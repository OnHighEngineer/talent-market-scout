"""Direct OpenWeb Ninja JSearch (search-v2) client, credit tracker, and normalizer."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from talent_scout.config import Settings, redact_secrets
from talent_scout.schemas import (
    HiringRequest,
    JobPosting,
    JobSearchInput,
    SearchPlan,
    normalize_country_code,
)
from talent_scout.tools.adzuna import (
    HttpBudgetExceededError,
    HttpBudgetTracker,
    _parse_retry_after,
    _safe_float,
    _safe_int,
)

JSEARCH_SEARCH_V2_URL = "https://api.openwebninja.com/jsearch/search-v2"
_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_AUTH_ERROR_CODES = frozenset({401, 403})

_ESTIMATE_SALARY_RE = re.compile(
    r"\b(?:estimated|est\.?|glassdoor\s+est|salary\s+estimate|approx(?:imate)?)\b",
    re.IGNORECASE,
)
_ESTIMATE_DESC_RE = re.compile(
    r"\b(?:estimated|glassdoor\s+est\.?|salary\s+estimate|pay\s+estimate|compensation\s+estimate|approx(?:imate)?)\b",
    re.IGNORECASE,
)
_EXPLICIT_SALARY_CUE_RE = re.compile(
    r"(?:[$₹£€]|\b(?:USD|INR|GBP|EUR|CAD|AUD|SGD|LPA|CPA|per\s+year|per\s+annum|per\s+hour|/hr|/yr)\b)",
    re.IGNORECASE,
)
_JSEARCH_PERIOD_MAP: dict[str, str] = {
    "year": "annual",
    "yearly": "annual",
    "annual": "annual",
    "annually": "annual",
    "annum": "annual",
    "month": "monthly",
    "monthly": "monthly",
    "hour": "hourly",
    "hourly": "hourly",
    "week": "weekly",
    "weekly": "weekly",
    "day": "daily",
    "daily": "daily",
}
_EMPLOYMENT_TIME_MAP: dict[str, str] = {
    "fulltime": "full_time",
    "full_time": "full_time",
    "parttime": "part_time",
    "part_time": "part_time",
    "contractor": "contract",
    "intern": "intern",
}


class JSearchCreditExceededError(RuntimeError):
    """Raised when JSearch request would exceed the per-run credit cap."""


@dataclass
class JSearchCreditTracker:
    """Conservatively reserves JSearch page credits prior to outbound HTTP dispatch."""

    max_credits: int
    reserved: int = 0
    billed: int = 0
    unverified: bool = False

    def remaining(self) -> int:
        return max(0, self.max_credits - self.reserved)

    def reserve(self, requested_pages: int) -> int:
        req = max(1, int(requested_pages))
        if self.reserved + req > self.max_credits:
            raise JSearchCreditExceededError(
                f"JSearch credit cap exhausted (reserved={self.reserved}/{self.max_credits}, requested={req})."
            )
        self.reserved += req
        return req

    def record_outcome(
        self,
        *,
        status_code: int | None,
        returned_jobs_count: int,
        reserved_now: int,
        is_timeout: bool,
    ) -> int | None:
        if status_code == 200:
            # OpenWeb Ninja: 1 credit per returned page (up to 10 jobs/page); 200 OK counts >= 1 credit even if empty.
            billed_now = min(reserved_now, max(1, (returned_jobs_count + 9) // 10))
            self.billed += billed_now
            return billed_now
        if is_timeout or status_code == 504:
            self.unverified = True
            return None
        return 0


@dataclass
class JSearchResponseBundle:
    """Normalized outcome from a JSearch search-v2 call."""

    postings: list[JobPosting] = field(default_factory=list)
    total_reported_count: int | None = None
    http_attempts_used: int = 0
    num_pages: int = 1
    cursor_used: str | None = None
    next_cursor: str | None = None
    credits_reserved: int = 0
    credits_billed: int | None = None
    credits_unverified: bool = False
    status_code: int | None = None
    error: str | None = None
    fatal_auth_error: bool = False
    ratelimit_remaining: int | None = None


def _map_date_posted(max_days_old: int) -> str:
    if max_days_old <= 1:
        return "today"
    if max_days_old <= 3:
        return "3days"
    if max_days_old <= 7:
        return "week"
    if max_days_old <= 30:
        return "month"
    return "all"


def build_jsearch_query_params(
    search_input: JobSearchInput,
    *,
    plan: SearchPlan | None = None,
    parsed_request: HiringRequest | None = None,
    num_pages: int = 1,
    cursor: str | None = None,
) -> dict[str, Any]:
    """Construct verified OpenWeb Ninja JSearch search-v2 parameters (never passing legacy offset page=)."""
    what = search_input.what.strip()
    where = search_input.where.strip()
    query_str = what if where.lower() in what.lower() else f"{what} in {where}"

    if parsed_request is not None and parsed_request.work_mode == "remote" and "remote" not in query_str.lower():
        query_str = f"{query_str} remote"

    params: dict[str, Any] = {
        "query": query_str,
        "country": normalize_country_code(search_input.country_code),
        "date_posted": _map_date_posted(search_input.max_days_old),
        "num_pages": max(1, min(20, int(num_pages))),
    }
    if cursor:
        params["cursor"] = cursor

    if parsed_request is not None:
        if parsed_request.work_mode == "remote":
            params["remote_jobs_only"] = "true"
        sen = (parsed_request.seniority or "").strip().lower()
        max_y = parsed_request.max_experience_years
        min_y = parsed_request.min_experience_years
        if (max_y is not None and max_y <= 2) or sen in {"internship", "fresher", "entry", "junior"}:
            params["job_requirements"] = "under_3_years_experience"
        elif (min_y is not None and min_y >= 4) or sen in {"senior", "lead_management"}:
            params["job_requirements"] = "more_than_3_years_experience"

    return params


def _select_jsearch_apply_url(raw: dict[str, Any]) -> tuple[str, bool | None]:
    options = raw.get("apply_options")
    if isinstance(options, list):
        for opt in options:
            if isinstance(opt, dict) and opt.get("is_direct") and opt.get("apply_link"):
                return str(opt["apply_link"]).strip(), True
    apply_link = str(raw.get("job_apply_link") or "").strip()
    is_direct_raw = raw.get("job_apply_is_direct")
    is_direct = bool(is_direct_raw) if isinstance(is_direct_raw, bool) else None
    if apply_link:
        return apply_link, is_direct
    google_link = str(raw.get("job_google_link") or "").strip()
    if google_link:
        return google_link, False
    return "", is_direct


def _classify_jsearch_salary(
    s_min: float | None,
    s_max: float | None,
    raw: dict[str, Any],
) -> tuple[str | None, str]:
    if s_min is None and s_max is None:
        return None, "unknown"
    sal_str = str(raw.get("job_salary_string") or "").strip()
    desc = str(raw.get("job_description") or "")
    if _ESTIMATE_SALARY_RE.search(sal_str):
        return "jsearch_estimated", "predicted"
    if sal_str and not _ESTIMATE_SALARY_RE.search(sal_str):
        return "jsearch_employer_string", "disclosed"
    # Non-null numeric min/max without explicit employer string or non-estimate text cue -> unknown provenance.
    if not _ESTIMATE_DESC_RE.search(desc):
        for val in (s_min, s_max):
            if val is not None and val > 0:
                int_tok = str(int(val)) if float(val).is_integer() else None
                if int_tok and int_tok in desc and _EXPLICIT_SALARY_CUE_RE.search(desc):
                    return "jsearch_description_match", "disclosed"
    elif _ESTIMATE_DESC_RE.search(desc):
        return "jsearch_estimated", "predicted"
    return "jsearch_unverified", "unknown"


def _normalize_jsearch_country(raw_country: Any, fallback_code: str) -> str:
    if isinstance(raw_country, str) and raw_country.strip():
        try:
            return normalize_country_code(raw_country)
        except ValueError:
            pass
    return normalize_country_code(fallback_code)


def _format_jsearch_datetime(raw: dict[str, Any]) -> str | None:
    dt_str = raw.get("job_posted_at_datetime_utc")
    if isinstance(dt_str, str) and dt_str.strip():
        return dt_str.strip()
    ts = _safe_int(raw.get("job_posted_at_timestamp"))
    if ts is not None and ts > 0:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def normalize_jsearch_posting(
    raw: dict[str, Any],
    fallback_country_code: str,
    *,
    redact_settings: Settings | None = None,
) -> JobPosting:
    """Map one OpenWeb Ninja JSearch item into JobPosting safely without fabricating pay/experience."""
    cc = _normalize_jsearch_country(raw.get("job_country"), fallback_country_code)
    city = str(raw.get("job_city") or "").strip()
    state = str(raw.get("job_state") or "").strip()
    country_lbl = str(raw.get("job_country") or cc.upper()).strip()
    area = [part for part in (country_lbl, state, city) if part]
    loc_parts = [part for part in (city, state, country_lbl if not (city or state) else "") if part]
    loc_display = ", ".join(loc_parts)

    url, is_direct = _select_jsearch_apply_url(raw)
    s_min = _safe_float(raw.get("job_min_salary"))
    s_max = _safe_float(raw.get("job_max_salary"))
    raw_flag, pred_status = _classify_jsearch_salary(s_min, s_max, raw)

    raw_period = str(raw.get("job_salary_period") or "").strip().lower()
    salary_period = _JSEARCH_PERIOD_MAP.get(raw_period) if raw_period else None
    raw_currency = str(raw.get("job_salary_currency") or "").strip().upper() or None

    emp_type = str(raw.get("job_employment_type") or "").strip().lower()
    contract_time = _EMPLOYMENT_TIME_MAP.get(emp_type)

    req_exp = raw.get("job_required_experience")
    req_months: int | None = None
    no_exp: bool | None = None
    exp_mentioned: bool | None = None
    if isinstance(req_exp, dict):
        if isinstance(req_exp.get("experience_mentioned"), bool):
            exp_mentioned = req_exp["experience_mentioned"]
        if isinstance(req_exp.get("no_experience_required"), bool):
            no_exp = req_exp["no_experience_required"]
        months_val = _safe_int(req_exp.get("required_experience_in_months"))
        if months_val is not None and months_val >= 0 and not req_exp.get("experience_preferred"):
            req_months = months_val

    return JobPosting(
        posting_id=str(raw.get("job_id") or "").strip(),
        source="jsearch",
        title=str(raw.get("job_title") or "").strip(),
        company=(str(raw.get("employer_name")).strip() if raw.get("employer_name") else None),
        location_display=loc_display,
        location_area=area,
        country_code=cc,
        redirect_url=redact_secrets(url, redact_settings),
        created_at=_format_jsearch_datetime(raw),
        description_snippet=str(raw.get("job_description") or "").strip(),
        salary_min=s_min,
        salary_max=s_max,
        salary_is_predicted_raw=raw_flag,
        salary_prediction_status=pred_status,  # type: ignore[arg-type]
        salary_currency=raw_currency,
        salary_period=salary_period,
        contract_time=contract_time,
        contract_type=emp_type or None,
        is_remote=raw.get("job_is_remote") if isinstance(raw.get("job_is_remote"), bool) else None,
        required_experience_months=req_months,
        no_experience_required=no_exp,
        experience_mentioned=exp_mentioned,
        publisher=(str(raw.get("job_publisher")).strip() if raw.get("job_publisher") else None),
        is_direct_apply=is_direct,
    )


class JSearchClient:
    """Bounded direct OpenWeb Ninja JSearch search-v2 client enforcing HTTP and credit caps."""

    def __init__(
        self,
        api_key: str | None,
        *,
        max_http_attempts: int = 2,
        timeout_seconds: float = 25.0,
        max_retry_delay_seconds: float = 5.0,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        redact_settings: Settings | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self.max_http_attempts = max(1, max_http_attempts)
        self.timeout_seconds = timeout_seconds
        self.max_retry_delay_seconds = max_retry_delay_seconds
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._redact_settings = redact_settings

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _redact(self, message: str) -> str:
        cleaned = redact_secrets(message, self._redact_settings)
        if self._api_key:
            cleaned = cleaned.replace(self._api_key, "[REDACTED]")
        return cleaned

    def search(
        self,
        search_input: JobSearchInput,
        *,
        plan: SearchPlan | None = None,
        parsed_request: HiringRequest | None = None,
        global_budget: HttpBudgetTracker,
        provider_budget: HttpBudgetTracker,
        credit_tracker: JSearchCreditTracker,
        num_pages: int = 5,
        cursor: str | None = None,
    ) -> JSearchResponseBundle:
        """Execute bounded search-v2 call reserving credits conservatively before HTTP dispatch."""
        if not self._api_key:
            return JSearchResponseBundle(
                error="Missing JSearch credentials (JSEARCH_API_KEY).",
                fatal_auth_error=True,
            )

        credits_left = credit_tracker.remaining()
        if credits_left <= 0:
            return JSearchResponseBundle(
                error=f"JSearch credit cap exhausted ({credit_tracker.reserved}/{credit_tracker.max_credits})."
            )

        effective_pages = max(1, min(20, int(num_pages), credits_left))
        attempts_used = 0
        reserved_total = 0
        billed_total: int | None = 0
        unverified_any = False
        last_status: int | None = None
        last_error: str | None = None

        with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
            for attempt in range(1, self.max_http_attempts + 1):
                if global_budget.remaining() <= 0 or provider_budget.remaining() <= 0:
                    err_msg = (
                        last_error
                        or f"HTTP budget exhausted (global={global_budget.used}/{global_budget.max_requests}, "
                        f"jsearch={provider_budget.used}/{provider_budget.max_requests})."
                    )
                    return JSearchResponseBundle(
                        http_attempts_used=attempts_used,
                        num_pages=effective_pages,
                        cursor_used=cursor,
                        credits_reserved=reserved_total,
                        credits_billed=None if unverified_any else billed_total,
                        credits_unverified=unverified_any,
                        status_code=last_status,
                        error=err_msg,
                    )

                credits_left_now = credit_tracker.remaining()
                if credits_left_now <= 0:
                    return JSearchResponseBundle(
                        http_attempts_used=attempts_used,
                        num_pages=effective_pages,
                        cursor_used=cursor,
                        credits_reserved=reserved_total,
                        credits_billed=None if unverified_any else billed_total,
                        credits_unverified=unverified_any,
                        status_code=last_status,
                        error=last_error or "JSearch credit cap exhausted.",
                    )

                pages_this_attempt = min(effective_pages, credits_left_now)
                try:
                    # Check/consume global HTTP budget (and shared server cap) before consuming run credits.
                    if credit_tracker.remaining() < pages_this_attempt:
                        raise JSearchCreditExceededError(
                            f"JSearch credit cap exhausted (reserved={credit_tracker.reserved}/{credit_tracker.max_credits})."
                        )
                    global_budget.consume()
                    provider_budget.consume()
                    credit_tracker.reserve(pages_this_attempt)
                except (HttpBudgetExceededError, JSearchCreditExceededError) as exc:
                    return JSearchResponseBundle(
                        http_attempts_used=attempts_used,
                        num_pages=pages_this_attempt,
                        cursor_used=cursor,
                        credits_reserved=reserved_total,
                        credits_billed=None if unverified_any else billed_total,
                        credits_unverified=unverified_any,
                        status_code=last_status,
                        error=str(exc),
                    )

                reserved_total += pages_this_attempt
                attempts_used += 1
                params = build_jsearch_query_params(
                    search_input,
                    plan=plan,
                    parsed_request=parsed_request,
                    num_pages=pages_this_attempt,
                    cursor=cursor,
                )
                last_status = None
                try:
                    response = client.get(
                        JSEARCH_SEARCH_V2_URL,
                        headers={"x-api-key": self._api_key},
                        params=params,
                    )
                    last_status = response.status_code
                except httpx.TimeoutException as exc:
                    credit_tracker.record_outcome(
                        status_code=None,
                        returned_jobs_count=0,
                        reserved_now=pages_this_attempt,
                        is_timeout=True,
                    )
                    unverified_any = True
                    last_error = self._redact(f"{type(exc).__name__}: {exc}")
                    if (
                        attempt < self.max_http_attempts
                        and global_budget.remaining() > 0
                        and provider_budget.remaining() > 0
                        and credit_tracker.remaining() > 0
                    ):
                        self._sleep_fn(min(0.5 * attempt, self.max_retry_delay_seconds))
                        continue
                    return JSearchResponseBundle(
                        http_attempts_used=attempts_used,
                        num_pages=pages_this_attempt,
                        cursor_used=cursor,
                        credits_reserved=reserved_total,
                        credits_billed=None,
                        credits_unverified=True,
                        status_code=last_status,
                        error=last_error,
                    )
                except httpx.HTTPError as exc:
                    last_error = self._redact(f"{type(exc).__name__}: {exc}")
                    retryable = isinstance(exc, httpx.TransportError)
                    if (
                        retryable
                        and attempt < self.max_http_attempts
                        and global_budget.remaining() > 0
                        and provider_budget.remaining() > 0
                        and credit_tracker.remaining() > 0
                    ):
                        self._sleep_fn(min(0.5 * attempt, self.max_retry_delay_seconds))
                        continue
                    return JSearchResponseBundle(
                        http_attempts_used=attempts_used,
                        num_pages=pages_this_attempt,
                        cursor_used=cursor,
                        credits_reserved=reserved_total,
                        credits_billed=None if unverified_any else billed_total,
                        credits_unverified=unverified_any,
                        status_code=last_status,
                        error=last_error,
                    )

                if response.status_code == 200:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        billed_now = credit_tracker.record_outcome(
                            status_code=200,
                            returned_jobs_count=0,
                            reserved_now=pages_this_attempt,
                            is_timeout=False,
                        )
                        if billed_now is not None:
                            billed_total += billed_now
                        return JSearchResponseBundle(
                            http_attempts_used=attempts_used,
                            num_pages=pages_this_attempt,
                            cursor_used=cursor,
                            credits_reserved=reserved_total,
                            credits_billed=None if unverified_any else billed_total,
                            credits_unverified=unverified_any,
                            status_code=200,
                            error=self._redact(f"Invalid JSON from JSearch: {exc}"),
                        )

                    data_obj = payload.get("data")
                    if isinstance(data_obj, dict):
                        raw_jobs = data_obj.get("jobs") or []
                        next_cursor = data_obj.get("cursor") or data_obj.get("next_cursor")
                    elif isinstance(data_obj, list):
                        raw_jobs = data_obj
                        next_cursor = payload.get("cursor") or payload.get("next_cursor")
                    else:
                        raw_jobs = []
                        next_cursor = None

                    postings = [
                        normalize_jsearch_posting(
                            item,
                            search_input.country_code,
                            redact_settings=self._redact_settings,
                        )
                        for item in raw_jobs
                        if isinstance(item, dict)
                    ]
                    billed_now = credit_tracker.record_outcome(
                        status_code=200,
                        returned_jobs_count=len(postings),
                        reserved_now=pages_this_attempt,
                        is_timeout=False,
                    )
                    if not unverified_any and billed_now is not None:
                        billed_total = (billed_total or 0) + billed_now

                    return JSearchResponseBundle(
                        postings=postings,
                        total_reported_count=None,  # JSearch does not provide total market match count
                        http_attempts_used=attempts_used,
                        num_pages=pages_this_attempt,
                        cursor_used=cursor,
                        next_cursor=str(next_cursor).strip() if next_cursor else None,
                        credits_reserved=reserved_total,
                        credits_billed=None if unverified_any else billed_total,
                        credits_unverified=unverified_any,
                        status_code=200,
                        ratelimit_remaining=_safe_int(response.headers.get("x-ratelimit-requests-remaining")),
                    )

                if response.status_code in _AUTH_ERROR_CODES:
                    snippet = self._redact(response.text[:250])
                    return JSearchResponseBundle(
                        http_attempts_used=attempts_used,
                        num_pages=pages_this_attempt,
                        cursor_used=cursor,
                        credits_reserved=reserved_total,
                        credits_billed=None if unverified_any else billed_total,
                        credits_unverified=unverified_any,
                        status_code=response.status_code,
                        error=f"JSearch authentication error (HTTP {response.status_code}): {snippet}",
                        fatal_auth_error=True,
                    )

                if response.status_code in _TRANSIENT_STATUS_CODES:
                    is_504 = response.status_code == 504
                    if is_504:
                        credit_tracker.record_outcome(
                            status_code=504,
                            returned_jobs_count=0,
                            reserved_now=pages_this_attempt,
                            is_timeout=True,
                        )
                        unverified_any = True
                    last_error = self._redact(
                        f"JSearch transient HTTP {response.status_code}: {response.text[:200]}"
                    )
                    if (
                        attempt < self.max_http_attempts
                        and global_budget.remaining() > 0
                        and provider_budget.remaining() > 0
                        and credit_tracker.remaining() > 0
                    ):
                        delay = (
                            _parse_retry_after(
                                response.headers.get("Retry-After"),
                                self.max_retry_delay_seconds,
                            )
                            if response.status_code == 429
                            else min(0.5 * attempt, self.max_retry_delay_seconds)
                        )
                        self._sleep_fn(delay)
                        continue
                    return JSearchResponseBundle(
                        http_attempts_used=attempts_used,
                        num_pages=pages_this_attempt,
                        cursor_used=cursor,
                        credits_reserved=reserved_total,
                        credits_billed=None if unverified_any else billed_total,
                        credits_unverified=unverified_any,
                        status_code=response.status_code,
                        error=last_error,
                    )

                return JSearchResponseBundle(
                    http_attempts_used=attempts_used,
                    num_pages=pages_this_attempt,
                    cursor_used=cursor,
                    credits_reserved=reserved_total,
                    credits_billed=None if unverified_any else billed_total,
                    credits_unverified=unverified_any,
                    status_code=response.status_code,
                    error=self._redact(
                        f"JSearch client error (HTTP {response.status_code}): {response.text[:200]}"
                    ),
                )

        return JSearchResponseBundle(
            http_attempts_used=attempts_used,
            num_pages=effective_pages,
            cursor_used=cursor,
            credits_reserved=reserved_total,
            credits_billed=None if unverified_any else billed_total,
            credits_unverified=unverified_any,
            status_code=last_status,
            error=last_error,
        )
