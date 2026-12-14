"""Adzuna Jobs API client, HTTP request budget tracker, and LangChain @tool wrapper."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from langchain_core.tools import BaseTool, tool

from talent_scout.config import ServerUsageLimitError, Settings, redact_secrets
from talent_scout.schemas import (
    COUNTRY_DEFAULT_CURRENCY,
    AdzunaSearchInput,
    JobPosting,
    normalize_country_code,
    normalize_prediction_flag,
)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_AUTH_ERROR_CODES = frozenset({401, 403})


class HttpBudgetExceededError(RuntimeError):
    """Raised when outbound HTTP calls would exceed the per-run request budget."""


@dataclass
class HttpBudgetTracker:
    """Counts every outbound HTTP attempt prior to execution, respecting optional shared server caps."""

    max_requests: int
    used: int = 0
    shared_remaining_fn: Callable[[], int] | None = field(default=None, repr=False)
    on_before_consume: Callable[[], Any] | None = field(default=None, repr=False)
    shared_exhausted: bool = field(default=False, repr=False)

    def remaining(self) -> int:
        per_run = max(0, self.max_requests - self.used)
        if self.shared_remaining_fn is None:
            return per_run
        shared_left = max(0, int(self.shared_remaining_fn()))
        if shared_left <= 0:
            self.shared_exhausted = True
        return min(per_run, shared_left)

    def consume(self) -> int:
        if self.used >= self.max_requests:
            raise HttpBudgetExceededError(
                f"Per-run HTTP budget exhausted ({self.used}/{self.max_requests})."
            )
        if self.on_before_consume is not None:
            try:
                self.on_before_consume()
            except ServerUsageLimitError as exc:
                self.shared_exhausted = True
                raise HttpBudgetExceededError(str(exc)) from exc
        self.used += 1
        return self.used


@dataclass
class AdzunaResponseBundle:
    """Normalized outcome of a single Adzuna search tool call."""

    postings: list[JobPosting] = field(default_factory=list)
    total_reported_count: int | None = None
    http_attempts_used: int = 0
    status_code: int | None = None
    error: str | None = None
    fatal_auth_error: bool = False


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def normalize_adzuna_posting(
    raw: dict[str, Any],
    country_code: str,
    *,
    redact_settings: Settings | None = None,
) -> JobPosting:
    """Convert one Adzuna JSON item into a normalized JobPosting without losing raw salary info."""
    cc = normalize_country_code(country_code)
    location_obj = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    company_obj = raw.get("company") if isinstance(raw.get("company"), dict) else {}
    raw_flag, pred_status = normalize_prediction_flag(raw.get("salary_is_predicted"))

    s_min = _safe_float(raw.get("salary_min"))
    s_max = _safe_float(raw.get("salary_max"))
    raw_period = raw.get("salary_period")
    # Adzuna's API documents salary_min/salary_max as normalized annual amounts in local currency.
    salary_period = (
        str(raw_period).strip().lower()
        if raw_period is not None and str(raw_period).strip()
        else ("annual" if (s_min is not None or s_max is not None) else None)
    )

    return JobPosting(
        posting_id=str(raw.get("id") or "").strip(),
        source="adzuna",
        title=str(raw.get("title") or "").strip(),
        company=(str(company_obj["display_name"]).strip() if company_obj.get("display_name") else None),
        location_display=str(location_obj.get("display_name") or "").strip(),
        location_area=[str(part) for part in (location_obj.get("area") or []) if part is not None],
        country_code=cc,
        redirect_url=redact_secrets(str(raw.get("redirect_url") or "").strip(), redact_settings),
        adref=(str(raw["adref"]) if raw.get("adref") is not None else None),
        created_at=(str(raw["created"]) if raw.get("created") is not None else None),
        description_snippet=str(raw.get("description") or "").strip(),
        salary_min=s_min,
        salary_max=s_max,
        salary_is_predicted_raw=raw_flag,
        salary_prediction_status=pred_status,
        salary_currency=COUNTRY_DEFAULT_CURRENCY.get(cc),
        salary_period=salary_period,
        contract_time=(str(raw["contract_time"]) if raw.get("contract_time") is not None else None),
        contract_type=(str(raw["contract_type"]) if raw.get("contract_type") is not None else None),
    )


def _parse_retry_after(header_val: str | None, max_delay: float) -> float:
    if not header_val:
        return min(1.0, max_delay)
    try:
        parsed = float(header_val.strip())
    except ValueError:
        return min(1.0, max_delay)
    return max(0.0, min(parsed, max_delay))


class AdzunaClient:
    """Bounded HTTP client for Adzuna job searches with secret redaction."""

    def __init__(
        self,
        app_id: str | None,
        app_key: str | None,
        *,
        max_http_attempts: int = 2,
        timeout_seconds: float = 20.0,
        max_retry_delay_seconds: float = 5.0,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        redact_settings: Settings | None = None,
    ) -> None:
        self._app_id = app_id.strip() if app_id else None
        self._app_key = app_key.strip() if app_key else None
        self.max_http_attempts = max(1, max_http_attempts)
        self.timeout_seconds = timeout_seconds
        self.max_retry_delay_seconds = max_retry_delay_seconds
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._redact_settings = redact_settings

    def _redact(self, message: str) -> str:
        cleaned = redact_secrets(message, self._redact_settings)
        for secret in (self._app_id, self._app_key):
            if secret:
                cleaned = cleaned.replace(secret, "[REDACTED]")
        return cleaned

    def search(
        self,
        params: AdzunaSearchInput,
        *,
        budget: HttpBudgetTracker,
    ) -> AdzunaResponseBundle:
        """Execute a validated Adzuna search respecting per-run HTTP budget and retry bounds."""
        if not self._app_id or not self._app_key:
            return AdzunaResponseBundle(
                error="Missing Adzuna credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY).",
                fatal_auth_error=True,
            )

        url = f"{ADZUNA_BASE_URL}/{params.country_code}/search/{params.page}"
        query = {
            "app_id": self._app_id,
            "app_key": self._app_key,
            "what": params.what,
            "where": params.where,
            "results_per_page": params.results_per_page,
            "max_days_old": params.max_days_old,
        }

        attempts_used = 0
        last_status: int | None = None
        last_error: str | None = None

        with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
            for attempt in range(1, self.max_http_attempts + 1):
                try:
                    budget.consume()
                except HttpBudgetExceededError as exc:
                    return AdzunaResponseBundle(
                        http_attempts_used=attempts_used,
                        status_code=last_status,
                        error=str(exc),
                    )

                attempts_used += 1
                last_status = None
                try:
                    response = client.get(url, params=query)
                    last_status = response.status_code
                except httpx.HTTPError as exc:
                    last_error = self._redact(f"{type(exc).__name__}: {exc}")
                    retryable = isinstance(exc, (httpx.TimeoutException, httpx.TransportError))
                    if retryable and attempt < self.max_http_attempts and budget.remaining() > 0:
                        self._sleep_fn(min(0.5 * attempt, self.max_retry_delay_seconds))
                        continue
                    return AdzunaResponseBundle(
                        http_attempts_used=attempts_used,
                        status_code=last_status,
                        error=last_error,
                    )

                if response.status_code == 200:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        return AdzunaResponseBundle(
                            http_attempts_used=attempts_used,
                            status_code=200,
                            error=self._redact(f"Invalid JSON from Adzuna: {exc}"),
                        )
                    raw_results = payload.get("results") or []
                    postings = [
                        normalize_adzuna_posting(
                            item,
                            params.country_code,
                            redact_settings=self._redact_settings,
                        )
                        for item in raw_results
                        if isinstance(item, dict)
                    ]
                    total_count = _safe_int(payload.get("count"))
                    return AdzunaResponseBundle(
                        postings=postings,
                        total_reported_count=total_count,
                        http_attempts_used=attempts_used,
                        status_code=200,
                    )

                if response.status_code in _AUTH_ERROR_CODES:
                    snippet = self._redact(response.text[:250])
                    return AdzunaResponseBundle(
                        http_attempts_used=attempts_used,
                        status_code=response.status_code,
                        error=f"Adzuna authentication error (HTTP {response.status_code}): {snippet}",
                        fatal_auth_error=True,
                    )

                if response.status_code in _TRANSIENT_STATUS_CODES:
                    last_error = self._redact(
                        f"Adzuna transient HTTP {response.status_code}: {response.text[:200]}"
                    )
                    if attempt < self.max_http_attempts and budget.remaining() > 0:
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
                    return AdzunaResponseBundle(
                        http_attempts_used=attempts_used,
                        status_code=response.status_code,
                        error=last_error,
                    )

                # Permanent client error (400, 404, 422, etc.): do not retry.
                return AdzunaResponseBundle(
                    http_attempts_used=attempts_used,
                    status_code=response.status_code,
                    error=self._redact(
                        f"Adzuna client error (HTTP {response.status_code}): {response.text[:200]}"
                    ),
                )

        return AdzunaResponseBundle(
            http_attempts_used=attempts_used,
            status_code=last_status,
            error=last_error,
        )


def make_adzuna_search_tool(
    *,
    client: AdzunaClient,
    budget: HttpBudgetTracker,
    collector: list[JobPosting],
    attempt_log: list[dict[str, Any]],
) -> BaseTool:
    """Create the registered LangChain @tool bound to the LLM during execute_search."""

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
    def search_adzuna_jobs(
        what: str,
        where: str,
        country_code: str,
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> str:
        """Search real job postings on Adzuna for a role, location, and country code."""
        validated = AdzunaSearchInput(
            what=what,
            where=where,
            country_code=country_code,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
        )
        bundle = client.search(validated, budget=budget)
        collector.extend(bundle.postings)
        attempt_log.append(
            {
                "what": validated.what,
                "where": validated.where,
                "country_code": validated.country_code,
                "page": validated.page,
                "results_per_page": validated.results_per_page,
                "max_days_old": validated.max_days_old,
                "http_attempts_charged": bundle.http_attempts_used,
                "raw_returned": len(bundle.postings),
                "total_reported_count": bundle.total_reported_count,
                "status_code": bundle.status_code,
                "error": bundle.error,
                "fatal_auth_error": bundle.fatal_auth_error,
            }
        )
        compact = {
            "status_code": bundle.status_code,
            "returned_count": len(bundle.postings),
            "total_reported_count": bundle.total_reported_count,
            "http_attempts_used": bundle.http_attempts_used,
            "budget_remaining": budget.remaining(),
            "error": bundle.error,
        }
        return json.dumps(compact)

    return search_adzuna_jobs
