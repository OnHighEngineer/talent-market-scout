"""Search planning and controlled model tool-calling execution nodes."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END
from langgraph.types import interrupt

from talent_scout.config import (
    Settings,
    SharedLiveUsageTracker,
    authorize_live_execution,
    get_shared_live_usage_tracker,
    redact_secrets,
)
from talent_scout.nodes.filtering import (
    _has_discipline_or_seniority_conflict,
    is_compatible_title_variant,
)
from talent_scout.schemas import (
    FilterStats,
    HiringRequest,
    JobPosting,
    JobSearchInput,
    RetrievalResult,
    SearchAttemptRecord,
    SearchPlan,
    SearchPlanEdits,
    normalize_country_code,
)
from talent_scout.state import ScoutState
from talent_scout.tools.adzuna import AdzunaClient, HttpBudgetTracker
from talent_scout.tools.jsearch import JSearchClient, JSearchCreditTracker
from talent_scout.tools.providers import AdzunaProvider, JSearchProvider, make_jobs_search_tool

_ALLOWED_SEARCH_TOOL_NAMES = frozenset({"search_jobs", "search_adzuna_jobs"})

_PLAN_SYSTEM_PROMPT = (
    "You draft a focused SearchPlan for job market retrieval.\n"
    "Preserve the user's exact country_code, geography/location, discipline, seniority, and experience year bounds.\n"
    "On initial search, keep max_days_old to the user's requested timeframe (default 30).\n"
    "On broadening retries, widen title_variants (compatible same-level titles only) or max_days_old "
    "without changing country_code, location, discipline, seniority, or dropping junior/experience constraints.\n"
    "Never broaden a junior or entry-level search into senior, lead, or mid-level roles.\n"
    "Avoid repeating queries already listed in attempted_queries."
)

_TOOL_SYSTEM_PROMPT = (
    "You execute job search queries by calling the search_jobs tool.\n"
    "Follow these rules strictly:\n"
    "- Call ONLY search_jobs.\n"
    "- Use lowercase 2-letter country_code matching the SearchPlan.\n"
    "- Keep where aligned to SearchPlan.location.\n"
    "- Keep what aligned to SearchPlan.primary_role or SearchPlan.title_variants without violating seniority.\n"
    "- Respect results_per_page <= 50 and page <= max_pages_per_tool_call.\n"
    "- Do NOT repeat any query key in attempted_queries."
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _query_key(params: JobSearchInput, *, provider: str = "adzuna") -> str:
    return "|".join(
        [
            provider.strip().lower(),
            params.what.strip().lower(),
            params.where.strip().lower(),
            params.country_code.strip().lower(),
            str(params.page),
            str(params.max_days_old),
        ]
    )


def _deterministic_fallback_plan(
    req: HiringRequest,
    retry_count: int,
    target_postings: int,
) -> SearchPlan:
    role = (req.role or "").strip()
    base_days = req.timeframe_days or 30
    days = base_days if retry_count == 0 else min(90, base_days + 30 * retry_count)
    variants = [role]
    if retry_count >= 1 and req.seniority:
        if req.seniority in {"junior", "entry", "fresher", "internship"}:
            stripped = re.sub(
                r"\b(?:junior|jr\.?|entry[\s-]+level|fresher|intern(?:ship)?)\b",
                "",
                role,
                flags=re.IGNORECASE,
            ).strip()
            if stripped and f"Entry Level {stripped}" not in variants:
                variants.append(f"Entry Level {stripped}")
        else:
            stripped = re.sub(
                r"\b(?:senior|sr\.?|mid[\s-]+level|lead|manager|director|head|associate|assoc\.?|staff|principal)\b",
                "",
                role,
                flags=re.IGNORECASE,
            ).strip()
            if stripped and stripped.lower() != role.lower():
                variants.append(stripped)
    return SearchPlan(
        primary_role=role,
        title_variants=variants,
        country_code=req.country_code or "us",
        location=req.location or "",
        seniority=req.seniority,
        min_experience_years=req.min_experience_years,
        max_experience_years=req.max_experience_years,
        work_mode=req.work_mode,
        max_days_old=days,
        target_postings=target_postings,
        rationale=f"Deterministic plan for round {retry_count + 1}",
    )


def plan_search(
    state: ScoutState,
    *,
    llm: Any,
    settings: Settings,
) -> dict[str, Any]:
    """Draft or broaden a validated SearchPlan while preserving user constraints."""
    parsed = state.get("parsed_request")
    if parsed is None:
        raise ValueError("plan_search requires parsed_request in state.")

    prev_plan = state.get("search_plan")
    existing_retry = int(state.get("search_retry_count") or 0)
    if prev_plan is not None and state.get("provider_switch_pending"):
        active_prov = state.get("active_provider") or settings.fallback_jobs_provider
        return {
            "search_plan": prev_plan,
            "search_retry_count": existing_retry,
            "provider_switch_pending": False,
            "run_notes": [
                f"Switched active provider to fallback '{active_prov}' without consuming a search broadening retry "
                f"(broadening used: {existing_retry}/{settings.max_search_retries})."
            ],
            "executed_nodes": ["plan_search"],
        }

    retry_count = 0 if prev_plan is None else existing_retry + 1
    attempted = list(state.get("attempted_queries") or [])

    base_days = parsed.timeframe_days or 30
    enforced_days = (
        base_days
        if retry_count == 0
        else min(90, (prev_plan.max_days_old if prev_plan else base_days) + 30)
    )

    prompt = (
        f"HiringRequest: {parsed.model_dump_json()}\n"
        f"Search retry count: {retry_count}\n"
        f"Target max_days_old: {enforced_days}\n"
        f"Target postings: {settings.target_postings}\n"
        f"Attempted query keys: {attempted[-10:]}"
    )

    plan: SearchPlan | None = None
    notes: list[str] = []
    try:
        structured_llm = llm.with_structured_output(SearchPlan)
        raw_plan = structured_llm.invoke(
            [SystemMessage(content=_PLAN_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        plan = (
            raw_plan
            if isinstance(raw_plan, SearchPlan)
            else SearchPlan.model_validate(raw_plan)
        )
    except Exception as exc:
        notes.append(
            redact_secrets(f"plan_search used deterministic fallback after LLM error: {exc}", settings)
        )
        plan = _deterministic_fallback_plan(parsed, retry_count, settings.target_postings)

    # Programmatically preserve immutable user constraints and user-approved edits.
    if prev_plan is not None and state.get("plan_approval_status") == "approved":
        primary_role = prev_plan.primary_role.strip()
        target_postings_cap = prev_plan.target_postings
        prior_variants = list(prev_plan.title_variants)
    else:
        primary_role = (parsed.role or plan.primary_role).strip()
        target_postings_cap = prev_plan.target_postings if prev_plan is not None else settings.target_postings
        prior_variants = []

    deduped_variants: list[str] = []
    seen_v: set[str] = set()
    for variant in [primary_role, *plan.title_variants, *prior_variants]:
        cleaned = variant.strip()
        if (
            cleaned
            and cleaned.lower() not in seen_v
            and (cleaned.lower() == primary_role.lower() or is_compatible_title_variant(cleaned, parsed))
        ):
            deduped_variants.append(cleaned)
            seen_v.add(cleaned.lower())

    enforced_plan = SearchPlan(
        primary_role=primary_role,
        title_variants=deduped_variants or [primary_role],
        country_code=normalize_country_code(parsed.country_code or plan.country_code),
        location=(parsed.location or plan.location).strip(),
        seniority=parsed.seniority,
        min_experience_years=parsed.min_experience_years,
        max_experience_years=parsed.max_experience_years,
        work_mode=parsed.work_mode,
        max_days_old=enforced_days,
        target_postings=target_postings_cap,
        rationale=plan.rationale or f"Search round {retry_count + 1}",
    )

    notes.append(
        f"Planned search round {retry_count + 1}: variants={enforced_plan.title_variants}, "
        f"where={enforced_plan.location!r}, country={enforced_plan.country_code}, "
        f"max_days_old={enforced_plan.max_days_old}."
    )
    return {
        "search_plan": enforced_plan,
        "search_retry_count": retry_count,
        "provider_switch_pending": False,
        "run_notes": notes,
        "executed_nodes": ["plan_search"],
    }


def _validate_tool_call(
    tool_call: dict[str, Any],
    plan: SearchPlan,
    parsed: HiringRequest,
    settings: Settings,
    attempted_queries: set[str],
    *,
    active_provider: str = "adzuna",
) -> tuple[JobSearchInput | None, str | None]:
    name = tool_call.get("name")
    if name not in _ALLOWED_SEARCH_TOOL_NAMES:
        return None, f"Unsupported tool name {name!r}; expected 'search_jobs'."

    raw_args = tool_call.get("args")
    if not isinstance(raw_args, dict):
        return None, "Tool arguments must be a dictionary."

    try:
        validated = JobSearchInput.model_validate(raw_args)
    except Exception as exc:
        return None, f"Schema validation failed: {exc}"

    if validated.country_code != plan.country_code:
        return (
            None,
            f"country_code {validated.country_code!r} does not match planned {plan.country_code!r}.",
        )

    primary_city_part = plan.location.split(",")[0].strip().lower()
    primary_city_tokens = _tokens(primary_city_part) - {"all", "of", "the", "in"}
    arg_loc_tokens = _tokens(validated.where)
    if primary_city_tokens:
        if primary_city_tokens & {"bangalore", "bengaluru"}:
            if not (arg_loc_tokens & {"bangalore", "bengaluru"}):
                return (
                    None,
                    f"where {validated.where!r} drifted outside planned location {plan.location!r}.",
                )
        elif not (primary_city_tokens <= arg_loc_tokens):
            return (
                None,
                f"where {validated.where!r} drifted outside planned location {plan.location!r}.",
            )

    if validated.max_days_old > plan.max_days_old:
        return (
            None,
            f"max_days_old={validated.max_days_old} exceeds planned window {plan.max_days_old}.",
        )

    allowed_role_tokens = _tokens(plan.primary_role) | _tokens(" ".join(plan.title_variants))
    if parsed.discipline:
        allowed_role_tokens |= _tokens(parsed.discipline)
    arg_role_tokens = _tokens(validated.what)
    # Remove generic connectors before checking role overlap.
    stopwords = {"and", "or", "in", "of", "the", "a", "to"}
    if (allowed_role_tokens - stopwords) and not (
        (allowed_role_tokens - stopwords) & (arg_role_tokens - stopwords)
    ):
        return (
            None,
            f"what {validated.what!r} does not match planned role {plan.primary_role!r}.",
        )

    if _has_discipline_or_seniority_conflict(validated.what, parsed):
        return (
            None,
            f"what {validated.what!r} conflicts with requested discipline or seniority {parsed.seniority!r}.",
        )

    if validated.page > settings.max_pages_per_tool_call:
        return (
            None,
            f"page={validated.page} exceeds MAX_PAGES_PER_TOOL_CALL={settings.max_pages_per_tool_call}.",
        )

    max_per_page = min(50, plan.target_postings)
    if validated.results_per_page > max_per_page:
        return (
            None,
            f"results_per_page={validated.results_per_page} exceeds approved plan limit {max_per_page}.",
        )

    qkey = _query_key(validated, provider=active_provider)
    if qkey in attempted_queries:
        return None, f"Query {qkey!r} was already executed in a previous round."

    return validated, None


def execute_search(
    state: ScoutState,
    *,
    llm: Any,
    settings: Settings,
    adzuna_client: AdzunaClient,
    jsearch_client: JSearchClient | None = None,
    allow_live_execution: bool | None = None,
    fixture_mode: bool = False,
    usage_tracker: SharedLiveUsageTracker | None = None,
) -> dict[str, Any]:
    """Use bound Gemini tool calling and route deterministically across primary/fallback providers."""
    plan = state.get("search_plan")
    parsed = state.get("parsed_request")
    if plan is None or parsed is None:
        raise ValueError("execute_search requires search_plan and parsed_request in state.")

    is_verified_fixture = bool(fixture_mode and state.get("is_synthetic_fixture", False))
    if settings.hosted_deployment and not is_verified_fixture:
        ok_live, reason_live = authorize_live_execution(
            settings,
            confirm_live=bool(allow_live_execution),
            check_shared_cap=False,
        )
        if not ok_live:
            reason = redact_secrets(
                reason_live or "Hosted live research is locked.", settings
            )
            return {
                "retrieved_postings": [],
                "provider_failure_fatal": True,
                "errors": [reason],
                "run_notes": [reason],
                "executed_nodes": ["execute_search"],
            }

    round_index = int(state.get("search_retry_count") or 0) + 1
    primary_provider = settings.primary_jobs_provider
    active_provider = state.get("active_provider") or primary_provider
    fallback_triggered = bool(state.get("fallback_triggered", False))
    fallback_client_ready = bool(
        settings.jobs_fallback_enabled
        and settings.fallback_jobs_provider == "jsearch"
        and jsearch_client is not None
        and jsearch_client.is_configured()
        and settings.jsearch_max_http_requests_per_run > 0
        and settings.jsearch_max_credits_per_run > 0
    )

    used_before = int(state.get("http_requests_used") or 0)
    enforce_shared_http = bool(
        settings.is_shared_live_cap_enabled()
        and not is_verified_fixture
        and (settings.hosted_deployment or allow_live_execution is True)
    )
    active_tracker = usage_tracker or get_shared_live_usage_tracker()
    global_budget = HttpBudgetTracker(
        max_requests=settings.max_http_requests_per_run,
        used=used_before,
        shared_remaining_fn=(
            (lambda: active_tracker.remaining_http_requests(settings))
            if enforce_shared_http
            else None
        ),
        on_before_consume=(
            (lambda: active_tracker.consume_http_request(settings))
            if enforce_shared_http
            else None
        ),
    )

    http_by_prov: dict[str, int] = {
        str(k): int(v) for k, v in (state.get("http_requests_by_provider") or {}).items()
    }
    reserve_for_fallback = (
        settings.jsearch_max_http_requests_per_run
        if (
            fallback_client_ready
            and not fallback_triggered
            and settings.max_http_requests_per_run > settings.jsearch_max_http_requests_per_run
        )
        else 0
    )
    adzuna_effective_cap = (
        min(
            settings.adzuna_max_http_requests_per_run,
            max(0, settings.max_http_requests_per_run - reserve_for_fallback),
        )
        if fallback_client_ready
        else settings.max_http_requests_per_run
    )
    adzuna_used = http_by_prov.get("adzuna", 0)
    adzuna_budget = HttpBudgetTracker(max_requests=adzuna_effective_cap, used=adzuna_used)

    jsearch_used = http_by_prov.get("jsearch", 0)
    jsearch_cap = min(
        settings.jsearch_max_http_requests_per_run,
        jsearch_used + global_budget.remaining(),
    )
    jsearch_budget = HttpBudgetTracker(max_requests=jsearch_cap, used=jsearch_used)

    credit_tracker = JSearchCreditTracker(
        max_credits=settings.jsearch_max_credits_per_run,
        reserved=int(state.get("jsearch_credits_reserved") or 0),
        billed=int(state.get("jsearch_credits_billed") or 0),
        unverified=bool(state.get("jsearch_credits_unverified", False)),
    )

    attempted_queries = list(state.get("attempted_queries") or [])
    attempted_set = set(attempted_queries)
    prior_attempts = list(state.get("search_attempts") or [])
    providers_used = list(state.get("providers_used") or [])

    active_exhausted = (
        global_budget.remaining() <= 0
        or (active_provider == "adzuna" and adzuna_budget.remaining() <= 0)
        or (
            active_provider == "jsearch"
            and (jsearch_budget.remaining() <= 0 or credit_tracker.remaining() <= 0)
        )
    )
    can_fallback_after = bool(
        fallback_client_ready
        and not fallback_triggered
        and global_budget.remaining() > 0
        and jsearch_budget.remaining() > 0
        and credit_tracker.remaining() > 0
    )
    if active_exhausted:
        note = (
            "Skipped execute_search because the shared server-wide outbound HTTP limit is exhausted."
            if global_budget.shared_exhausted
            else f"Skipped execute_search on '{active_provider}' because HTTP/credit budget is exhausted."
        )
        return {
            "retrieved_postings": [],
            "active_provider": active_provider,
            "fallback_available": can_fallback_after,
            "primary_round_failed": False,
            "fallback_round_failed": False,
            "server_http_cap_exhausted": bool(global_budget.shared_exhausted),
            "run_notes": [note],
            "executed_nodes": ["execute_search"],
        }

    collected: list[JobPosting] = []
    attempt_log: list[dict[str, Any]] = []
    jsearch_num_pages = min(5, 20, max(1, credit_tracker.remaining()))
    search_tool = make_jobs_search_tool(
        active_provider=active_provider,  # type: ignore[arg-type]
        adzuna_provider=AdzunaProvider(adzuna_client),
        jsearch_provider=JSearchProvider(jsearch_client) if jsearch_client is not None else None,
        global_budget=global_budget,
        adzuna_budget=adzuna_budget,
        jsearch_budget=jsearch_budget,
        credit_tracker=credit_tracker,
        plan=plan,
        parsed_request=parsed,
        jsearch_num_pages=jsearch_num_pages,
        jsearch_cursor=state.get("jsearch_next_cursor"),
        collector=collected,
        attempt_log=attempt_log,
    )
    bound_llm = llm.bind_tools([search_tool])

    selection_prompt = (
        f"SearchPlan: {plan.model_dump_json()}\n"
        f"Constraints: max_tool_calls_per_round={settings.max_tool_calls_per_round}, "
        f"max_pages_per_tool_call={settings.max_pages_per_tool_call}, "
        f"results_per_page<={min(50, plan.target_postings)}, remaining_http_budget={global_budget.remaining()}.\n"
        f"Already attempted query keys: {attempted_queries[-10:]}"
    )

    messages: list[BaseMessage] = [
        SystemMessage(content=_TOOL_SYSTEM_PROMPT),
        HumanMessage(content=selection_prompt),
    ]

    valid_calls: list[JobSearchInput] = []
    errors: list[str] = []

    for turn in range(2):
        try:
            ai_msg = bound_llm.invoke(messages)
        except Exception as exc:
            errors.append(redact_secrets(f"Tool selection LLM call failed: {exc}", settings))
            break

        raw_tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])
        if not raw_tool_calls:
            if turn == 0:
                messages.append(
                    ai_msg if isinstance(ai_msg, AIMessage) else AIMessage(content=str(ai_msg))
                )
                messages.append(
                    HumanMessage(
                        content="You did not emit a tool call. Call search_jobs once with valid arguments."
                    )
                )
                continue
            errors.append("Model returned no valid search_jobs tool calls.")
            break

        turn_valid: list[JobSearchInput] = []
        rejection_feedback: list[ToolMessage] = []
        for idx, tc in enumerate(raw_tool_calls):
            tc_id = str(tc.get("id") or f"call_{turn}_{idx}")
            tc_name = str(tc.get("name") or "search_jobs")
            if len(turn_valid) >= settings.max_tool_calls_per_round:
                rejection_feedback.append(
                    ToolMessage(
                        content=json.dumps({"skipped": "Exceeds max_tool_calls_per_round."}),
                        tool_call_id=tc_id,
                        name=tc_name,
                    )
                )
                continue
            validated, err = _validate_tool_call(
                tc,
                plan,
                parsed,
                settings,
                attempted_set,
                active_provider=active_provider,
            )
            if validated is not None:
                turn_valid.append(validated)
            else:
                rejection_feedback.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "validation_error": err,
                                "instruction": "Fix arguments and call search_jobs.",
                            }
                        ),
                        tool_call_id=tc_id,
                        name=tc_name,
                    )
                )

        if turn_valid:
            valid_calls = turn_valid
            break

        if turn == 0 and rejection_feedback:
            messages.append(ai_msg)
            messages.extend(rejection_feedback)
            continue

        errors.extend(
            str(json.loads(msg.content).get("validation_error")) for msg in rejection_feedback
        )
        break

    fatal_auth_error = bool(state.get("provider_failure_fatal"))
    round_provider_failed = False
    jsearch_next_cursor = state.get("jsearch_next_cursor")

    for call_input in valid_calls[: settings.max_tool_calls_per_round]:
        if global_budget.remaining() <= 0 or (fatal_auth_error and not can_fallback_after):
            break
        qkey = _query_key(call_input, provider=active_provider)
        if qkey in attempted_set:
            continue
        attempted_set.add(qkey)
        attempted_queries.append(qkey)
        search_tool.invoke(call_input.model_dump())
        last_entry = attempt_log[-1]
        prov_used = str(last_entry.get("provider") or active_provider)
        if prov_used not in providers_used:
            providers_used.append(prov_used)
        http_by_prov[prov_used] = http_by_prov.get(prov_used, 0) + int(
            last_entry.get("http_attempts_charged") or 0
        )
        if prov_used == "jsearch" and last_entry.get("status_code") == 200:
            jsearch_next_cursor = last_entry.get("next_cursor")
        if last_entry.get("fatal_auth_error") or last_entry.get("error"):
            if int(last_entry.get("raw_returned") or 0) == 0:
                round_provider_failed = True
        if last_entry.get("fatal_auth_error"):
            fatal_auth_error = True
        if last_entry.get("error"):
            errors.append(redact_secrets(str(last_entry["error"]), settings))

    can_fallback_now = bool(
        fallback_client_ready
        and not fallback_triggered
        and global_budget.remaining() > 0
        and jsearch_budget.remaining() > 0
        and credit_tracker.remaining() > 0
    )
    # Only promote fatal_auth_error as graph-terminal when fallback is not available to recover.
    effective_fatal = bool(
        fatal_auth_error and not (active_provider == primary_provider and can_fallback_now)
    )

    new_records = [
        SearchAttemptRecord(
            round_index=round_index,
            provider=entry.get("provider", "adzuna"),
            what=entry["what"],
            where=entry["where"],
            country_code=entry["country_code"],
            page=entry["page"],
            results_per_page=entry["results_per_page"],
            max_days_old=entry["max_days_old"],
            num_pages=int(entry.get("num_pages") or 1),
            cursor_used=entry.get("cursor_used"),
            next_cursor=entry.get("next_cursor"),
            http_attempts_charged=entry["http_attempts_charged"],
            credits_reserved=int(entry.get("credits_reserved") or 0),
            credits_billed=entry.get("credits_billed"),
            credits_unverified=bool(entry.get("credits_unverified", False)),
            raw_returned=entry["raw_returned"],
            total_reported_count=entry.get("total_reported_count"),
            status_code=entry["status_code"],
            error=entry["error"],
        )
        for entry in attempt_log
    ]

    result: dict[str, Any] = {
        "retrieved_postings": collected,
        "http_requests_used": global_budget.used,
        "active_provider": active_provider,
        "providers_used": providers_used,
        "fallback_available": can_fallback_now,
        "http_requests_by_provider": http_by_prov,
        "jsearch_credits_reserved": credit_tracker.reserved,
        "jsearch_credits_billed": credit_tracker.billed,
        "jsearch_credits_unverified": credit_tracker.unverified,
        "jsearch_next_cursor": jsearch_next_cursor,
        "primary_round_failed": (active_provider == primary_provider and round_provider_failed),
        "fallback_round_failed": (active_provider != primary_provider and round_provider_failed),
        "attempted_queries": attempted_queries,
        "search_attempts": prior_attempts + new_records,
        "provider_failure_fatal": effective_fatal,
        "server_http_cap_exhausted": bool(
            global_budget.shared_exhausted
            or (enforce_shared_http and global_budget.remaining() <= 0 and active_tracker.remaining_http_requests(settings) <= 0)
        ),
        "run_notes": [
            f"Search round {round_index} ({active_provider}): {len(collected)} raw posting(s), "
            f"HTTP used {global_budget.used}/{settings.max_http_requests_per_run}."
        ],
        "executed_nodes": ["execute_search"],
    }
    if errors:
        result["errors"] = errors
    return result


_APPROVE_STRINGS = frozenset({"approve", "approved", "yes", "y", "ok", "confirm", "run", "proceed"})
_CANCEL_STRINGS = frozenset({"cancel", "cancelled", "no", "n", "abort", "stop", "reject"})
_BROAD_EXACT_REGIONS = frozenset(
    {
        "texas",
        "california",
        "new york",
        "florida",
        "india",
        "usa",
        "us",
        "united states",
        "uk",
        "united kingdom",
        "canada",
        "australia",
        "germany",
    }
)
_STATEWIDE_PREFIXES = ("statewide", "all of ", "anywhere in", "across ")
_US_STATE_REGIONS = frozenset({"texas", "california", "new york", "florida"})
_US_STATE_CODES = {"texas": "tx", "california": "ca", "new york": "ny", "florida": "fl"}
_LOC_ALIAS_GROUPS = ({"bangalore", "bengaluru"},)


def _is_broad_region(loc_lower: str) -> bool:
    if loc_lower in _BROAD_EXACT_REGIONS:
        return True
    if any(loc_lower.startswith(pref) for pref in _STATEWIDE_PREFIXES):
        return True
    parts = [p.strip() for p in loc_lower.split(",") if p.strip()]
    if len(parts) == 2 and parts[0] in _BROAD_EXACT_REGIONS and parts[1] in _BROAD_EXACT_REGIONS:
        return True
    return False


def _locations_compatible(locked_loc: str, new_loc: str) -> tuple[bool, bool]:
    """Check whether edited location preserves locked geography; returns (ok, narrowed_broad_region)."""
    low_old = locked_loc.strip().lower()
    low_new = new_loc.strip().lower()
    if not low_old or low_old == low_new:
        return True, False
    old_city = low_old.split(",")[0].strip()
    new_city = low_new.split(",")[0].strip()
    if _is_broad_region(low_old):
        if _is_broad_region(low_new) and low_new != low_old and low_old not in low_new:
            return False, False
        for state_name in _US_STATE_REGIONS:
            if state_name in low_old and state_name not in low_new:
                new_tokens = _tokens(low_new)
                other_states = (_US_STATE_REGIONS - {state_name}) | {
                    abbr for st_k, abbr in _US_STATE_CODES.items() if st_k != state_name
                }
                if new_tokens & other_states:
                    return False, False
                if state_name in low_old and (new_tokens & (_BROAD_EXACT_REGIONS - {state_name, "usa", "us", "united states"})):
                    return False, False
        return True, True

    # Non-broad locked city: forbid broadening back up to state/region names
    if old_city == new_city or old_city in _tokens(new_city) or old_city in low_new:
        return True, False
    for group in _LOC_ALIAS_GROUPS:
        if old_city in group and new_city in group:
            return True, False
    return False, False


def validate_search_plan_edits(
    plan: SearchPlan,
    parsed: HiringRequest | None,
    raw_edits: Any,
    settings: Settings,
) -> tuple[SearchPlan | None, HiringRequest | None, str | None]:
    """Validate user edits against SearchPlanEdits schema, provider budgets, and hiring constraints."""
    if not isinstance(raw_edits, dict) or not raw_edits:
        return None, None, "Provide at least one editable search plan parameter inside 'edits'."

    try:
        edits = SearchPlanEdits.model_validate(raw_edits)
    except Exception as exc:
        return None, None, f"Invalid search plan edits: {exc}"

    if edits.target_postings is not None and edits.target_postings > settings.target_postings:
        return (
            None,
            None,
            f"Edited target_postings ({edits.target_postings}) exceeds configured limit ({settings.target_postings}).",
        )

    expected_country = normalize_country_code(
        (parsed.country_code if parsed and parsed.country_code else None) or plan.country_code
    )
    new_country = expected_country
    if edits.country_code is not None:
        try:
            new_country = normalize_country_code(edits.country_code)
        except Exception as exc:
            return None, None, f"Invalid country_code edit: {exc}"
        if new_country != expected_country:
            return (
                None,
                None,
                f"Cannot change country_code from {expected_country!r} to {new_country!r}; start a new request instead.",
            )

    role_ref = parsed or HiringRequest(
        role=plan.primary_role,
        location=plan.location,
        country_code=expected_country,
        seniority=plan.seniority,
        min_experience_years=plan.min_experience_years,
        max_experience_years=plan.max_experience_years,
        work_mode=plan.work_mode,
    )

    new_primary = (edits.primary_role if edits.primary_role is not None else plan.primary_role).strip()
    if not new_primary:
        return None, None, "primary_role cannot be empty."
    if _has_discipline_or_seniority_conflict(new_primary, role_ref):
        return (
            None,
            None,
            f"Edited primary_role {new_primary!r} conflicts with hiring discipline or seniority constraints.",
        )

    base_core = _tokens((parsed.role if parsed and parsed.role else None) or plan.primary_role) - {
        "and",
        "or",
        "in",
        "of",
        "the",
        "a",
        "senior",
        "sr",
        "junior",
        "jr",
        "mid",
        "lead",
    }
    if edits.primary_role is not None and base_core and not (base_core & _tokens(new_primary)):
        return (
            None,
            None,
            f"Edited primary_role {new_primary!r} drifts outside requested role {(parsed.role if parsed else plan.primary_role)!r}.",
        )

    raw_variants = (
        edits.title_variants if edits.title_variants is not None else list(plan.title_variants)
    )
    cleaned_variants: list[str] = []
    seen_v: set[str] = set()
    for item in raw_variants:
        v = str(item or "").strip()
        if not v:
            continue
        if not is_compatible_title_variant(v, role_ref):
            return (
                None,
                None,
                f"Title variant {v!r} violates hiring discipline or seniority constraints.",
            )
        if v.lower() not in seen_v:
            cleaned_variants.append(v)
            seen_v.add(v.lower())
    if not cleaned_variants:
        return None, None, "At least one compatible non-empty title variant is required."

    new_location = (edits.location if edits.location is not None else plan.location).strip()
    if not new_location:
        return None, None, "location cannot be empty."
    updated_parsed = parsed
    if edits.location is not None:
        locked_loc = ((parsed.location if parsed and parsed.location else None) or plan.location or "").strip()
        if locked_loc:
            loc_ok, narrowed = _locations_compatible(locked_loc, new_location)
            if not loc_ok:
                return (
                    None,
                    None,
                    f"Cannot drift location from {locked_loc!r} to {new_location!r}; start a new request instead.",
                )
            if narrowed and parsed is not None:
                updated_parsed = parsed.model_copy(update={"location": new_location})

    new_days = edits.max_days_old if edits.max_days_old is not None else plan.max_days_old
    new_target = edits.target_postings if edits.target_postings is not None else plan.target_postings

    try:
        updated_plan = SearchPlan.model_validate(
            {
                "primary_role": new_primary,
                "title_variants": cleaned_variants,
                "country_code": new_country,
                "location": new_location,
                "seniority": plan.seniority,
                "min_experience_years": plan.min_experience_years,
                "max_experience_years": plan.max_experience_years,
                "work_mode": plan.work_mode,
                "max_days_old": new_days,
                "target_postings": new_target,
                "rationale": f"{plan.rationale} (user-edited & approved)".strip(),
            }
        )
    except Exception as exc:
        return None, None, f"Updated search plan failed schema validation: {exc}"

    return updated_plan, updated_parsed, None


def _parse_plan_approval_response(response: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(response, dict):
        action = str(response.get("action") or "").strip().lower()
        if action in _APPROVE_STRINGS:
            return "approve", {}
        if action in _CANCEL_STRINGS:
            return "cancel", {}
        if action == "edit":
            if isinstance(response.get("edits"), dict):
                return "edit", dict(response["edits"])
            direct = {k: v for k, v in response.items() if k != "action"}
            return "edit", direct
        if not action and response:
            return "edit", dict(response)
        return "invalid", {}

    if isinstance(response, str):
        text = response.strip()
        low = text.lower()
        if low in _APPROVE_STRINGS:
            return "approve", {}
        if low in _CANCEL_STRINGS:
            return "cancel", {}
        if text.startswith("{"):
            try:
                parsed_json = json.loads(text)
                if isinstance(parsed_json, dict):
                    return _parse_plan_approval_response(parsed_json)
            except Exception:
                return "invalid", {}
        if "=" in text:
            kv_edits: dict[str, Any] = {}
            for chunk in re.split(r"[;\n]+", text):
                if "=" not in chunk:
                    continue
                k, v = chunk.split("=", 1)
                key = k.strip()
                val_s = v.strip()
                if key in {"max_days_old", "target_postings"}:
                    try:
                        kv_edits[key] = int(val_s)
                    except ValueError:
                        kv_edits[key] = val_s
                elif key == "title_variants":
                    kv_edits[key] = [p.strip() for p in val_s.split(",") if p.strip()]
                elif key:
                    kv_edits[key] = val_s
            if kv_edits:
                return "edit", kv_edits
    return "invalid", {}


def approve_search_plan(
    state: ScoutState,
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Second HITL interrupt: display validated SearchPlan and gate jobs API calls."""
    plan = state.get("search_plan")
    parsed = state.get("parsed_request")
    if plan is None:
        raise ValueError("approve_search_plan requires search_plan in state.")

    retry_count = int(state.get("search_retry_count") or 0)
    attempts = int(state.get("plan_approval_attempts") or 0)

    response = interrupt(
        {
            "interrupt_type": "search_plan_approval",
            "round_index": retry_count + 1,
            "attempt": attempts + 1,
            "search_plan": plan.model_dump(),
            "parsed_request": parsed.model_dump() if parsed else None,
            "validation_error": state.get("plan_validation_error"),
            "budget_summary": {
                "max_http_requests_per_run": settings.max_http_requests_per_run,
                "adzuna_max_http_requests_per_run": settings.adzuna_max_http_requests_per_run,
                "jsearch_fallback_enabled": settings.is_jsearch_fallback_ready(),
                "jsearch_max_credits_per_run": settings.jsearch_max_credits_per_run,
            },
            "allowed_actions": ["approve", "edit", "cancel"],
        }
    )

    action, raw_edits = _parse_plan_approval_response(response)
    if action == "approve":
        return {
            "plan_approval_status": "approved",
            "plan_validation_error": None,
            "run_notes": ["Search plan approved for execution."],
            "executed_nodes": ["approve_search_plan"],
        }

    if action == "cancel":
        stop_reason = "plan_cancelled_by_user"
        note = "Search plan cancelled by user before any jobs API requests."
        result_obj = RetrievalResult(
            status="cancelled",
            parsed_request=parsed,
            clarification_history=list(state.get("clarification_history") or []),
            filter_stats=FilterStats(),
            stop_reason=stop_reason,
            run_notes=[note],
        )
        return {
            "plan_approval_status": "cancelled",
            "plan_validation_error": None,
            "stop_reason": stop_reason,
            "retrieval_result": result_obj,
            "run_notes": [note],
            "executed_nodes": ["approve_search_plan"],
        }

    if action == "edit":
        updated_plan, updated_parsed, err_msg = validate_search_plan_edits(
            plan, parsed, raw_edits, settings
        )
        if err_msg is None and updated_plan is not None:
            note = (
                f"Approved edited search plan: role={updated_plan.primary_role!r}, "
                f"variants={updated_plan.title_variants}, where={updated_plan.location!r}, "
                f"max_days_old={updated_plan.max_days_old}, target_postings={updated_plan.target_postings}."
            )
            update: dict[str, Any] = {
                "search_plan": updated_plan,
                "plan_approval_status": "approved",
                "plan_validation_error": None,
                "run_notes": [note],
                "executed_nodes": ["approve_search_plan"],
            }
            if updated_parsed is not None:
                update["parsed_request"] = updated_parsed
            return update
    else:
        err_msg = "Unsupported response. Approve the search plan, submit valid parameter edits, or cancel."

    next_attempts = attempts + 1
    if next_attempts >= 3:
        stop_reason = "plan_approval_invalid_edits"
        fail_note = f"Aborted search plan approval after repeated invalid edits: {err_msg}"
        result_obj = RetrievalResult(
            status="incomplete_request",
            parsed_request=parsed,
            clarification_history=list(state.get("clarification_history") or []),
            filter_stats=FilterStats(),
            stop_reason=stop_reason,
            run_notes=[fail_note],
            errors=[fail_note],
        )
        return {
            "plan_approval_status": "cancelled",
            "plan_approval_attempts": next_attempts,
            "plan_validation_error": err_msg,
            "stop_reason": stop_reason,
            "retrieval_result": result_obj,
            "errors": [fail_note],
            "run_notes": [fail_note],
            "executed_nodes": ["approve_search_plan"],
        }

    return {
        "plan_approval_status": "needs_revision",
        "plan_approval_attempts": next_attempts,
        "plan_validation_error": err_msg,
        "run_notes": [f"Search plan edit rejected: {err_msg}"],
        "executed_nodes": ["approve_search_plan"],
    }


def route_after_plan(state: ScoutState, *, settings: Settings) -> str:
    """Pure conditional edge deciding whether to pause for plan approval before fetching jobs."""
    raw_flag = state.get("require_plan_approval")
    needs_approval = bool(settings.require_plan_approval) if raw_flag is None else bool(raw_flag)
    if needs_approval and state.get("plan_approval_status") != "approved":
        return "approve_search_plan"
    return "execute_search"


def route_after_plan_approval(state: ScoutState) -> str:
    """Pure conditional edge after approve_search_plan."""
    status = state.get("plan_approval_status")
    if status == "approved":
        return "execute_search"
    if status == "needs_revision":
        return "approve_search_plan"
    return END
