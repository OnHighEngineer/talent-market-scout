"""Deduplication, deterministic relevance filtering, cross-provider matching, and pure search routing."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from langgraph.graph import END
from langgraph.types import Send

from talent_scout.analytics import (
    _is_targeted_seniority_request,
    _parse_utc_timestamp,
    classify_posting_seniority_and_experience,
)
from talent_scout.config import Settings
from talent_scout.schemas import (
    FilterStats,
    HiringRequest,
    JobPosting,
    RetrievalResult,
    SearchPlan,
    normalize_requested_seniority,
)
from talent_scout.state import ScoutState

_VOLATILE_QUERY_PARAMS = frozenset(
    {
        "se",
        "v",
        "tk",
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_content",
        "utm_term",
        "fbclid",
        "gclid",
        "ref",
        "sponsored",
    }
)

_LOCATION_ALIASES = {
    "bangalore": {"bangalore", "bengaluru"},
    "bengaluru": {"bangalore", "bengaluru"},
}

_STATEWIDE_MARKERS = ("statewide", "whole state", "all of ", "anywhere in", "across ", "entire state")

_ALL_SENIORITY_TOKENS = frozenset(
    {
        "senior",
        "sr",
        "lead",
        "staff",
        "principal",
        "manager",
        "management",
        "director",
        "head",
        "intern",
        "internship",
        "junior",
        "jr",
        "entry",
        "level",
        "trainee",
        "fresher",
        "graduate",
        "mid",
        "midlevel",
        "intermediate",
        "associate",
        "assoc",
    }
)

_GENERIC_ROLE_NOUNS = frozenset(
    {"engineer", "engineering", "developer", "analyst", "manager", "designer", "consultant", "specialist", "architect", "scientist", "intern"}
)
_CONNECTOR_STOPWORDS = frozenset({"and", "or", "in", "of", "the", "a", "an", "for", "with"})

_DISCIPLINE_CONFLICTS = {
    "mechanical": {"software", "frontend", "backend", "civil", "electrical", "devops", "nursing"},
    "software": {"mechanical", "civil", "nursing", "electrical"},
    "civil": {"software", "mechanical", "frontend", "backend", "devops"},
    "electrical": {"software", "civil", "mechanical", "nursing"},
    "data": {"nursing", "mechanical", "civil"},
}


def _norm_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _has_structured_experience_conflict(posting: JobPosting, parsed: HiringRequest) -> bool:
    months = posting.required_experience_months
    if months is None or months <= 0:
        return False
    req_sen = normalize_requested_seniority(parsed.seniority)
    if parsed.max_experience_years is not None and months > (parsed.max_experience_years * 12 + 6):
        return True
    if req_sen in {"internship", "fresher", "entry", "junior"} and months >= 36:
        return True
    return False


def _has_discipline_or_seniority_conflict(
    title: str,
    parsed: HiringRequest,
    description_snippet: str = "",
) -> bool:
    ev = classify_posting_seniority_and_experience(title, description_snippet)
    if ev.match_status(parsed) == "conflicting":
        return True

    title_tokens = _norm_tokens(title)
    discipline = (parsed.discipline or "").strip().lower()
    role_tokens = _norm_tokens(parsed.role or "")
    for disc, forbidden in _DISCIPLINE_CONFLICTS.items():
        if disc == discipline or disc in role_tokens:
            if title_tokens & forbidden:
                return True
    return False


def is_compatible_title_variant(variant: str, parsed: HiringRequest) -> bool:
    """Verify an LLM-proposed title variant preserves requested discipline and seniority."""
    cleaned = (variant or "").strip()
    if not cleaned:
        return False
    return not _has_discipline_or_seniority_conflict(cleaned, parsed)


def _canonical_url(url: str) -> str | None:
    raw = (url or "").strip()
    if not raw.startswith(("http://", "https://")):
        return None
    parts = urlsplit(raw)
    if not parts.netloc or not parts.path or parts.path == "/":
        return None
    kept_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in _VOLATILE_QUERY_PARAMS
    ]
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/"),
            urlencode(sorted(kept_query)),
            "",
        )
    )


def _posting_dedupe_keys(posting: JobPosting) -> list[str]:
    """Return strong keys (provider ID, canonical URL) or fallback content fingerprint."""
    keys: list[str] = []
    pid = posting.posting_id.strip()
    if pid:
        keys.append(f"id:{posting.source}:{pid}")
    canon_url = _canonical_url(posting.redirect_url)
    if canon_url:
        keys.append(f"url:{canon_url}")
    if keys:
        return keys

    payload = "|".join(
        [
            (posting.company or "").strip().lower(),
            posting.title.strip().lower(),
            posting.location_display.strip().lower(),
            posting.description_snippet.strip().lower()[:200],
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return [f"fp:{digest}"]


def _cross_provider_content_key(posting: JobPosting) -> str | None:
    """Conservative cross-provider fingerprint requiring substantively matching description."""
    company = re.sub(r"\s+", " ", (posting.company or "").strip().lower())
    title = re.sub(r"\s+", " ", posting.title.strip().lower())
    raw_city = (posting.location_display or "").split(",")[0].strip().lower()
    city = sorted(_LOCATION_ALIASES.get(raw_city, {raw_city}))[0]
    desc_norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", posting.description_snippet.lower())).strip()
    if not company or not title or len(desc_norm) < 60:
        return None
    payload = "|".join([company, title, city, desc_norm[:160]])
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"xp:{digest}"


def _location_matches(posting: JobPosting, parsed: HiringRequest) -> bool:
    if parsed.country_code and posting.country_code != parsed.country_code:
        return False
    target_loc = (parsed.location or "").strip().lower()
    if not target_loc or target_loc in {"remote", "anywhere"}:
        return True

    primary_city = target_loc.split(",")[0].strip()
    expected_terms = _LOCATION_ALIASES.get(primary_city, {primary_city})
    haystack = " ".join(
        [
            posting.location_display,
            " ".join(posting.location_area),
            posting.title,
        ]
    ).lower()
    if any(term in haystack for term in expected_terms):
        return True
    if any(marker in target_loc for marker in _STATEWIDE_MARKERS):
        tokens = [t for t in _norm_tokens(target_loc) if t not in {"all", "of", "statewide", "in"}]
        return any(t in haystack for t in tokens)
    return False


def _role_and_seniority_matches(
    posting: JobPosting,
    parsed: HiringRequest,
    plan: SearchPlan | None,
) -> bool:
    if _has_discipline_or_seniority_conflict(posting.title, parsed, posting.description_snippet):
        return False
    if _has_structured_experience_conflict(posting, parsed):
        return False

    title_tokens = _norm_tokens(posting.title)
    text_tokens = title_tokens | _norm_tokens(posting.description_snippet)

    candidates = [parsed.role or ""] + (plan.title_variants if plan else [])
    for candidate in candidates:
        c_tokens = _norm_tokens(candidate) - _CONNECTOR_STOPWORDS - _ALL_SENIORITY_TOKENS
        if not c_tokens:
            continue
        core_tokens = c_tokens - _GENERIC_ROLE_NOUNS
        # Require domain tokens to appear in the posting title itself so unrelated
        # titles mentioning keywords only in their description snippet are rejected.
        if core_tokens:
            if not (core_tokens & title_tokens):
                continue
            if c_tokens <= title_tokens or (len(c_tokens & text_tokens) >= len(c_tokens)):
                return True
        elif c_tokens <= title_tokens:
            return True
    return False


def _within_date_window(
    posting: JobPosting,
    plan: SearchPlan | None,
    *,
    reference_utc: datetime | None = None,
) -> bool:
    if posting.source != "jsearch" or plan is None or not posting.created_at:
        return True
    dt = _parse_utc_timestamp(posting.created_at)
    if dt is None:
        return True
    ref = (reference_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    age_days = max(0.0, (ref - dt).total_seconds() / 86400.0)
    return age_days <= float(plan.max_days_old) + 1.0


def is_relevant_posting(
    posting: JobPosting,
    parsed: HiringRequest,
    plan: SearchPlan | None,
) -> bool:
    """Deterministic relevance gate preserving geography, discipline, seniority, and date window."""
    return (
        _location_matches(posting, parsed)
        and _role_and_seniority_matches(posting, parsed, plan)
        and _within_date_window(posting, plan)
    )


def _decide_filter_outcome(
    state: ScoutState,
    settings: Settings,
) -> tuple[bool, str, str | None]:
    """Pure routing decision returning (should_stop, stop_reason, fallback_trigger_reason)."""
    if state.get("provider_failure_fatal"):
        return True, "fatal_provider_error", None

    # A fallback switch scheduled by filter_and_dedupe must still execute before stopping.
    if state.get("provider_switch_pending"):
        return False, "", None

    parsed = state.get("parsed_request")
    relevant = list(state.get("relevant_postings") or [])
    stats = state.get("filter_stats")
    if _is_targeted_seniority_request(parsed):
        effective_count = (
            int(stats.confirmed_experience_count)
            if stats is not None
            else sum(
                1
                for p in relevant
                if classify_posting_seniority_and_experience(
                    p.title, p.description_snippet
                ).match_status(parsed)
                == "confirmed_match"
            )
        )
    else:
        effective_count = len(relevant)

    if effective_count >= settings.min_relevant_postings:
        return True, "sufficient_relevant_postings", None

    http_used = int(state.get("http_requests_used") or 0)
    global_remaining = max(0, settings.max_http_requests_per_run - http_used)
    if state.get("fallback_round_failed") and not relevant:
        return True, "provider_error", None
    if state.get("server_http_cap_exhausted"):
        return True, "server_usage_cap_exhausted", None
    if global_remaining <= 0:
        return True, "http_budget_exhausted", None

    primary_prov = settings.primary_jobs_provider
    active_prov = state.get("active_provider") or primary_prov
    fallback_triggered = bool(state.get("fallback_triggered", False))
    fallback_can_run = bool(state.get("fallback_available", False)) and not fallback_triggered
    retry_count = int(state.get("search_retry_count") or 0)
    http_by_prov = state.get("http_requests_by_provider") or {}

    if active_prov == primary_prov and not fallback_triggered:
        reserve_jsearch = (
            settings.jsearch_max_http_requests_per_run
            if (
                fallback_can_run
                and settings.max_http_requests_per_run > settings.jsearch_max_http_requests_per_run
            )
            else 0
        )
        adzuna_cap = (
            min(
                settings.adzuna_max_http_requests_per_run,
                max(0, settings.max_http_requests_per_run - reserve_jsearch),
            )
            if fallback_can_run
            else settings.max_http_requests_per_run
        )
        adzuna_used = int(http_by_prov.get("adzuna") or http_used)

        if fallback_can_run:
            if state.get("primary_round_failed"):
                return False, "", "primary_provider_failure"
            if adzuna_used >= adzuna_cap:
                return False, "", "primary_budget_exhausted"
            if retry_count >= settings.max_search_retries:
                return False, "", "insufficient_confirmed_after_broadening"
            return False, "", None

        if adzuna_used >= adzuna_cap:
            return True, "http_budget_exhausted", None
        if retry_count >= settings.max_search_retries:
            return True, "search_retries_exhausted", None
        return False, "", None

    # Active provider is already fallback (single one-way transition enforced: never switch back).
    if state.get("fallback_round_failed") and not relevant:
        return True, "provider_error", None
    jsearch_used = int(http_by_prov.get("jsearch") or 0)
    credits_reserved = int(state.get("jsearch_credits_reserved") or 0)
    if (
        jsearch_used >= settings.jsearch_max_http_requests_per_run
        or credits_reserved >= settings.jsearch_max_credits_per_run
    ):
        return True, "fallback_budget_exhausted", None
    if state.get("fallback_round_failed"):
        return True, "fallback_provider_failure", None
    if retry_count >= settings.max_search_retries:
        return True, "search_retries_exhausted", None
    return False, "", None


def evaluate_search_termination(state: ScoutState, settings: Settings) -> tuple[bool, str]:
    """Pure predicate returning (should_stop, stop_reason) for filter_and_dedupe routing."""
    should_stop, stop_reason, _ = _decide_filter_outcome(state, settings)
    return should_stop, stop_reason


def filter_and_dedupe(state: ScoutState, *, settings: Settings) -> dict[str, Any]:
    """Deduplicate within and conservatively across providers and apply deterministic relevance filters."""
    parsed = state.get("parsed_request")
    if parsed is None:
        raise ValueError("filter_and_dedupe requires parsed_request in state.")

    plan = state.get("search_plan")
    retrieved = list(state.get("retrieved_postings") or [])
    relevant = list(state.get("relevant_postings") or [])
    seen_keys = set(state.get("seen_posting_keys") or [])
    seen_cross = dict(state.get("seen_cross_provider_keys") or {})
    prev_stats = state.get("filter_stats") or FilterStats()

    round_dupes = 0
    round_cross_dupes = 0
    round_irrelevant = 0
    round_confirmed = 0
    round_unknown = 0
    round_other_explicit = 0
    round_conflicting = 0
    is_targeted = _is_targeted_seniority_request(parsed)

    for posting in retrieved:
        keys = _posting_dedupe_keys(posting)
        url_key = next((k for k in keys if k.startswith("url:")), None)
        xp_key = _cross_provider_content_key(posting)

        if any(k in seen_keys for k in keys):
            if url_key and seen_cross.get(url_key) not in (None, posting.source):
                round_cross_dupes += 1
            round_dupes += 1
            continue

        if xp_key and seen_cross.get(xp_key) not in (None, posting.source):
            round_cross_dupes += 1
            round_dupes += 1
            continue

        seen_keys.update(keys)
        if url_key and url_key not in seen_cross:
            seen_cross[url_key] = posting.source
        if xp_key and xp_key not in seen_cross:
            seen_cross[xp_key] = posting.source

        if is_relevant_posting(posting, parsed, plan):
            if not posting.posting_id.strip():
                fp = next((k.split(":", 1)[1][:12] for k in keys if k.startswith("fp:")), None)
                if fp is None:
                    fp = hashlib.sha256(posting.title.encode("utf-8")).hexdigest()[:12]
                posting = posting.model_copy(update={"posting_id": f"fp-{fp}"})
            relevant.append(posting)
            if is_targeted:
                ev = classify_posting_seniority_and_experience(
                    posting.title, posting.description_snippet
                )
                status = ev.match_status(parsed)
                has_years = ev.min_experience_years is not None or ev.max_experience_years is not None
                if status == "confirmed_match":
                    round_confirmed += 1
                elif ev.category in {"unknown", "ambiguous"} and not has_years and not _has_structured_experience_conflict(posting, parsed):
                    round_unknown += 1
                else:
                    round_other_explicit += 1
        else:
            round_irrelevant += 1
            if is_targeted and _location_matches(posting, parsed):
                ev = classify_posting_seniority_and_experience(
                    posting.title, posting.description_snippet
                )
                if ev.match_status(parsed) == "conflicting" or _has_structured_experience_conflict(posting, parsed):
                    round_conflicting += 1

    prov_counts: dict[str, int] = {}
    for item in relevant:
        prov_counts[item.source] = prov_counts.get(item.source, 0) + 1

    updated_stats = FilterStats(
        raw_count=prev_stats.raw_count + len(retrieved),
        duplicate_count=prev_stats.duplicate_count + round_dupes,
        irrelevant_count=prev_stats.irrelevant_count + round_irrelevant,
        relevant_count=len(relevant),
        confirmed_experience_count=prev_stats.confirmed_experience_count + round_confirmed,
        unknown_experience_count=prev_stats.unknown_experience_count + round_unknown,
        conflicting_experience_count=prev_stats.conflicting_experience_count + round_conflicting,
        other_explicit_experience_count=prev_stats.other_explicit_experience_count + round_other_explicit,
        cross_provider_duplicate_count=prev_stats.cross_provider_duplicate_count + round_cross_dupes,
        relevant_counts_by_provider=prov_counts,
    )

    next_view: ScoutState = {
        **state,
        "relevant_postings": relevant,
        "filter_stats": updated_stats,
    }
    should_stop, stop_reason, switch_trigger = _decide_filter_outcome(next_view, settings)

    scope_note = (
        f" Targeted seniority breakdown (round/cumulative): confirmed={round_confirmed}/{updated_stats.confirmed_experience_count}, "
        f"other_explicit={round_other_explicit}/{updated_stats.other_explicit_experience_count}, "
        f"unknown={round_unknown}/{updated_stats.unknown_experience_count}, "
        f"conflicting_rejected={round_conflicting}/{updated_stats.conflicting_experience_count}."
        if is_targeted
        else ""
    )
    cross_note = f", cross_provider_dupes={round_cross_dupes}" if round_cross_dupes else ""
    update: dict[str, Any] = {
        "relevant_postings": relevant,
        "seen_posting_keys": sorted(seen_keys),
        "seen_cross_provider_keys": seen_cross,
        "filter_stats": updated_stats,
        "run_notes": [
            f"Filtered {len(retrieved)} raw -> {updated_stats.relevant_count} cumulative relevant "
            f"(+{round_dupes} dupes{cross_note}, +{round_irrelevant} irrelevant).{scope_note}"
        ],
        "executed_nodes": ["filter_and_dedupe"],
    }

    if not should_stop and switch_trigger is not None:
        update["active_provider"] = settings.fallback_jobs_provider
        update["fallback_triggered"] = True
        update["fallback_trigger_reason"] = switch_trigger
        update["provider_switch_pending"] = True
        update["primary_round_failed"] = False
        update["fallback_available"] = False
        update["run_notes"] = list(update["run_notes"]) + [
            f"Triggering one-way provider fallback '{settings.primary_jobs_provider}' -> "
            f"'{settings.fallback_jobs_provider}' (reason={switch_trigger})."
        ]

    if should_stop:
        if state.get("provider_failure_fatal") and not relevant:
            final_status = "provider_error"
        elif not relevant and state.get("errors"):
            final_status = "provider_error"
        elif stop_reason == "sufficient_relevant_postings":
            final_status = "completed"
        else:
            final_status = "limited_evidence"

        notes = list(state.get("run_notes") or []) + update["run_notes"]
        if final_status in {"limited_evidence", "provider_error"}:
            notes.append(
                f"Stopped with {final_status} ({len(relevant)}/{settings.min_relevant_postings} "
                f"relevant postings; reason={stop_reason})."
            )

        credits_reserved = int(state.get("jsearch_credits_reserved") or 0)
        credits_unverified = bool(state.get("jsearch_credits_unverified", False))
        credits_billed = (
            None
            if credits_unverified
            else (int(state.get("jsearch_credits_billed") or 0) if credits_reserved > 0 else None)
        )

        update["stop_reason"] = stop_reason
        update["retrieval_result"] = RetrievalResult(
            status=final_status,  # type: ignore[arg-type]
            parsed_request=parsed,
            clarification_history=list(state.get("clarification_history") or []),
            relevant_postings=relevant,
            filter_stats=updated_stats,
            search_attempts=list(state.get("search_attempts") or []),
            http_requests_used=int(state.get("http_requests_used") or 0),
            providers_used=list(state.get("providers_used") or []),
            fallback_triggered=bool(state.get("fallback_triggered", False)),
            fallback_trigger_reason=state.get("fallback_trigger_reason"),
            http_requests_by_provider=dict(state.get("http_requests_by_provider") or {}),
            jsearch_credits_reserved=credits_reserved,
            jsearch_credits_billed=credits_billed,
            jsearch_credits_unverified=credits_unverified,
            stop_reason=stop_reason,
            run_notes=notes,
            errors=list(state.get("errors") or []),
        )

    return update


def route_after_filter(
    state: ScoutState,
    *,
    settings: Settings,
    terminal_node: str = "analyze_batches",
    parallel_batch_analysis: bool = False,
) -> str | list[Send]:
    """Pure conditional edge after filter_and_dedupe, optionally fanning out via Send."""
    should_stop, _ = evaluate_search_termination(state, settings)
    if not should_stop:
        return "plan_search"
    postings = list(state.get("relevant_postings") or [])
    if state.get("provider_failure_fatal") and not postings:
        return END
    if terminal_node == END:
        return END
    if parallel_batch_analysis and postings:
        from talent_scout.nodes.analyze import plan_token_aware_batches

        planned = plan_token_aware_batches(postings, settings=settings)
        return [
            Send(
                "analyze_batch_worker",
                {
                    "batch_index": b.batch_index,
                    "worker_postings": b.postings,
                    "worker_estimated_tokens": b.estimated_input_tokens,
                    "worker_oversized_ids": b.oversized_posting_ids,
                    "worker_truncated_ids": b.truncated_posting_ids,
                    "worker_prompt_snippets": b.prompt_snippets_by_id,
                },
            )
            for b in planned
        ]
    return terminal_node
