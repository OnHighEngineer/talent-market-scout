"""LangGraph InMemoryStore helpers, explicit save detection, and preference precedence."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from langgraph.store.base import BaseStore

from talent_scout.analytics import (
    classify_seniority_label_from_text,
    extract_experience_years_from_text,
)
from talent_scout.schemas import (
    COUNTRY_DEFAULT_CURRENCY,
    HiringRequest,
    UserPreferences,
    normalize_currency_code,
)

PREFERENCES_NAMESPACE_PREFIX = ("talent_scout", "preferences")
PREFERENCES_ITEM_KEY = "user_preferences"
DEFAULT_USER_ID = "default"
DEFAULT_TIMEFRAME_DAYS = 30

_REMEMBER_INTENT_RE = re.compile(
    r"\b(?:remember|save\s+(?:this\s+|these\s+|my\s+)?preferences?|always\s+use|"
    r"set\s+(?:as\s+)?(?:my\s+)?defaults?|as\s+my\s+default)\b",
    re.IGNORECASE,
)
_NEGATED_REMEMBER_RE = re.compile(
    r"\b(?:do\s+not|don't|never|without)\s+(?:remember|save)\b|\bnot\s+permanently\b",
    re.IGNORECASE,
)
_UNAMBIGUOUS_CURRENCY_RE = re.compile(
    r"(?:[$₹£€]|"
    r"\b(?:USD|INR|GBP|EUR|LPA|Rs\.?|US\$|C\$|dollars?|rupees?|pounds?|euros?)\b)",
    re.IGNORECASE,
)
_CONTEXT_CURRENCY_RE = re.compile(
    r"(?:"
    r"\b(?:currency|paying|paid|pay|salary|salaries|compensation|budget|preferred|remember|default|rate|in)\s+"
    r"(?P<code>USD|INR|GBP|EUR|CAD|AUD|SGD|CHF|BRL|MXN|NZD|PLN|RUB|ZAR|JPY|AED|CNY|DKK|HKD|KRW|NOK|SEK)\b|"
    r"\b(?P<code2>USD|INR|GBP|EUR|CAD|AUD|SGD|CHF|BRL|MXN|NZD|PLN|RUB|ZAR|JPY|AED|CNY|DKK|HKD|KRW|NOK|SEK)\s+"
    r"(?:currency|salary|salaries|pay|compensation|budget|default|as\s+my\s+default|\d)|\b\d[\d,]*\s*"
    r"(?P<code3>USD|INR|GBP|EUR|CAD|AUD|SGD|CHF|BRL|MXN|NZD|PLN|RUB|ZAR|JPY|AED|CNY|DKK|HKD|KRW|NOK|SEK)\b"
    r")",
    re.IGNORECASE,
)
_CAD_DESIGN_CONTEXT_RE = re.compile(
    r"\b(?:auto[\s-]*cad|cad\s+(?:engineer|designer|design|drafting|drafter|cam|model(?:ing|ling)?|solidworks|tech|technician|specialist|developer|tools?|software|systems?))\b",
    re.IGNORECASE,
)
_EXPLICIT_WORK_MODE_RE = re.compile(
    r"\b(?P<remote>remote|wfh|work\s+from\s+home)|(?P<hybrid>hybrid)|(?P<onsite>on[\s-]?site|in[\s-]?office)\b",
    re.IGNORECASE,
)
_TIMEFRAME_DAYS_RE = re.compile(
    r"\b(?:last|past|within)\s+(\d{1,3})\s*(days?|d|weeks?|wks?|months?|mos?)\b|"
    r"\b(\d{1,3})[\s-]*(?:days?|d)[\s-]+(?:window|search(?:\s+window|\s+period)?|period|range)\b",
    re.IGNORECASE,
)
_REMEMBER_DAYS_FALLBACK_RE = re.compile(
    r"\b(\d{1,3})\s*(days?|d|weeks?|wks?|months?|mos?)\b",
    re.IGNORECASE,
)


def get_user_namespace(user_id: str | None) -> tuple[str, ...]:
    """Build a stable isolated LangGraph Store namespace tuple keyed by user identity."""
    raw = (user_id or "").strip()
    safe_uid = re.sub(r"[^A-Za-z0-9_.:-]", "_", raw) or DEFAULT_USER_ID
    return (*PREFERENCES_NAMESPACE_PREFIX, safe_uid)


def resolve_user_id(
    state: Mapping[str, Any] | None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Resolve user_id cleanly from LangGraph configurable/state without mixing with thread_id."""
    cfg_user = None
    if isinstance(config, Mapping):
        configurable = config.get("configurable")
        if isinstance(configurable, Mapping):
            cfg_user = configurable.get("user_id")
    candidate = cfg_user if cfg_user is not None else (state.get("user_id") if state else None)
    text = str(candidate).strip() if candidate is not None else ""
    return text or DEFAULT_USER_ID


def read_user_preferences(
    store: BaseStore | None,
    user_id: str,
) -> UserPreferences | None:
    """Fetch and validate saved preferences from LangGraph Store."""
    if store is None:
        return None
    item = store.get(get_user_namespace(user_id), PREFERENCES_ITEM_KEY)
    if item is None or not isinstance(item.value, Mapping):
        return None
    try:
        return UserPreferences.model_validate(dict(item.value))
    except Exception:
        return None


def save_user_preferences(
    store: BaseStore,
    user_id: str,
    preferences: UserPreferences | Mapping[str, Any],
) -> UserPreferences:
    """Validate deterministically and persist preferences in LangGraph Store."""
    validated = (
        preferences
        if isinstance(preferences, UserPreferences)
        else UserPreferences.model_validate(dict(preferences))
    )
    store.put(
        get_user_namespace(user_id),
        PREFERENCES_ITEM_KEY,
        validated.model_dump(mode="json"),
    )
    return validated


def clear_user_preferences(store: BaseStore | None, user_id: str) -> bool:
    """Delete saved preferences for a user namespace from LangGraph Store."""
    if store is None:
        return False
    ns = get_user_namespace(user_id)
    if store.get(ns, PREFERENCES_ITEM_KEY) is None:
        return False
    store.delete(ns, PREFERENCES_ITEM_KEY)
    return True


def _extract_currency_from_text(text: str) -> str | None:
    cleaned = text or ""
    scrubbed = _CAD_DESIGN_CONTEXT_RE.sub(" ", cleaned)
    m_ctx = _CONTEXT_CURRENCY_RE.search(scrubbed)
    if m_ctx:
        tok = m_ctx.group("code") or m_ctx.group("code2") or m_ctx.group("code3")
        if tok:
            return normalize_currency_code(tok, strict=False)
    m = _UNAMBIGUOUS_CURRENCY_RE.search(scrubbed)
    if not m:
        return None
    tok = m.group(0).strip().rstrip(".")
    if tok.upper() == "LPA":
        return "INR"
    if tok.upper() == "C$":
        return "CAD"
    return normalize_currency_code(tok, strict=False)


def _extract_work_mode_from_text(
    text: str,
) -> Literal["remote", "hybrid", "onsite"] | None:
    m = _EXPLICIT_WORK_MODE_RE.search(text or "")
    if not m:
        return None
    if m.group("remote"):
        return "remote"
    if m.group("hybrid"):
        return "hybrid"
    if m.group("onsite"):
        return "onsite"
    return None


def _extract_timeframe_days_from_text(text: str) -> int | None:
    m = _TIMEFRAME_DAYS_RE.search(text or "")
    if not m:
        return None
    if m.group(1):
        num = int(m.group(1))
        unit = (m.group(2) or "days").lower()
        if unit.startswith("w"):
            num *= 7
        elif unit.startswith("m"):
            num *= 30
    else:
        num = int(m.group(3))
    if 1 <= num <= 365:
        return num
    return None


def extract_explicit_request_overrides(
    combined_text: str,
    llm_parsed: HiringRequest,
    *,
    ui_requested_seniority: str | None = None,
) -> dict[str, Any]:
    """Identify which preference dimensions were explicitly stated in the current request."""
    text_currency = _extract_currency_from_text(combined_text)
    country_default = COUNTRY_DEFAULT_CURRENCY.get(llm_parsed.country_code or "")
    llm_curr = normalize_currency_code(llm_parsed.currency, strict=False)
    explicit_currency: str | None = None
    if text_currency:
        explicit_currency = text_currency
    elif llm_curr and llm_curr != country_default:
        explicit_currency = llm_curr

    text_min_y, text_max_y, _ = extract_experience_years_from_text(combined_text)
    text_sen, _ = classify_seniority_label_from_text(combined_text)
    llm_sen = llm_parsed.seniority
    llm_min_y = llm_parsed.min_experience_years
    llm_max_y = llm_parsed.max_experience_years

    # Do NOT attribute UI-dropdown requested_seniority echoed back by the LLM as an explicit user request.
    if (
        text_sen is None
        and ui_requested_seniority is not None
        and llm_sen == ui_requested_seniority
    ):
        llm_sen = None

    resolved_sen = llm_sen or text_sen
    resolved_min_y = llm_min_y if llm_min_y is not None else text_min_y
    resolved_max_y = llm_max_y if llm_max_y is not None else text_max_y
    has_explicit_experience = bool(
        resolved_sen is not None or resolved_min_y is not None or resolved_max_y is not None
    )

    text_work = _extract_work_mode_from_text(combined_text)
    llm_work = llm_parsed.work_mode if llm_parsed.work_mode != "unspecified" else None
    explicit_work = text_work or llm_work

    text_days = _extract_timeframe_days_from_text(combined_text)
    llm_days = (
        llm_parsed.timeframe_days
        if llm_parsed.timeframe_days != DEFAULT_TIMEFRAME_DAYS
        else None
    )
    explicit_days = text_days or llm_days

    return {
        "currency": explicit_currency,
        "has_explicit_experience": has_explicit_experience,
        "seniority": resolved_sen,
        "min_experience_years": resolved_min_y,
        "max_experience_years": resolved_max_y,
        "work_mode": explicit_work,
        "timeframe_days": explicit_days,
    }


def _extract_experience_tuple_from_text(combined_text: str) -> tuple[str | None, int | None, int | None]:
    sen, _ = classify_seniority_label_from_text(combined_text)
    min_y, max_y, _ = extract_experience_years_from_text(combined_text)
    return sen, min_y, max_y


def _extract_remember_days_from_clause(clause: str) -> int | None:
    days = _extract_timeframe_days_from_text(clause)
    if days is not None:
        return days
    m = _REMEMBER_DAYS_FALLBACK_RE.search(clause or "")
    if not m:
        return None
    num = int(m.group(1))
    unit = (m.group(2) or "days").lower()
    if unit.startswith("w"):
        num *= 7
    elif unit.startswith("m"):
        num *= 30
    return num if 1 <= num <= 365 else None


def format_experience_bounds_label(min_years: int | None, max_years: int | None, *, unit: str = "yrs") -> str:
    """Format inclusive/open-ended experience bounds cleanly without 'min-+' artifacts."""
    if min_years is not None and max_years is not None:
        return f"{min_years}-{max_years} {unit}"
    if min_years is not None:
        return f"{min_years}+ {unit}"
    if max_years is not None:
        return f"0-{max_years} {unit}"
    return "Any"


def parse_explicit_preference_save_command(
    combined_text: str,
    existing_saved: UserPreferences | None = None,
) -> UserPreferences | None:
    """Deterministically extract preferences ONLY when the user explicitly asks to remember/save them."""
    text = (combined_text or "").strip()
    if not text or _NEGATED_REMEMBER_RE.search(text) or not _REMEMBER_INTENT_RE.search(text):
        return None

    # Scope extraction strictly from the remember/save directive forward inside each punctuated segment.
    clauses = re.split(r"[.;!\n]+", text)
    remember_slices: list[str] = []
    for clause in clauses:
        m = _REMEMBER_INTENT_RE.search(clause)
        if m:
            remember_slices.append(clause[m.start():])
    target_text = " ".join(remember_slices) if remember_slices else text

    curr = _extract_currency_from_text(target_text)
    sen, min_y, max_y = _extract_experience_tuple_from_text(target_text)
    work = _extract_work_mode_from_text(target_text)
    days = _extract_remember_days_from_clause(target_text)

    if all(v is None for v in (curr, sen, min_y, max_y, work, days)):
        return None

    base = existing_saved.model_dump() if existing_saved is not None else {}
    if curr is not None:
        base["preferred_currency"] = normalize_currency_code(curr, strict=True)
    if sen is not None or min_y is not None or max_y is not None:
        base["seniority"] = sen
        base["min_experience_years"] = min_y
        base["max_experience_years"] = max_y
    if work is not None:
        base["work_mode"] = work
    if days is not None:
        base["default_timeframe_days"] = days

    return UserPreferences.model_validate(base)


def apply_preference_precedence(
    *,
    base_request: HiringRequest,
    explicit_overrides: Mapping[str, Any],
    ui_overrides: UserPreferences | None,
    saved_preferences: UserPreferences | None,
    memory_enabled: bool,
) -> tuple[HiringRequest, dict[str, Any], list[str]]:
    """Resolve preferences cleanly: Request > Current-Run UI > Saved Memory > Defaults."""
    store_prefs = saved_preferences if (memory_enabled and saved_preferences is not None) else None
    applied_from_store: list[str] = []
    overridden_by_request: list[str] = []
    overridden_by_ui: list[str] = []
    sources: dict[str, str] = {}
    notes: list[str] = []

    # 1. Currency
    req_curr = explicit_overrides.get("currency")
    ui_curr = ui_overrides.preferred_currency if ui_overrides else None
    mem_curr = store_prefs.preferred_currency if store_prefs else None
    if req_curr is not None:
        final_curr = req_curr
        sources["currency"] = "explicit_request"
        if mem_curr and mem_curr != req_curr:
            overridden_by_request.append(f"currency ({req_curr} over saved {mem_curr})")
    elif ui_curr is not None:
        final_curr = ui_curr
        sources["currency"] = "ui_override"
        if mem_curr and mem_curr != ui_curr:
            overridden_by_ui.append(f"currency ({ui_curr} over saved {mem_curr})")
    elif mem_curr is not None:
        final_curr = mem_curr
        sources["currency"] = "saved_preference"
        applied_from_store.append("currency")
        notes.append(f"currency {mem_curr}")
    else:
        final_curr = None
        sources["currency"] = "default"

    # 2. Seniority and experience bounds (resolved together so saved years do not bleed into explicit tiers)
    has_req_exp = bool(explicit_overrides.get("has_explicit_experience"))
    ui_has_exp = bool(
        ui_overrides
        and (
            ui_overrides.seniority is not None
            or ui_overrides.min_experience_years is not None
            or ui_overrides.max_experience_years is not None
        )
    )
    mem_has_exp = bool(
        store_prefs
        and (
            store_prefs.seniority is not None
            or store_prefs.min_experience_years is not None
            or store_prefs.max_experience_years is not None
        )
    )
    if has_req_exp:
        final_sen = explicit_overrides.get("seniority")
        final_min_y = explicit_overrides.get("min_experience_years")
        final_max_y = explicit_overrides.get("max_experience_years")
        sources["seniority"] = "explicit_request"
        if mem_has_exp:
            overridden_by_request.append("experience/seniority")
    elif ui_has_exp and ui_overrides is not None:
        final_sen = ui_overrides.seniority
        final_min_y = ui_overrides.min_experience_years
        final_max_y = ui_overrides.max_experience_years
        sources["seniority"] = "ui_override"
        if mem_has_exp:
            overridden_by_ui.append("experience/seniority")
    elif mem_has_exp and store_prefs is not None:
        final_sen = store_prefs.seniority
        final_min_y = store_prefs.min_experience_years
        final_max_y = store_prefs.max_experience_years
        sources["seniority"] = "saved_preference"
        if final_sen is not None:
            applied_from_store.append("seniority")
            notes.append(f"seniority {final_sen}")
        if final_min_y is not None or final_max_y is not None:
            applied_from_store.append("experience_years")
            notes.append(f"experience {format_experience_bounds_label(final_min_y, final_max_y, unit='yrs')}")
    else:
        final_sen = None
        final_min_y = None
        final_max_y = None
        sources["seniority"] = "default"

    if final_min_y is not None and final_max_y is not None and final_min_y > final_max_y:
        final_min_y, final_max_y = final_max_y, final_min_y

    # 3. Work mode
    req_work = explicit_overrides.get("work_mode")
    ui_work = ui_overrides.work_mode if ui_overrides else None
    mem_work = store_prefs.work_mode if store_prefs else None
    if req_work is not None:
        final_work = req_work
        sources["work_mode"] = "explicit_request"
        if mem_work and mem_work != req_work:
            overridden_by_request.append(f"work arrangement ({req_work} over saved {mem_work})")
    elif ui_work is not None:
        final_work = ui_work
        sources["work_mode"] = "ui_override"
        if mem_work and mem_work != ui_work:
            overridden_by_ui.append(f"work arrangement ({ui_work} over saved {mem_work})")
    elif mem_work is not None:
        final_work = mem_work
        sources["work_mode"] = "saved_preference"
        applied_from_store.append("work_mode")
        notes.append(f"work arrangement {mem_work}")
    else:
        final_work = "unspecified"
        sources["work_mode"] = "default"

    # 4. Search window
    req_days = explicit_overrides.get("timeframe_days")
    ui_days = ui_overrides.default_timeframe_days if ui_overrides else None
    mem_days = store_prefs.default_timeframe_days if store_prefs else None
    if req_days is not None:
        final_days = int(req_days)
        sources["timeframe_days"] = "explicit_request"
        if mem_days and mem_days != final_days:
            overridden_by_request.append(f"search window ({final_days}d over saved {mem_days}d)")
    elif ui_days is not None:
        final_days = int(ui_days)
        sources["timeframe_days"] = "ui_override"
        if mem_days and mem_days != final_days:
            overridden_by_ui.append(f"search window ({final_days}d over saved {mem_days}d)")
    elif mem_days is not None:
        final_days = int(mem_days)
        sources["timeframe_days"] = "saved_preference"
        applied_from_store.append("timeframe_days")
        notes.append(f"search window {final_days} days")
    else:
        final_days = DEFAULT_TIMEFRAME_DAYS
        sources["timeframe_days"] = "default"

    updated = base_request.model_copy(
        update={
            "currency": final_curr,
            "seniority": final_sen,
            "min_experience_years": final_min_y,
            "max_experience_years": final_max_y,
            "work_mode": final_work,
            "timeframe_days": final_days,
        }
    )

    precedence_notes: list[str] = []
    if notes:
        precedence_notes.append(f"Applied saved preferences from memory: {', '.join(notes)}.")
    if overridden_by_request:
        precedence_notes.append(
            f"Current request overrode saved preferences: {', '.join(overridden_by_request)}."
        )
    if overridden_by_ui:
        precedence_notes.append(
            f"Current UI selection overrode saved preferences: {', '.join(overridden_by_ui)}."
        )
    if not memory_enabled and saved_preferences is not None:
        precedence_notes.append("Remember preferences disabled for this run; saved preferences ignored.")

    summary = {
        "applied_from_store": applied_from_store,
        "applied_labels": notes,
        "overridden_by_request": overridden_by_request,
        "overridden_by_ui": overridden_by_ui,
        "sources": sources,
    }
    return updated, summary, precedence_notes
