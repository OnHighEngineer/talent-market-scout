"""Intake assessment, programmatic clarity validation, and LangGraph interrupt() node."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from talent_scout.analytics import (
    classify_seniority_label_from_text,
    extract_experience_years_from_text,
)
from talent_scout.config import Settings, redact_secrets
from talent_scout.memory import (
    apply_preference_precedence,
    extract_explicit_request_overrides,
    parse_explicit_preference_save_command,
    read_user_preferences,
    resolve_user_id,
    save_user_preferences,
)
from talent_scout.schemas import (
    FilterStats,
    HiringRequest,
    IntakeAssessment,
    RetrievalResult,
    UserPreferences,
    normalize_country_code,
    normalize_requested_seniority,
)
from talent_scout.state import ScoutState

_AMBIGUOUS_UMBRELLA_ROLES = frozenset(
    {
        "engineer",
        "developer",
        "programmer",
        "analyst",
        "manager",
        "designer",
        "consultant",
        "specialist",
        "architect",
        "scientist",
        "intern",
    }
)

_BROAD_LOCATIONS_WITHOUT_CITY = frozenset(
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

_LOCATION_COUNTRY_HINTS = {
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "hyderabad": "in",
    "chennai": "in",
    "pune": "in",
    "india": "in",
    "austin": "us",
    "texas": "us",
    "dallas": "us",
    "houston": "us",
    "san francisco": "us",
    "new york": "us",
    "seattle": "us",
    "chicago": "us",
    "california": "us",
    "usa": "us",
    "united states": "us",
    "london": "gb",
    "uk": "gb",
    "toronto": "ca",
    "canada": "ca",
    "singapore": "sg",
    "sydney": "au",
}

_STATEWIDE_MARKERS = (
    "statewide",
    "whole state",
    "all of ",
    "anywhere in",
    "across ",
    "entire state",
)

_INTAKE_SYSTEM_PROMPT = (
    "You assess hiring requests for a recruitment intelligence agent.\n"
    "Extract structured HiringRequest fields and determine whether the role discipline "
    "and target geography are unambiguous enough to search a jobs API.\n"
    "Rules:\n"
    "- A specific role and city (e.g. 'Senior Data Analyst in Bangalore' or 'Data Analyst, Bangalore') is clear even if seniority is broad or mixed.\n"
    "- Umbrella roles (e.g. 'Engineer') or broad states/countries without explicit "
    "statewide intent (e.g. 'Texas') are ambiguous.\n"
    "- Keep seniority categories (internship, fresher, entry, junior, associate, mid, senior, lead_management) separate from numeric experience years (min_experience_years, max_experience_years).\n"
    "- Do NOT classify 'Associate' as 'entry' or 'junior'; keep 'associate' distinct.\n"
    "- Never force clarification solely because seniority is broad or mixed.\n"
    "- Only populate currency, work_mode, or non-default timeframe_days when explicitly specified by the user; otherwise leave currency=None, work_mode='unspecified', and timeframe_days=30.\n"
    "- When ambiguous, write 1 to 3 concise, targeted clarification questions.\n"
    "- Incorporate any clarification history verbatim when re-assessing.\n"
    "- Set country_code to a lowercase 2-letter Adzuna code ('in', 'us', 'gb', etc.)."
)


_SENIORITY_MODIFIERS = frozenset(
    {
        "senior",
        "sr",
        "junior",
        "jr",
        "lead",
        "staff",
        "principal",
        "associate",
        "chief",
        "head",
        "intern",
        "internship",
        "fresher",
        "entry",
        "level",
        "mid",
        "trainee",
    }
)

def extract_request_seniority_and_experience(
    text: str,
) -> tuple[str | None, int | None, int | None]:
    """Deterministically parse explicit seniority category and experience year bounds from text."""
    sen, _ = classify_seniority_label_from_text(text)
    min_y, max_y, _ = extract_experience_years_from_text(text)
    return sen, min_y, max_y


def _infer_country_code(location: str | None) -> str | None:
    if not location:
        return None
    low = location.lower()
    for token, cc in _LOCATION_COUNTRY_HINTS.items():
        if re.search(rf"\b{re.escape(token)}\b", low):
            return cc
    return None


def _is_umbrella_role(role: str) -> bool:
    tokens = [
        t.rstrip("s") if len(t) > 4 and t.endswith("s") else t
        for t in re.findall(r"[a-z]+", role.lower())
    ]
    core = [t for t in tokens if t not in _SENIORITY_MODIFIERS]
    return len(core) == 1 and core[0] in _AMBIGUOUS_UMBRELLA_ROLES


def _validate_request_clarity(
    parsed: HiringRequest,
    raw_request: str,
    history: list[dict[str, str]],
) -> tuple[HiringRequest, list[str]]:
    """Enforce deterministic role, location, and country_code clarity invariants."""
    reasons: list[str] = []
    role = (parsed.role or "").strip()
    discipline = (parsed.discipline or "").strip()
    location = (parsed.location or "").strip()
    country_code = parsed.country_code

    if not role:
        reasons.append("Missing specific target job role.")
    elif _is_umbrella_role(role) and not discipline:
        reasons.append(f"Role '{role}' is too broad without a specific discipline.")

    combined_text = " ".join(
        [raw_request] + [entry.get("answer", "") for entry in history]
    ).lower()
    allows_broad_region = any(marker in combined_text for marker in _STATEWIDE_MARKERS)

    if not location:
        reasons.append("Missing target hiring location.")
    elif location.lower() in _BROAD_LOCATIONS_WITHOUT_CITY and not allows_broad_region:
        reasons.append(
            f"Location '{location}' is broad; clarify whether to search all of {location} or a specific city."
        )

    if not country_code and location:
        inferred = _infer_country_code(location)
        if inferred:
            country_code = normalize_country_code(inferred)
        else:
            reasons.append("Target country is ambiguous for Adzuna search.")

    inferred_sen, inferred_min_y, inferred_max_y = extract_request_seniority_and_experience(
        combined_text
    )
    resolved_sen = normalize_requested_seniority(parsed.seniority) or inferred_sen
    resolved_min_y = (
        parsed.min_experience_years
        if parsed.min_experience_years is not None
        else inferred_min_y
    )
    resolved_max_y = (
        parsed.max_experience_years
        if parsed.max_experience_years is not None
        else inferred_max_y
    )
    if (
        resolved_min_y is not None
        and resolved_max_y is not None
        and resolved_min_y > resolved_max_y
    ):
        resolved_min_y, resolved_max_y = resolved_max_y, resolved_min_y

    updated = parsed.model_copy(
        update={
            "country_code": country_code,
            "seniority": resolved_sen,
            "min_experience_years": resolved_min_y,
            "max_experience_years": resolved_max_y,
        }
    )
    return updated, reasons


def _fallback_questions(reasons: list[str], existing: list[str]) -> list[str]:
    clean = [q.strip() for q in existing if q and q.strip()][:3]
    if clean:
        return clean
    generated: list[str] = []
    for reason in reasons:
        low = reason.lower()
        if "discipline" in low or "role" in low:
            generated.append("Which specific job role or discipline are you hiring for?")
        elif "location" in low or "broad" in low:
            generated.append("Should the search target a specific city or the entire region?")
        elif "country" in low:
            generated.append("Which country should this search target (for example India or US)?")
    return generated[:3] or ["Could you specify the exact role title and target city/country?"]


def _format_intake_prompt(
    raw_request: str,
    history: list[dict[str, str]],
    requested_seniority: str | None = None,
) -> str:
    combined = " ".join([raw_request] + [item.get("answer", "") for item in history])
    nl_sen, _, _ = extract_request_seniority_and_experience(combined)
    norm_sel = normalize_requested_seniority(requested_seniority)
    sen_line = (
        f"\nOptional UI experience/seniority preference: {requested_seniority}"
        if norm_sel and nl_sen is None
        else ""
    )
    if not history:
        return f"Original hiring request:\n{raw_request}{sen_line}"
    turns = "\n".join(
        f"Round {item.get('round', '?')} | Q: {item.get('questions', '')} | A: {item.get('answer', '')}"
        for item in history
    )
    return f"Original hiring request:\n{raw_request}{sen_line}\n\nClarification history:\n{turns}"


def intake_and_assess(
    state: ScoutState,
    *,
    llm: Any,
    settings: Settings,
    config: dict[str, Any] | None = None,
    store: BaseStore | None = None,
) -> dict[str, Any]:
    """Parse hiring request, resolve user preference memory, validate clarity, and route."""
    raw_request = (state.get("raw_request") or "").strip()
    requested_seniority = normalize_requested_seniority(state.get("requested_seniority"))
    history = list(state.get("clarification_history") or [])
    clarification_count = int(state.get("clarification_count") or 0)
    user_id = resolve_user_id(state, config)
    memory_enabled = bool(state.get("memory_enabled", True))
    combined_text = " ".join(
        [raw_request] + [item.get("answer", "") for item in history]
    ).strip()

    structured_llm = llm.with_structured_output(IntakeAssessment)
    prompt_text = _format_intake_prompt(raw_request, history, requested_seniority)

    assessment: IntakeAssessment | None = None
    last_error: str | None = None
    for attempt in range(2):
        try:
            messages = [
                SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        prompt_text
                        if attempt == 0
                        else f"{prompt_text}\n\nReturn valid JSON matching IntakeAssessment."
                    )
                ),
            ]
            result = structured_llm.invoke(messages)
            assessment = (
                result
                if isinstance(result, IntakeAssessment)
                else IntakeAssessment.model_validate(result)
            )
            break
        except Exception as exc:
            last_error = redact_secrets(f"Intake structured assessment failed: {exc}", settings)

    if assessment is None:
        fail_msg = last_error or "Intake assessment failed with malformed output."
        result_obj = RetrievalResult(
            status="incomplete_request",
            parsed_request=state.get("parsed_request"),
            clarification_history=history,
            filter_stats=FilterStats(),
            stop_reason="intake_assessment_failed",
            run_notes=["Aborted intake after bounded structured-output failure."],
            errors=[fail_msg],
        )
        return {
            "user_id": user_id,
            "request_status": "incomplete_request",
            "clarification_questions": [],
            "stop_reason": "intake_assessment_failed",
            "retrieval_result": result_obj,
            "errors": [fail_msg],
            "executed_nodes": ["intake_and_assess"],
        }

    validated_req, programmatic_reasons = _validate_request_clarity(
        assessment.parsed_request,
        raw_request,
        history,
    )

    # Read session Store preferences and persist ONLY when user explicitly asked to remember them.
    store_snapshot = read_user_preferences(store, user_id)
    action_note = state.get("preference_action_note")
    extra_notes: list[str] = []
    if store is not None and memory_enabled:
        explicit_save = parse_explicit_preference_save_command(
            combined_text,
            existing_saved=store_snapshot,
        )
        if explicit_save is not None:
            saved_ok = save_user_preferences(store, user_id, explicit_save)
            store_snapshot = saved_ok
            action_note = f"Saved user preferences to session memory ({saved_ok.model_dump(exclude_none=True)})."
            extra_notes.append(action_note)

    raw_ui_override = state.get("ui_preferences_override")
    ui_override: UserPreferences | None = None
    if isinstance(raw_ui_override, UserPreferences):
        ui_override = raw_ui_override
    elif isinstance(raw_ui_override, dict):
        ui_override = UserPreferences.model_validate(raw_ui_override)
    if requested_seniority:
        if ui_override is None:
            ui_override = UserPreferences(seniority=requested_seniority)
        elif ui_override.seniority is None:
            ui_override = ui_override.model_copy(update={"seniority": requested_seniority})

    explicit_overrides = extract_explicit_request_overrides(
        combined_text,
        validated_req,
        ui_requested_seniority=requested_seniority,
    )
    parsed_request, applied_summary, precedence_notes = apply_preference_precedence(
        base_request=validated_req,
        explicit_overrides=explicit_overrides,
        ui_overrides=ui_override,
        saved_preferences=store_snapshot,
        memory_enabled=memory_enabled,
    )
    extra_notes.extend(precedence_notes)

    is_clear = bool(assessment.is_clear) and not programmatic_reasons
    pref_state_fields = {
        "user_id": user_id,
        "remembered_preferences": store_snapshot if memory_enabled else None,
        "applied_preferences": applied_summary,
        "preference_action_note": action_note,
    }

    if is_clear:
        return {
            **pref_state_fields,
            "parsed_request": parsed_request,
            "clarification_questions": [],
            "request_status": "clear",
            "run_notes": ["Intake confirmed clear role and geography."] + extra_notes,
            "executed_nodes": ["intake_and_assess"],
        }

    all_reasons = list(assessment.ambiguity_reasons) + programmatic_reasons
    if clarification_count >= settings.max_clarification_rounds:
        stop_reason = "clarification_limit_reached"
        note = (
            f"Clarification limit ({settings.max_clarification_rounds}) reached with "
            f"unresolved ambiguity: {'; '.join(all_reasons) or 'details still vague'}."
        )
        result_obj = RetrievalResult(
            status="incomplete_request",
            parsed_request=parsed_request,
            clarification_history=history,
            filter_stats=FilterStats(),
            stop_reason=stop_reason,
            run_notes=[note] + extra_notes,
        )
        return {
            **pref_state_fields,
            "parsed_request": parsed_request,
            "clarification_questions": [],
            "request_status": "incomplete_request",
            "stop_reason": stop_reason,
            "retrieval_result": result_obj,
            "run_notes": [note] + extra_notes,
            "executed_nodes": ["intake_and_assess"],
        }

    questions = _fallback_questions(all_reasons, assessment.clarification_questions)
    return {
        **pref_state_fields,
        "parsed_request": parsed_request,
        "clarification_questions": questions,
        "request_status": "needs_clarification",
        "run_notes": [f"Clarification requested ({len(questions)} question(s))."] + extra_notes,
        "executed_nodes": ["intake_and_assess"],
    }


def human_clarify(state: ScoutState) -> dict[str, Any]:
    """Pause graph via LangGraph interrupt() using precomputed clarification questions."""
    questions = list(state.get("clarification_questions") or [])
    current_count = int(state.get("clarification_count") or 0)
    next_round = current_count + 1

    response = interrupt(
        {
            "interrupt_type": "clarification",
            "clarification_round": next_round,
            "questions": questions,
        }
    )

    answer_text = str(response).strip() if response is not None else ""
    history = list(state.get("clarification_history") or [])
    history.append(
        {
            "round": str(next_round),
            "questions": " | ".join(questions),
            "answer": answer_text,
        }
    )
    return {
        "clarification_history": history,
        "clarification_count": next_round,
        "executed_nodes": ["human_clarify"],
    }


def route_after_intake(state: ScoutState) -> str:
    """Pure routing function after intake_and_assess."""
    status = state.get("request_status")
    if status == "clear":
        return "plan_search"
    if status == "needs_clarification":
        return "human_clarify"
    return END
