"""Conversational session controller and formatting helpers for TalentScout."""

from __future__ import annotations

import asyncio
import inspect
import json
import queue
import threading
import time
import uuid
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.types import Command

from talent_scout.cli import _build_runtime_for_mode
from talent_scout.config import (
    ServerUsageSnapshot,
    Settings,
    SharedLiveUsageTracker,
    authorize_live_execution,
    get_shared_live_usage_tracker,
    load_settings,
    redact_secrets,
)
from talent_scout.graph import (
    build_graph,
    close_llm_async_clients,
    create_checkpointer,
    create_store,
    run_coro_sync,
)
from talent_scout.llm import build_chat_model
from talent_scout.memory import (
    clear_user_preferences,
    format_experience_bounds_label,
    read_user_preferences,
    save_user_preferences,
)
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import (
    HiringRequest,
    MarketBrief,
    RetrievalResult,
    UserPreferences,
    normalize_requested_seniority,
)
from talent_scout.tools.jsearch import JSearchClient

_REPO_ROOT = Path(__file__).resolve().parents[2]

MODE_OFFLINE_DEMO = "Offline demo"
MODE_LIVE_RESEARCH = "Live research"
MODE_SAVED_LIVE = "Saved reports"
ALL_MODES = (MODE_OFFLINE_DEMO, MODE_LIVE_RESEARCH, MODE_SAVED_LIVE)
DEFAULT_MODE = MODE_OFFLINE_DEMO

CANONICAL_GRAPH_NODES: tuple[str, ...] = (
    "intake_and_assess",
    "human_clarify",
    "plan_search",
    "execute_search",
    "filter_and_dedupe",
    "analyze_batches",
    "aggregate_metrics",
    "write_brief",
)

NODE_PROGRESS_LABELS: dict[str, str] = {
    "intake_and_assess": "Understanding your request",
    "human_clarify": "Applying your clarification",
    "plan_search": "Planning search strategy",
    "approve_search_plan": "Reviewing search plan",
    "execute_search": "Searching job postings",
    "filter_and_dedupe": "Filtering relevant roles",
    "analyze_batches": "Evaluating compensation and skills",
    "analyze_batch_worker": "Evaluating compensation and skills",
    "aggregate_metrics": "Analysing hiring demand",
    "write_brief": "Preparing market brief",
}

_SAVED_SAMPLE_SPECS: tuple[tuple[str, str], ...] = (
    ("clear_request", "Data Analyst, Bangalore"),
    ("ambiguous_request", "Mechanical Engineer, Austin"),
)

SENIORITY_SELECTOR_OPTIONS: tuple[str, ...] = (
    "All experience levels",
    "Internship",
    "Fresher",
    "Entry-level",
    "Junior",
    "Associate",
    "Mid-level",
    "Senior",
    "Lead / Management",
)

PREF_CURRENCY_OPTIONS: tuple[str, ...] = (
    "Default (local market)",
    "INR",
    "USD",
    "GBP",
    "EUR",
    "CAD",
    "AUD",
    "SGD",
)
PREF_WORK_MODE_OPTIONS: tuple[str, ...] = ("Any", "remote", "hybrid", "onsite")
PREF_WINDOW_OPTIONS: tuple[str, ...] = (
    "Default (30 days)",
    "3 days",
    "7 days",
    "14 days",
    "30 days",
    "60 days",
    "90 days",
)


@dataclass(frozen=True)
class SavedSampleRecord:
    """Validated historical live sample bundle read from samples/ with zero API calls."""

    key: str
    label: str
    raw_request: str
    timestamp_utc: str
    clarification_history: list[dict[str, str]]
    brief: MarketBrief
    run_notes: dict[str, Any]
    brief_json: str
    brief_markdown: str


@dataclass
class SessionTelemetry:
    """Observed execution metrics for the latest run (never fabricated)."""

    duration_seconds: float | None = None
    llm_calls_total: int = 0
    structured_calls: int = 0
    tool_calls: int = 0
    token_usage: dict[str, Any] = field(default_factory=dict)
    is_simulated_llm: bool = True
    is_saved_sample: bool = False


class ObservabilityLLMProxy:
    """Count structured and tool LLM calls and emit real call lifecycle events cleanly."""

    def __init__(self, inner: Any, *, settings: Settings | None = None) -> None:
        self._inner = inner
        self._settings = settings
        self._on_event: Callable[[str], None] | None = None
        self.reset()

    def set_event_callback(self, callback: Callable[[str], None] | None) -> None:
        self._on_event = callback

    def _emit(self, text: str) -> None:
        if self._on_event is None:
            return
        safe = redact_secrets(text, self._settings) if self._settings is not None else text
        self._on_event(safe)

    def reset(self) -> None:
        self.total_calls = 0
        self.structured_calls = 0
        self.tool_calls = 0
        self.batch_calls = 0
        self.tool_usage_records: list[dict[str, Any]] = []

    def _before_structured_call(self, schema_name: str) -> None:
        self.total_calls += 1
        self.structured_calls += 1
        if schema_name == "BatchExtractionResult":
            self.batch_calls += 1
            self._emit(f"LLM call: extracting batch {self.batch_calls} ({schema_name})")
        else:
            self._emit(f"LLM call: generating structured output ({schema_name})")

    def _before_tool_call(self) -> None:
        self.total_calls += 1
        self.tool_calls += 1
        self._emit("LLM call: selecting job search tool arguments")

    def _after_tool_call(self, msg: Any) -> Any:
        for tc in getattr(msg, "tool_calls", None) or []:
            tc_name = str(tc.get("name") or "tool")
            tc_args = tc.get("args") or {}
            if isinstance(tc_args, dict):
                preview = ", ".join(f"{k}={v!r}" for k, v in list(tc_args.items())[:4])
                self._emit(f"Tool call selected: {tc_name}({preview})")
            else:
                self._emit(f"Tool call selected: {tc_name}")
        usage = getattr(msg, "usage_metadata", None)
        if isinstance(usage, dict):
            self.tool_usage_records.append(usage)
        return msg

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        runnable = self._inner.with_structured_output(schema, **kwargs)
        outer = self
        schema_name = getattr(schema, "__name__", str(schema))

        class _StructuredProxy:
            def invoke(self, *args: Any, **kw: Any) -> Any:
                outer._before_structured_call(schema_name)
                return runnable.invoke(*args, **kw)

            async def ainvoke(self, *args: Any, **kw: Any) -> Any:
                outer._before_structured_call(schema_name)
                if hasattr(runnable, "ainvoke"):
                    return await runnable.ainvoke(*args, **kw)
                return await asyncio.to_thread(runnable.invoke, *args, **kw)

        return _StructuredProxy()

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        runnable = self._inner.bind_tools(tools, **kwargs)
        outer = self

        class _ToolProxy:
            def invoke(self, *args: Any, **kw: Any) -> Any:
                outer._before_tool_call()
                msg = runnable.invoke(*args, **kw)
                return outer._after_tool_call(msg)

            async def ainvoke(self, *args: Any, **kw: Any) -> Any:
                outer._before_tool_call()
                if hasattr(runnable, "ainvoke"):
                    msg = await runnable.ainvoke(*args, **kw)
                else:
                    msg = await asyncio.to_thread(runnable.invoke, *args, **kw)
                return outer._after_tool_call(msg)

        return _ToolProxy()

    def invoke(self, *args: Any, **kw: Any) -> Any:
        self.total_calls += 1
        self._emit("LLM call: invoke")
        return self._inner.invoke(*args, **kw)

    async def ainvoke(self, *args: Any, **kw: Any) -> Any:
        self.total_calls += 1
        self._emit("LLM call: invoke")
        if hasattr(self._inner, "ainvoke"):
            return await self._inner.ainvoke(*args, **kw)
        return await asyncio.to_thread(self._inner.invoke, *args, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _new_thread_id() -> str:
    return f"ui-{uuid.uuid4().hex[:10]}"


def _new_user_id() -> str:
    return f"user-{uuid.uuid4().hex[:10]}"


def ensure_session_state(
    session_state: MutableMapping[str, Any],
    *,
    load_env_file: bool = True,
) -> None:
    """Initialize per-session UI state and isolated LangGraph Checkpointer & Store safely."""
    if "checkpointer" not in session_state:
        session_state["checkpointer"] = create_checkpointer()
    if "store" not in session_state:
        session_state["store"] = create_store()
    if "user_id" not in session_state:
        session_state["user_id"] = _new_user_id()
    if "memory_enabled" not in session_state:
        session_state["memory_enabled"] = True
    if "ui_parallel_batch_analysis" not in session_state:
        session_state["ui_parallel_batch_analysis"] = True
    if "ui_require_plan_approval" not in session_state:
        session_state["ui_require_plan_approval"] = False
    if "preference_feedback" not in session_state:
        session_state["preference_feedback"] = None
    if "compiled_graphs" not in session_state:
        session_state["compiled_graphs"] = {}
    if "llm_proxies" not in session_state:
        session_state["llm_proxies"] = {}
    if "active_thread_id" not in session_state:
        session_state["active_thread_id"] = _new_thread_id()
    if "selected_mode" not in session_state:
        session_state["selected_mode"] = DEFAULT_MODE
    if "active_mode" not in session_state:
        session_state["active_mode"] = DEFAULT_MODE
    if "selected_sample_key" not in session_state:
        session_state["selected_sample_key"] = "clear_request"
    if "live_approval_nonce" not in session_state:
        session_state["live_approval_nonce"] = 0
    if "chat_messages" not in session_state:
        session_state["chat_messages"] = []
    if "pending_interrupt" not in session_state:
        session_state["pending_interrupt"] = None
    if "latest_state" not in session_state:
        session_state["latest_state"] = None
    if "latest_brief" not in session_state:
        session_state["latest_brief"] = None
    if "latest_result" not in session_state:
        session_state["latest_result"] = None
    if "latest_saved_notes" not in session_state:
        session_state["latest_saved_notes"] = None
    if "latest_telemetry" not in session_state:
        session_state["latest_telemetry"] = None
    if "execution_status" not in session_state:
        session_state["execution_status"] = "idle"
    if "error_message" not in session_state:
        session_state["error_message"] = None
    if "settings_snapshot" not in session_state:
        loaded = load_settings(load_env_file=load_env_file)
        session_state["settings_snapshot"] = loaded
        session_state["ui_parallel_batch_analysis"] = bool(loaded.parallel_batch_analysis)
        session_state["ui_require_plan_approval"] = bool(loaded.require_plan_approval)


def set_execution_options_action(
    session_state: MutableMapping[str, Any],
    *,
    parallel_batch_analysis: bool | None = None,
    require_plan_approval: bool | None = None,
) -> Settings:
    """Update UI toggles for parallel Send analysis and pre-fetch search plan approval."""
    ensure_session_state(session_state, load_env_file=False)
    cur: Settings = session_state["settings_snapshot"]
    updates: dict[str, Any] = {}
    if parallel_batch_analysis is not None:
        val = bool(parallel_batch_analysis)
        session_state["ui_parallel_batch_analysis"] = val
        updates["parallel_batch_analysis"] = val
    if require_plan_approval is not None:
        val = bool(require_plan_approval)
        session_state["ui_require_plan_approval"] = val
        updates["require_plan_approval"] = val
    if updates:
        cur = cur.model_copy(update=updates)
        session_state["settings_snapshot"] = cur
    return cur


def get_session_preferences(session_state: MutableMapping[str, Any]) -> UserPreferences | None:
    """Read validated UserPreferences from this session's InMemoryStore."""
    store = session_state.get("store")
    user_id = str(session_state.get("user_id") or "default")
    return read_user_preferences(store, user_id)


def set_memory_enabled_action(session_state: MutableMapping[str, Any], enabled: bool) -> None:
    """Toggle whether saved Store preferences apply during intake."""
    session_state["memory_enabled"] = bool(enabled)


def save_session_preferences_action(
    session_state: MutableMapping[str, Any],
    *,
    preferred_currency: str | None = None,
    seniority: str | None = None,
    min_experience_years: int | None = None,
    max_experience_years: int | None = None,
    work_mode: str | None = None,
    default_timeframe_days: int | str | None = None,
) -> tuple[bool, str]:
    """Validate deterministically and persist preferences to session LangGraph Store."""
    if "store" not in session_state or session_state["store"] is None:
        session_state["store"] = create_store()
    if "user_id" not in session_state:
        session_state["user_id"] = _new_user_id()

    curr = (
        None
        if preferred_currency is None
        or str(preferred_currency).strip().lower() in {"", "default (local market)", "default", "local"}
        else str(preferred_currency).strip()
    )
    sen = (
        None
        if seniority is None
        or str(seniority).strip().lower() in {"", "any", "all", "all experience levels"}
        else str(seniority).strip()
    )
    work = (
        None
        if work_mode is None or str(work_mode).strip().lower() in {"", "any", "unspecified"}
        else str(work_mode).strip().lower()
    )
    days_val: int | None
    if default_timeframe_days is None:
        days_val = None
    elif isinstance(default_timeframe_days, int):
        days_val = default_timeframe_days
    else:
        raw_days = str(default_timeframe_days).strip().lower()
        if raw_days in {"", "default", "default (30 days)"}:
            days_val = None
        else:
            cleaned_digits = raw_days.replace("days", "").replace("day", "").strip()
            try:
                days_val = int(cleaned_digits)
            except ValueError:
                msg = f"Invalid search period preference: {default_timeframe_days!r}."
                session_state["preference_feedback"] = ("error", msg)
                return False, msg

    try:
        validated = save_user_preferences(
            session_state["store"],
            str(session_state["user_id"]),
            {
                "preferred_currency": curr,
                "seniority": sen,
                "min_experience_years": min_experience_years,
                "max_experience_years": max_experience_years,
                "work_mode": work,
                "default_timeframe_days": days_val,
            },
        )
    except Exception as exc:
        msg = f"Could not save preferences: {exc}"
        session_state["preference_feedback"] = ("error", msg)
        return False, msg

    active_parts: list[str] = []
    if validated.preferred_currency:
        active_parts.append(f"currency={validated.preferred_currency}")
    if validated.seniority:
        active_parts.append(f"seniority={validated.seniority}")
    if validated.min_experience_years is not None or validated.max_experience_years is not None:
        exp_lbl = format_experience_bounds_label(
            validated.min_experience_years,
            validated.max_experience_years,
            unit="y",
        ).replace(" ", "")
        active_parts.append(f"experience={exp_lbl}")
    if validated.work_mode:
        active_parts.append(f"work={validated.work_mode}")
    if validated.default_timeframe_days is not None:
        active_parts.append(f"window={validated.default_timeframe_days}d")

    summary = (
        f"Saved preferences ({', '.join(active_parts)})."
        if active_parts
        else "Saved empty default preferences."
    )
    session_state["preference_feedback"] = ("success", summary)
    return True, summary


def clear_session_preferences_action(session_state: MutableMapping[str, Any]) -> bool:
    """Clear stored preferences for this session's user namespace."""
    store = session_state.get("store")
    user_id = str(session_state.get("user_id") or "default")
    removed = clear_user_preferences(store, user_id)
    session_state["preference_feedback"] = (
        "info",
        "Cleared saved preferences from session memory." if removed else "No saved preferences to clear.",
    )
    return removed


def _clear_live_auth(session_state: MutableMapping[str, Any]) -> None:
    session_state["_live_thread_authorized"] = False


def get_server_usage_snapshot(
    settings: Settings,
    *,
    usage_tracker: SharedLiveUsageTracker | None = None,
) -> ServerUsageSnapshot:
    """Return a thread-safe snapshot of shared server-wide live usage."""
    tracker = usage_tracker or get_shared_live_usage_tracker()
    return tracker.snapshot(settings)


def sync_preference_widgets_from_store(session_state: MutableMapping[str, Any]) -> None:
    """Sync Settings preference widgets when Store is updated outside widget interaction (e.g., chat)."""
    if not session_state.get("_sync_pref_widgets_flag", False):
        return
    session_state["_sync_pref_widgets_flag"] = False
    saved = get_session_preferences(session_state)
    sen_display_map = {
        "internship": "Internship",
        "fresher": "Fresher",
        "entry": "Entry-level",
        "junior": "Junior",
        "associate": "Associate",
        "mid": "Mid-level",
        "senior": "Senior",
        "lead_management": "Lead / Management",
    }
    if saved is None:
        defaults: dict[str, Any] = {
            "pref_currency_sel": PREF_CURRENCY_OPTIONS[0],
            "pref_seniority_sel": "Any",
            "pref_min_yrs_num": None,
            "pref_max_yrs_num": None,
            "pref_work_mode_sel": PREF_WORK_MODE_OPTIONS[0],
            "pref_days_sel": PREF_WINDOW_OPTIONS[0],
        }
    else:
        curr_opt = saved.preferred_currency if saved.preferred_currency in PREF_CURRENCY_OPTIONS else PREF_CURRENCY_OPTIONS[0]
        sen_opt = sen_display_map.get(saved.seniority or "", "Any")
        work_opt = saved.work_mode if saved.work_mode in PREF_WORK_MODE_OPTIONS else PREF_WORK_MODE_OPTIONS[0]
        day_str = f"{saved.default_timeframe_days} days" if saved.default_timeframe_days else PREF_WINDOW_OPTIONS[0]
        day_opt = day_str if day_str in PREF_WINDOW_OPTIONS else PREF_WINDOW_OPTIONS[0]
        defaults = {
            "pref_currency_sel": curr_opt,
            "pref_seniority_sel": sen_opt,
            "pref_min_yrs_num": saved.min_experience_years,
            "pref_max_yrs_num": saved.max_experience_years,
            "pref_work_mode_sel": work_opt,
            "pref_days_sel": day_opt,
        }
    for key, val in defaults.items():
        session_state[key] = val


def start_new_research_thread(
    session_state: MutableMapping[str, Any],
    *,
    clear_chat: bool = True,
) -> str:
    """Reset workflow state onto a fresh thread ID while optionally keeping chat scrollback."""
    new_tid = _new_thread_id()
    session_state["active_thread_id"] = new_tid
    session_state["live_approval_nonce"] = int(session_state.get("live_approval_nonce") or 0) + 1
    _clear_live_auth(session_state)
    session_state["preference_feedback"] = None
    if clear_chat:
        session_state["chat_messages"] = []
    session_state["pending_interrupt"] = None
    session_state["latest_state"] = None
    session_state["latest_brief"] = None
    session_state["latest_result"] = None
    session_state["latest_saved_notes"] = None
    session_state["latest_telemetry"] = None
    session_state["execution_status"] = "idle"
    session_state["error_message"] = None
    return new_tid


def resolve_samples_root(samples_root: Path | None = None) -> Path:
    """Resolve saved samples directory across editable installs and non-editable deployments."""
    if samples_root is not None:
        return samples_root

    cwd = Path.cwd()
    candidates: list[Path] = [cwd / "samples"]
    for parent in cwd.parents:
        candidates.append(parent / "samples")
        if (parent / "pyproject.toml").is_file() or (parent / ".git").exists():
            break
    pkg_samples = _REPO_ROOT / "samples"
    if pkg_samples not in candidates:
        candidates.append(pkg_samples)

    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return _REPO_ROOT / "samples"


def load_saved_samples(samples_root: Path | None = None) -> dict[str, SavedSampleRecord]:
    """Load and validate preserved genuine sample reports offline (zero API calls)."""
    root = resolve_samples_root(samples_root)
    loaded: dict[str, SavedSampleRecord] = {}
    for key, label in _SAVED_SAMPLE_SPECS:
        sdir = root / key
        brief_path = sdir / "brief.json"
        notes_path = sdir / "run_notes.json"
        if not brief_path.exists() or not notes_path.exists():
            continue
        brief = MarketBrief.model_validate_json(brief_path.read_text(encoding="utf-8"))
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        loaded[key] = SavedSampleRecord(
            key=key,
            label=label,
            raw_request=str(notes.get("raw_request") or brief.run_notes.original_request),
            timestamp_utc=brief.demand_metrics.reference_utc,
            clarification_history=list(notes.get("clarification_history") or []),
            brief=brief,
            run_notes=notes,
            brief_json=render_market_brief_json(brief),
            brief_markdown=render_market_brief_markdown(brief),
        )
    return loaded


def activate_saved_sample(
    session_state: MutableMapping[str, Any],
    sample_key: str,
    *,
    samples_root: Path | None = None,
) -> SavedSampleRecord:
    """Hydrate a saved live report as a clean conversation without API or LLM calls."""
    samples = load_saved_samples(samples_root)
    if sample_key not in samples:
        raise KeyError(f"Saved sample '{sample_key}' not found.")
    rec = samples[sample_key]
    llm_counts = rec.run_notes.get("llm_calls_consumed") or {}
    raw_parsed = rec.run_notes.get("parsed_request")
    parsed_req = HiringRequest.model_validate(raw_parsed) if isinstance(raw_parsed, dict) else None

    state_dict: dict[str, Any] = {
        "parsed_request": parsed_req,
        "executed_nodes": list(rec.run_notes.get("executed_nodes") or []),
        "search_attempts": list(rec.run_notes.get("search_attempts") or []),
        "clarification_history": rec.clarification_history,
        "batch_analysis_summary": rec.run_notes.get("batch_analysis_summary"),
        "errors": list(rec.run_notes.get("errors") or []),
        "stop_reason": rec.run_notes.get("stop_reason", ""),
        "retrieval_status": rec.run_notes.get("retrieval_status", ""),
        "http_requests_used": int(rec.run_notes.get("http_requests_used") or 0),
    }
    telemetry = SessionTelemetry(
        duration_seconds=rec.run_notes.get("duration_seconds"),
        llm_calls_total=int(llm_counts.get("total") or 0),
        structured_calls=int(llm_counts.get("structured") or 0),
        tool_calls=int(llm_counts.get("tool_calling") or 0),
        token_usage=dict(rec.run_notes.get("token_usage") or {}),
        is_simulated_llm=False,
        is_saved_sample=True,
    )

    chat_msgs: list[dict[str, Any]] = [
        {"role": "user", "kind": "text", "content": rec.raw_request}
    ]
    for turn in rec.clarification_history:
        q_raw = str(turn.get("questions") or "").strip()
        qs = [q.strip() for q in q_raw.split("|") if q.strip()]
        if qs:
            chat_msgs.append(
                {
                    "role": "assistant",
                    "kind": "clarification",
                    "round": turn.get("round", "1"),
                    "questions": qs,
                }
            )
        ans = str(turn.get("answer") or "").strip()
        if ans:
            chat_msgs.append({"role": "user", "kind": "text", "content": ans})

    chat_msgs.append(
        {
            "role": "assistant",
            "kind": "report",
            "thread_id": f"saved-{sample_key}",
            "brief": rec.brief,
            "state": state_dict,
            "telemetry": telemetry,
            "is_saved_sample": True,
            "saved_timestamp": rec.timestamp_utc,
            "saved_notes": rec.run_notes,
        }
    )

    session_state["active_mode"] = MODE_SAVED_LIVE
    session_state["selected_sample_key"] = sample_key
    session_state["live_approval_nonce"] = int(session_state.get("live_approval_nonce") or 0) + 1
    session_state["pending_interrupt"] = None
    session_state["latest_state"] = state_dict
    session_state["latest_brief"] = rec.brief
    session_state["latest_result"] = RetrievalResult(
        status=(rec.run_notes.get("retrieval_status") or "completed"),  # type: ignore[arg-type]
        clarification_history=rec.clarification_history,
        stop_reason=str(rec.run_notes.get("stop_reason") or ""),
        http_requests_used=int(rec.run_notes.get("http_requests_used") or 0),
        run_notes=list(rec.run_notes.get("run_notes") or []),
        errors=list(rec.run_notes.get("errors") or []),
    )
    session_state["latest_saved_notes"] = rec.run_notes
    session_state["latest_telemetry"] = telemetry
    session_state["chat_messages"] = chat_msgs
    session_state["execution_status"] = "completed"
    session_state["error_message"] = None
    return rec


def check_live_readiness(settings: Settings) -> tuple[bool, list[str]]:
    """Verify required live credentials exist without exposing secret values."""
    missing: list[str] = []
    if settings.gemini_api_key is None:
        missing.append("GEMINI_API_KEY (or GOOGLE_API_KEY)")
    if settings.adzuna_app_id is None:
        missing.append("ADZUNA_APP_ID")
    if settings.adzuna_app_key is None:
        missing.append("ADZUNA_APP_KEY")
    return len(missing) == 0, missing


def _get_or_compile_graph(
    session_state: MutableMapping[str, Any],
    *,
    mode: str,
    settings: Settings,
    graph_factory: Callable[..., Any] | None = None,
    allow_live_execution: bool = False,
    usage_tracker: SharedLiveUsageTracker | None = None,
) -> tuple[Any, ObservabilityLLMProxy | None]:
    compiled_map: dict[str, Any] = session_state["compiled_graphs"]
    proxies: dict[str, ObservabilityLLMProxy] = session_state["llm_proxies"]

    if graph_factory is not None:
        checkpointer = session_state["checkpointer"]
        store = session_state.get("store")
        params = inspect.signature(graph_factory).parameters
        if "store" in params:
            return graph_factory(settings=settings, checkpointer=checkpointer, store=store), None
        return graph_factory(settings=settings, checkpointer=checkpointer), None

    graph_sig = (
        bool(settings.parallel_batch_analysis),
        bool(settings.require_plan_approval),
        settings.batch_size,
        settings.max_batch_input_tokens,
        settings.min_relevant_postings,
        settings.max_analysis_concurrency,
    )
    cached_flags = session_state.setdefault("_compiled_graph_flags", {})
    if (
        mode != MODE_LIVE_RESEARCH
        and mode in compiled_map
        and cached_flags.get(mode) == graph_sig
    ):
        return compiled_map[mode], proxies.get(mode)

    checkpointer = session_state["checkpointer"]
    store = session_state.get("store")
    if store is None:
        store = create_store()
        session_state["store"] = store
    if mode == MODE_OFFLINE_DEMO:
        raw_llm, adzuna_client, run_settings = _build_runtime_for_mode("fixture", settings)
        proxy = ObservabilityLLMProxy(raw_llm, settings=run_settings)
        disabled_jsearch = JSearchClient(
            api_key=None,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(503, text="Offline demo disables live JSearch.")
            ),
        )
        compiled = build_graph(
            settings=run_settings,
            checkpointer=checkpointer,
            store=store,
            llm=proxy,
            adzuna_client=adzuna_client,
            jsearch_client=disabled_jsearch,
            stop_after_retrieval=False,
            parallel_batch_analysis=run_settings.parallel_batch_analysis,
            allow_live_execution=False,
            fixture_mode=True,
        )
        compiled_map[mode] = compiled
        proxies[mode] = proxy
        cached_flags[mode] = graph_sig
        return compiled, proxy

    if mode == MODE_LIVE_RESEARCH:
        if not allow_live_execution:
            raise PermissionError("Live execution requires explicit backend authorization.")
        _, adzuna_client, run_settings = _build_runtime_for_mode("live", settings)
        raw_llm = build_chat_model(run_settings)
        proxy = ObservabilityLLMProxy(raw_llm, settings=run_settings)
        compiled = build_graph(
            settings=run_settings,
            checkpointer=checkpointer,
            store=store,
            llm=proxy,
            adzuna_client=adzuna_client,
            stop_after_retrieval=False,
            parallel_batch_analysis=run_settings.parallel_batch_analysis,
            allow_live_execution=True,
            fixture_mode=False,
            usage_tracker=usage_tracker,
        )
        return compiled, proxy

    raise ValueError(f"Unsupported execution mode: {mode}")


def _format_node_detail(node_name: str, val: Any) -> str | None:
    if not isinstance(val, dict):
        return None
    if node_name == "approve_search_plan":
        pstat = val.get("plan_approval_status")
        if pstat == "approved":
            return "Search plan approved for execution"
        if pstat == "cancelled":
            return "Search plan cancelled before API calls"
        if pstat == "needs_revision":
            return "Search plan edit rejected; awaiting updated parameters"
        return None
    if node_name == "execute_search":
        n_raw = len(val.get("retrieved_postings") or [])
        used = int(val.get("http_requests_used") or 0)
        return f"Search complete: {n_raw} raw posting(s) retrieved (HTTP used: {used})"
    if node_name == "filter_and_dedupe":
        stats = val.get("filter_stats")
        if stats is not None:
            return (
                f"Filtered to {getattr(stats, 'relevant_count', 0)} relevant posting(s) "
                f"({getattr(stats, 'duplicate_count', 0)} dupes removed)"
            )
    if node_name == "analyze_batches":
        ba = val.get("batch_analysis")
        if ba is not None:
            n_ok = len(getattr(ba, "analyzed_posting_ids", []) or [])
            tot = getattr(ba, "total_postings", 0)
            return f"Analyzed {n_ok}/{tot} posting(s) across extraction batches"
    if node_name == "analyze_batch_worker":
        results = val.get("batch_worker_results") or []
        if results:
            wr = results[-1]
            b_idx = int(getattr(wr, "batch_index", 0)) + 1
            b_ok = len(getattr(wr, "analyzed_posting_ids", []) or [])
            summary = getattr(wr, "summary", None)
            b_tot = int(
                getattr(summary, "posting_count", 0)
                or len(getattr(summary, "posting_ids", []) or [])
            )
            return f"Batch {b_idx} analyzed ({b_ok}/{b_tot} posting(s))"
    if node_name == "write_brief":
        brief = val.get("final_brief")
        if brief is not None and getattr(brief, "run_notes", None) is not None:
            return f"Market brief validated ({brief.run_notes.report_generation_mode})"
    return None


def _handle_stream_chunk(
    chunk: Any,
    *,
    seen_labels: set[str],
    interrupts: list[Any],
    emit: Callable[[str], None],
) -> None:
    if not isinstance(chunk, dict):
        return
    for node_name, val in chunk.items():
        if node_name == "__interrupt__":
            if isinstance(val, (list, tuple)):
                interrupts.extend(val)
            else:
                interrupts.append(val)
        else:
            if node_name in NODE_PROGRESS_LABELS:
                label = NODE_PROGRESS_LABELS[node_name]
                if label not in seen_labels:
                    seen_labels.add(label)
                    emit(label)
            detail = _format_node_detail(node_name, val)
            if detail:
                emit(detail)


def _run_graph_with_progress(
    graph: Any,
    payload: Any,
    config: dict[str, Any],
    *,
    proxy: ObservabilityLLMProxy | None = None,
    on_progress: Callable[[str], None] | None = None,
    close_live_clients: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Execute graph via real node update streaming and live LLM/tool event callbacks."""
    recorded_events: list[str] = []
    events_lock = threading.Lock()
    event_queue: queue.SimpleQueue[object] | None = (
        queue.SimpleQueue() if on_progress is not None else None
    )

    def _emit(msg: str) -> None:
        if msg:
            with events_lock:
                recorded_events.append(msg)
            if event_queue is not None:
                event_queue.put(msg)

    if proxy is not None:
        proxy.set_event_callback(_emit)

    if hasattr(graph, "astream") and hasattr(graph, "aget_state"):
        async def _run_async() -> dict[str, Any]:
            try:
                interrupts: list[Any] = []
                seen_labels: set[str] = set()
                async for chunk in graph.astream(
                    payload, config=config, stream_mode="updates"
                ):
                    _handle_stream_chunk(
                        chunk,
                        seen_labels=seen_labels,
                        interrupts=interrupts,
                        emit=_emit,
                    )
                snapshot = await graph.aget_state(config)
                state_out = dict(getattr(snapshot, "values", None) or {})
                if interrupts:
                    state_out["__interrupt__"] = interrupts
                return state_out
            finally:
                if proxy is not None:
                    proxy.set_event_callback(None)
                if close_live_clients and proxy is not None:
                    await close_llm_async_clients(getattr(proxy, "_inner", proxy))

        if event_queue is None:
            return run_coro_sync(_run_async), recorded_events

        done_sentinel = object()
        result_box: list[dict[str, Any]] = []
        error_box: list[BaseException] = []

        def _worker() -> None:
            try:
                result_box.append(run_coro_sync(_run_async))
            except BaseException as exc:  # pragma: no cover - surfaced to caller thread
                error_box.append(exc)
            finally:
                event_queue.put(done_sentinel)

        worker = threading.Thread(target=_worker, name="talentscout-async-runner", daemon=True)
        worker.start()
        try:
            while True:
                try:
                    ev = event_queue.get(timeout=0.005)
                except queue.Empty:
                    if not worker.is_alive() and event_queue.empty():
                        break
                    continue
                if ev is done_sentinel:
                    break
                if on_progress is not None:
                    on_progress(str(ev))
        finally:
            worker.join()

        if error_box:
            raise error_box[0]
        return result_box[0], recorded_events

    try:
        if hasattr(graph, "stream") and hasattr(graph, "get_state"):
            interrupts: list[Any] = []
            seen_labels: set[str] = set()
            for chunk in graph.stream(payload, config=config, stream_mode="updates"):
                _handle_stream_chunk(
                    chunk,
                    seen_labels=seen_labels,
                    interrupts=interrupts,
                    emit=_emit,
                )
                if event_queue is not None and on_progress is not None:
                    while not event_queue.empty():
                        on_progress(str(event_queue.get_nowait()))
            snapshot = graph.get_state(config)
            state_out = dict(getattr(snapshot, "values", None) or {})
            if interrupts:
                state_out["__interrupt__"] = interrupts
            return state_out, recorded_events
        state_out = graph.invoke(payload, config=config)
        if event_queue is not None and on_progress is not None:
            while not event_queue.empty():
                on_progress(str(event_queue.get_nowait()))
        return state_out, recorded_events
    finally:
        if proxy is not None:
            proxy.set_event_callback(None)


def _merge_token_usage(
    previous: dict[str, Any],
    new_cb_usage: dict[str, Any],
    new_tool_records: list[dict[str, Any]],
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    prev_cb = dict(previous.get("callback_usage_metadata") or {})
    for model_name, stats in (new_cb_usage or {}).items():
        if not isinstance(stats, dict):
            continue
        cur = dict(prev_cb.get(model_name) or {})
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            if isinstance(stats.get(k), int):
                cur[k] = int(cur.get(k) or 0) + int(stats[k])
        prev_cb[model_name] = cur
    if prev_cb:
        merged["callback_usage_metadata"] = prev_cb

    combined_tools = list(previous.get("tool_call_usage_metadata") or []) + list(new_tool_records)
    if combined_tools:
        merged["tool_call_usage_metadata"] = combined_tools
    return merged


def _apply_graph_output(
    session_state: MutableMapping[str, Any],
    *,
    state_out: dict[str, Any],
    elapsed_seconds: float,
    proxy: ObservabilityLLMProxy | None,
    usage_cb: UsageMetadataCallbackHandler,
    is_simulated: bool,
    settings: Settings,
    stream_events: list[str] | None = None,
) -> None:
    interrupts = state_out.get("__interrupt__")
    prev_tel: SessionTelemetry | None = session_state.get("latest_telemetry")
    prev_dur = prev_tel.duration_seconds if (prev_tel and prev_tel.duration_seconds) else 0.0
    prev_total = prev_tel.llm_calls_total if prev_tel else 0
    prev_struct = prev_tel.structured_calls if prev_tel else 0
    prev_tool = prev_tel.tool_calls if prev_tel else 0
    prev_usage = prev_tel.token_usage if prev_tel else {}

    token_data = _merge_token_usage(
        prev_usage,
        dict(usage_cb.usage_metadata) if usage_cb.usage_metadata else {},
        list(proxy.tool_usage_records) if proxy is not None else [],
    )
    telemetry = SessionTelemetry(
        duration_seconds=round(prev_dur + elapsed_seconds, 2),
        llm_calls_total=prev_total + (proxy.total_calls if proxy else 0),
        structured_calls=prev_struct + (proxy.structured_calls if proxy else 0),
        tool_calls=prev_tool + (proxy.tool_calls if proxy else 0),
        token_usage=token_data,
        is_simulated_llm=is_simulated,
        is_saved_sample=False,
    )
    session_state["latest_telemetry"] = telemetry
    session_state["latest_state"] = state_out
    session_state["latest_saved_notes"] = None
    messages: list[dict[str, Any]] = list(session_state.get("chat_messages") or [])

    if interrupts:
        first = getattr(interrupts[0], "value", interrupts[0])
        payload = (
            first
            if isinstance(first, dict)
            else {"clarification_round": 1, "questions": [str(first)]}
        )
        session_state["pending_interrupt"] = payload
        session_state["latest_brief"] = None
        session_state["latest_result"] = None
        if payload.get("interrupt_type") == "search_plan_approval":
            val_err = payload.get("validation_error")
            session_state["execution_status"] = "awaiting_plan_approval"
            session_state["error_message"] = str(val_err) if val_err else None
            messages.append(
                {
                    "role": "assistant",
                    "kind": "plan_approval",
                    "round": payload.get("round_index", 1),
                    "search_plan": dict(payload.get("search_plan") or {}),
                    "budget_summary": dict(payload.get("budget_summary") or {}),
                    "validation_error": val_err,
                }
            )
            session_state["chat_messages"] = messages
            return
        session_state["execution_status"] = "awaiting_clarification"
        session_state["error_message"] = None
        messages.append(
            {
                "role": "assistant",
                "kind": "clarification",
                "round": payload.get("clarification_round", 1),
                "questions": list(payload.get("questions") or []),
            }
        )
        session_state["chat_messages"] = messages
        return

    session_state["pending_interrupt"] = None
    if state_out.get("preference_action_note"):
        session_state["_sync_pref_widgets_flag"] = True
    brief: MarketBrief | None = state_out.get("final_brief")
    result: RetrievalResult | None = state_out.get("retrieval_result")
    session_state["latest_brief"] = brief
    session_state["latest_result"] = result

    if brief is not None:
        session_state["execution_status"] = "completed"
        session_state["live_approval_nonce"] = int(session_state.get("live_approval_nonce") or 0) + 1
        _clear_live_auth(session_state)
        errors = list(state_out.get("errors") or [])
        session_state["error_message"] = (
            redact_secrets("; ".join(errors), settings) if errors else None
        )
        messages.append(
            {
                "role": "assistant",
                "kind": "report",
                "thread_id": str(session_state.get("active_thread_id") or ""),
                "brief": brief,
                "state": state_out,
                "telemetry": telemetry,
                "stream_events": list(stream_events or []),
                "is_saved_sample": False,
                "saved_timestamp": None,
                "saved_notes": None,
            }
        )
        session_state["chat_messages"] = messages
        return

    if result is not None and result.status in {"incomplete_request", "provider_error", "cancelled"}:
        session_state["execution_status"] = result.status
        session_state["live_approval_nonce"] = int(session_state.get("live_approval_nonce") or 0) + 1
        _clear_live_auth(session_state)
        msg = "; ".join(result.errors) if result.errors else "; ".join(result.run_notes)
        redacted = redact_secrets(
            msg or f"Workflow stopped with status={result.status}.",
            settings,
        )
        session_state["error_message"] = redacted
        messages.append(
            {
                "role": "assistant",
                "kind": "notice",
                "status": result.status,
                "content": redacted,
                "state": state_out,
                "telemetry": telemetry,
                "stream_events": list(stream_events or []),
            }
        )
        session_state["chat_messages"] = messages
        return

    session_state["execution_status"] = "provider_error"
    _clear_live_auth(session_state)
    err = "Workflow ended without a market brief or retrieval result."
    session_state["error_message"] = err
    messages.append(
        {
            "role": "assistant",
            "kind": "notice",
            "status": "provider_error",
            "content": err,
            "state": state_out,
            "telemetry": telemetry,
        }
    )
    session_state["chat_messages"] = messages


def execute_research_action(
    session_state: MutableMapping[str, Any],
    *,
    mode: str,
    raw_request: str,
    requested_seniority: str | None = None,
    confirm_live: bool = False,
    graph_factory: Callable[..., Any] | None = None,
    settings: Settings | None = None,
    on_progress: Callable[[str], None] | None = None,
    usage_tracker: SharedLiveUsageTracker | None = None,
) -> dict[str, Any]:
    """Start a new hiring research workflow on a fresh thread ID (never on reruns)."""
    clean_req = (raw_request or "").strip()
    prior_mode = session_state.get("active_mode")
    session_state["active_mode"] = mode
    if not clean_req:
        session_state["execution_status"] = "blocked"
        session_state["error_message"] = "Enter a hiring request (for example: 'Data Analyst, Bangalore')."
        return {}

    runtime_settings = settings or session_state.get("settings_snapshot") or load_settings()
    tracker = usage_tracker or get_shared_live_usage_tracker()

    live_authorized = False
    if mode == MODE_LIVE_RESEARCH:
        ok, err_msg = authorize_live_execution(
            runtime_settings,
            confirm_live=confirm_live,
            usage_tracker=tracker,
        )
        if not ok:
            session_state["pending_interrupt"] = None
            session_state["latest_brief"] = None
            session_state["latest_result"] = None
            _clear_live_auth(session_state)
            session_state["execution_status"] = "blocked"
            session_state["error_message"] = redact_secrets(
                err_msg or "Live research blocked.", runtime_settings
            )
            return {}
        live_authorized = True

    new_tid = start_new_research_thread(
        session_state,
        clear_chat=(prior_mode == MODE_SAVED_LIVE),
    )
    if live_authorized and runtime_settings.is_shared_live_cap_enabled():
        ok_slot, slot_err, _ = tracker.acquire_run_slot(runtime_settings, thread_id=new_tid)
        if not ok_slot:
            _clear_live_auth(session_state)
            session_state["execution_status"] = "blocked"
            session_state["error_message"] = redact_secrets(
                slot_err or "Shared server-wide live research limit reached.", runtime_settings
            )
            return {}
    if live_authorized:
        session_state["_live_thread_authorized"] = True
    msgs = list(session_state.get("chat_messages") or [])
    msgs.append({"role": "user", "kind": "text", "content": clean_req})
    session_state["chat_messages"] = msgs
    is_fixture = mode == MODE_OFFLINE_DEMO

    try:
        graph, proxy = _get_or_compile_graph(
            session_state,
            mode=mode,
            settings=runtime_settings,
            graph_factory=graph_factory,
            allow_live_execution=live_authorized,
            usage_tracker=tracker,
        )
        if proxy is not None:
            proxy.reset()
        usage_cb = UsageMetadataCallbackHandler()
        t0 = time.perf_counter()
        user_id = str(session_state.get("user_id") or _new_user_id())
        session_state["user_id"] = user_id
        memory_enabled = bool(session_state.get("memory_enabled", True))
        state_out, stream_events = _run_graph_with_progress(
            graph,
            {
                "raw_request": clean_req,
                "requested_seniority": normalize_requested_seniority(requested_seniority),
                "user_id": user_id,
                "memory_enabled": memory_enabled,
                "is_synthetic_fixture": is_fixture,
            },
            {
                "configurable": {"thread_id": new_tid, "user_id": user_id},
                "callbacks": [usage_cb],
                "max_concurrency": runtime_settings.max_analysis_concurrency,
            },
            proxy=proxy,
            on_progress=on_progress,
            close_live_clients=(mode == MODE_LIVE_RESEARCH),
        )
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        err = redact_secrets(f"Research run failed: {exc}", runtime_settings)
        session_state["execution_status"] = "provider_error"
        session_state["error_message"] = err
        msgs = list(session_state.get("chat_messages") or [])
        msgs.append({"role": "assistant", "kind": "notice", "status": "provider_error", "content": err})
        session_state["chat_messages"] = msgs
        return {}

    _apply_graph_output(
        session_state,
        state_out=state_out,
        elapsed_seconds=elapsed,
        proxy=proxy,
        usage_cb=usage_cb,
        is_simulated=is_fixture,
        settings=runtime_settings,
        stream_events=stream_events,
    )
    return state_out


def cancel_clarification_action(session_state: MutableMapping[str, Any]) -> None:
    """Exit an active clarification prompt cleanly while preserving chat history."""
    session_state["pending_interrupt"] = None
    session_state["execution_status"] = "idle"
    session_state["error_message"] = None
    _clear_live_auth(session_state)


def _resume_thread_action(
    session_state: MutableMapping[str, Any],
    *,
    resume_payload: Any,
    user_chat_text: str,
    error_prefix: str,
    graph_factory: Callable[..., Any] | None = None,
    settings: Settings | None = None,
    on_progress: Callable[[str], None] | None = None,
    usage_tracker: SharedLiveUsageTracker | None = None,
) -> dict[str, Any]:
    mode = str(session_state.get("active_mode") or MODE_OFFLINE_DEMO)
    tid = str(session_state["active_thread_id"])
    runtime_settings = settings or session_state.get("settings_snapshot") or load_settings()
    tracker = usage_tracker or get_shared_live_usage_tracker()
    is_fixture = mode == MODE_OFFLINE_DEMO

    live_authorized = False
    if mode == MODE_LIVE_RESEARCH:
        if runtime_settings.hosted_deployment and not bool(
            session_state.get("_live_thread_authorized", False)
        ):
            session_state["execution_status"] = "blocked"
            session_state["error_message"] = (
                "Hosted live research session is not authorized; use Offline demo or Saved reports."
            )
            return {}
        ok, err_msg = authorize_live_execution(
            runtime_settings,
            confirm_live=True,
            thread_id=tid,
            usage_tracker=tracker,
        )
        if not ok:
            session_state["execution_status"] = "blocked"
            session_state["error_message"] = redact_secrets(
                err_msg or "Live research blocked.", runtime_settings
            )
            return {}
        live_authorized = True

    msgs = list(session_state.get("chat_messages") or [])
    msgs.append({"role": "user", "kind": "text", "content": user_chat_text})
    session_state["chat_messages"] = msgs
    session_state["error_message"] = None

    try:
        graph, proxy = _get_or_compile_graph(
            session_state,
            mode=mode,
            settings=runtime_settings,
            graph_factory=graph_factory,
            allow_live_execution=live_authorized,
            usage_tracker=tracker,
        )
        if proxy is not None:
            proxy.reset()
        usage_cb = UsageMetadataCallbackHandler()
        t0 = time.perf_counter()
        user_id = str(session_state.get("user_id") or _new_user_id())
        session_state["user_id"] = user_id
        state_out, stream_events = _run_graph_with_progress(
            graph,
            Command(resume=resume_payload),
            {
                "configurable": {"thread_id": tid, "user_id": user_id},
                "callbacks": [usage_cb],
                "max_concurrency": runtime_settings.max_analysis_concurrency,
            },
            proxy=proxy,
            on_progress=on_progress,
            close_live_clients=(mode == MODE_LIVE_RESEARCH),
        )
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        err = redact_secrets(f"{error_prefix}: {exc}", runtime_settings)
        session_state["execution_status"] = "provider_error"
        session_state["error_message"] = err
        msgs = list(session_state.get("chat_messages") or [])
        msgs.append({"role": "assistant", "kind": "notice", "status": "provider_error", "content": err})
        session_state["chat_messages"] = msgs
        return {}

    _apply_graph_output(
        session_state,
        state_out=state_out,
        elapsed_seconds=elapsed,
        proxy=proxy,
        usage_cb=usage_cb,
        is_simulated=is_fixture,
        settings=runtime_settings,
        stream_events=stream_events,
    )
    return state_out


def submit_clarification_action(
    session_state: MutableMapping[str, Any],
    *,
    answer: str,
    graph_factory: Callable[..., Any] | None = None,
    settings: Settings | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Resume the currently interrupted workflow thread with user clarification text."""
    clean_answer = (answer or "").strip()
    if not clean_answer:
        session_state["error_message"] = "Please enter an answer to clarify the role or location."
        return {}
    return _resume_thread_action(
        session_state,
        resume_payload=clean_answer,
        user_chat_text=clean_answer,
        error_prefix="Clarification resume failed",
        graph_factory=graph_factory,
        settings=settings,
        on_progress=on_progress,
    )


def submit_plan_approval_action(
    session_state: MutableMapping[str, Any],
    *,
    decision: str,
    edits: dict[str, Any] | None = None,
    graph_factory: Callable[..., Any] | None = None,
    settings: Settings | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Resume the interrupted workflow thread with search plan approval, edits, or cancellation."""
    action = (decision or "").strip().lower()
    if action == "approve":
        payload: dict[str, Any] = {"action": "approve"}
        user_txt = "Approved search plan."
    elif action == "cancel":
        payload = {"action": "cancel"}
        user_txt = "Cancelled search plan."
    elif action == "edit":
        payload = {"action": "edit", "edits": dict(edits or {})}
        user_txt = f"Edited search plan: {json.dumps(edits or {})}"
    else:
        session_state["error_message"] = f"Unsupported plan approval action: {decision!r}."
        return {}
    return _resume_thread_action(
        session_state,
        resume_payload=payload,
        user_chat_text=user_txt,
        error_prefix="Search plan approval resume failed",
        graph_factory=graph_factory,
        settings=settings,
        on_progress=on_progress,
    )


def compute_node_trace(
    executed_nodes: list[str],
    execution_status: str,
) -> list[dict[str, str]]:
    """Build honest node-by-node execution trace separating Executed, Skipped, and Pending."""
    counts: dict[str, int] = {}
    for name in executed_nodes:
        counts[name] = counts.get(name, 0) + 1

    ordered_nodes = list(CANONICAL_GRAPH_NODES)
    if counts.get("approve_search_plan", 0) > 0 or execution_status == "awaiting_plan_approval":
        idx_plan = ordered_nodes.index("plan_search")
        ordered_nodes.insert(idx_plan + 1, "approve_search_plan")

    rows: list[dict[str, str]] = []
    for node in ordered_nodes:
        if node == "analyze_batches":
            run_count = counts.get("analyze_batches", 0) + counts.get(
                "analyze_batch_worker", 0
            )
        else:
            run_count = counts.get(node, 0)
        if (
            (execution_status == "awaiting_clarification" and node == "human_clarify")
            or (execution_status == "awaiting_plan_approval" and node == "approve_search_plan")
        ):
            rows.append(
                {
                    "node": node,
                    "status": "Interrupted / Waiting",
                    "runs": str(run_count),
                }
            )
            continue
        if run_count > 0:
            rows.append(
                {
                    "node": node,
                    "status": "Executed",
                    "runs": str(run_count),
                }
            )
            continue
        if execution_status in {"awaiting_clarification", "awaiting_plan_approval", "idle"}:
            rows.append({"node": node, "status": "Pending", "runs": "0"})
        else:
            rows.append({"node": node, "status": "Skipped", "runs": "0"})
    return rows


def format_optional_money(value: float | None, currency: str | None) -> str:
    """Format monetary metrics honestly: None prints 'N/A' and 0 prints 'CUR 0'."""
    if value is None:
        return "N/A"
    cur = (currency or "").strip()
    prefix = f"{cur} " if cur else ""
    return f"{prefix}{value:,.0f}"


def get_export_payloads(
    brief: MarketBrief,
    *,
    redact_with_settings: Settings | None = None,
) -> tuple[str, str]:
    """Render consistent JSON and Markdown downloads from the single validated MarketBrief."""
    json_str = render_market_brief_json(brief)
    md_str = render_market_brief_markdown(brief)
    if redact_with_settings is not None:
        json_str = redact_secrets(json_str, redact_with_settings)
        md_str = redact_secrets(md_str, redact_with_settings)
    return json_str, md_str
