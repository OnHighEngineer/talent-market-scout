"""LangGraph StateGraph assembly for TalentScout."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from talent_scout.config import (
    Settings,
    SharedLiveUsageTracker,
    authorize_live_execution,
    get_shared_live_usage_tracker,
    redact_secrets,
)
from talent_scout.llm import build_chat_model
from talent_scout.nodes.aggregate import aggregate_metrics
from talent_scout.nodes.analyze import analyze_batch_worker, analyze_batches
from talent_scout.nodes.brief import write_brief
from talent_scout.nodes.filtering import filter_and_dedupe, route_after_filter
from talent_scout.nodes.intake import human_clarify, intake_and_assess, route_after_intake
from talent_scout.nodes.search import (
    approve_search_plan,
    execute_search,
    plan_search,
    route_after_plan,
    route_after_plan_approval,
)
from talent_scout.schemas import (
    BatchAnalysisSummary,
    BatchExecutionSummary,
    BatchExtractionResult,
    BatchWorkerResult,
    BriefDraft,
    BriefRecommendations,
    BriefRunNotes,
    CompensationMetrics,
    ComputedMetrics,
    DemandMetrics,
    EmployerCount,
    ExtractedSkill,
    FilterStats,
    HiringRequest,
    IntakeAssessment,
    JobPosting,
    MarketBrief,
    MarketInsight,
    PostingExtraction,
    RetrievalResult,
    SearchAttemptRecord,
    SearchPlan,
    SearchPlanEdits,
    SeniorityBucketCount,
    SeniorityMetrics,
    SkillMetric,
    SkillMetrics,
    UserPreferences,
)
from talent_scout.state import ScoutState
from talent_scout.tools.adzuna import AdzunaClient
from talent_scout.tools.jsearch import JSearchClient

_ALLOWED_MSGPACK_MODULES = [
    ("talent_scout.schemas", cls.__name__)
    for cls in (
        UserPreferences,
        HiringRequest,
        IntakeAssessment,
        SearchPlan,
        SearchPlanEdits,
        JobPosting,
        SearchAttemptRecord,
        FilterStats,
        RetrievalResult,
        ExtractedSkill,
        PostingExtraction,
        BatchExtractionResult,
        BatchExecutionSummary,
        BatchWorkerResult,
        BatchAnalysisSummary,
        EmployerCount,
        DemandMetrics,
        CompensationMetrics,
        SeniorityBucketCount,
        SeniorityMetrics,
        SkillMetric,
        SkillMetrics,
        ComputedMetrics,
        MarketInsight,
        BriefRecommendations,
        BriefRunNotes,
        BriefDraft,
        MarketBrief,
    )
]


def create_checkpointer() -> InMemorySaver:
    """Create an InMemorySaver permitting safe msgpack serialization of schema artifacts."""
    return InMemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    )


def create_store() -> InMemoryStore:
    """Create a session-scoped LangGraph InMemoryStore for cross-thread user preferences."""
    return InMemoryStore()


_T = TypeVar("_T")


def run_coro_sync(coro_factory: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
    """Execute an async coroutine safely from sync code (Streamlit/CLI) without nested loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    def _thread_runner() -> _T:
        return asyncio.run(coro_factory())

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_thread_runner).result()


async def close_llm_async_clients(llm: Any) -> None:
    """Close loop-bound Gemini async HTTP/gRPC transports on their owning event loop."""
    if llm is None:
        return
    visited: set[int] = set()
    queue: list[Any] = [llm]
    while queue:
        obj = queue.pop(0)
        if obj is None or id(obj) in visited:
            continue
        visited.add(id(obj))
        inner = getattr(obj, "_inner", None)
        if inner is not None:
            queue.append(inner)
        aclose_fn = getattr(obj, "aclose", None)
        if callable(aclose_fn):
            try:
                await aclose_fn()
                continue
            except Exception:
                pass
        cleanup_fn = getattr(obj, "_ensure_client_cleanup", None)
        if callable(cleanup_fn):
            try:
                cleanup = cleanup_fn()
                if cleanup is not None and callable(getattr(cleanup, "aclose", None)):
                    await cleanup.aclose()
            except Exception:
                pass


class _HostedBlockedClient:
    """Sentinel runtime client refusing model calls when hosted live execution is locked."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def with_structured_output(self, *_: Any, **__: Any) -> Any:
        raise PermissionError(self._reason)

    def bind_tools(self, *_: Any, **__: Any) -> Any:
        raise PermissionError(self._reason)


def build_graph(
    *,
    settings: Settings,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    llm: Any | None = None,
    adzuna_client: AdzunaClient | None = None,
    jsearch_client: JSearchClient | None = None,
    stop_after_retrieval: bool = False,
    parallel_batch_analysis: bool = False,
    allow_live_execution: bool | None = None,
    fixture_mode: bool = False,
    usage_tracker: SharedLiveUsageTracker | None = None,
):
    """Compile the eight-node TalentScout StateGraph (or 5-node retrieval slice when requested)."""
    active_tracker = usage_tracker or get_shared_live_usage_tracker()
    enforce_shared_cap = bool(
        settings.is_shared_live_cap_enabled()
        and not fixture_mode
        and (settings.hosted_deployment or allow_live_execution is True or llm is None)
    )
    hosted_block_reason: str | None = None
    if settings.hosted_deployment and not fixture_mode:
        ok_live, reason_live = authorize_live_execution(
            settings,
            confirm_live=bool(allow_live_execution),
            usage_tracker=active_tracker,
            check_shared_cap=False,
        )
        if not ok_live:
            hosted_block_reason = redact_secrets(
                reason_live or "Hosted live research is locked.", settings
            )
            if allow_live_execution is True:
                raise PermissionError(hosted_block_reason)

    runtime_llm = (
        llm
        if llm is not None
        else (
            _HostedBlockedClient(hosted_block_reason)
            if hosted_block_reason is not None
            else build_chat_model(settings)
        )
    )
    runtime_adzuna = (
        adzuna_client
        if adzuna_client is not None
        else (
            AdzunaClient(
                app_id=None,
                app_key=None,
                max_http_attempts=1,
                redact_settings=settings,
            )
            if hosted_block_reason is not None
            else AdzunaClient(
                app_id=settings.adzuna_app_id.get_secret_value() if settings.adzuna_app_id else None,
                app_key=settings.adzuna_app_key.get_secret_value() if settings.adzuna_app_key else None,
                max_http_attempts=settings.max_http_attempts,
                redact_settings=settings,
            )
        )
    )
    runtime_jsearch = (
        jsearch_client
        if jsearch_client is not None
        else (
            JSearchClient(
                api_key=settings.jsearch_api_key.get_secret_value(),
                max_http_attempts=settings.max_http_attempts,
                redact_settings=settings,
            )
            if (settings.jsearch_api_key is not None and hosted_block_reason is None)
            else None
        )
    )
    runtime_checkpointer = checkpointer if checkpointer is not None else create_checkpointer()
    runtime_store = store if store is not None else create_store()

    def _hosted_block_state(
        node_name: str,
        state: ScoutState,
        reason: str,
        *,
        stop_reason: str = "hosted_live_disabled",
    ) -> dict[str, Any]:
        clean_reason = redact_secrets(reason, settings)
        result_obj = RetrievalResult(
            status="provider_error",
            parsed_request=state.get("parsed_request"),
            clarification_history=list(state.get("clarification_history") or []),
            filter_stats=FilterStats(),
            stop_reason=stop_reason,
            run_notes=[clean_reason],
            errors=[clean_reason],
        )
        return {
            "request_status": "incomplete_request",
            "stop_reason": stop_reason,
            "retrieval_result": result_obj,
            "provider_failure_fatal": True,
            "retrieved_postings": [],
            "errors": [clean_reason],
            "run_notes": [clean_reason],
            "executed_nodes": [node_name],
        }

    def _intake_node(
        state: ScoutState,
        config=None,
        store=None,
    ) -> dict[str, Any]:
        if hosted_block_reason is not None:
            return _hosted_block_state("intake_and_assess", state, hosted_block_reason)
        if enforce_shared_cap:
            raw_tid = ((config or {}).get("configurable") or {}).get("thread_id")
            effective_tid = str(raw_tid).strip() if raw_tid else f"ephemeral-{uuid.uuid4().hex}"
            ok_cap, cap_reason, _ = active_tracker.acquire_run_slot(
                settings, thread_id=effective_tid
            )
            if not ok_cap:
                return _hosted_block_state(
                    "intake_and_assess",
                    state,
                    cap_reason or "Shared server-wide live research limit reached.",
                    stop_reason="server_usage_cap_exhausted",
                )
        return intake_and_assess(
            state, llm=runtime_llm, settings=settings, config=config, store=store
        )

    def _plan_node(state: ScoutState) -> dict[str, Any]:
        if hosted_block_reason is not None:
            return _hosted_block_state("plan_search", state, hosted_block_reason)
        return plan_search(state, llm=runtime_llm, settings=settings)

    builder = StateGraph(ScoutState)
    builder.add_node("intake_and_assess", _intake_node)
    builder.add_node("human_clarify", human_clarify)
    builder.add_node("plan_search", _plan_node)
    builder.add_node(
        "approve_search_plan",
        lambda state: approve_search_plan(state, settings=settings),
    )
    builder.add_node(
        "execute_search",
        lambda state: execute_search(
            state,
            llm=runtime_llm,
            settings=settings,
            adzuna_client=runtime_adzuna,
            jsearch_client=runtime_jsearch,
            allow_live_execution=(hosted_block_reason is None and bool(allow_live_execution)),
            fixture_mode=fixture_mode,
            usage_tracker=active_tracker,
        ),
    )
    builder.add_node(
        "filter_and_dedupe",
        lambda state: filter_and_dedupe(state, settings=settings),
    )

    builder.add_edge(START, "intake_and_assess")
    builder.add_conditional_edges(
        "intake_and_assess",
        route_after_intake,
        {
            "human_clarify": "human_clarify",
            "plan_search": "plan_search",
            END: END,
        },
    )
    builder.add_edge("human_clarify", "intake_and_assess")
    builder.add_conditional_edges(
        "plan_search",
        lambda state: route_after_plan(state, settings=settings),
        {
            "approve_search_plan": "approve_search_plan",
            "execute_search": "execute_search",
        },
    )
    builder.add_conditional_edges(
        "approve_search_plan",
        route_after_plan_approval,
        {
            "approve_search_plan": "approve_search_plan",
            "execute_search": "execute_search",
            END: END,
        },
    )
    builder.add_edge("execute_search", "filter_and_dedupe")

    if stop_after_retrieval:
        builder.add_conditional_edges(
            "filter_and_dedupe",
            lambda state: route_after_filter(state, settings=settings, terminal_node=END),
            {
                "plan_search": "plan_search",
                END: END,
            },
        )
    else:
        builder.add_node(
            "analyze_batches",
            lambda state: analyze_batches(state, llm=runtime_llm, settings=settings),
        )

        async def _batch_worker_node(state: ScoutState) -> dict[str, Any]:
            return await analyze_batch_worker(state, llm=runtime_llm, settings=settings)

        builder.add_node("analyze_batch_worker", _batch_worker_node)
        builder.add_node(
            "aggregate_metrics",
            lambda state: aggregate_metrics(state, settings=settings),
        )
        builder.add_node(
            "write_brief",
            lambda state: write_brief(state, llm=runtime_llm, settings=settings),
        )
        builder.add_conditional_edges(
            "filter_and_dedupe",
            lambda state: route_after_filter(
                state,
                settings=settings,
                terminal_node="analyze_batches",
                parallel_batch_analysis=parallel_batch_analysis,
            ),
            ["plan_search", "analyze_batches", "analyze_batch_worker", END],
        )
        builder.add_edge("analyze_batches", "aggregate_metrics")
        builder.add_edge("analyze_batch_worker", "aggregate_metrics")
        builder.add_edge("aggregate_metrics", "write_brief")
        builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=runtime_checkpointer, store=runtime_store)


def build_phase1_graph(
    *,
    settings: Settings,
    checkpointer: BaseCheckpointSaver | None = None,
    llm: Any | None = None,
    adzuna_client: AdzunaClient | None = None,
    jsearch_client: JSearchClient | None = None,
):
    """Compile the 5-node retrieval-only StateGraph slice (preserved for Phase 1 tests)."""
    return build_graph(
        settings=settings,
        checkpointer=checkpointer,
        llm=llm,
        adzuna_client=adzuna_client,
        jsearch_client=jsearch_client,
        stop_after_retrieval=True,
    )
