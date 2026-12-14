"""TypedDict graph state schema for the TalentScout StateGraph.

Field read/write ownership across Phase 1 nodes:
- raw_request: Caller input; read by intake_and_assess.
- parsed_request: Written by intake_and_assess; read by plan_search, execute_search, filter_and_dedupe.
- clarification_questions: Written by intake_and_assess; read by human_clarify before interrupt().
- clarification_history: Updated by human_clarify; read by intake_and_assess and retrieval output.
- clarification_count: Incremented by human_clarify; read by intake_and_assess and route_after_intake.
- request_status: Written by intake_and_assess; read by route_after_intake.
- search_plan: Written by plan_search; read by approve_search_plan, execute_search, and filter_and_dedupe.
- require_plan_approval / plan_approval_*: Controls the optional second HITL interrupt before jobs API execution.
- search_retry_count: Incremented by plan_search on broadening; read by filter_and_dedupe and route_after_filter.
- attempted_queries: Updated by execute_search; read by plan_search and execute_search to avoid duplicates.
- search_attempts: Updated by execute_search; read by filter_and_dedupe for RetrievalResult.
- http_requests_used: Updated by execute_search; read by execute_search, filter_and_dedupe, route_after_filter.
- retrieved_postings: Replaced per round by execute_search; consumed by filter_and_dedupe.
- relevant_postings: Accumulated across rounds by filter_and_dedupe; read by route_after_filter and Phase 2.
- seen_posting_keys: Accumulated by filter_and_dedupe across rounds to preserve exact dedupe state.
- filter_stats: Updated cumulatively by filter_and_dedupe; read by route_after_filter.
- provider_failure_fatal: Written by execute_search; read by filter_and_dedupe and route_after_filter.
- stop_reason: Written by intake_and_assess (incomplete) or filter_and_dedupe (terminal).
- executed_nodes: Appended via operator.add reducer by each node.
- run_notes: Appended via operator.add reducer for concise execution notes.
- errors: Appended via operator.add reducer for redacted failure messages.
- retrieval_result: Written by filter_and_dedupe (or incomplete intake) with retrieval counts and stop reason.
- batch_worker_results: Appended via operator.add reducer by parallel Send workers before aggregate_metrics.
- batch_index / worker_*: Scoped Send payload inputs passed to analyze_batch_worker only.
- batch_analysis: Written by analyze_batches or merged by aggregate_metrics from batch_worker_results.
- computed_metrics: Written by aggregate_metrics with deterministic demand, compensation, and skill metrics.
- final_brief: Written by write_brief with the validated MarketBrief object.
- brief_markdown: Written by write_brief from final_brief.
- user_id: Stable session user identity kept separate from thread_id for Store isolation.
- memory_enabled: Whether saved Store preferences apply during intake_and_assess.
- ui_preferences_override: Optional current-run UI selection overrides (seniority/currency/years/work_mode/window).
- remembered_preferences: Snapshot of saved UserPreferences read from InMemoryStore during intake.
- applied_preferences: Provenance map detailing applied saved preferences vs explicit overrides.
- preference_action_note: Explicit remember/save or clear status note from intake.
- is_synthetic_fixture: Optional caller flag marking fixture-mode demonstration runs.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from talent_scout.schemas import (
    BatchAnalysisSummary,
    BatchWorkerResult,
    ComputedMetrics,
    FilterStats,
    HiringRequest,
    JobPosting,
    MarketBrief,
    RetrievalResult,
    SearchAttemptRecord,
    SearchPlan,
    UserPreferences,
)


class ScoutState(TypedDict, total=False):
    """Typed graph state shared across all LangGraph nodes."""

    user_id: str | None
    memory_enabled: bool
    ui_preferences_override: UserPreferences | None
    remembered_preferences: UserPreferences | None
    applied_preferences: dict[str, Any]
    preference_action_note: str | None
    raw_request: str
    requested_seniority: str | None
    parsed_request: HiringRequest | None
    clarification_questions: list[str]
    clarification_history: list[dict[str, str]]
    clarification_count: int
    request_status: Literal[
        "pending",
        "clear",
        "needs_clarification",
        "incomplete_request",
    ]
    search_plan: SearchPlan | None
    require_plan_approval: bool
    plan_approval_status: Literal["pending", "approved", "needs_revision", "cancelled"]
    plan_approval_attempts: int
    plan_validation_error: str | None
    search_retry_count: int
    attempted_queries: list[str]
    search_attempts: list[SearchAttemptRecord]
    http_requests_used: int
    active_provider: Literal["adzuna", "jsearch"]
    providers_used: list[str]
    fallback_triggered: bool
    fallback_trigger_reason: str | None
    provider_switch_pending: bool
    fallback_available: bool
    http_requests_by_provider: dict[str, int]
    jsearch_credits_reserved: int
    jsearch_credits_billed: int
    jsearch_credits_unverified: bool
    jsearch_next_cursor: str | None
    primary_round_failed: bool
    fallback_round_failed: bool
    retrieved_postings: list[JobPosting]
    relevant_postings: list[JobPosting]
    seen_posting_keys: list[str]
    seen_cross_provider_keys: dict[str, str]
    filter_stats: FilterStats
    provider_failure_fatal: bool
    server_http_cap_exhausted: bool
    stop_reason: str
    executed_nodes: Annotated[list[str], operator.add]
    run_notes: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    retrieval_result: RetrievalResult | None
    batch_worker_results: Annotated[list[BatchWorkerResult], operator.add]
    batch_index: int
    worker_postings: list[JobPosting]
    worker_estimated_tokens: int
    worker_oversized_ids: list[str]
    worker_truncated_ids: list[str]
    worker_prompt_snippets: dict[str, str]
    batch_analysis: BatchAnalysisSummary | None
    computed_metrics: ComputedMetrics | None
    final_brief: MarketBrief | None
    brief_markdown: str | None
    is_synthetic_fixture: bool
