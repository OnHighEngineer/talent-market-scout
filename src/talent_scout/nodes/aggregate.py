"""Pure Python metrics aggregation node (aggregate_metrics)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from talent_scout.analytics import compute_all_metrics
from talent_scout.config import Settings
from talent_scout.nodes.analyze import merge_batch_worker_results
from talent_scout.schemas import BatchAnalysisSummary, FilterStats
from talent_scout.state import ScoutState


def aggregate_metrics(
    state: ScoutState,
    *,
    settings: Settings | None = None,
    reference_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fan in Send batch results (when parallel) and compute deterministic metrics."""
    postings = list(state.get("relevant_postings") or [])
    parsed = state.get("parsed_request")
    analysis = state.get("batch_analysis")
    worker_results = list(state.get("batch_worker_results") or [])
    if analysis is None and worker_results:
        analysis = merge_batch_worker_results(
            postings,
            worker_results,
            settings=settings,
            execution_mode="parallel_async_send",
        )
    elif analysis is None and not postings:
        analysis = BatchAnalysisSummary(total_postings=0, coverage_rate=0.0)

    attempts = list(state.get("search_attempts") or [])
    filter_stats = state.get("filter_stats") or FilterStats()

    computed = compute_all_metrics(
        relevant_postings=postings,
        parsed_request=parsed,
        batch_analysis=analysis,
        search_attempts=attempts,
        raw_retrieved_count=filter_stats.raw_count,
        filter_stats=filter_stats,
        reference_utc=reference_utc,
    )
    extra_limitations = list(computed.overall_limitations)
    if analysis and analysis.truncated_posting_ids:
        msg = (
            f"{len(analysis.truncated_posting_ids)} oversized posting(s) exceeded MAX_BATCH_INPUT_TOKENS="
            f"{analysis.max_batch_input_tokens} alone and used head+tail prompt excerpts during skill extraction."
        )
        if msg not in extra_limitations:
            extra_limitations.append(msg)
    if analysis and (analysis.context_limit_failures or analysis.rate_limit_failures):
        msg = (
            f"Batch extraction encountered context_limit_failures={analysis.context_limit_failures}, "
            f"rate_limit_failures={analysis.rate_limit_failures}."
        )
        if msg not in extra_limitations:
            extra_limitations.append(msg)
    if extra_limitations != computed.overall_limitations:
        computed = computed.model_copy(update={"overall_limitations": extra_limitations})

    mode_info = (
        f" via {analysis.execution_mode} ({len(analysis.batch_summaries)} batches, "
        f"max_concurrency={analysis.max_observed_concurrency})"
        if analysis is not None
        else ""
    )
    note = (
        f"Aggregated metrics{mode_info}: {computed.demand.unique_relevant_count} relevant postings, "
        f"{computed.compensation.usable_disclosed_count} usable disclosed salaries "
        f"({computed.compensation.confidence} confidence), "
        f"{len(computed.skills.skills)} normalized skills."
    )
    out: dict[str, Any] = {
        "computed_metrics": computed,
        "run_notes": [note],
        "executed_nodes": ["aggregate_metrics"],
    }
    if analysis is not None:
        out["batch_analysis"] = analysis
    return out
