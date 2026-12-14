"""Quota-guarded Phase 3 live sample runner for TalentScout.

Executes the actual compiled eight-node StateGraph against live Gemini and Adzuna
APIs with strict per-sample HTTP call enforcement (max 1 outbound Adzuna request per
sample, max 2 across clear + ambiguous). Saves only sanitized market briefs and
run telemetry to samples/ (never raw descriptions or credentials), while printing
a limited posting/extraction preview to stdout for manual evidence auditing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.types import Command

from talent_scout.config import Settings, load_settings, redact_secrets
from talent_scout.graph import build_graph, create_checkpointer
from talent_scout.llm import build_chat_model
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import AdzunaSearchInput, JobPosting, MarketBrief
from talent_scout.tools.adzuna import AdzunaClient, HttpBudgetTracker

_REPO_ROOT = Path(__file__).resolve().parents[1]


class QuotaGuardedAdzunaClient(AdzunaClient):
    """Defense-in-depth Adzuna client refusing >1 outbound request per sample."""

    def __init__(self, *args: Any, max_calls: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._max_calls = max_calls
        self.calls_made = 0

    def search(self, params: AdzunaSearchInput, *, budget: HttpBudgetTracker) -> Any:
        if self.calls_made >= self._max_calls:
            raise RuntimeError(
                f"Hard Phase 3 quota guard blocked extra Adzuna request (limit={self._max_calls})."
            )
        self.calls_made += 1
        return super().search(params, budget=budget)


class _ObservabilityLLMWrapper:
    """Transparent LLM wrapper counting structured and tool-selection invocations."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.total_calls = 0
        self.structured_calls = 0
        self.tool_calls = 0
        self.tool_usage_records: list[dict[str, Any]] = []
        self.call_durations_seconds: list[dict[str, Any]] = []

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        runnable = self._inner.with_structured_output(schema, **kwargs)
        schema_name = getattr(schema, "__name__", str(schema))
        outer = self

        class _StructuredProxy:
            def invoke(self, *args: Any, **kw: Any) -> Any:
                outer.total_calls += 1
                outer.structured_calls += 1
                t0 = time.perf_counter()
                try:
                    return runnable.invoke(*args, **kw)
                finally:
                    outer.call_durations_seconds.append(
                        {
                            "kind": "structured",
                            "schema": schema_name,
                            "seconds": round(time.perf_counter() - t0, 3),
                        }
                    )

        return _StructuredProxy()

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        runnable = self._inner.bind_tools(tools, **kwargs)
        outer = self

        class _ToolProxy:
            def invoke(self, *args: Any, **kw: Any) -> Any:
                outer.total_calls += 1
                outer.tool_calls += 1
                t0 = time.perf_counter()
                try:
                    msg = runnable.invoke(*args, **kw)
                    usage = getattr(msg, "usage_metadata", None)
                    if isinstance(usage, dict):
                        outer.tool_usage_records.append(usage)
                    return msg
                finally:
                    outer.call_durations_seconds.append(
                        {
                            "kind": "bind_tools",
                            "schema": "AIMessage",
                            "seconds": round(time.perf_counter() - t0, 3),
                        }
                    )

        return _ToolProxy()

    def invoke(self, *args: Any, **kw: Any) -> Any:
        self.total_calls += 1
        return self._inner.invoke(*args, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _sample_settings(base: Settings) -> tuple[Settings, dict[str, int]]:
    overrides = {
        "target_postings": 50,
        "max_http_requests_per_run": 1,
        "max_tool_calls_per_round": 1,
        "max_pages_per_tool_call": 1,
        "max_http_attempts": 1,
    }
    return base.model_copy(update=overrides), overrides


def _redact_obj(data: Any, settings: Settings) -> Any:
    if isinstance(data, str):
        return redact_secrets(data, settings)
    if isinstance(data, list):
        return [_redact_obj(item, settings) for item in data]
    if isinstance(data, dict):
        return {str(k): _redact_obj(v, settings) for k, v in data.items()}
    return data


def _build_audit_preview(state: dict[str, Any], max_items: int = 8) -> list[dict[str, Any]]:
    postings: list[JobPosting] = list(state.get("relevant_postings") or [])
    batch_analysis = state.get("batch_analysis")
    extraction_by_id = {}
    if batch_analysis is not None:
        extraction_by_id = {ext.posting_id: ext for ext in batch_analysis.extractions}

    # Pick a representative mix: disclosed non-null salaries, predicted salaries, and general postings.
    disclosed = [
        p
        for p in postings
        if p.salary_prediction_status == "disclosed"
        and (p.salary_min is not None or p.salary_max is not None)
    ]
    predicted = [
        p
        for p in postings
        if p.salary_prediction_status == "predicted"
        and (p.salary_min is not None or p.salary_max is not None)
    ]
    used_ids = {p.posting_id for p in disclosed[:3]} | {p.posting_id for p in predicted[:3]}
    others = [p for p in postings if p.posting_id not in used_ids]
    selected = (disclosed[:3] + predicted[:3] + others)[:max_items]

    preview: list[dict[str, Any]] = []
    for p in selected:
        ext = extraction_by_id.get(p.posting_id)
        preview.append(
            {
                "posting_id": p.posting_id,
                "title": p.title,
                "company": p.company,
                "location_display": p.location_display,
                "country_code": p.country_code,
                "created_at": p.created_at,
                "salary_min": p.salary_min,
                "salary_max": p.salary_max,
                "salary_is_predicted_raw": p.salary_is_predicted_raw,
                "salary_prediction_status": p.salary_prediction_status,
                "salary_currency": p.salary_currency,
                "salary_period": p.salary_period,
                "description_snippet": p.description_snippet,
                "extracted_skills": (
                    [{"skill": s.skill, "evidence_snippet": s.evidence_snippet} for s in ext.skills]
                    if ext is not None
                    else []
                ),
            }
        )
    return preview


def _run_one_sample(
    *,
    sample_key: str,
    raw_request: str,
    clarification_answer: str | None,
    base_settings: Settings,
    out_dir: Path,
) -> tuple[bool, dict[str, Any]]:
    run_settings, overrides = _sample_settings(base_settings)
    real_llm = build_chat_model(run_settings)
    counting_llm = _ObservabilityLLMWrapper(real_llm)
    usage_cb = UsageMetadataCallbackHandler()
    guarded_adzuna = QuotaGuardedAdzunaClient(
        app_id=run_settings.adzuna_app_id.get_secret_value()
        if run_settings.adzuna_app_id
        else None,
        app_key=run_settings.adzuna_app_key.get_secret_value()
        if run_settings.adzuna_app_key
        else None,
        max_http_attempts=run_settings.max_http_attempts,
        redact_settings=run_settings,
        max_calls=1,
    )

    checkpointer = create_checkpointer()
    graph = build_graph(
        settings=run_settings,
        checkpointer=checkpointer,
        llm=counting_llm,
        adzuna_client=guarded_adzuna,
        stop_after_retrieval=False,
    )

    thread_id = f"phase3-{sample_key}-{uuid.uuid4().hex[:8]}"
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [usage_cb],
    }

    override_note = (
        "Phase 3 quota overrides active for this sample: "
        f"TARGET_POSTINGS={overrides['target_postings']}, "
        f"MAX_HTTP_REQUESTS_PER_RUN={overrides['max_http_requests_per_run']}, "
        f"MAX_TOOL_CALLS_PER_ROUND={overrides['max_tool_calls_per_round']}, "
        f"MAX_PAGES_PER_TOOL_CALL={overrides['max_pages_per_tool_call']}, "
        f"MAX_HTTP_ATTEMPTS={overrides['max_http_attempts']}."
    )

    t0 = time.perf_counter()
    interrupt_questions: list[str] = []
    interrupt_payloads: list[Any] = []

    state_out = graph.invoke(
        {
            "raw_request": raw_request,
            "run_notes": [override_note],
        },
        config=config,
    )

    interrupts = state_out.get("__interrupt__")
    if interrupts:
        for item in interrupts:
            val = getattr(item, "value", item)
            interrupt_payloads.append(val)
            if isinstance(val, dict) and isinstance(val.get("questions"), list):
                interrupt_questions.extend(str(q) for q in val["questions"])
        if clarification_answer is None:
            elapsed = round(time.perf_counter() - t0, 2)
            return (
                False,
                {
                    "sample": sample_key,
                    "error": "Unexpected interrupt on clear request.",
                    "interrupt_questions": interrupt_questions,
                    "duration_seconds": elapsed,
                    "adzuna_calls_sent": guarded_adzuna.calls_made,
                },
            )
        state_out = graph.invoke(Command(resume=clarification_answer), config=config)
    elif clarification_answer is not None:
        elapsed = round(time.perf_counter() - t0, 2)
        return (
            False,
            {
                "sample": sample_key,
                "error": "Expected interrupt on ambiguous request, but graph skipped clarification.",
                "duration_seconds": elapsed,
                "adzuna_calls_sent": guarded_adzuna.calls_made,
            },
        )

    duration = round(time.perf_counter() - t0, 2)
    retrieval_result = state_out.get("retrieval_result")
    final_brief: MarketBrief | None = state_out.get("final_brief")
    brief_markdown: str | None = state_out.get("brief_markdown")
    batch_analysis = state_out.get("batch_analysis")
    search_plan = state_out.get("search_plan")
    filter_stats = state_out.get("filter_stats")

    retrieval_status = retrieval_result.status if retrieval_result is not None else "unknown"
    errors = list(state_out.get("errors") or [])

    provider_failed = (
        retrieval_status == "provider_error"
        or final_brief is None
        or not brief_markdown
        or guarded_adzuna.calls_made == 0
    )

    run_notes_payload = _redact_obj(
        {
            "sample": sample_key,
            "raw_request": raw_request,
            "thread_id": thread_id,
            "model": run_settings.gemini_model,
            "configuration_overrides": {k.upper(): v for k, v in overrides.items()},
            "executed_nodes": list(state_out.get("executed_nodes") or []),
            "interrupt_triggered": bool(interrupts),
            "interrupt_questions": interrupt_questions,
            "clarification_history": list(state_out.get("clarification_history") or []),
            "clarification_count": int(state_out.get("clarification_count") or 0),
            "request_status": state_out.get("request_status"),
            "parsed_request": (
                state_out["parsed_request"].model_dump()
                if state_out.get("parsed_request") is not None
                else None
            ),
            "search_plan": search_plan.model_dump() if search_plan is not None else None,
            "search_attempts": [a.model_dump() for a in (state_out.get("search_attempts") or [])],
            "filter_stats": filter_stats.model_dump() if filter_stats is not None else None,
            "http_requests_used": int(state_out.get("http_requests_used") or 0),
            "adzuna_calls_sent": guarded_adzuna.calls_made,
            "llm_calls_consumed": {
                "total": counting_llm.total_calls,
                "structured": counting_llm.structured_calls,
                "tool_calling": counting_llm.tool_calls,
                "durations_seconds": counting_llm.call_durations_seconds,
            },
            "token_usage": {
                "callback_usage_metadata": dict(usage_cb.usage_metadata),
                "tool_call_usage_metadata": counting_llm.tool_usage_records,
            },
            "duration_seconds": duration,
            "stop_reason": state_out.get("stop_reason", ""),
            "retrieval_status": retrieval_status,
            "batch_analysis_summary": (
                {
                    "total_postings": batch_analysis.total_postings,
                    "analyzed_count": len(batch_analysis.analyzed_posting_ids),
                    "failed_count": len(batch_analysis.failed_posting_ids),
                    "missing_count": len(batch_analysis.missing_posting_ids),
                    "coverage_rate": batch_analysis.coverage_rate,
                    "rejected_unsupported_skills": batch_analysis.rejected_unsupported_skills,
                    "batches": [
                        {
                            "batch_index": b.batch_index,
                            "status": b.status,
                            "analyzed_count": b.analyzed_count,
                            "rejected_unknown_ids": b.rejected_unknown_ids,
                            "duplicate_ids": b.duplicate_ids,
                            "rejected_unsupported_skills": b.rejected_unsupported_skills,
                            "error": b.error,
                        }
                        for b in batch_analysis.batch_summaries
                    ],
                }
                if batch_analysis is not None
                else None
            ),
            "run_notes": list(state_out.get("run_notes") or []),
            "errors": errors,
        },
        run_settings,
    )

    if provider_failed:
        return (
            False,
            {
                "status": "FAILED",
                "run_notes": run_notes_payload,
            },
        )

    assert final_brief is not None and brief_markdown is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    brief_json_str = redact_secrets(render_market_brief_json(final_brief), run_settings)
    brief_md_str = redact_secrets(render_market_brief_markdown(final_brief), run_settings)

    (out_dir / "brief.json").write_text(brief_json_str + "\n", encoding="utf-8")
    (out_dir / "brief.md").write_text(brief_md_str + "\n", encoding="utf-8")
    (out_dir / "run_notes.json").write_text(
        json.dumps(run_notes_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    report = {
        "status": "OK",
        "saved_files": [
            str(out_dir / "brief.json"),
            str(out_dir / "brief.md"),
            str(out_dir / "run_notes.json"),
        ],
        "run_notes": run_notes_payload,
        "brief_summary": {
            "summary": final_brief.summary,
            "hiring_outlook": final_brief.hiring_outlook,
            "outlook_reason": final_brief.outlook_reason,
            "outlook_is_provisional": final_brief.outlook_is_provisional,
            "recommendations": final_brief.recommendations.model_dump(),
            "demand_metrics": final_brief.demand_metrics.model_dump(),
            "compensation_metrics": final_brief.compensation_metrics.model_dump(),
            "top_skills": [s.model_dump() for s in final_brief.skill_metrics.skills[:10]],
        },
        "manual_audit_preview": _redact_obj(_build_audit_preview(state_out), run_settings),
    }
    return True, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 3 quota-guarded live samples.")
    parser.add_argument(
        "--sample",
        choices=["clear", "ambiguous", "both"],
        required=True,
        help="Which live sample to run (clear uses 1 Adzuna call, ambiguous uses 1).",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    if settings.gemini_api_key is None or settings.adzuna_app_id is None or settings.adzuna_app_key is None:
        print(json.dumps({"error": "Missing GEMINI_API_KEY or ADZUNA_APP_ID / ADZUNA_APP_KEY in .env."}))
        return 1

    samples_to_run: list[tuple[str, str, str | None, Path]] = []
    if args.sample in ("clear", "both"):
        samples_to_run.append(
            (
                "clear_request",
                "Data Analyst, Bangalore",
                None,
                _REPO_ROOT / "samples" / "clear_request",
            )
        )
    if args.sample in ("ambiguous", "both"):
        samples_to_run.append(
            (
                "ambiguous_request",
                "Engineer, Texas",
                "Mechanical Engineer, Austin only",
                _REPO_ROOT / "samples" / "ambiguous_request",
            )
        )

    results: list[dict[str, Any]] = []
    overall_ok = True
    for key, req, answer, target_dir in samples_to_run:
        ok, payload = _run_one_sample(
            sample_key=key,
            raw_request=req,
            clarification_answer=answer,
            base_settings=settings,
            out_dir=target_dir,
        )
        results.append(payload)
        if not ok:
            overall_ok = False
            break

    print(json.dumps({"overall_ok": overall_ok, "results": results}, indent=2))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
