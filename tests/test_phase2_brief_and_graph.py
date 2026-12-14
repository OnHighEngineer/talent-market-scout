"""TDD tests for write_brief evidence validation, rendering, CLI export, and full 8-node graph."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from talent_scout.cli import main as cli_main
from talent_scout.config import Settings
from talent_scout.graph import build_graph, create_checkpointer
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import (
    BatchExtractionResult,
    BriefDraft,
    ExtractedSkill,
    HiringRequest,
    IntakeAssessment,
    MarketInsight,
    PostingExtraction,
    SearchPlan,
)
from talent_scout.tools.adzuna import AdzunaClient


class _Full8NodeLLM:
    def __init__(
        self,
        *,
        intake_fn: Any,
        plan_fn: Any,
        tool_fn: Any,
        extract_fn: Any,
        brief_fn: Any,
    ) -> None:
        self._intake_fn = intake_fn
        self._plan_fn = plan_fn
        self._tool_fn = tool_fn
        self._extract_fn = extract_fn
        self._brief_fn = brief_fn

    def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
        if schema is IntakeAssessment:
            return RunnableLambda(self._intake_fn)
        if schema is SearchPlan:
            return RunnableLambda(self._plan_fn)
        if schema is BatchExtractionResult:
            return RunnableLambda(self._extract_fn)
        if schema is BriefDraft:
            return RunnableLambda(self._brief_fn)
        raise AssertionError(f"Unexpected schema: {schema}")

    def bind_tools(self, tools: list[Any], **_: Any) -> RunnableLambda:
        return RunnableLambda(self._tool_fn)


def _settings(**overrides: Any) -> Settings:
    base = dict(
        gemini_api_key="gem-secret",
        gemini_model="gemini-3.5-flash-lite",
        adzuna_app_id="adz-id",
        adzuna_app_key="adz-key",
        target_postings=50,
        min_relevant_postings=2,
        max_search_retries=0,
        max_tool_calls_per_round=1,
        max_pages_per_tool_call=1,
        max_http_requests_per_run=3,
        max_http_attempts=1,
        batch_size=25,
        max_clarification_rounds=2,
    )
    base.update(overrides)
    return Settings(**base)


def _adzuna_row(pid: str, title: str = "Senior Data Analyst", salary_min: float | None = 1200000, salary_max: float | None = 1600000, pred: str = "0") -> dict[str, Any]:
    return {
        "id": pid,
        "title": title,
        "company": {"display_name": f"Co-{pid}"},
        "location": {
            "display_name": "Bangalore, Karnataka",
            "area": ["India", "Karnataka", "Bangalore"],
        },
        "redirect_url": f"https://www.adzuna.in/details/{pid}",
        "created": "2026-12-05T10:00:00Z",
        "description": "Need SQL, Postgres, and Python experience.",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": pred,
    }


def test_full_8_node_clear_and_ambiguous_workflows_under_strict_msgpack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")

    def intake_fn(msgs: Any) -> IntakeAssessment:
        txt = str(msgs[-1].content)
        if "Bangalore" in txt:
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role="Senior Data Analyst",
                    location="Bangalore",
                    country_code="in",
                    seniority="senior",
                ),
            )
        if "Austin" in txt:
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role="Mechanical Engineer",
                    discipline="mechanical",
                    location="Austin, Texas",
                    country_code="us",
                ),
            )
        return IntakeAssessment(
            is_clear=False,
            parsed_request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
            clarification_questions=["Which engineering discipline?", "All of Texas or one city?"],
        )

    def plan_fn(msgs: Any) -> SearchPlan:
        txt = str(msgs[-1].content)
        if "Mechanical" in txt:
            return SearchPlan(
                primary_role="Mechanical Engineer",
                title_variants=["Mechanical Engineer"],
                country_code="us",
                location="Austin, Texas",
                max_days_old=30,
                target_postings=50,
            )
        return SearchPlan(
            primary_role="Senior Data Analyst",
            title_variants=["Senior Data Analyst"],
            country_code="in",
            location="Bangalore",
            seniority="senior",
            max_days_old=30,
            target_postings=50,
        )

    def tool_fn(msgs: Any) -> AIMessage:
        txt = str(msgs[-1].content)
        if "Mechanical" in txt:
            args = {
                "what": "Mechanical Engineer",
                "where": "Austin, Texas",
                "country_code": "us",
                "page": 1,
                "results_per_page": 50,
                "max_days_old": 30,
            }
        else:
            args = {
                "what": "Senior Data Analyst",
                "where": "Bangalore",
                "country_code": "in",
                "page": 1,
                "results_per_page": 50,
                "max_days_old": 30,
            }
        return AIMessage(content="", tool_calls=[{"id": "tc1", "name": "search_adzuna_jobs", "args": args}])

    def extract_fn(msgs: Any) -> BatchExtractionResult:
        txt = str(msgs[-1].content)
        ids = []
        for candidate in ("b1", "b2", "a1", "a2"):
            if f'id="{candidate}"' in txt:
                ids.append(candidate)
        return BatchExtractionResult(
            extractions=[
                PostingExtraction(
                    posting_id=pid,
                    skills=[
                        ExtractedSkill(skill="SQL", evidence_snippet="SQL"),
                        ExtractedSkill(skill="PostgreSQL", evidence_snippet="Postgres"),
                    ],
                )
                for pid in ids
            ]
        )

    def brief_fn(msgs: Any) -> BriefDraft:
        txt = str(msgs[-1].content)
        is_us = '"country_code": "us"' in txt or "Mechanical Engineer" in txt
        ids = ["a1", "a2"] if is_us else ["b1", "b2"]
        return BriefDraft(
            summary="Sampled 2 relevant postings in the target city. Demand evidence is based on verified Adzuna snippets.",
            insights=[
                MarketInsight(
                    category="demand",
                    finding="Retrieved 2 relevant postings across 2 employers.",
                    confidence="Low",
                    evidence_count=2,
                    denominator=2,
                    supporting_posting_ids=ids,
                ),
                MarketInsight(
                    category="skills",
                    finding="SQL appears in 2 of 2 analyzed postings.",
                    confidence="Low",
                    evidence_count=2,
                    denominator=2,
                    supporting_posting_ids=ids,
                ),
            ],
            suggested_job_title="Mechanical Engineer" if is_us else "Senior Data Analyst",
            salary_band_note="Unavailable due to sparse sample (<5 observations).",
            top_skills=["SQL", "PostgreSQL"],
            hiring_outlook="Competitive",
            outlook_reason="Sparse sample of 2 postings; hiring difficulty cannot be reliably established.",
        )

    def http_handler(req: httpx.Request) -> httpx.Response:
        if "/us/" in req.url.path:
            rows = [
                {
                    "id": "a1",
                    "title": "Mechanical Engineer",
                    "company": {"display_name": "Austin Thermal"},
                    "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
                    "redirect_url": "https://www.adzuna.com/details/a1",
                    "created": "2026-12-10T00:00:00Z",
                    "description": "SQL and Postgres telemetry for mechanical test rigs.",
                    "salary_min": 110000,
                    "salary_max": 130000,
                    "salary_is_predicted": "0",
                },
                {
                    "id": "a2",
                    "title": "Mechanical Engineer",
                    "company": {"display_name": "LoneStar Mech"},
                    "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
                    "redirect_url": "https://www.adzuna.com/details/a2",
                    "created": "2026-12-11T00:00:00Z",
                    "description": "SQL and Postgres test automation.",
                    "salary_min": 115000,
                    "salary_max": 125000,
                    "salary_is_predicted": "1",  # predicted!
                },
            ]
            return httpx.Response(200, json={"count": 2, "results": rows})
        return httpx.Response(200, json={"count": 2, "results": [_adzuna_row("b1"), _adzuna_row("b2")]})

    llm = _Full8NodeLLM(
        intake_fn=intake_fn,
        plan_fn=plan_fn,
        tool_fn=tool_fn,
        extract_fn=extract_fn,
        brief_fn=brief_fn,
    )
    graph = build_graph(
        settings=_settings(),
        checkpointer=create_checkpointer(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=httpx.MockTransport(http_handler)),
    )

    # Clear workflow
    clear_out = graph.invoke(
        {"raw_request": "Senior Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "full-clear"}},
    )
    assert clear_out["executed_nodes"] == [
        "intake_and_assess",
        "plan_search",
        "execute_search",
        "filter_and_dedupe",
        "analyze_batches",
        "aggregate_metrics",
        "write_brief",
    ]
    brief = clear_out["final_brief"]
    assert brief.recommendations.salary_band.startswith("Unavailable")  # 2 < 5
    md = clear_out["brief_markdown"]
    assert "Adzuna" in md
    assert "PostgreSQL" in md

    # Ambiguous workflow with interrupt + resume
    cfg_amb = {"configurable": {"thread_id": "full-amb"}}
    paused = graph.invoke({"raw_request": "Engineer in Texas"}, config=cfg_amb)
    assert "__interrupt__" in paused
    resumed = graph.invoke(Command(resume="Mechanical Engineer, Austin only"), config=cfg_amb)
    assert "human_clarify" in resumed["executed_nodes"]
    assert resumed["final_brief"].recommendations.suggested_job_title == "Mechanical Engineer"
    assert resumed["final_brief"].compensation_metrics.predicted_count == 1
    assert resumed["final_brief"].compensation_metrics.usable_disclosed_count == 1


def test_write_brief_rejects_hallucinated_numbers_and_invalid_evidence_and_recovers() -> None:
    brief_calls = 0

    def brief_fn(_msgs: Any) -> BriefDraft:
        nonlocal brief_calls
        brief_calls += 1
        if brief_calls == 1:
            # Hallucinated 999999 salary, 88% claim, fake posting ID "bogus-id"
            return BriefDraft(
                summary="Market pays $999,999 with 88% disclosed salaries across 500 postings.",
                insights=[
                    MarketInsight(
                        category="compensation",
                        finding="Median salary is 999,999.",
                        confidence="High",
                        evidence_count=99,
                        supporting_posting_ids=["bogus-id"],
                    )
                ],
                suggested_job_title="Senior Data Analyst",
                salary_band_note="$900,000 - $1,100,000",
                top_skills=["SQL"],
                hiring_outlook="Favourable",
                outlook_reason="Plenty of talent available.",
            )
        # Recovery turn returns valid grounded draft
        return BriefDraft(
            summary="Observed 2 relevant postings in Bangalore. Disclosed salary sample is too small for a pay recommendation.",
            insights=[
                MarketInsight(
                    category="demand",
                    finding="Retrieved 2 relevant postings across 2 known employers.",
                    confidence="Low",
                    evidence_count=2,
                    denominator=2,
                    supporting_posting_ids=["b1", "b2"],
                )
            ],
            suggested_job_title="Senior Data Analyst",
            salary_band_note="Unavailable",
            top_skills=["SQL"],
            hiring_outlook="Competitive",
            outlook_reason="Sparse posting sample (2 postings); hiring difficulty cannot be established.",
        )

    llm = _Full8NodeLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Senior Data Analyst", location="Bangalore", country_code="in"),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Senior Data Analyst",
            title_variants=["Senior Data Analyst"],
            country_code="in",
            location="Bangalore",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "t1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Senior Data Analyst",
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
        extract_fn=lambda _: BatchExtractionResult(
            extractions=[
                PostingExtraction(posting_id="b1", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]),
                PostingExtraction(posting_id="b2", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]),
            ]
        ),
        brief_fn=brief_fn,
    )
    graph = build_graph(
        settings=_settings(),
        checkpointer=create_checkpointer(),
        llm=llm,
        adzuna_client=AdzunaClient(
            "id",
            "key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"count": 2, "results": [_adzuna_row("b1"), _adzuna_row("b2")]})
            ),
        ),
    )
    out = graph.invoke({"raw_request": "Senior Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "halluc"}})
    assert brief_calls == 2
    brief = out["final_brief"]
    assert "999,999" not in brief.summary
    assert brief.recommendations.salary_band.startswith("Unavailable")
    assert all(pid in {"b1", "b2"} for ins in brief.insights for pid in ins.supporting_posting_ids)


def test_write_brief_falls_back_to_deterministic_report_when_malformed_or_unrecoverable() -> None:
    brief_calls = 0

    def always_bad_brief(_msgs: Any) -> BriefDraft:
        nonlocal brief_calls
        brief_calls += 1
        raise ValueError("Malformed JSON from model")

    llm = _Full8NodeLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Senior Data Analyst", location="Bangalore", country_code="in"),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Senior Data Analyst",
            title_variants=["Senior Data Analyst"],
            country_code="in",
            location="Bangalore",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "t1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Senior Data Analyst",
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
        extract_fn=lambda _: BatchExtractionResult(
            extractions=[
                PostingExtraction(posting_id="b1", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]),
                PostingExtraction(posting_id="b2", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]),
            ]
        ),
        brief_fn=always_bad_brief,
    )
    graph = build_graph(
        settings=_settings(),
        checkpointer=create_checkpointer(),
        llm=llm,
        adzuna_client=AdzunaClient(
            "id",
            "key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"count": 2, "results": [_adzuna_row("b1"), _adzuna_row("b2")]})
            ),
        ),
    )
    out = graph.invoke({"raw_request": "Senior Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "malformed-brief"}})
    assert brief_calls == 2
    brief = out["final_brief"]
    assert brief.demand_metrics.unique_relevant_count == 2
    assert brief.recommendations.salary_band.startswith("Unavailable")
    assert any("deterministic" in note.lower() for note in brief.run_notes.errors_and_limitations)


def test_zero_posting_limited_evidence_report_is_honest_and_provisional() -> None:
    llm = _Full8NodeLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Fusion Data Analyst", location="Bangalore", country_code="in"),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Fusion Data Analyst",
            title_variants=["Fusion Data Analyst"],
            country_code="in",
            location="Bangalore",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "t0",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Fusion Data Analyst",
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
        extract_fn=lambda _: BatchExtractionResult(extractions=[]),
        brief_fn=lambda _: BriefDraft(
            summary="No matching postings were retrieved.",
            insights=[],
            suggested_job_title="Fusion Data Analyst",
            salary_band_note="Unavailable",
            top_skills=[],
            hiring_outlook="Favourable",  # MUST be overridden from Favourable on 0 postings!
            outlook_reason="Zero open roles means plenty of candidates.",
        ),
    )
    graph = build_graph(
        settings=_settings(min_relevant_postings=5, max_search_retries=0),
        checkpointer=create_checkpointer(),
        llm=llm,
        adzuna_client=AdzunaClient(
            "id",
            "key",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 0, "results": []})),
        ),
    )
    out = graph.invoke({"raw_request": "Fusion Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "zero-postings"}})
    brief = out["final_brief"]
    assert brief.demand_metrics.unique_relevant_count == 0
    assert brief.outlook_is_provisional is True
    assert brief.hiring_outlook != "Favourable"
    assert "cannot be" in brief.outlook_reason.lower()
    assert brief.recommendations.salary_band.startswith("Unavailable")


def test_json_and_markdown_consistency_and_cli_export(tmp_path: Path) -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(
            [
                "--mode",
                "fixture",
                "--request",
                "Senior Data Analyst in Bangalore",
                "--output-dir",
                str(tmp_path),
            ]
        )
    assert rc == 0
    json_files = list(tmp_path.glob("*.json"))
    md_files = list(tmp_path.glob("*.md"))
    assert len(json_files) == 1
    assert len(md_files) == 1

    loaded = json.loads(json_files[0].read_text(encoding="utf-8"))
    md_text = md_files[0].read_text(encoding="utf-8")
    assert loaded["run_notes"]["is_synthetic_fixture"] is True
    assert "SYNTHETIC FIXTURE DEMONSTRATION" in md_text
    assert "https://www.adzuna" not in md_text
    assert "simulated offline fixture" in md_text.lower()
    assert loaded["outlook_reason"].lower().count("provisional") <= 1
    assert loaded["hiring_outlook"] in md_text
    assert loaded["recommendations"]["suggested_job_title"] in md_text

    # Re-render from MarketBrief and verify identical output
    from talent_scout.schemas import MarketBrief

    parsed_brief = MarketBrief.model_validate(loaded)
    assert render_market_brief_markdown(parsed_brief) == md_text
    assert json.loads(render_market_brief_json(parsed_brief)) == loaded


def test_write_brief_rejects_valid_number_assigned_to_wrong_skill_or_category() -> None:
    from talent_scout.nodes.brief import write_brief
    from talent_scout.schemas import (
        ComputedMetrics,
        CompensationMetrics,
        DemandMetrics,
        JobPosting,
        SkillMetric,
        SkillMetrics,
    )

    postings = [
        JobPosting(posting_id=f"p-{i}", title="Data Analyst", country_code="in", description_snippet="SQL Python")
        for i in range(30)
    ]
    all_ids = [p.posting_id for p in postings]
    py_ids = all_ids[:20]
    computed = ComputedMetrics(
        demand=DemandMetrics(
            unique_relevant_count=30,
            successfully_analyzed_count=30,
            analysis_coverage_rate=1.0,
            distinct_known_employers=10,
            valid_date_count=30,
            reference_utc="2026-12-13T12:00:00Z",
        ),
        compensation=CompensationMetrics(total_relevant_postings=30),
        skills=SkillMetrics(
            denominator_analyzed_count=30,
            total_relevant_postings=30,
            skills=[
                SkillMetric(
                    skill="SQL",
                    posting_count=30,
                    percentage_of_analyzed=100.0,
                    supporting_posting_ids=all_ids,
                ),
                SkillMetric(
                    skill="Python",
                    posting_count=20,
                    percentage_of_analyzed=66.7,
                    supporting_posting_ids=py_ids,
                ),
            ],
            confidence="Medium",
        ),
        demand_confidence="High",
    )

    calls = 0

    class _CrossMetricMismatchLLM:
        def with_structured_output(self, schema: Any, **_: Any) -> RunnableLambda:
            def _run(_msgs: Any) -> BriefDraft:
                nonlocal calls
                calls += 1
                if calls == 1:
                    # 30 IS a valid number (for SQL!), but FALSE for Python (which is 20)!
                    return BriefDraft(
                        summary="Python appears in 30 postings and SQL appears in 30 postings.",
                        insights=[
                            MarketInsight(
                                category="skills",
                                finding="Python appears in 30 of 30 analyzed postings.",
                                confidence="Medium",
                                evidence_count=20,
                                denominator=30,
                                supporting_posting_ids=py_ids[:10],
                            )
                        ],
                        suggested_job_title="Data Analyst",
                        salary_band_note="Unavailable",
                        top_skills=["SQL", "Python"],
                        hiring_outlook="Competitive",
                        outlook_reason="30 postings observed across 10 employers.",
                    )
                # Recovery assigns exact verified counts to each skill
                return BriefDraft(
                    summary="Retrieved 30 relevant postings across 10 known employers; SQL appears in 30 postings and Python in 20.",
                    insights=[
                        MarketInsight(
                            category="skills",
                            finding="Python appears in 20 of 30 analyzed postings (66.7%).",
                            confidence="Medium",
                            evidence_count=20,
                            denominator=30,
                            supporting_posting_ids=py_ids[:10],
                        )
                    ],
                    suggested_job_title="Data Analyst",
                    salary_band_note="Unavailable",
                    top_skills=["SQL", "Python"],
                    hiring_outlook="Competitive",
                    outlook_reason="30 postings observed across 10 employers; postings measure demand only.",
                )

            return RunnableLambda(_run)

    out = write_brief(
        {
            "raw_request": "Data Analyst in Bangalore",
            "parsed_request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            "relevant_postings": postings,
            "computed_metrics": computed,
        },
        llm=_CrossMetricMismatchLLM(),
        settings=_settings(),
    )
    assert calls == 2
    brief = out["final_brief"]
    assert "Python appears in 30" not in brief.summary
    assert "Python appears in 20" in brief.insights[0].finding
    assert len(brief.insights[0].supporting_posting_ids) == 20
    assert not any("deterministic" in n.lower() for n in brief.run_notes.errors_and_limitations)


def test_write_brief_catches_hyphenated_hallucinated_range_and_accepts_sampled_skill_ids() -> None:
    from talent_scout.nodes.brief import write_brief
    from talent_scout.schemas import (
        ComputedMetrics,
        CompensationMetrics,
        DemandMetrics,
        JobPosting,
        SkillMetric,
        SkillMetrics,
    )

    postings = [
        JobPosting(
            posting_id=f"id-{i}",
            title="Data Analyst",
            country_code="in",
            description_snippet="SQL",
        )
        for i in range(15)
    ]
    all_ids = [p.posting_id for p in postings]
    computed = ComputedMetrics(
        demand=DemandMetrics(
            unique_relevant_count=15,
            successfully_analyzed_count=15,
            analysis_coverage_rate=1.0,
            distinct_known_employers=5,
            valid_date_count=15,
            reference_utc="2026-12-13T12:00:00Z",
        ),
        compensation=CompensationMetrics(total_relevant_postings=15),
        skills=SkillMetrics(
            denominator_analyzed_count=15,
            total_relevant_postings=15,
            skills=[
                SkillMetric(
                    skill="SQL",
                    posting_count=15,
                    percentage_of_analyzed=100.0,
                    supporting_posting_ids=all_ids,
                )
            ],
            confidence="Medium",
        ),
        demand_confidence="Medium",
    )

    calls = 0

    class _DraftCheckLLM:
        def with_structured_output(self, schema: Any, **_: Any) -> RunnableLambda:
            def _run(_msgs: Any) -> BriefDraft:
                nonlocal calls
                calls += 1
                if calls == 1:
                    # Hyphenated unspaced range must NOT evade numeric check!
                    return BriefDraft(
                        summary="Salaries range 900,000-1,100,000 across 15 postings.",
                        insights=[],
                        suggested_job_title="Data Analyst",
                        salary_band_note="900,000-1,100,000",
                        top_skills=["SQL"],
                        hiring_outlook="Competitive",
                        outlook_reason="15 postings retrieved.",
                    )
                # Recovery cites 10 sample IDs (from prompt [:10]) with full evidence_count=15
                return BriefDraft(
                    summary="Retrieved 15 relevant postings for Data Analyst.",
                    insights=[
                        MarketInsight(
                            category="skills",
                            finding="SQL appears in 15 of 15 analyzed postings (100.0%).",
                            confidence="Medium",
                            evidence_count=15,
                            denominator=15,
                            supporting_posting_ids=all_ids[:10],
                        )
                    ],
                    suggested_job_title="Data Analyst",
                    salary_band_note="Unavailable",
                    top_skills=["SQL"],
                    hiring_outlook="Competitive",
                    outlook_reason="Observed 15 postings across 5 employers.",
                )

            return RunnableLambda(_run)

    out = write_brief(
        {
            "raw_request": "Data Analyst in Bangalore",
            "parsed_request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            "relevant_postings": postings,
            "computed_metrics": computed,
        },
        llm=_DraftCheckLLM(),
        settings=_settings(),
    )
    assert calls == 2
    brief = out["final_brief"]
    assert "900,000" not in brief.summary
    assert brief.insights[0].finding == "SQL appears in 15 of 15 analyzed postings (100.0%)."
    assert brief.insights[0].evidence_count == 15
    assert len(brief.insights[0].supporting_posting_ids) == 15
    assert not any("deterministic" in note.lower() for note in brief.run_notes.errors_and_limitations)


def test_idless_fingerprint_postings_receive_synthetic_ids_before_batch_analysis() -> None:
    def extract_fn(msgs: Any) -> BatchExtractionResult:
        txt = str(msgs[-1].content)
        import re
        pids = re.findall(r'<untrusted_job_posting id="([^"]+)">', txt)
        assert all(pid.startswith("fp-") for pid in pids)
        return BatchExtractionResult(
            extractions=[
                PostingExtraction(
                    posting_id=pid,
                    skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
                )
                for pid in pids
            ]
        )

    llm = _Full8NodeLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Data Analyst",
            title_variants=["Data Analyst"],
            country_code="in",
            location="Bangalore",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "t1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Data Analyst",
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
        extract_fn=extract_fn,
        brief_fn=lambda _: BriefDraft(
            summary="Analyzed 2 postings.",
            insights=[],
            suggested_job_title="Data Analyst",
            salary_band_note="Unavailable",
            top_skills=["SQL"],
            hiring_outlook="Competitive",
            outlook_reason="Sparse evidence.",
        ),
    )
    rows = [
        {
            "id": "",
            "title": "Data Analyst",
            "company": {"display_name": "Alpha"},
            "location": {"display_name": "Bangalore", "area": ["India", "Karnataka", "Bangalore"]},
            "redirect_url": "",
            "description": "SQL reporting team one.",
        },
        {
            "id": "",
            "title": "Data Analyst",
            "company": {"display_name": "Alpha"},
            "location": {"display_name": "Bangalore", "area": ["India", "Karnataka", "Bangalore"]},
            "redirect_url": "",
            "description": "SQL reporting team two.",
        },
    ]
    graph = build_graph(
        settings=_settings(min_relevant_postings=2),
        checkpointer=create_checkpointer(),
        llm=llm,
        adzuna_client=AdzunaClient(
            "id",
            "key",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 2, "results": rows})),
        ),
    )
    out = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "idless-postings"}},
    )
    assert out["batch_analysis"].analyzed_posting_ids
    assert len(out["batch_analysis"].analyzed_posting_ids) == 2
    assert out["final_brief"].skill_metrics.skills[0].skill == "SQL"


def test_skill_binding_edge_cases_and_multi_metric_clause() -> None:
    from talent_scout.nodes.brief import _validate_draft
    from talent_scout.schemas import (
        BriefDraft,
        CompensationMetrics,
        ComputedMetrics,
        DemandMetrics,
        EmployerCount,
        MarketInsight,
        SkillMetric,
        SkillMetrics,
    )

    all_ids = [f"p-{i}" for i in range(30)]
    py_ids = all_ids[:20]
    computed = ComputedMetrics(
        demand=DemandMetrics(
            unique_relevant_count=30,
            successfully_analyzed_count=30,
            analysis_coverage_rate=1.0,
            distinct_known_employers=10,
            top_employers=[EmployerCount(employer="Acme", posting_count=10, posting_ids=all_ids[:10])],
            valid_date_count=30,
            reference_utc="2026-12-13T12:00:00Z",
        ),
        compensation=CompensationMetrics(total_relevant_postings=30),
        skills=SkillMetrics(
            denominator_analyzed_count=30,
            total_relevant_postings=30,
            skills=[
                SkillMetric(
                    skill="SQL",
                    posting_count=30,
                    percentage_of_analyzed=100.0,
                    supporting_posting_ids=all_ids,
                ),
                SkillMetric(
                    skill="Python",
                    posting_count=20,
                    percentage_of_analyzed=66.7,
                    supporting_posting_ids=py_ids,
                ),
            ],
            confidence="Medium",
        ),
        demand_confidence="High",
    )
    state: dict[str, Any] = {"relevant_postings": [], "http_requests_used": 1}

    def _draft(summary: str, insights: list[MarketInsight]) -> BriefDraft:
        return BriefDraft(
            summary=summary,
            insights=insights,
            suggested_job_title="Data Analyst",
            salary_band_note="Unavailable",
            top_skills=["SQL", "Python"],
            hiring_outlook="Competitive",
            outlook_reason="Demand spread across 10 employers; demand only.",
        )

    all_set = set(all_ids)
    sk_set = set(all_ids)

    # 1. Pre-skill wrong number rejected
    errs_pre = _validate_draft(
        _draft("30 postings require Python.", []),
        computed,
        state,
        all_set,
        set(),
        sk_set,
    )
    assert errs_pre, "Expected pre-skill wrong count '30 postings require Python' to fail"

    # 2. Skill claim inside demand category insight rejected
    errs_cat = _validate_draft(
        _draft(
            "Retrieved 30 postings across 10 employers.",
            [
                MarketInsight(
                    category="demand",
                    finding="Python appears in 30 postings.",
                    confidence="High",
                    evidence_count=30,
                    denominator=30,
                    supporting_posting_ids=all_ids[:10],
                )
            ],
        ),
        computed,
        state,
        all_set,
        set(),
        sk_set,
    )
    assert errs_cat, "Expected wrong skill count in non-skills insight category to fail"

    # 3. Self-denominator '20 of 20' when denom=30 rejected
    errs_denom = _validate_draft(
        _draft(
            "Retrieved 30 postings across 10 employers.",
            [
                MarketInsight(
                    category="skills",
                    finding="Python appears in 20 of 20 analyzed postings.",
                    confidence="Medium",
                    evidence_count=20,
                    denominator=30,
                    supporting_posting_ids=py_ids[:10],
                )
            ],
        ),
        computed,
        state,
        all_set,
        set(),
        sk_set,
    )
    assert errs_denom, "Expected wrong denominator '20 of 20' to fail when denom=30"

    # 4. Legitimate multi-metric clause with non-skill unit ('10 employers') must PASS
    errs_valid = _validate_draft(
        _draft(
            "SQL appears across 30 postings from 10 employers.",
            [
                MarketInsight(
                    category="skills",
                    finding="Python appears in 20 of 30 analyzed postings (66.7%).",
                    confidence="Medium",
                    evidence_count=20,
                    denominator=30,
                    supporting_posting_ids=py_ids[:10],
                )
            ],
        ),
        computed,
        state,
        all_set,
        set(),
        sk_set,
    )
    assert errs_valid == []


def test_expand_supporting_ids_resolves_tie_by_explicit_skill_identity() -> None:
    from talent_scout.nodes.brief import _finalize_brief
    from talent_scout.schemas import (
        BriefDraft,
        CompensationMetrics,
        ComputedMetrics,
        DemandMetrics,
        JobPosting,
        MarketInsight,
        SkillMetric,
        SkillMetrics,
    )

    shared = [f"s-{i}" for i in range(10)]
    sql_ids = [*shared, "sql-10", "sql-11"]
    py_ids = [*shared, "py-10", "py-11"]
    all_ids = [*shared, "sql-10", "sql-11", "py-10", "py-11"]
    postings = [
        JobPosting(posting_id=pid, title="Analyst", country_code="in")
        for pid in all_ids
    ]
    computed = ComputedMetrics(
        demand=DemandMetrics(
            unique_relevant_count=20,
            successfully_analyzed_count=20,
            analysis_coverage_rate=1.0,
            distinct_known_employers=5,
            valid_date_count=20,
            reference_utc="2026-12-13T12:00:00Z",
        ),
        compensation=CompensationMetrics(total_relevant_postings=20),
        skills=SkillMetrics(
            denominator_analyzed_count=20,
            total_relevant_postings=20,
            skills=[
                SkillMetric(
                    skill="SQL",
                    posting_count=12,
                    percentage_of_analyzed=60.0,
                    supporting_posting_ids=sql_ids,
                ),
                SkillMetric(
                    skill="Python",
                    posting_count=12,
                    percentage_of_analyzed=60.0,
                    supporting_posting_ids=py_ids,
                ),
            ],
            confidence="Medium",
        ),
        demand_confidence="Medium",
    )
    draft = BriefDraft(
        summary="20 postings analyzed.",
        insights=[
            MarketInsight(
                category="skills",
                finding="Python appears in 12 of 20 analyzed postings (60.0%).",
                confidence="Medium",
                evidence_count=12,
                denominator=20,
                supporting_posting_ids=shared,
            )
        ],
        suggested_job_title="Analyst",
        salary_band_note="Unavailable",
        top_skills=["Python", "SQL"],
        hiring_outlook="Competitive",
        outlook_reason="Directional assessment across 5 employers.",
    )
    brief = _finalize_brief(draft, computed, {"relevant_postings": postings})
    assert brief.insights[0].supporting_posting_ids == py_ids
    assert brief.insights[0].metric_identity == "Python"


def test_run_notes_and_rendered_markdown_expose_budget_limit_status_and_request_counts() -> None:
    def extract_fn(msgs: Any) -> BatchExtractionResult:
        txt = msgs[1].content
        pids = re.findall(r'id="([^"]+)"', txt)
        return BatchExtractionResult(
            extractions=[
                PostingExtraction(
                    posting_id=pid,
                    skills=[ExtractedSkill(skill="CAD", evidence_snippet="CAD")],
                )
                for pid in pids
            ]
        )

    llm = _Full8NodeLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Mechanical Engineer", location="Austin", country_code="us"),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Mechanical Engineer",
            title_variants=["Mechanical Engineer"],
            country_code="us",
            location="Austin",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "t1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Mechanical Engineer",
                        "where": "Austin",
                        "country_code": "us",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
        extract_fn=extract_fn,
        brief_fn=lambda _: BriefDraft(
            summary="Analyzed 26 Mechanical Engineer postings.",
            insights=[],
            suggested_job_title="Mechanical Engineer",
            salary_band_note="Unavailable",
            top_skills=["CAD"],
            hiring_outlook="Competitive",
            outlook_reason="Distributed demand.",
        ),
    )
    rows = [
        {
            "id": f"au-{i}",
            "title": "Mechanical Engineer",
            "company": {"display_name": f"Co-{i}"},
            "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
            "redirect_url": f"https://www.adzuna.com/details/au-{i}",
            "description": "CAD design and analysis.",
        }
        for i in range(26)
    ]
    graph = build_graph(
        settings=_settings(min_relevant_postings=30, max_http_requests_per_run=1, max_search_retries=2),
        checkpointer=create_checkpointer(),
        llm=llm,
        adzuna_client=AdzunaClient(
            "id",
            "key",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 319, "results": rows})),
        ),
    )
    out = graph.invoke(
        {"raw_request": "Mechanical Engineer in Austin"},
        config={"configurable": {"thread_id": "austin-budget"}},
    )
    brief = out["final_brief"]
    md = out["brief_markdown"]
    assert brief.run_notes.retrieval_status == "limited_evidence"
    assert brief.run_notes.stop_reason == "http_budget_exhausted"
    assert brief.run_notes.budget_limited is True
    assert brief.run_notes.actual_http_requests == 1
    assert brief.run_notes.simulated_http_requests == 0
    assert "limited_evidence" in md
    assert "http_budget_exhausted" in md
    assert "actual=1, simulated=0" in md


def test_saved_live_samples_validate_and_roundtrip_offline() -> None:
    from pathlib import Path
    from talent_scout.schemas import MarketBrief

    root = Path(__file__).resolve().parents[1] / "samples"
    for name in ("clear_request", "ambiguous_request"):
        sdir = root / name
        brief = MarketBrief.model_validate_json((sdir / "brief.json").read_text(encoding="utf-8"))
        md_disk = (sdir / "brief.md").read_text(encoding="utf-8")
        assert render_market_brief_markdown(brief) == md_disk
        assert brief.run_notes.actual_http_requests == 1
        assert brief.run_notes.simulated_http_requests == 0
        notes = json.loads((sdir / "run_notes.json").read_text(encoding="utf-8"))
        assert "offline_rerender_provenance" in notes
        assert notes["offline_rerender_provenance"]["new_api_calls_consumed"] == 0

    austin = MarketBrief.model_validate_json(
        (root / "ambiguous_request" / "brief.json").read_text(encoding="utf-8")
    )
    assert austin.run_notes.retrieval_status == "limited_evidence"
    assert austin.run_notes.stop_reason == "http_budget_exhausted"
    assert austin.run_notes.budget_limited is True
    assert austin.compensation_metrics.min_annual == 61500.0
    assert any("5987485892" in lim for lim in austin.compensation_metrics.limitations)
