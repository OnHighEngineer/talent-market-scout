"""Phase 4C TDD suite for seniority-aware intake, filtering, analytics, brief recovery, and compatibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from talent_scout.cli import _FixtureLLM
from talent_scout.analytics import (
    compute_all_metrics,
    compute_compensation_metrics,
    compute_seniority_metrics,
    verify_seniority_evidence,
)
from talent_scout.config import Settings
from talent_scout.graph import create_checkpointer
from talent_scout.nodes.analyze import analyze_batches
from talent_scout.nodes.brief import _validate_draft, write_brief
from talent_scout.nodes.filtering import (
    classify_posting_seniority_and_experience,
    filter_and_dedupe,
    is_compatible_title_variant,
    is_relevant_posting,
)
from talent_scout.nodes.intake import extract_request_seniority_and_experience, intake_and_assess
from talent_scout.nodes.search import _deterministic_fallback_plan, _validate_tool_call, plan_search
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import (
    BatchAnalysisSummary,
    BatchExtractionResult,
    BriefDraft,
    ExtractedSkill,
    HiringRequest,
    IntakeAssessment,
    JobPosting,
    MarketBrief,
    MarketInsight,
    PostingExtraction,
    SearchPlan,
    SeniorityBucketCount,
    SeniorityMetrics,
)

_SAMPLES_ROOT = Path(__file__).resolve().parents[1] / "samples"


def test_seniority_schemas_and_msgpack_roundtrip() -> None:
    req = HiringRequest(
        role="Junior Data Analyst",
        location="Bangalore",
        country_code="in",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )
    assert req.seniority == "junior"
    assert req.min_experience_years == 0
    assert req.max_experience_years == 2

    plan = SearchPlan(
        primary_role="Junior Data Analyst",
        title_variants=["Junior Data Analyst"],
        country_code="in",
        location="Bangalore",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )
    assert plan.min_experience_years == 0 and plan.max_experience_years == 2

    ext = PostingExtraction(
        posting_id="p-1",
        seniority="associate",
        min_experience_years=2,
        max_experience_years=4,
        seniority_evidence="Associate Data Analyst (2-4 yrs)",
    )
    assert ext.seniority == "associate"
    assert PostingExtraction(posting_id="p-default").seniority == "unknown"

    sm = SeniorityMetrics(
        requested_scope_label="Junior (0-2 years)",
        is_targeted_scope=True,
        target_seniority="junior",
        target_min_years=0,
        target_max_years=2,
        denominator_count=2,
        distribution=[
            SeniorityBucketCount(
                category="junior",
                label="Junior",
                posting_count=1,
                percentage_of_analyzed=50.0,
                supporting_posting_ids=["p-1"],
            ),
            SeniorityBucketCount(
                category="unknown",
                label="Unknown / unstated",
                posting_count=1,
                percentage_of_analyzed=50.0,
                supporting_posting_ids=["p-2"],
            ),
        ],
        confirmed_match_count=1,
        unknown_experience_count=1,
        conflicting_count=0,
        has_evidence=True,
    )
    cp = create_checkpointer()
    encoded = cp.serde.dumps_typed({"metrics": sm, "ext": ext})
    decoded = cp.serde.loads_typed(encoded)
    assert decoded["metrics"].distribution[0].category == "junior"
    assert decoded["ext"].seniority == "associate"


def test_saved_historical_live_reports_remain_readable_without_seniority_fabrication() -> None:
    for folder in ("clear_request", "ambiguous_request"):
        raw = (_SAMPLES_ROOT / folder / "brief.json").read_text(encoding="utf-8")
        brief = MarketBrief.model_validate_json(raw)
        assert brief.seniority_metrics is None
        assert brief.run_notes.report_generation_mode == "unknown"
        assert render_market_brief_json(brief)
        md = render_market_brief_markdown(brief)
        assert "Talent Market Brief" in md


def test_seniority_and_experience_extraction_keeps_years_and_associate_distinct() -> None:
    assert extract_request_seniority_and_experience("Data Analyst, Bangalore") == (None, None, None)
    assert extract_request_seniority_and_experience("Junior Data Analyst, Bangalore, 0–2 years") == ("junior", 0, 2)
    assert extract_request_seniority_and_experience("Data Analyst in Bangalore, 3-5 years") == (None, 3, 5)
    assert extract_request_seniority_and_experience("Associate Data Analyst, Bangalore") == ("associate", None, None)
    assert extract_request_seniority_and_experience("Fresher Software Engineer, Pune") == ("fresher", None, None)
    assert extract_request_seniority_and_experience("Data Science Intern, Mumbai") == ("internship", None, None)
    assert extract_request_seniority_and_experience("Entry-level Analyst, Austin") == ("entry", None, None)
    assert extract_request_seniority_and_experience("Mid-level Data Analyst, Austin") == ("mid", None, None)
    assert extract_request_seniority_and_experience("Lead Data Analyst, Bangalore") == ("lead_management", None, None)


def test_intake_skips_clarification_on_clear_seniority_and_applies_ui_selector_hint() -> None:
    class _StubIntakeLLM:
        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            return RunnableLambda(
                lambda _: IntakeAssessment(
                    is_clear=True,
                    parsed_request=HiringRequest(
                        role="Data Analyst",
                        discipline="data",
                        location="Bangalore",
                        country_code="in",
                    ),
                )
            )

    settings = Settings()
    out_broad = intake_and_assess(
        {"raw_request": "Data Analyst, Bangalore"},
        llm=_StubIntakeLLM(),
        settings=settings,
    )
    assert out_broad["request_status"] == "clear"
    assert out_broad["parsed_request"].seniority is None

    out_jr = intake_and_assess(
        {"raw_request": "Junior Data Analyst, Bangalore, 0–2 years"},
        llm=_StubIntakeLLM(),
        settings=settings,
    )
    assert out_jr["request_status"] == "clear"
    assert out_jr["parsed_request"].seniority == "junior"
    assert out_jr["parsed_request"].min_experience_years == 0
    assert out_jr["parsed_request"].max_experience_years == 2

    out_selector = intake_and_assess(
        {"raw_request": "Data Analyst, Bangalore", "requested_seniority": "Junior"},
        llm=_StubIntakeLLM(),
        settings=settings,
    )
    assert out_selector["request_status"] == "clear"
    assert out_selector["parsed_request"].seniority == "junior"


def test_search_broadening_and_tool_validation_preserve_junior_constraints() -> None:
    req = HiringRequest(
        role="Junior Data Analyst",
        discipline="data",
        location="Bangalore",
        country_code="in",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )
    assert is_compatible_title_variant("Data Analyst", req) is True
    assert is_compatible_title_variant("Junior BI Analyst", req) is True
    assert is_compatible_title_variant("Senior Data Analyst", req) is False
    assert is_compatible_title_variant("Lead Data Analyst", req) is False

    fallback_retry = _deterministic_fallback_plan(req, retry_count=2, target_postings=50)
    assert fallback_retry.seniority == "junior"
    assert fallback_retry.min_experience_years == 0
    assert fallback_retry.max_experience_years == 2
    assert all("senior" not in v.lower() for v in fallback_retry.title_variants)

    class _OverbroadPlanLLM:
        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            return RunnableLambda(
                lambda _: SearchPlan(
                    primary_role="Junior Data Analyst",
                    title_variants=["Junior Data Analyst", "Senior Data Analyst", "Data Analyst"],
                    country_code="in",
                    location="Bangalore",
                    seniority="senior",
                    max_days_old=90,
                    target_postings=50,
                )
            )

    planned = plan_search(
        {"parsed_request": req, "search_plan": fallback_retry, "search_retry_count": 0},
        llm=_OverbroadPlanLLM(),
        settings=Settings(),
    )
    sp = planned["search_plan"]
    assert sp.seniority == "junior"
    assert sp.min_experience_years == 0 and sp.max_experience_years == 2
    assert "Senior Data Analyst" not in sp.title_variants

    # Tool validator rejects LLM tool call broadening a junior search into Senior Data Analyst
    bad_tool, err = _validate_tool_call(
        {
            "name": "search_adzuna_jobs",
            "args": {
                "what": "Senior Data Analyst",
                "where": "Bangalore",
                "country_code": "in",
                "page": 1,
                "results_per_page": 50,
                "max_days_old": 30,
            },
        },
        sp,
        req,
        Settings(),
        attempted_queries=set(),
    )
    assert bad_tool is None and err is not None


def test_filtering_excludes_senior_and_excess_experience_and_handles_associate_and_unknown() -> None:
    req = HiringRequest(
        role="Junior Data Analyst",
        discipline="data",
        location="Bangalore",
        country_code="in",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )
    plan = SearchPlan(
        primary_role="Junior Data Analyst",
        title_variants=["Junior Data Analyst", "Data Analyst"],
        country_code="in",
        location="Bangalore",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )

    p_jr = JobPosting(
        posting_id="jr-1",
        title="Junior Data Analyst",
        location_display="Bangalore",
        country_code="in",
        description_snippet="0-2 years experience in SQL and Python.",
    )
    p_sr = JobPosting(
        posting_id="sr-1",
        title="Senior Data Analyst",
        location_display="Bangalore",
        country_code="in",
        description_snippet="Lead analytics pipelines with SQL.",
    )
    p_exp_conflict = JobPosting(
        posting_id="exp-5",
        title="Data Analyst",
        location_display="Bangalore",
        country_code="in",
        description_snippet="Requires 5+ years of analytics experience in SQL.",
    )
    p_assoc = JobPosting(
        posting_id="assoc-1",
        title="Associate Data Analyst",
        location_display="Bangalore",
        country_code="in",
        description_snippet="Work on BI dashboards and reporting.",
    )
    p_unknown = JobPosting(
        posting_id="unk-1",
        title="Data Analyst",
        location_display="Bangalore",
        country_code="in",
        description_snippet="Build SQL dashboards for product teams.",
    )

    assert is_relevant_posting(p_jr, req, plan) is True
    assert is_relevant_posting(p_sr, req, plan) is False
    assert is_relevant_posting(p_exp_conflict, req, plan) is False
    assert is_relevant_posting(p_unknown, req, plan) is True

    # Associate classification stays distinct from entry/junior and is tagged 'associate'
    assoc_ev = classify_posting_seniority_and_experience(p_assoc.title, p_assoc.description_snippet)
    assert assoc_ev.category == "associate"

    unk_ev = classify_posting_seniority_and_experience(p_unknown.title, p_unknown.description_snippet)
    assert unk_ev.category == "unknown"
    assert unk_ev.min_experience_years is None
    assert unk_ev.match_status(req) == "unknown_experience"

    jr_ev = classify_posting_seniority_and_experience(p_jr.title, p_jr.description_snippet)
    assert jr_ev.match_status(req) == "confirmed_match"

    # Filtered relevant list rejects senior + 5+ year conflicts while keeping jr-1 and unk-1
    filtered = filter_and_dedupe(
        {
            "parsed_request": req,
            "search_plan": plan,
            "retrieved_postings": [p_jr, p_sr, p_exp_conflict, p_unknown],
            "relevant_postings": [],
            "seen_posting_keys": [],
            "http_requests_used": 1,
        },
        settings=Settings(min_relevant_postings=1, max_http_requests_per_run=1),
    )
    kept_ids = [p.posting_id for p in filtered["relevant_postings"]]
    assert kept_ids == ["jr-1", "unk-1"]


def test_analyze_batches_validates_seniority_experience_and_rejects_salary_inference() -> None:
    postings = [
        JobPosting(
            posting_id="p-jr",
            title="Junior Data Analyst",
            country_code="in",
            description_snippet="Requires 0-2 years experience in SQL.",
        ),
        JobPosting(
            posting_id="p-assoc",
            title="Associate Data Analyst",
            country_code="in",
            description_snippet="Work on reporting with SQL.",
        ),
        JobPosting(
            posting_id="p-sal-inf",
            title="Data Analyst",
            country_code="in",
            description_snippet="Compensation up to INR 2,500,000 per annum. Use SQL.",
        ),
        JobPosting(
            posting_id="p-unk",
            title="Data Analyst",
            country_code="in",
            description_snippet="Build weekly metrics in SQL.",
        ),
    ]
    calls = 0

    class _BatchStubLLM:
        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            def _run(_: Any) -> BatchExtractionResult:
                nonlocal calls
                calls += 1
                return BatchExtractionResult(
                    extractions=[
                        PostingExtraction(
                            posting_id="p-jr",
                            skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
                            seniority="junior",
                            min_experience_years=0,
                            max_experience_years=2,
                            seniority_evidence="Junior Data Analyst",
                        ),
                        PostingExtraction(
                            posting_id="p-assoc",
                            skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
                            # LLM erroneously tries to classify Associate as entry:
                            seniority="entry",
                            seniority_evidence="Associate Data Analyst",
                        ),
                        PostingExtraction(
                            posting_id="p-sal-inf",
                            skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
                            # Hallucinated from salary INR 2,500,000:
                            seniority="senior",
                            min_experience_years=5,
                            max_experience_years=8,
                            seniority_evidence="INR 2,500,000",
                        ),
                        PostingExtraction(
                            posting_id="p-unk",
                            skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
                            seniority="unknown",
                        ),
                    ]
                )

            return RunnableLambda(_run)

    out = analyze_batches(
        {"relevant_postings": postings},
        llm=_BatchStubLLM(),
        settings=Settings(batch_size=25),
    )
    assert calls == 1  # Zero extra LLM calls per posting!
    assert out["batch_analysis"].rejected_unverified_seniority == 2
    assert out["batch_analysis"].batch_summaries[0].rejected_unverified_seniority == 2
    by_id = {e.posting_id: e for e in out["batch_analysis"].extractions}
    assert by_id["p-jr"].seniority == "junior"
    assert by_id["p-jr"].min_experience_years == 0 and by_id["p-jr"].max_experience_years == 2
    assert by_id["p-assoc"].seniority == "associate"  # Associate never auto-mapped to entry!
    assert by_id["p-sal-inf"].seniority == "unknown"
    assert by_id["p-sal-inf"].min_experience_years is None
    assert by_id["p-unk"].seniority == "unknown"


def test_targeted_population_scoping_mixed_labels_and_seniority_reconciliation() -> None:
    # 3 confirmed junior (only 2 with salary), 7 unknown-level WITH disclosed salaries
    postings: list[JobPosting] = [
        JobPosting(
            posting_id="jr-1",
            title="Junior Data Analyst",
            country_code="in",
            description_snippet="0-2 years SQL",
            salary_min=500000,
            salary_max=700000,
            salary_prediction_status="disclosed",
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="jr-2",
            title="Junior Data Analyst",
            country_code="in",
            description_snippet="0-2 years Python",
            salary_min=600000,
            salary_max=800000,
            salary_prediction_status="disclosed",
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="jr-3",
            title="Junior Data Analyst",
            country_code="in",
            description_snippet="0-2 years Tableau",
            salary_min=None,
            salary_max=None,
        ),
    ]
    extractions: list[PostingExtraction] = [
        PostingExtraction(
            posting_id="jr-1",
            skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
            seniority="junior",
            min_experience_years=0,
            max_experience_years=2,
            seniority_evidence="Junior Data Analyst",
        ),
        PostingExtraction(
            posting_id="jr-2",
            skills=[ExtractedSkill(skill="Python", evidence_snippet="Python")],
            seniority="junior",
            min_experience_years=0,
            max_experience_years=2,
            seniority_evidence="Junior Data Analyst",
        ),
        PostingExtraction(
            posting_id="jr-3",
            skills=[ExtractedSkill(skill="Tableau", evidence_snippet="Tableau")],
            seniority="junior",
            min_experience_years=0,
            max_experience_years=2,
            seniority_evidence="Junior Data Analyst",
        ),
    ]
    for i in range(7):
        pid = f"unk-{i}"
        postings.append(
            JobPosting(
                posting_id=pid,
                title="Data Analyst",
                country_code="in",
                description_snippet="SQL reporting role",
                salary_min=1500000,
                salary_max=2000000,
                salary_prediction_status="disclosed",
                salary_currency="INR",
                salary_period="annual",
            )
        )
        extractions.append(
            PostingExtraction(
                posting_id=pid,
                skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
                seniority="unknown",
            )
        )

    batch_summary = BatchAnalysisSummary(
        extractions=extractions,
        analyzed_posting_ids=[p.posting_id for p in postings],
        total_postings=len(postings),
        coverage_rate=1.0,
    )
    targeted_req = HiringRequest(
        role="Junior Data Analyst",
        discipline="data",
        location="Bangalore",
        country_code="in",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )
    computed_jr = compute_all_metrics(
        relevant_postings=postings,
        parsed_request=targeted_req,
        batch_analysis=batch_summary,
        search_attempts=[],
        raw_retrieved_count=10,
    )
    assert computed_jr.seniority is not None
    assert computed_jr.seniority.denominator_count == 10
    assert sum(b.posting_count for b in computed_jr.seniority.distribution) == 10
    assert computed_jr.seniority.confirmed_match_count == 3
    assert computed_jr.seniority.unknown_experience_count == 7
    # Salary recommendations strictly exclude unknown-level salaries when targeting Junior 0-2 yrs!
    assert computed_jr.compensation.usable_disclosed_count == 2
    assert computed_jr.compensation.salary_recommendation_available is False
    # Skill frequencies scope cleanly to the confirmed junior population (3) rather than unknown (10)
    assert computed_jr.skills.denominator_analyzed_count == 3

    # Mixed broad request uses all relevant observations and labels them explicitly as mixed-level
    broad_req = HiringRequest(role="Data Analyst", discipline="data", location="Bangalore", country_code="in")
    postings[0] = postings[0].model_copy(update={"title": "Senior Data Analyst"})
    extractions[0] = extractions[0].model_copy(update={"seniority": "senior", "seniority_evidence": "Senior Data Analyst"})
    computed_mixed = compute_all_metrics(
        relevant_postings=postings,
        parsed_request=broad_req,
        batch_analysis=batch_summary,
        search_attempts=[],
        raw_retrieved_count=10,
    )
    assert "mixed" in computed_mixed.compensation.scope_label.lower()
    assert computed_mixed.compensation.usable_disclosed_count == 9
    assert computed_mixed.compensation.salary_recommendation_available is True
    assert "mixed" in computed_mixed.compensation.population_note.lower()


def test_write_brief_catches_comp_denominator_mismatch_and_exposes_fallback_mode() -> None:
    postings = [
        JobPosting(
            posting_id=f"p-{i}",
            title="Senior Data Analyst" if i < 2 else "Data Analyst",
            country_code="in",
            description_snippet="Need SQL.",
            salary_min=1200000 if i < 5 else None,
            salary_max=1600000 if i < 5 else None,
            salary_prediction_status="disclosed" if i < 5 else "unknown",
            salary_currency="INR" if i < 5 else None,
            salary_period="annual" if i < 5 else None,
        )
        for i in range(50)
    ]
    batch_summary = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(
                posting_id=p.posting_id,
                skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")],
                seniority="senior" if i < 2 else "unknown",
                seniority_evidence="Senior Data Analyst" if i < 2 else "",
            )
            for i, p in enumerate(postings)
        ],
        analyzed_posting_ids=[p.posting_id for p in postings],
        total_postings=50,
        coverage_rate=1.0,
    )
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    computed = compute_all_metrics(
        relevant_postings=postings,
        parsed_request=req,
        batch_analysis=batch_summary,
        search_attempts=[],
        raw_retrieved_count=50,
    )

    bad_comp_draft = BriefDraft(
        summary="Retrieved 50 postings across Bangalore. Disclosed salaries exist in 5 of 50 postings.",
        insights=[
            MarketInsight(
                category="demand",
                finding="Retrieved 50 unique relevant postings.",
                confidence="High",
                evidence_count=50,
                denominator=50,
                supporting_posting_ids=[p.posting_id for p in postings],
            ),
            MarketInsight(
                category="compensation",
                finding="5 usable disclosed salaries had median INR 1,400,000.",
                confidence="Low",
                evidence_count=5,
                denominator=5,  # Bugs like LLM putting 5 instead of 50!
                supporting_posting_ids=[f"p-{i}" for i in range(5)],
            ),
        ],
        suggested_job_title="Data Analyst",
        salary_band_note="INR 1,400,000",
        top_skills=["SQL"],
        hiring_outlook="Competitive",
        outlook_reason="Directional assessment across 50 postings.",
    )
    errs = _validate_draft(
        bad_comp_draft,
        computed,
        {"relevant_postings": postings},
        {p.posting_id for p in postings},
        set(computed.compensation.supporting_posting_ids),
        {p.posting_id for p in postings},
    )
    assert any("denominator (5) != verified compensation denominator (50)" in e for e in errs)

    class _AlwaysWrongDenomLLM:
        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            return RunnableLambda(lambda _: bad_comp_draft)

    res_fallback = write_brief(
        {
            "raw_request": "Data Analyst, Bangalore",
            "parsed_request": req,
            "relevant_postings": postings,
            "computed_metrics": computed,
            "http_requests_used": 1,
        },
        llm=_AlwaysWrongDenomLLM(),
        settings=Settings(),
    )
    fb_brief: MarketBrief = res_fallback["final_brief"]
    assert fb_brief.run_notes.report_generation_mode == "deterministic_fallback"
    assert fb_brief.run_notes.report_fallback_reason is not None
    assert "50" in str([i.denominator for i in fb_brief.insights if i.category == "compensation"])

    # When LLM fixes denominator=50 cleanly, report_generation_mode == "accepted_llm_draft"
    fixed_draft = bad_comp_draft.model_copy(
        update={
            "insights": [
                bad_comp_draft.insights[0],
                bad_comp_draft.insights[1].model_copy(update={"denominator": 50}),
            ]
        }
    )

    class _AcceptedLLM:
        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            return RunnableLambda(lambda _: fixed_draft)

    res_ok = write_brief(
        {
            "raw_request": "Data Analyst, Bangalore",
            "parsed_request": req,
            "relevant_postings": postings,
            "computed_metrics": computed,
            "http_requests_used": 1,
        },
        llm=_AcceptedLLM(),
        settings=Settings(),
    )
    assert res_ok["final_brief"].run_notes.report_generation_mode == "accepted_llm_draft"
    assert res_ok["final_brief"].run_notes.report_fallback_reason is None


def test_year_only_constraints_exclude_senior_and_reject_grazing_ranges() -> None:
    req_yrs = HiringRequest(
        role="Data Analyst",
        discipline="data",
        location="Bangalore",
        country_code="in",
        seniority=None,
        min_experience_years=0,
        max_experience_years=2,
    )
    plan_yrs = SearchPlan(
        primary_role="Data Analyst",
        title_variants=["Data Analyst"],
        country_code="in",
        location="Bangalore",
        min_experience_years=0,
        max_experience_years=2,
    )
    p_sr = JobPosting(
        posting_id="sr-no-yrs",
        title="Senior Data Analyst",
        location_display="Bangalore",
        country_code="in",
        description_snippet="Lead analytics with SQL.",
    )
    assert is_relevant_posting(p_sr, req_yrs, plan_yrs) is False
    bad_tool, _ = _validate_tool_call(
        {
            "name": "search_adzuna_jobs",
            "args": {
                "what": "Senior Data Analyst",
                "where": "Bangalore",
                "country_code": "in",
                "page": 1,
                "results_per_page": 50,
                "max_days_old": 30,
            },
        },
        plan_yrs,
        req_yrs,
        Settings(),
        attempted_queries=set(),
    )
    assert bad_tool is None

    # Critical #1 & #2: Senior + 2-5 yrs OR Data Analyst + 2-4 yrs / 2+ yrs NOT confirmed for 0-2 yrs!
    sr_2_5 = classify_posting_seniority_and_experience("Senior Data Analyst", "2-5 years SQL")
    assert sr_2_5.match_status(req_yrs) == "conflicting"

    jr_req = HiringRequest(
        role="Junior Data Analyst",
        discipline="data",
        location="Bangalore",
        country_code="in",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )
    grazing_2_4 = classify_posting_seniority_and_experience("Data Analyst", "Requires 2-4 years experience")
    assert grazing_2_4.match_status(jr_req) != "confirmed_match"
    open_2_plus = classify_posting_seniority_and_experience("Data Analyst", "Requires 2+ years experience")
    assert open_2_plus.match_status(jr_req) != "confirmed_match"


def test_ambiguous_snippet_markers_preserve_years_and_associate_distinct_from_unknown() -> None:
    # Critical #4: Multiple seniority markers in snippet do NOT discard explicit years!
    ev_amb = classify_posting_seniority_and_experience(
        "Data Analyst",
        "0-2 years experience. Report to Senior Lead analytics team.",
    )
    assert ev_amb.min_experience_years == 0 and ev_amb.max_experience_years == 2

    ev_5_amb = classify_posting_seniority_and_experience(
        "Data Analyst",
        "Requires 5+ years experience partnering with Junior and Senior analysts.",
    )
    assert ev_5_amb.min_experience_years == 5
    jr_req = HiringRequest(role="Junior Data Analyst", location="Bangalore", country_code="in", seniority="junior")
    assert ev_5_amb.match_status(jr_req) == "conflicting"

    # Critical #3: Untargeted mixed request keeps unknown_experience_count ONLY for unstated postings!
    postings = [
        JobPosting(posting_id="s1", title="Senior Data Analyst", country_code="in", description_snippet="SQL"),
        JobPosting(posting_id="a1", title="Associate Data Analyst", country_code="in", description_snippet="SQL"),
        JobPosting(posting_id="u1", title="Data Analyst", country_code="in", description_snippet="SQL"),
    ]
    batch = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(posting_id="s1", seniority="senior", seniority_evidence="Senior Data Analyst"),
            PostingExtraction(posting_id="a1", seniority="associate", seniority_evidence="Associate Data Analyst"),
            PostingExtraction(posting_id="u1", seniority="unknown"),
        ],
        analyzed_posting_ids=["s1", "a1", "u1"],
        total_postings=3,
        coverage_rate=1.0,
    )
    broad_req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    sm_broad = compute_seniority_metrics(postings, broad_req, batch)
    assert sm_broad.unknown_experience_count == 1
    assert sm_broad.confirmed_match_count == 0

    # Targeted junior sees Associate counted as other explicit level, NOT "unknown_experience"
    sm_jr = compute_seniority_metrics(postings, jr_req, batch)
    assert sm_jr.unknown_experience_count == 1
    assert sm_jr.conflicting_count == 1  # s1 excluded if present in pool


def test_intake_selector_precedence_batch_all_failed_and_seniority_draft_validation() -> None:
    # Important #1 & #2: Unified precedence ("Junior Associate", "Management Trainee") & UI selector never overrides NL
    assert extract_request_seniority_and_experience("Junior Associate Data Analyst, Bangalore")[0] == "junior"
    assert extract_request_seniority_and_experience("Management Trainee, Bangalore")[0] == "entry"
    assert extract_request_seniority_and_experience("Data Analyst, 3 years experience")[1] == 3

    out_nl_priority = intake_and_assess(
        {"raw_request": "Junior Data Analyst, Bangalore", "requested_seniority": "Senior"},
        llm=_FixtureLLM(),
        settings=Settings(),
    )
    assert out_nl_priority["parsed_request"].seniority == "junior"

    # Important #4: All batches failing in batch_analysis yields denominator=0, has_evidence=False (no fallback to raw relevant)
    p1 = JobPosting(posting_id="x1", title="Senior Data Analyst", country_code="in")
    failed_batch = BatchAnalysisSummary(
        extractions=[],
        analyzed_posting_ids=[],
        failed_posting_ids=["x1"],
        total_postings=1,
        coverage_rate=0.0,
    )
    sm_failed = compute_seniority_metrics([p1], HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"), failed_batch)
    assert sm_failed.denominator_count == 0
    assert sm_failed.has_evidence is False

    # Critical #5: Seniority claim citing wrong bucket count or wrong IDs fails _validate_draft!
    p_sr = [JobPosting(posting_id=f"s-{i}", title="Senior Data Analyst", country_code="in", description_snippet="SQL") for i in range(3)]
    p_un = [JobPosting(posting_id=f"u-{i}", title="Data Analyst", country_code="in", description_snippet="SQL") for i in range(7)]
    all_p = p_sr + p_un
    batch_10 = BatchAnalysisSummary(
        extractions=[
            *(PostingExtraction(posting_id=p.posting_id, seniority="senior", seniority_evidence="Senior Data Analyst", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]) for p in p_sr),
            *(PostingExtraction(posting_id=p.posting_id, seniority="unknown", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]) for p in p_un),
        ],
        analyzed_posting_ids=[p.posting_id for p in all_p],
        total_postings=10,
        coverage_rate=1.0,
    )
    req_b = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    computed_10 = compute_all_metrics(relevant_postings=all_p, parsed_request=req_b, batch_analysis=batch_10, search_attempts=[], raw_retrieved_count=10)
    hallucinated_sen = BriefDraft(
        summary="Retrieved 10 mixed-level postings in Bangalore.",
        insights=[
            MarketInsight(
                category="seniority",
                finding="Senior postings account for 7 of 10 analyzed postings (70.0%).",
                confidence="Low",
                evidence_count=7,
                denominator=10,
                supporting_posting_ids=[p.posting_id for p in p_un],
            )
        ],
        suggested_job_title="Data Analyst",
        salary_band_note="Unavailable",
        top_skills=["SQL"],
        hiring_outlook="Competitive",
        outlook_reason="Mixed-level demand assessment across 10 postings.",
    )
    errs = _validate_draft(
        hallucinated_sen,
        computed_10,
        {"relevant_postings": all_p},
        {p.posting_id for p in all_p},
        set(),
        {p.posting_id for p in all_p},
    )
    assert errs, "Must reject seniority insight binding Senior label to count=7 / unknown IDs!"


def test_phase4d_task1_senior_manager_symmetric_bounds_aliases_and_strict_sufficiency() -> None:
    from talent_scout.analytics import (
        classify_seniority_label_from_text,
        compute_skill_metrics,
        normalize_skill_name,
        verify_skill_evidence,
    )
    from talent_scout.nodes.filtering import (
        evaluate_search_termination,
        filter_and_dedupe,
        route_after_filter,
    )

    # 1. Senior Manager -> lead_management rather than senior
    cat_sm, _ = classify_seniority_label_from_text("Senior Manager, Analytics")
    assert cat_sm == "lead_management"
    assert extract_request_seniority_and_experience("Sr. Manager Data Science, Bangalore")[0] == "lead_management"

    # 2. Symmetric lower-edge grazing: 0-2 years does not confirm match for 2-5 years target
    mid_2_5_req = HiringRequest(
        role="Data Analyst",
        location="Bangalore",
        country_code="in",
        min_experience_years=2,
        max_experience_years=5,
    )
    ev_0_2 = classify_posting_seniority_and_experience("Data Analyst", "0-2 years experience")
    assert ev_0_2.match_status(mid_2_5_req) != "confirmed_match"
    ev_2_5 = classify_posting_seniority_and_experience("Data Analyst", "2-5 years experience")
    assert ev_2_5.match_status(mid_2_5_req) == "confirmed_match"

    # 3. Safe aliases without double counting and keeping AI separate from Generative AI
    assert normalize_skill_name("ai") == "AI"
    assert normalize_skill_name("Artificial Intelligence") == "AI"
    assert normalize_skill_name("Generative AI") == "Generative AI"
    assert normalize_skill_name("data modeling") == "Data Modeling"
    assert normalize_skill_name("data modelling") == "Data Modeling"

    # Standalone AI must NOT pass verification from text that only says "Generative AI"
    assert verify_skill_evidence("AI", "Generative AI systems", "Build Generative AI systems") is False
    assert verify_skill_evidence("AI", "AI and Artificial Intelligence", "Applied AI and Artificial Intelligence") is True

    ai_postings = [
        JobPosting(posting_id="p1", title="Data Analyst", country_code="in", description_snippet="AI, Artificial Intelligence, Generative AI, data modeling, data modelling"),
    ]
    ai_batch = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(
                posting_id="p1",
                skills=[
                    ExtractedSkill(skill="AI", evidence_snippet="AI"),
                    ExtractedSkill(skill="Artificial Intelligence", evidence_snippet="Artificial Intelligence"),
                    ExtractedSkill(skill="Generative AI", evidence_snippet="Generative AI"),
                    ExtractedSkill(skill="data modeling", evidence_snippet="data modeling"),
                    ExtractedSkill(skill="data modelling", evidence_snippet="data modelling"),
                ],
            )
        ],
        analyzed_posting_ids=["p1"],
        total_postings=1,
        coverage_rate=1.0,
    )
    sk_res = compute_skill_metrics(ai_postings, ai_batch)
    sk_counts = {m.skill: m.posting_count for m in sk_res.skills}
    assert sk_counts == {"AI": 1, "Data Modeling": 1, "Generative AI": 1}

    # 4. Seniority validation rejects false count on category missing from distribution (e.g. Mid-level)
    p_mix = [
        JobPosting(posting_id="s1", title="Senior Data Analyst", country_code="in", description_snippet="Senior Data Analyst SQL"),
        JobPosting(posting_id="a1", title="Associate Data Analyst", country_code="in", description_snippet="Associate Data Analyst SQL"),
        JobPosting(posting_id="u1", title="Data Analyst", country_code="in", description_snippet="SQL"),
    ]
    b_mix = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(posting_id="s1", seniority="senior", seniority_evidence="Senior Data Analyst"),
            PostingExtraction(posting_id="a1", seniority="associate", seniority_evidence="Associate Data Analyst"),
            PostingExtraction(posting_id="u1", seniority="unknown"),
        ],
        analyzed_posting_ids=["s1", "a1", "u1"],
        total_postings=3,
        coverage_rate=1.0,
    )
    req_jr = HiringRequest(role="Junior Data Analyst", location="Bangalore", country_code="in", seniority="junior")
    comp_mix = compute_all_metrics(relevant_postings=p_mix, parsed_request=req_jr, batch_analysis=b_mix, search_attempts=[], raw_retrieved_count=3)
    bad_mid_draft = BriefDraft(
        summary="Retrieved 3 postings for Junior Data Analyst.",
        insights=[
            MarketInsight(
                category="seniority",
                finding="Mid-level postings account for 2 of 3 analyzed postings.",
                confidence="Low",
                evidence_count=2,
                denominator=3,
                supporting_posting_ids=["s1", "a1"],
            )
        ],
        suggested_job_title="Junior Data Analyst",
        salary_band_note="Unavailable",
        top_skills=[],
        hiring_outlook="Competitive",
        outlook_reason="Low sample; demand only.",
    )
    assert _validate_draft(bad_mid_draft, comp_mix, {"relevant_postings": p_mix}, {"s1", "a1", "u1"}, set(), set())

    # 5. Strict targeted sufficiency excludes unknown-experience postings from MIN_RELEVANT_POSTINGS
    strict_settings = Settings(min_relevant_postings=2, max_search_retries=2, max_http_requests_per_run=4)
    strict_req = HiringRequest(
        role="Junior Data Analyst",
        discipline="data",
        location="Bangalore",
        country_code="in",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
    )
    unknown_batch = [
        JobPosting(posting_id=f"u-{i}", title="Data Analyst", location_display="Bangalore", country_code="in", description_snippet="SQL dashboards")
        for i in range(4)
    ]
    senior_conflict = [
        JobPosting(posting_id="sr-c1", title="Senior Data Analyst", location_display="Bangalore", country_code="in", description_snippet="5+ years SQL")
    ]
    plan = SearchPlan(
        primary_role="Junior Data Analyst",
        title_variants=["Junior Data Analyst", "Data Analyst"],
        country_code="in",
        location="Bangalore",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
        max_days_old=30,
        target_postings=50,
    )
    f_state = {
        "parsed_request": strict_req,
        "search_plan": plan,
        "retrieved_postings": unknown_batch + senior_conflict,
        "relevant_postings": [],
        "seen_posting_keys": [],
        "search_retry_count": 0,
        "http_requests_used": 1,
    }
    f_out = filter_and_dedupe(f_state, settings=strict_settings)
    fs = f_out["filter_stats"]
    assert fs.relevant_count == 4
    assert fs.confirmed_experience_count == 0
    assert fs.unknown_experience_count == 4
    assert fs.conflicting_experience_count == 1
    should_stop, stop_reason = evaluate_search_termination({**f_state, **f_out}, strict_settings)
    assert should_stop is False
    assert route_after_filter({**f_state, **f_out}, settings=strict_settings) == "plan_search"

    # Adding 2 confirmed matches reaches strict threshold
    confirmed_batch = [
        JobPosting(posting_id="jr-ok-1", title="Junior Data Analyst", location_display="Bangalore", country_code="in", description_snippet="0-2 years SQL"),
        JobPosting(posting_id="jr-ok-2", title="Junior Data Analyst", location_display="Bangalore", country_code="in", description_snippet="1-2 years Python"),
    ]
    f_out2 = filter_and_dedupe(
        {
            **f_state,
            **f_out,
            "retrieved_postings": confirmed_batch,
            "http_requests_used": 2,
            "search_retry_count": 1,
        },
        settings=strict_settings,
    )
    fs2 = f_out2["filter_stats"]
    assert fs2.confirmed_experience_count == 2
    assert fs2.unknown_experience_count == 4
    assert fs2.conflicting_experience_count == 1
    stop2, reason2 = evaluate_search_termination({**f_state, **f_out, **f_out2}, strict_settings)
    assert stop2 is True and reason2 == "sufficient_relevant_postings"


def test_targeted_zero_confirmed_matches_excludes_unconfirmed_skills_and_marks_provisional() -> None:
    from streamlit.testing.v1 import AppTest

    from talent_scout.nodes.brief import _finalize_brief
    from talent_scout.schemas import FilterStats

    req = HiringRequest(
        role="Mechanical Engineer",
        discipline="Mechanical",
        location="Austin",
        country_code="us",
        seniority="entry",
        min_experience_years=0,
        max_experience_years=2,
    )
    postings = [
        JobPosting(
            posting_id=f"u-{i}",
            title="Mechanical Engineer",
            location_display="Austin, TX",
            country_code="us",
            description_snippet="SolidWorks, FEA, and CAD tools.",
        )
        for i in range(6)
    ]
    batch_summary = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(
                posting_id=p.posting_id,
                skills=[ExtractedSkill(skill="SolidWorks", evidence_snippet="SolidWorks")],
                seniority="unknown",
            )
            for p in postings
        ],
        analyzed_posting_ids=[p.posting_id for p in postings],
        total_postings=6,
        coverage_rate=1.0,
    )
    computed = compute_all_metrics(
        relevant_postings=postings,
        parsed_request=req,
        batch_analysis=batch_summary,
        search_attempts=[],
        raw_retrieved_count=6,
    )
    assert computed.skills.denominator_analyzed_count == 0
    assert computed.skills.skills == []
    assert "0 confirmed matching" in computed.skills.scope_note
    assert any(
        "withheld rather than mixed with unlabelled postings" in note
        for note in computed.overall_limitations
    )

    draft = BriefDraft(
        summary="Found 6 relevant postings with 0 confirmed 0-2y matches.",
        insights=[
            MarketInsight(
                category="demand",
                finding="Found 6 relevant postings.",
                confidence="Low",
                evidence_count=6,
                denominator=6,
                supporting_posting_ids=[p.posting_id for p in postings],
            )
        ],
        suggested_job_title="Mechanical Engineer",
        salary_band_note="Unavailable",
        top_skills=["SolidWorks"],
        hiring_outlook="Favourable",
        outlook_reason="Favourable volume overall.",
    )
    state_0: dict[str, Any] = {
        "raw_request": "Mechanical Engineer in Austin 0-2 years",
        "parsed_request": req,
        "relevant_postings": postings,
        "filter_stats": FilterStats(relevant_count=6, unknown_experience_count=6),
        "batch_analysis": batch_summary,
        "computed_metrics": computed,
        "search_attempts": [],
    }
    brief = _finalize_brief(draft, computed, state_0, settings=Settings())
    assert brief.recommendations.top_skills == []
    assert brief.hiring_outlook == "Competitive"
    assert brief.outlook_is_provisional is True
    assert "0 of 6" in brief.outlook_reason

    class _StaticBriefLLM:
        def __init__(self, target_draft: BriefDraft) -> None:
            self._draft = target_draft

        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            return RunnableLambda(lambda _: self._draft)

    # Exercise genuine write_brief node path with 0 confirmed skills & Favourable LLM draft.
    node_out = write_brief(state_0, llm=_StaticBriefLLM(draft), settings=Settings())
    written_brief: MarketBrief = node_out["final_brief"]
    assert written_brief.recommendations.top_skills == []
    assert written_brief.hiring_outlook == "Competitive"
    assert written_brief.outlook_is_provisional is True
    assert "0 of 6" in written_brief.outlook_reason
    assert any(
        "withheld rather than mixed with unlabelled postings" in lim
        for lim in written_brief.run_notes.errors_and_limitations
    )

    # Exercise 1..4 confirmed matches (< 5 sparse targeted threshold) with 0 extracted skills.
    sparse_extractions = [
        PostingExtraction(
            posting_id=postings[i].posting_id,
            skills=[],
            seniority="entry" if i < 2 else "unknown",
            min_experience_years=0 if i < 2 else None,
            max_experience_years=2 if i < 2 else None,
            seniority_evidence="Mechanical Engineer" if i < 2 else "",
        )
        for i in range(6)
    ]
    sparse_batch = BatchAnalysisSummary(
        extractions=sparse_extractions,
        analyzed_posting_ids=[p.posting_id for p in postings],
        total_postings=6,
        coverage_rate=1.0,
    )
    computed_2 = compute_all_metrics(
        relevant_postings=postings,
        parsed_request=req,
        batch_analysis=sparse_batch,
        search_attempts=[],
        raw_retrieved_count=6,
    )
    assert computed_2.seniority is not None
    assert computed_2.seniority.confirmed_match_count == 2
    assert computed_2.skills.denominator_analyzed_count == 2
    assert computed_2.skills.skills == []
    brief_2 = write_brief(
        {
            **state_0,
            "filter_stats": FilterStats(relevant_count=6, confirmed_experience_count=2, unknown_experience_count=4),
            "batch_analysis": sparse_batch,
            "computed_metrics": computed_2,
        },
        llm=_StaticBriefLLM(
            draft.model_copy(
                update={
                    "summary": "Found 6 relevant postings across 2 confirmed 0-2y matches.",
                    "top_skills": [],
                }
            )
        ),
        settings=Settings(),
    )["final_brief"]
    assert brief_2.hiring_outlook == "Competitive"
    assert brief_2.outlook_is_provisional is True
    assert "only 2 of 6" in brief_2.outlook_reason

    # Verify Streamlit rendering displays BOTH empty-skills notice AND targeted scope caption.
    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20).run()
    at.session_state["execution_status"] = "completed"
    at.session_state["latest_brief"] = brief_2
    at.session_state["chat_messages"] = [
        {"role": "user", "kind": "text", "content": "Mechanical Engineer in Austin 0-2 years"},
        {
            "role": "assistant",
            "kind": "report",
            "brief": brief_2,
            "state": None,
            "telemetry": None,
            "is_saved_sample": False,
            "saved_timestamp": None,
            "saved_notes": None,
        },
    ]
    at.run()
    assert not at.exception
    info_texts = [el.value for el in at.main.info]
    caption_texts = [el.value for el in at.main.caption]
    assert any("No verified skills were extracted within the confirmed scope." in txt for txt in info_texts)
    assert any(brief_2.skill_metrics.scope_note in txt for txt in caption_texts)
