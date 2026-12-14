"""TDD tests for pure Python demand, compensation, skill, and confidence analytics."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from talent_scout.analytics import (
    compute_compensation_metrics,
    compute_demand_confidence,
    compute_demand_metrics,
    compute_skill_metrics,
    normalize_skill_name,
)
from talent_scout.schemas import (
    BatchAnalysisSummary,
    ExtractedSkill,
    HiringRequest,
    JobPosting,
    PostingExtraction,
    SearchAttemptRecord,
)


def test_demand_metrics_uses_utc_reference_and_never_sums_overlapping_provider_totals() -> None:
    ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    postings = [
        JobPosting(
            posting_id="1",
            title="Data Analyst",
            company="Acme Corp",
            country_code="in",
            created_at="2026-12-10T12:00:00Z",  # 3 days -> <=7
        ),
        JobPosting(
            posting_id="2",
            title="Data Analyst",
            company="Acme Corp",
            country_code="in",
            created_at="2026-11-25T12:00:00Z",  # 18 days -> 8..30
        ),
        JobPosting(
            posting_id="3",
            title="Data Analyst",
            company="Beta Labs",
            country_code="in",
            created_at="2026-10-01T12:00:00Z",  # >30
        ),
        JobPosting(
            posting_id="4",
            title="Data Analyst",
            company="Confidential",
            country_code="in",
            created_at="not-a-date",
        ),
    ]
    attempts = [
        SearchAttemptRecord(
            round_index=1,
            what="Data Analyst",
            where="Bangalore",
            country_code="in",
            page=1,
            results_per_page=50,
            max_days_old=30,
            raw_returned=4,
            status_code=200,
            total_reported_count=201,
        ),
        SearchAttemptRecord(
            round_index=2,
            what="Data Analyst",
            where="Bangalore",
            country_code="in",
            page=2,
            results_per_page=50,
            max_days_old=30,
            raw_returned=0,
            status_code=200,
            total_reported_count=201,
        ),
        SearchAttemptRecord(
            round_index=2,
            what="BI Analyst",
            where="Bangalore",
            country_code="in",
            page=1,
            results_per_page=50,
            max_days_old=60,
            raw_returned=1,
            status_code=200,
            total_reported_count=85,
        ),
    ]
    analysis = BatchAnalysisSummary(
        analyzed_posting_ids=["1", "2", "3"],
        total_postings=4,
        coverage_rate=0.75,
    )
    demand = compute_demand_metrics(
        postings,
        analysis,
        attempts,
        raw_retrieved_count=5,
        reference_utc=ref,
    )
    assert demand.unique_relevant_count == 4
    assert demand.successfully_analyzed_count == 3
    assert demand.raw_retrieved_count == 5
    # Two distinct query shapes -> 2 entries, NOT summed to 286 or 487
    assert len(demand.provider_reported_counts_by_query) == 2
    assert demand.distinct_known_employers == 2
    assert demand.unknown_employer_count == 1
    assert demand.top_employers[0].employer == "Acme Corp"
    assert demand.top_employers[0].posting_count == 2
    assert demand.recency_last_7_days == 1
    assert demand.recency_8_to_30_days == 1
    assert demand.recency_over_30_days == 1
    assert demand.valid_date_count == 3
    assert demand.missing_or_invalid_date_count == 1
    assert demand.oldest_posting_date == "2026-10-01T12:00:00Z"
    assert demand.newest_posting_date == "2026-12-10T12:00:00Z"


def test_compensation_excludes_predicted_unknown_invalid_and_incompatible_salaries() -> None:
    req = HiringRequest(role="Mechanical Engineer", location="Austin", country_code="us")
    postings = [
        # 1. Disclosed annual range -> midpoint (100k, 140k) = 120,000
        JobPosting(
            posting_id="d1",
            title="Mech Eng",
            country_code="us",
            salary_min=100000,
            salary_max=140000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
        # 2. Disclosed full-time hourly -> $50/hr * 2080 = 104,000
        JobPosting(
            posting_id="d2",
            title="Mech Eng",
            country_code="us",
            salary_min=50,
            salary_max=50,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="hourly",
            contract_time="full_time",
        ),
        # 3. Disclosed monthly -> $8000/mo * 12 = 96,000
        JobPosting(
            posting_id="d3",
            title="Mech Eng",
            country_code="us",
            salary_min=8000,
            salary_max=8000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            description_snippet="Pay is $8,000 per month.",
        ),
        # 4. One-sided disclosed range (min only) -> 80,000
        JobPosting(
            posting_id="d4",
            title="Mech Eng",
            country_code="us",
            salary_min=80000,
            salary_max=None,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
        # 5. Disclosed annual point -> 160,000
        JobPosting(
            posting_id="d5",
            title="Mech Eng",
            country_code="us",
            salary_min=160000,
            salary_max=160000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
        # 6. Predicted -> MUST BE EXCLUDED
        JobPosting(
            posting_id="p1",
            title="Mech Eng",
            country_code="us",
            salary_min=999999,
            salary_max=999999,
            salary_is_predicted_raw="1",
            salary_prediction_status="predicted",
            salary_currency="USD",
        ),
        # 7. Unknown provenance -> MUST BE EXCLUDED
        JobPosting(
            posting_id="u1",
            title="Mech Eng",
            country_code="us",
            salary_min=999999,
            salary_max=999999,
            salary_is_predicted_raw=None,
            salary_prediction_status="unknown",
            salary_currency="USD",
        ),
        # 8. Invalid range (min > max)
        JobPosting(
            posting_id="bad1",
            title="Mech Eng",
            country_code="us",
            salary_min=150000,
            salary_max=100000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
        ),
        # 9. Incompatible currency (INR in US request)
        JobPosting(
            posting_id="cur1",
            title="Mech Eng",
            country_code="us",
            salary_min=1200000,
            salary_max=1500000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="INR",
        ),
        # 10. Unestablished pay period (small number < 5000 with no period cue)
        JobPosting(
            posting_id="per1",
            title="Mech Eng",
            country_code="us",
            salary_min=60,
            salary_max=80,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            description_snippet="Competitive pay with benefits.",
        ),
        # 11. Missing salary
        JobPosting(posting_id="m1", title="Mech Eng", country_code="us"),
    ]
    comp = compute_compensation_metrics(postings, req)
    assert comp.total_relevant_postings == 11
    assert comp.disclosed_count == 8  # d1..d5 + bad1 + cur1 + per1
    assert comp.predicted_count == 1
    assert comp.unknown_provenance_count == 1
    assert comp.missing_salary_count == 1
    assert comp.invalid_salary_count == 1
    assert comp.incompatible_currency_or_period_count == 2
    assert comp.usable_disclosed_count == 5
    assert comp.supporting_posting_ids == ["d1", "d2", "d3", "d4", "d5"]
    # Sorted usable annual salaries: [80000, 96000, 104000, 120000, 160000]
    assert comp.median_annual == 104000.0
    assert comp.p25_annual == 96000.0
    assert comp.p75_annual == 120000.0
    assert comp.salary_recommendation_available is True
    assert comp.confidence == "Low"  # 5 < 10 usable observations


def test_compensation_zero_and_single_and_below_five_observations() -> None:
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    zero_comp = compute_compensation_metrics([], req)
    assert zero_comp.usable_disclosed_count == 0
    assert zero_comp.median_annual is None
    assert zero_comp.p25_annual is None
    assert zero_comp.salary_recommendation_available is False

    one_comp = compute_compensation_metrics(
        [
            JobPosting(
                posting_id="o1",
                title="Data Analyst",
                country_code="in",
                salary_min=1000000,
                salary_max=1200000,
                salary_is_predicted_raw="0",
                salary_prediction_status="disclosed",
                salary_currency="INR",
                salary_period="annual",
            )
        ],
        req,
    )
    assert one_comp.usable_disclosed_count == 1
    assert one_comp.median_annual == 1100000.0
    assert one_comp.p25_annual == 1100000.0
    assert one_comp.p75_annual == 1100000.0
    assert one_comp.salary_recommendation_available is False
    assert one_comp.confidence == "Low"


@pytest.mark.parametrize(
    ("usable", "total", "expected_conf"),
    [
        (30, 60, "High"),    # 30 >= 30 and 50.0% >= 50%
        (30, 61, "Medium"),  # 30 >= 30 but 49.18% < 50% -> Medium
        (10, 50, "Medium"),  # 10 >= 10 and 20.0% >= 20%
        (10, 51, "Low"),     # 10 >= 10 but 19.6% < 20% -> Low
        (9, 10, "Low"),      # 9 < 10 even with 90% -> Low
    ],
)
def test_compensation_confidence_boundary_conditions(
    usable: int, total: int, expected_conf: str
) -> None:
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    postings = [
        JobPosting(
            posting_id=f"u-{i}",
            title="Data Analyst",
            country_code="in",
            salary_min=1000000,
            salary_max=1200000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="INR",
            salary_period="annual",
        )
        for i in range(usable)
    ] + [
        JobPosting(posting_id=f"m-{i}", title="Data Analyst", country_code="in")
        for i in range(total - usable)
    ]
    comp = compute_compensation_metrics(postings, req)
    assert comp.confidence == expected_conf


def test_skill_normalization_and_partial_denominator_and_once_per_posting() -> None:
    assert normalize_skill_name("Postgres") == "PostgreSQL"
    assert normalize_skill_name("K8s") == "Kubernetes"
    assert normalize_skill_name("JS") == "JavaScript"
    assert normalize_skill_name("MS Excel") == "Microsoft Excel"
    # Distinct technologies stay separate
    assert normalize_skill_name("Java") == "Java"
    assert normalize_skill_name("SQL") == "SQL"

    postings = [
        JobPosting(
            posting_id="1",
            title="Data Analyst",
            country_code="in",
            description_snippet="A" * 600,
        ),
        JobPosting(
            posting_id="2",
            title="Data Analyst",
            country_code="in",
            description_snippet="B" * 600,
        ),
        JobPosting(
            posting_id="3",
            title="Data Analyst",
            country_code="in",
            description_snippet="C" * 600,
        ),
    ]
    # 2 of 3 postings successfully analyzed; 1 failed -> denominator MUST be 2, not 3!
    analysis = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(
                posting_id="1",
                skills=[
                    ExtractedSkill(skill="Postgres", evidence_snippet="Postgres"),
                    ExtractedSkill(skill="PostgreSQL", evidence_snippet="PostgreSQL"),
                    ExtractedSkill(skill="Python", evidence_snippet="Python"),
                ],
            ),
            PostingExtraction(
                posting_id="2",
                skills=[ExtractedSkill(skill="PostgreSQL", evidence_snippet="PostgreSQL")],
            ),
        ],
        analyzed_posting_ids=["1", "2"],
        failed_posting_ids=["3"],
        total_postings=3,
        coverage_rate=2 / 3,
    )
    sm = compute_skill_metrics(postings, analysis)
    assert sm.denominator_analyzed_count == 2
    assert sm.failed_or_missing_postings == 1
    pg = next(s for s in sm.skills if s.skill == "PostgreSQL")
    py = next(s for s in sm.skills if s.skill == "Python")
    assert pg.posting_count == 2
    assert pg.percentage_of_analyzed == 100.0
    assert py.posting_count == 1
    assert py.percentage_of_analyzed == 50.0


def test_skill_confidence_caps_truncated_snippets_at_medium() -> None:
    # 30 postings with <=500 char descriptions -> capped at Medium despite n=30
    short_postings = [
        JobPosting(
            posting_id=f"s-{i}",
            title="Data Analyst",
            country_code="in",
            description_snippet="SQL Python" * 20,  # 200 chars <= 500
        )
        for i in range(30)
    ]
    analysis = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(posting_id=f"s-{i}", skills=[ExtractedSkill(skill="SQL")])
            for i in range(30)
        ],
        analyzed_posting_ids=[f"s-{i}" for i in range(30)],
        total_postings=30,
        coverage_rate=1.0,
    )
    assert compute_skill_metrics(short_postings, analysis).confidence == "Medium"

    # Full descriptions (>500 chars) with n=30 and 100% coverage -> High
    long_postings = [
        p.model_copy(update={"description_snippet": "SQL Python " * 80}) for p in short_postings
    ]
    assert compute_skill_metrics(long_postings, analysis).confidence == "High"


def test_demand_confidence_boundaries() -> None:
    from talent_scout.schemas import DemandMetrics

    base = DemandMetrics(
        unique_relevant_count=30,
        valid_date_count=23,  # 76.7% >= 75%
        reference_utc="2026-12-13T12:00:00Z",
    )
    assert compute_demand_confidence(base) == "High"
    assert compute_demand_confidence(base.model_copy(update={"valid_date_count": 20})) == "Medium"
    assert compute_demand_confidence(base.model_copy(update={"unique_relevant_count": 9})) == "Low"


def test_compensation_ignores_non_pay_frequency_words_like_monthly_kpi_or_daily_standup() -> None:
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    postings = [
        JobPosting(
            posting_id="kpi-1",
            title="Data Analyst",
            country_code="in",
            salary_min=1200000,
            salary_max=1600000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="INR",
            salary_period="annual",
            description_snippet="Build monthly KPI dashboards, weekly stakeholder reports, and join daily standups.",
        ),
        JobPosting(
            posting_id="sensor-1",
            title="Data Analyst",
            country_code="in",
            salary_min=1000000,
            salary_max=1000000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="INR",
            salary_period="annual",
            description_snippet="Analyze hourly sensor telemetry streams for manufacturing plants.",
        ),
        JobPosting(
            posting_id="pay-mo-1",
            title="Data Analyst",
            country_code="in",
            salary_min=100000,
            salary_max=100000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="INR",
            description_snippet="Compensation is INR 100,000 per month plus benefits.",
        ),
        # No salary_period AND no pay-period text cue -> MUST NOT guess annual from >=5000!
        JobPosting(
            posting_id="uncertain-1",
            title="Data Analyst",
            country_code="in",
            salary_min=60000,
            salary_max=80000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="INR",
            salary_period=None,
            description_snippet="Competitive pay with health benefits.",
        ),
        # Adzuna already normalized salary_period="annual" even though snippet mentions $50/hr
        JobPosting(
            posting_id="adz-annual-hr",
            title="Data Analyst",
            country_code="in",
            salary_min=1200000,
            salary_max=1200000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="INR",
            salary_period="annual",
            description_snippet="Equivalent to INR 600 per hour or INR 100,000 per month.",
        ),
    ]
    comp = compute_compensation_metrics(postings, req)
    assert comp.usable_disclosed_count == 4
    assert comp.incompatible_currency_or_period_count == 1
    # Usable annual salaries: [1_000_000, 1_200_000, 1_200_000, 1_400_000] -> median 1,200,000
    assert comp.median_annual == 1200000.0


def test_verify_skill_evidence_rejects_non_verbatim_quotes_and_merges_unaliased_casing() -> None:
    from talent_scout.analytics import verify_skill_evidence

    assert verify_skill_evidence("SQL", "10 years of SQL leadership", "Basic SQL required") is False
    assert verify_skill_evidence("SQL", "Basic   SQL", "Basic SQL\nrequired") is True
    assert verify_skill_evidence("SQL", "", "Basic SQL required") is False

    postings = [
        JobPosting(posting_id="1", title="Analyst", country_code="in", description_snippet="A" * 600),
        JobPosting(posting_id="2", title="Analyst", country_code="in", description_snippet="B" * 600),
    ]
    analysis = BatchAnalysisSummary(
        extractions=[
            PostingExtraction(posting_id="1", skills=[ExtractedSkill(skill="Pandas", evidence_snippet="Pandas")]),
            PostingExtraction(posting_id="2", skills=[ExtractedSkill(skill="pandas", evidence_snippet="pandas")]),
        ],
        analyzed_posting_ids=["1", "2"],
        total_postings=2,
        coverage_rate=1.0,
    )
    sm = compute_skill_metrics(postings, analysis)
    assert len(sm.skills) == 1
    assert sm.skills[0].posting_count == 2


def test_compensation_preserves_unusual_salary_and_discloses_noise() -> None:
    req = HiringRequest(role="Mechanical Engineer", location="Austin", country_code="us")
    postings = [
        JobPosting(
            posting_id="outlier-wide",
            title="Mechanical Engineer",
            country_code="us",
            salary_min=13000,
            salary_max=110000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="norm-1",
            title="Mechanical Engineer",
            country_code="us",
            salary_min=100000,
            salary_max=155000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="norm-2",
            title="Mechanical Engineer",
            country_code="us",
            salary_min=140000,
            salary_max=170000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="norm-3",
            title="Mechanical Engineer",
            country_code="us",
            salary_min=150000,
            salary_max=180000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="norm-4",
            title="Mechanical Engineer",
            country_code="us",
            salary_min=160000,
            salary_max=190000,
            salary_is_predicted_raw="0",
            salary_prediction_status="disclosed",
            salary_currency="USD",
            salary_period="annual",
        ),
    ]
    comp = compute_compensation_metrics(postings, req)
    assert comp.usable_disclosed_count == 5
    assert comp.min_annual == 61500.0
    assert any("preserved" in lim.lower() and "spread" in lim.lower() for lim in comp.limitations)
