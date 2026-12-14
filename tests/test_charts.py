"""TDD tests for pure Altair visualization builders."""

from __future__ import annotations

from talent_scout.charts import (
    build_compensation_range_chart,
    build_disclosure_bar_chart,
    build_disclosure_donut_chart,
    build_employers_bar_chart,
    build_experience_matching_donut_chart,
    build_recency_bar_chart,
    build_seniority_bar_chart,
    build_skills_bar_chart,
)
from talent_scout.schemas import (
    CompensationMetrics,
    DemandMetrics,
    EmployerCount,
    SeniorityBucketCount,
    SeniorityMetrics,
    SkillMetric,
    SkillMetrics,
)


def test_build_skills_bar_chart_handles_empty_and_preserves_denominator_and_labels() -> None:
    empty = SkillMetrics(denominator_analyzed_count=0, total_relevant_postings=0, skills=[])
    assert build_skills_bar_chart(empty) is None

    populated = SkillMetrics(
        denominator_analyzed_count=26,
        total_relevant_postings=26,
        skills=[
            SkillMetric(
                skill="New Product Introduction (NPI)",
                posting_count=4,
                percentage_of_analyzed=15.4,
                supporting_posting_ids=["1", "2", "3", "4"],
            ),
            SkillMetric(
                skill="FEA",
                posting_count=1,
                percentage_of_analyzed=3.8,
                supporting_posting_ids=["5"],
            ),
        ],
        confidence="Medium",
    )
    chart = build_skills_bar_chart(populated)
    assert chart is not None
    spec = chart.to_dict()
    spec_text = str(spec)
    assert "26 analyzed postings" in spec_text
    assert "New Product Introduction (NPI)" in spec_text
    # Ensure labelLimit keeps long skill names unclipped and explicit sort preserves order
    assert spec["layer"][0]["encoding"]["y"]["axis"]["labelLimit"] >= 200
    assert spec["layer"][0]["encoding"]["y"]["sort"] == [
        "New Product Introduction (NPI)",
        "FEA",
    ]

    # 100% skills should not generate a 120% axis tick, and tie order must remain as passed
    full_pct = SkillMetrics(
        denominator_analyzed_count=10,
        total_relevant_postings=10,
        skills=[
            SkillMetric(skill="data modeling", posting_count=10, percentage_of_analyzed=100.0, supporting_posting_ids=["1"]),
            SkillMetric(skill="Power BI", posting_count=10, percentage_of_analyzed=100.0, supporting_posting_ids=["2"]),
        ],
        confidence="Medium",
    )
    full_spec = build_skills_bar_chart(full_pct).to_dict()
    assert full_spec["layer"][0]["encoding"]["x"]["axis"]["values"] == [0, 25, 50, 75, 100]
    assert full_spec["layer"][0]["encoding"]["y"]["sort"] == ["data modeling", "Power BI"]


def test_build_compensation_range_chart_handles_missing_single_and_currency_formatting() -> None:
    missing = CompensationMetrics(
        total_relevant_postings=10,
        missing_salary_count=10,
        usable_disclosed_count=0,
        median_annual=None,
        target_currency="USD",
    )
    assert build_compensation_range_chart(missing) is None

    single = CompensationMetrics(
        total_relevant_postings=5,
        disclosed_count=1,
        usable_disclosed_count=1,
        median_annual=150000.0,
        p25_annual=150000.0,
        p75_annual=150000.0,
        min_annual=150000.0,
        max_annual=150000.0,
        target_currency="USD",
    )
    single_chart = build_compensation_range_chart(single)
    assert single_chart is not None
    assert "USD 150,000" in str(single_chart.to_dict())

    inr = CompensationMetrics(
        total_relevant_postings=50,
        disclosed_count=5,
        usable_disclosed_count=5,
        median_annual=1450000.0,
        p25_annual=1100000.0,
        p75_annual=1600000.0,
        min_annual=600000.0,
        max_annual=1950000.0,
        target_currency="INR",
    )
    inr_chart = build_compensation_range_chart(inr)
    assert inr_chart is not None
    inr_spec = inr_chart.to_dict()
    spec_str = str(inr_spec)
    assert "INR 1,450,000" in spec_str
    assert "INR 1,100,000" in spec_str
    assert "INR 1,600,000" in spec_str
    # Generous domain padding avoids P25/P75 edge clipping
    domain = inr_spec["layer"][0]["encoding"]["x"]["scale"]["domain"]
    span = 1950000.0 - 600000.0
    assert domain[0] <= 600000.0 - span * 0.25
    assert domain[1] >= 1950000.0 + span * 0.25


def test_build_disclosure_donut_chart_reconciles_counts_to_total() -> None:
    empty = CompensationMetrics(total_relevant_postings=0)
    assert build_disclosure_donut_chart(empty) is None

    austin = CompensationMetrics(
        total_relevant_postings=26,
        disclosed_count=9,
        usable_disclosed_count=9,
        predicted_count=17,
        missing_salary_count=0,
        unknown_provenance_count=0,
        target_currency="USD",
    )
    chart = build_disclosure_donut_chart(austin)
    assert chart is not None
    spec = chart.to_dict()
    rows = spec["data"]["values"]
    assert sum(r["Count"] for r in rows) == 26
    categories = {r["Category"] for r in rows}
    assert categories == {"Disclosed (usable)", "Predicted (excluded)"}


def test_build_employers_and_recency_charts() -> None:
    empty_dem = DemandMetrics(reference_utc="2026-12-13T12:00:00Z")
    assert build_employers_bar_chart(empty_dem) is None
    assert build_recency_bar_chart(empty_dem) is None

    demand = DemandMetrics(
        unique_relevant_count=26,
        successfully_analyzed_count=26,
        distinct_known_employers=2,
        top_employers=[
            EmployerCount(employer="Acutronic", posting_count=4, posting_ids=["1", "2", "3", "4"]),
            EmployerCount(employer="Apptronik", posting_count=2, posting_ids=["5", "6"]),
        ],
        recency_last_7_days=10,
        recency_8_to_30_days=14,
        recency_over_30_days=2,
        valid_date_count=26,
        reference_utc="2026-12-13T12:00:00Z",
    )
    emp_chart = build_employers_bar_chart(demand)
    rec_chart = build_recency_bar_chart(demand)
    assert emp_chart is not None and "Acutronic" in str(emp_chart.to_dict())
    assert rec_chart is not None and "<= 7 days" in str(rec_chart.to_dict())


def test_build_seniority_bar_chart_handles_historical_none_and_reconciles_labels() -> None:
    assert build_seniority_bar_chart(None) is None
    assert build_seniority_bar_chart(SeniorityMetrics(has_evidence=False, denominator_count=0)) is None

    sen = SeniorityMetrics(
        requested_scope_label="All experience levels (mixed/unspecified)",
        denominator_count=5,
        distribution=[
            SeniorityBucketCount(
                category="senior",
                label="Senior",
                posting_count=2,
                percentage_of_analyzed=40.0,
                supporting_posting_ids=["1", "2"],
            ),
            SeniorityBucketCount(
                category="unknown",
                label="Unknown / unstated",
                posting_count=3,
                percentage_of_analyzed=60.0,
                supporting_posting_ids=["3", "4", "5"],
            ),
        ],
        has_evidence=True,
    )
    chart = build_seniority_bar_chart(sen)
    assert chart is not None
    spec = chart.to_dict()
    assert "5 analyzed postings" in str(spec)
    assert spec["layer"][0]["encoding"]["y"]["axis"]["labelLimit"] >= 200
    assert spec["layer"][0]["encoding"]["y"]["sort"] == ["Senior", "Unknown / unstated"]


def test_build_experience_matching_donut_chart_reconciles_counts() -> None:
    assert build_experience_matching_donut_chart(None) is None
    assert (
        build_experience_matching_donut_chart(
            SeniorityMetrics(has_evidence=False, denominator_count=0)
        )
        is None
    )

    targeted = SeniorityMetrics(
        is_targeted_scope=True,
        requested_scope_label="0-2 years",
        denominator_count=50,
        confirmed_match_count=30,
        other_explicit_level_count=8,
        unknown_experience_count=12,
        conflicting_count=8,
        has_evidence=True,
        distribution=[
            SeniorityBucketCount(
                category="junior",
                label="Junior",
                posting_count=30,
                percentage_of_analyzed=60.0,
                supporting_posting_ids=["1"],
            ),
            SeniorityBucketCount(
                category="senior",
                label="Senior",
                posting_count=8,
                percentage_of_analyzed=16.0,
                supporting_posting_ids=["2"],
            ),
            SeniorityBucketCount(
                category="unknown",
                label="Unknown / unstated",
                posting_count=12,
                percentage_of_analyzed=24.0,
                supporting_posting_ids=["3"],
            ),
        ],
    )
    chart = build_experience_matching_donut_chart(targeted)
    assert chart is not None
    spec = chart.to_dict()
    rows = spec["data"]["values"] if "data" in spec else spec["datasets"][next(iter(spec["datasets"]))]
    assert sum(r["Count"] for r in rows) == 50
    assert "50" in str(spec)


def test_build_disclosure_bar_chart_reconciles_percentages() -> None:
    assert build_disclosure_bar_chart(CompensationMetrics(total_relevant_postings=0)) is None

    comp = CompensationMetrics(
        total_relevant_postings=30,
        disclosed_count=6,
        usable_disclosed_count=6,
        predicted_count=9,
        missing_salary_count=15,
        unknown_provenance_count=0,
        target_currency="INR",
    )
    chart = build_disclosure_bar_chart(comp)
    assert chart is not None
    spec = chart.to_dict()
    spec_text = str(spec)
    assert "Disclosed (usable)" in spec_text
    assert "Predicted (excluded)" in spec_text
    assert "Missing" in spec_text
    rows = spec.get("data", {}).get("values") or spec["datasets"][next(iter(spec["datasets"]))]
    assert sum(r["Count"] for r in rows) == 30
