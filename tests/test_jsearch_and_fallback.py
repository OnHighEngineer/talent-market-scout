"""TDD tests for OpenWeb Ninja JSearch search-v2 client, credits, normalization, and fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from pydantic import ValidationError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from talent_scout.config import Settings, load_settings, redact_secrets
from talent_scout.graph import build_graph
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import (
    BatchExtractionResult,
    BriefDraft,
    ExtractedSkill,
    HiringRequest,
    IntakeAssessment,
    JobSearchInput,
    MarketBrief,
    MarketInsight,
    PostingExtraction,
    SearchPlan,
)
from talent_scout.tools.adzuna import AdzunaClient, HttpBudgetTracker
from talent_scout.tools.jsearch import (
    JSEARCH_SEARCH_V2_URL,
    JSearchClient,
    JSearchCreditTracker,
    build_jsearch_query_params,
    normalize_jsearch_posting,
)


def test_settings_fallback_defaults_preserve_adzuna_and_honor_explicit_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "JSEARCH_API_KEY",
        "PRIMARY_JOBS_PROVIDER",
        "FALLBACK_JOBS_PROVIDER",
        "JOBS_FALLBACK_ENABLED",
        "ADZUNA_MAX_HTTP_REQUESTS_PER_RUN",
        "JSEARCH_MAX_HTTP_REQUESTS_PER_RUN",
        "JSEARCH_MAX_CREDITS_PER_RUN",
        "MAX_HTTP_REQUESTS_PER_RUN",
    ):
        monkeypatch.delenv(key, raising=False)

    # Without JSEARCH_API_KEY, default global budget preserves Adzuna-only 3 requests
    s_no_key = load_settings(load_env_file=False)
    assert s_no_key.jsearch_api_key is None
    assert s_no_key.max_http_requests_per_run == 3
    assert s_no_key.adzuna_max_http_requests_per_run == 3
    assert s_no_key.jsearch_max_http_requests_per_run == 1
    assert s_no_key.jsearch_max_credits_per_run == 5

    # With JSEARCH_API_KEY and fallback enabled, default proposes 4 unless explicitly constrained
    monkeypatch.setenv("JSEARCH_API_KEY", "js-secret-xyz")
    s_with_key = load_settings(load_env_file=False)
    assert s_with_key.max_http_requests_per_run == 4
    assert "js-secret-xyz" in s_with_key.secret_values()
    assert "[REDACTED]" in redact_secrets("failed key=js-secret-xyz", s_with_key)

    # Explicit smaller global budget MUST be honored without silently increasing it
    monkeypatch.setenv("MAX_HTTP_REQUESTS_PER_RUN", "2")
    s_small = load_settings(load_env_file=False)
    assert s_small.max_http_requests_per_run == 2


def test_jsearch_v2_endpoint_auth_cursor_and_credit_accounting() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if len(seen_requests) == 1:
            return httpx.Response(
                200,
                headers={
                    "x-ratelimit-requests-limit": "200",
                    "x-ratelimit-requests-remaining": "195",
                },
                json={
                    "status": "OK",
                    "request_id": "req-1",
                    "data": {
                        "cursor": "cur-page-6",
                        "jobs": [
                            {
                                "job_id": f"js-{i}",
                                "job_title": "Data Analyst",
                                "employer_name": f"Employer {i}",
                                "job_city": "Bengaluru",
                                "job_state": "Karnataka",
                                "job_country": "IN",
                                "job_description": "SQL, Python, AI dashboards with 1-2 years experience.",
                                "job_apply_link": f"https://aggregator.example/apply/{i}",
                                "apply_options": [
                                    {
                                        "publisher": "Company Site",
                                        "apply_link": f"https://careers.employer{i}.com/jobs/{i}",
                                        "is_direct": True,
                                    }
                                ],
                                "job_posted_at_datetime_utc": "2026-12-11T09:00:00Z",
                                "job_is_remote": False,
                                "job_min_salary": 800000,
                                "job_max_salary": 1200000,
                                "job_salary_currency": "INR",
                                "job_salary_period": "YEAR",
                                "job_salary_string": "INR 800,000 - 1,200,000 per year",
                                "job_required_experience": {
                                    "no_experience_required": False,
                                    "required_experience_in_months": 18,
                                    "experience_mentioned": True,
                                    "experience_preferred": False,
                                },
                            }
                            for i in range(12)
                        ],
                    },
                },
            )
        return httpx.Response(
            200,
            json={"status": "OK", "data": {"cursor": None, "jobs": []}},
        )

    client = JSearchClient(
        "live-jsearch-secret",
        max_http_attempts=1,
        transport=httpx.MockTransport(handler),
    )
    global_budget = HttpBudgetTracker(max_requests=4)
    provider_budget = HttpBudgetTracker(max_requests=2)
    credit_tracker = JSearchCreditTracker(max_credits=5)

    parsed_req = HiringRequest(
        role="Junior Data Analyst",
        discipline="data",
        location="Bangalore",
        country_code="in",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
        timeframe_days=14,
    )
    plan = SearchPlan(
        primary_role="Junior Data Analyst",
        title_variants=["Junior Data Analyst", "Data Analyst"],
        country_code="in",
        location="Bangalore",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
        max_days_old=14,
        target_postings=50,
    )
    search_in = JobSearchInput(
        what="Junior Data Analyst",
        where="Bangalore",
        country_code="in",
        max_days_old=14,
    )
    bundle1 = client.search(
        search_in,
        plan=plan,
        parsed_request=parsed_req,
        global_budget=global_budget,
        provider_budget=provider_budget,
        credit_tracker=credit_tracker,
        num_pages=3,
    )
    assert len(seen_requests) == 1
    req1 = seen_requests[0]
    assert str(req1.url).startswith(JSEARCH_SEARCH_V2_URL)
    assert req1.headers.get("x-api-key") == "live-jsearch-secret"
    assert "cursor" not in req1.url.params
    assert req1.url.params.get("num_pages") == "3"
    assert req1.url.params.get("country") == "in"
    assert req1.url.params.get("date_posted") == "month"
    assert bundle1.next_cursor == "cur-page-6"
    assert bundle1.total_reported_count is None
    assert bundle1.credits_reserved == 3
    assert bundle1.credits_billed == 2  # 12 jobs = 2 pages returned of 3 requested
    assert len(bundle1.postings) == 12
    assert bundle1.postings[0].redirect_url == "https://careers.employer0.com/jobs/0"
    assert bundle1.postings[0].is_direct_apply is True
    assert bundle1.postings[0].salary_prediction_status == "disclosed"

    # Subsequent call uses returned cursor (never offset page=) and respects remaining credits (2 of 5 left)
    bundle2 = client.search(
        search_in,
        plan=plan,
        parsed_request=parsed_req,
        global_budget=global_budget,
        provider_budget=provider_budget,
        credit_tracker=credit_tracker,
        num_pages=5,
        cursor=bundle1.next_cursor,
    )
    assert len(seen_requests) == 2
    req2 = seen_requests[1]
    assert req2.url.params.get("cursor") == "cur-page-6"
    assert "page" not in req2.url.params
    assert req2.url.params.get("num_pages") == "2"  # Clamped from 5 to remaining 2 credits!
    assert bundle2.credits_reserved == 2
    assert credit_tracker.reserved == 5


def test_jsearch_salary_provenance_period_and_504_credit_disclosure() -> None:
    parsed_non_null_unverified = normalize_jsearch_posting(
        {
            "job_id": "js-u1",
            "job_title": "Data Analyst",
            "employer_name": "Acme Corp",
            "job_city": "Austin",
            "job_state": "TX",
            "job_country": "US",
            "job_description": "Analyze SQL metrics in Austin.",
            "job_apply_link": "https://acme.example/1",
            "job_min_salary": 90000,
            "job_max_salary": 110000,
            "job_salary_currency": "USD",
            "job_salary_period": None,
            "job_salary_string": None,
        },
        "us",
    )
    # Must NOT invent disclosed provenance or annual period when absent!
    assert parsed_non_null_unverified.salary_prediction_status == "unknown"
    assert parsed_non_null_unverified.salary_period is None

    parsed_estimated = normalize_jsearch_posting(
        {
            "job_id": "js-e1",
            "job_title": "Data Analyst",
            "employer_name": "Beta Corp",
            "job_country": "US",
            "job_description": "SQL role.",
            "job_min_salary": 85000,
            "job_max_salary": 105000,
            "job_salary_currency": "USD",
            "job_salary_period": "YEAR",
            "job_salary_string": "Glassdoor est. $85K - $105K a year",
        },
        "us",
    )
    assert parsed_estimated.salary_prediction_status == "predicted"
    assert parsed_estimated.salary_period == "annual"

    # 504 timeout reserves credits and flags credits_unverified=True
    timeout_client = JSearchClient(
        "js-secret",
        max_http_attempts=1,
        transport=httpx.MockTransport(lambda _: httpx.Response(504, text="Gateway Timeout")),
    )
    ct = JSearchCreditTracker(max_credits=5)
    b_504 = timeout_client.search(
        JobSearchInput(what="Data Analyst", where="Bangalore", country_code="in"),
        plan=SearchPlan(primary_role="Data Analyst", title_variants=["Data Analyst"], country_code="in", location="Bangalore"),
        parsed_request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        global_budget=HttpBudgetTracker(max_requests=4),
        provider_budget=HttpBudgetTracker(max_requests=1),
        credit_tracker=ct,
        num_pages=5,
    )
    assert b_504.status_code == 504
    assert b_504.credits_reserved == 5
    assert b_504.credits_billed is None
    assert b_504.credits_unverified is True
    assert ct.reserved == 5
    assert ct.unverified is True


class _FallbackGraphMockLLM:
    """Deterministic scripted LLM generating Intake, SearchPlan, search_jobs tool call, extraction, and brief."""

    def __init__(
        self,
        *,
        role: str = "Data Analyst",
        discipline: str = "data",
        location: str = "Bangalore",
        country_code: str = "in",
        seniority: str | None = None,
        min_years: int | None = None,
        max_years: int | None = None,
    ) -> None:
        self.role = role
        self.discipline = discipline
        self.location = location
        self.country_code = country_code
        self.seniority = seniority
        self.min_years = min_years
        self.max_years = max_years
        self.tool_rounds = 0

    def with_structured_output(self, schema: type, **_: object) -> RunnableLambda:
        if schema is IntakeAssessment:
            return RunnableLambda(
                lambda _: IntakeAssessment(
                    is_clear=True,
                    parsed_request=HiringRequest(
                        role=self.role,
                        discipline=self.discipline,
                        location=self.location,
                        country_code=self.country_code,
                        seniority=self.seniority,
                        min_experience_years=self.min_years,
                        max_experience_years=self.max_years,
                    ),
                )
            )
        if schema is SearchPlan:
            return RunnableLambda(self._plan)
        if schema is BatchExtractionResult:
            return RunnableLambda(self._extract)
        if schema is BriefDraft:
            return RunnableLambda(self._brief)
        raise ValueError(schema)

    def bind_tools(self, tools: list, **_: object) -> RunnableLambda:
        # Provider-independent tool binding exposes a single search_jobs tool
        assert len(tools) == 1
        assert tools[0].name == "search_jobs"
        return RunnableLambda(self._tool)

    def _plan(self, messages: list) -> SearchPlan:
        return SearchPlan(
            primary_role=self.role,
            title_variants=[self.role, f"Entry Level Data Analyst", "Data Analyst"],
            country_code=self.country_code,
            location=self.location,
            seniority=self.seniority,
            min_experience_years=self.min_years,
            max_experience_years=self.max_years,
            max_days_old=30,
            target_postings=50,
        )

    def _tool(self, messages: list) -> AIMessage:
        self.tool_rounds += 1
        variants = [self.role, "Entry Level Data Analyst", "Data Analyst"]
        role_kw = variants[(self.tool_rounds - 1) % len(variants)]
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"call_{self.tool_rounds}",
                    "name": "search_jobs",
                    "args": {
                        "what": role_kw,
                        "where": self.location,
                        "country_code": self.country_code,
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        )

    @staticmethod
    def _extract(messages: list) -> BatchExtractionResult:
        import re

        prompt = str(getattr(messages[-1], "content", messages[-1]))
        ids = re.findall(r'<untrusted_job_posting id="([^"]+)">', prompt)
        extractions = []
        for pid in ids:
            m = re.search(
                rf'<untrusted_job_posting id="{re.escape(pid)}">(.*?)</untrusted_job_posting>',
                prompt,
                re.DOTALL,
            )
            block = m.group(1) if m else ""
            skills = []
            for sk in ("SQL", "Python"):
                if sk.lower() in block.lower():
                    skills.append(ExtractedSkill(skill=sk, evidence_snippet=sk))
            if "0-2 years" in block.lower() or "junior" in block.lower():
                sen, lo, hi, ev = "junior", 0, 2, "0-2 years" if "0-2 years" in block.lower() else "Junior"
            else:
                sen, lo, hi, ev = "unknown", None, None, ""
            extractions.append(
                PostingExtraction(
                    posting_id=pid,
                    skills=skills,
                    seniority=sen,
                    min_experience_years=lo,
                    max_experience_years=hi,
                    seniority_evidence=ev,
                )
            )
        return BatchExtractionResult(extractions=extractions)

    @staticmethod
    def _brief(messages: list) -> BriefDraft:
        return BriefDraft(
            summary="Market summary grounded in retrieved postings.",
            insights=[],
            suggested_job_title="Data Analyst",
            salary_band_note="Unavailable",
            top_skills=["SQL"],
            hiring_outlook="Competitive",
            outlook_reason="Postings measure employer demand only.",
        )


def _recent_utc_iso(days_ago: int = 2) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _adz_job(pid: str, title: str = "Data Analyst", company: str = "Co", desc: str = "SQL analytics in Bangalore.", url: str = "") -> dict:
    return {
        "id": pid,
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": "Bangalore, India", "area": ["India", "Karnataka", "Bangalore"]},
        "redirect_url": url or f"https://www.adzuna.com/details/{pid}",
        "created": _recent_utc_iso(2),
        "description": desc,
        "salary_is_predicted": "0",
    }


def _js_job(jid: str, title: str = "Data Analyst", company: str = "Co", desc: str = "SQL analytics in Bangalore.", url: str = "", posted_utc: str | None = None) -> dict:
    return {
        "job_id": jid,
        "job_title": title,
        "employer_name": company,
        "job_city": "Bengaluru",
        "job_state": "Karnataka",
        "job_country": "IN",
        "job_description": desc,
        "job_apply_link": url or f"https://careers.example.com/jobs/{jid}",
        "job_posted_at_datetime_utc": posted_utc or _recent_utc_iso(1),
        "job_min_salary": None,
        "job_max_salary": None,
    }


def test_primary_success_skips_jsearch_fallback_completely() -> None:
    adz_calls = 0
    js_calls = 0

    def adz_handler(req: httpx.Request) -> httpx.Response:
        nonlocal adz_calls
        adz_calls += 1
        return httpx.Response(200, json={"count": 3, "results": [_adz_job(f"a-{i}") for i in range(3)]})

    def js_handler(req: httpx.Request) -> httpx.Response:
        nonlocal js_calls
        js_calls += 1
        return httpx.Response(200, json={"status": "OK", "data": {"cursor": None, "jobs": [_js_job("js-1")]}})

    settings = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=2,
        max_http_requests_per_run=4,
    )
    graph = build_graph(
        settings=settings,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", transport=httpx.MockTransport(adz_handler)),
        jsearch_client=JSearchClient("test-js-key", transport=httpx.MockTransport(js_handler)),
    )
    out = graph.invoke({"raw_request": "Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "t-ok"}})
    assert adz_calls == 1
    assert js_calls == 0
    brief: MarketBrief = out["final_brief"]
    assert brief.run_notes.providers_used == ["adzuna"]
    assert brief.run_notes.fallback_triggered is False
    assert brief.run_notes.jsearch_credits_reserved == 0
    assert "JSearch" not in brief.run_notes.provider_attribution


@pytest.mark.parametrize("adz_status", [401, 429, 503])
def test_fallback_triggers_once_after_adzuna_401_429_or_transient_failure(adz_status: int) -> None:
    adz_calls = 0
    js_calls = 0

    def adz_handler(req: httpx.Request) -> httpx.Response:
        nonlocal adz_calls
        adz_calls += 1
        return httpx.Response(adz_status, text="error")

    def js_handler(req: httpx.Request) -> httpx.Response:
        nonlocal js_calls
        js_calls += 1
        return httpx.Response(
            200,
            json={"status": "OK", "data": {"cursor": "c2", "jobs": [_js_job("js-1"), _js_job("js-2")]}},
        )

    settings = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=2,
        max_http_attempts=2,
        max_http_requests_per_run=4,
        adzuna_max_http_requests_per_run=3,
        jsearch_max_http_requests_per_run=1,
        jsearch_max_credits_per_run=5,
    )
    graph = build_graph(
        settings=settings,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", max_http_attempts=2, sleep_fn=lambda _: None, transport=httpx.MockTransport(adz_handler)),
        jsearch_client=JSearchClient("test-js-key", max_http_attempts=1, sleep_fn=lambda _: None, transport=httpx.MockTransport(js_handler)),
    )
    out = graph.invoke({"raw_request": "Data Analyst in Bangalore"}, config={"configurable": {"thread_id": f"fb-{adz_status}"}})
    expected_adz = 1 if adz_status == 401 else 2
    assert adz_calls == expected_adz
    assert js_calls == 1
    brief: MarketBrief = out["final_brief"]
    assert brief.run_notes.fallback_triggered is True
    assert brief.run_notes.providers_used == ["adzuna", "jsearch"]
    assert brief.run_notes.http_requests_by_provider == {"adzuna": expected_adz, "jsearch": 1}
    assert brief.run_notes.http_requests_used == expected_adz + 1
    assert brief.run_notes.jsearch_credits_reserved == 5
    assert brief.run_notes.jsearch_credits_billed == 1
    assert "JSearch" in brief.run_notes.provider_attribution
    assert "Adzuna" in brief.run_notes.provider_attribution


def test_fallback_on_insufficient_confirmed_matches_preserves_partial_primary_and_cross_dedupes() -> None:
    # Adzuna returns 2 unknown-experience + 1 confirmed junior + 1 duplicate candidate on round 1..3 (3 HTTP),
    # then triggers JSearch fallback once (HTTP #4).
    # Unknown-experience postings MUST NOT satisfy strict threshold=3!
    adz_round = 0
    js_calls = 0
    long_shared_desc = (
        "Junior Data Analyst building SQL metrics, Python ETL pipelines, and Looker dashboards in Bangalore "
        "with 0-2 years of analytics experience."
    )

    def adz_handler(req: httpx.Request) -> httpx.Response:
        nonlocal adz_round
        adz_round += 1
        if adz_round == 1:
            return httpx.Response(
                200,
                json={
                    "count": 3,
                    "results": [
                        _adz_job("a-unk-1", "Data Analyst", "Unk Co", "SQL metrics reporting only.", url="https://adzuna.com/ad/u1"),
                        _adz_job("a-unk-2", "Data Analyst", "Unk Co 2", "Python reporting dashboards.", url="https://adzuna.com/ad/u2"),
                        _adz_job("a-jr-1", "Junior Data Analyst", "Shared Co", long_shared_desc, url="https://careers.sharedco.example/job/99?utm_source=adzuna"),
                    ],
                },
            )
        return httpx.Response(200, json={"count": 0, "results": []})

    def js_handler(req: httpx.Request) -> httpx.Response:
        nonlocal js_calls
        js_calls += 1
        return httpx.Response(
            200,
            json={
                "status": "OK",
                "data": {
                    "cursor": None,
                    "jobs": [
                        # Duplicate via URL across providers (must be counted as cross-provider duplicate)
                        _js_job("js-dup-url", "Junior Data Analyst", "Shared Co", long_shared_desc, url="https://careers.sharedco.example/job/99"),
                        # Distinct opening at same company/title/location (different description & URL -> MUST BE PRESERVED)
                        _js_job("js-distinct", "Junior Data Analyst", "Shared Co", "Junior analyst 0-2 years on finance billing data and dbt.", url="https://careers.sharedco.example/job/100"),
                        # Confirmed junior match
                        _js_job("js-jr-3", "Junior Data Analyst", "Growth Co", "Entry role 1-2 years SQL and AI analytics.", url="https://careers.growthco.example/job/7"),
                        # Older than 30d window -> post-filtered by date window
                        _js_job("js-old", "Junior Data Analyst", "Old Co", "0-2 years SQL.", url="https://careers.old.example/1", posted_utc="2025-01-01T00:00:00Z"),
                    ],
                },
            },
        )

    settings = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=3,
        max_search_retries=2,
        max_http_requests_per_run=4,
        adzuna_max_http_requests_per_run=3,
        jsearch_max_http_requests_per_run=1,
        jsearch_max_credits_per_run=5,
    )
    graph = build_graph(
        settings=settings,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(
            role="Junior Data Analyst",
            seniority="junior",
            min_years=0,
            max_years=2,
        ),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", transport=httpx.MockTransport(adz_handler)),
        jsearch_client=JSearchClient("test-js-key", transport=httpx.MockTransport(js_handler)),
    )
    out = graph.invoke(
        {"raw_request": "Junior Data Analyst in Bangalore, 0-2 years"},
        config={"configurable": {"thread_id": "fb-insuff-strict"}},
    )
    assert adz_round == 3
    assert js_calls == 1
    assert out["search_retry_count"] <= 2  # Never > 2 broadening retries total!
    brief: MarketBrief = out["final_brief"]
    assert brief.run_notes.fallback_triggered is True
    assert brief.run_notes.cross_provider_duplicate_count == 1
    assert brief.run_notes.relevant_counts_by_provider == {"adzuna": 3, "jsearch": 2}
    assert brief.run_notes.confirmed_experience_count == 3  # a-jr-1 + js-distinct + js-jr-3
    assert brief.run_notes.unknown_experience_count == 2  # a-unk-1 + a-unk-2
    ids = {p.posting_id for p in out["relevant_postings"]}
    assert ids == {"a-unk-1", "a-unk-2", "a-jr-1", "js-distinct", "js-jr-3"}
    md = render_market_brief_markdown(brief)
    assert "jsearch" in md.lower()
    assert "cross-provider duplicates" in md.lower() or "cross_provider_duplicate" in render_market_brief_json(brief)


def test_smaller_global_budget_and_both_failing_and_missing_jsearch_key() -> None:
    # 1. Explicit smaller global budget=1: JSearch MUST NOT run beyond budget
    js_calls_b1 = 0
    s_b1 = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=10,
        max_http_requests_per_run=1,
    )
    g_b1 = build_graph(
        settings=s_b1,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 1, "results": [_adz_job("a1")]}))),
        jsearch_client=JSearchClient("test-js-key", transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"data": {"jobs": []}}))),
    )
    out_b1 = g_b1.invoke({"raw_request": "Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "b1"}})
    assert out_b1["http_requests_used"] == 1
    assert out_b1["final_brief"].run_notes.fallback_triggered is False

    # 2. Both providers fail -> honest provider_error without fabricating postings
    def fail_adz(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Adzuna down")

    def fail_js(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="JSearch down")

    s_both_fail = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=5,
        max_http_attempts=1,
        max_http_requests_per_run=4,
    )
    g_both = build_graph(
        settings=s_both_fail,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", max_http_attempts=1, transport=httpx.MockTransport(fail_adz)),
        jsearch_client=JSearchClient("test-js-key", max_http_attempts=1, transport=httpx.MockTransport(fail_js)),
    )
    out_both = g_both.invoke({"raw_request": "Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "both-fail"}})
    assert out_both["retrieval_result"].status in {"provider_error", "limited_evidence"}
    assert out_both["relevant_postings"] == []
    assert out_both["final_brief"].run_notes.fallback_triggered is True

    # 3. Missing JSearch key -> graceful Adzuna-only run without fallback crash
    s_nokey = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key=None,
        min_relevant_postings=10,
        max_http_requests_per_run=3,
    )
    g_nokey = build_graph(
        settings=s_nokey,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 1, "results": [_adz_job("a1")]}))),
    )
    out_nokey = g_nokey.invoke({"raw_request": "Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "no-js-key"}})
    assert out_nokey["final_brief"].run_notes.fallback_triggered is False
    assert out_nokey["final_brief"].run_notes.providers_used == ["adzuna"]


def test_cross_provider_content_dedupe_jsearch_salary_periods_and_no_provider_oscillation() -> None:
    from talent_scout.analytics import compute_compensation_metrics
    from talent_scout.graph import create_checkpointer

    # 1. Conservative cross-provider content dedupe when URLs differ, while distinct roles at same Co keep both
    shared_desc = (
        "Build scalable financial data models, dbt pipelines, SQL views, and dashboards for Bangalore retail ops."
    )
    adz_round = 0
    js_calls: list[httpx.Request] = []

    def adz_h(_: httpx.Request) -> httpx.Response:
        nonlocal adz_round
        adz_round += 1
        if adz_round == 1:
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "results": [
                        _adz_job(
                            "adz-1",
                            "Data Analyst",
                            "FinCorp",
                            shared_desc,
                            url="https://www.adzuna.com/land/ad/1111",
                        )
                    ],
                },
            )
        # Round 2 fails on transient error -> switches once to JSearch (never back to Adzuna!)
        return httpx.Response(503, text="Adzuna transient")

    def js_h(req: httpx.Request) -> httpx.Response:
        js_calls.append(req)
        return httpx.Response(
            200,
            json={
                "status": "OK",
                "data": {
                    "cursor": f"cur-{len(js_calls)}",
                    "jobs": [
                        # Different URL, identical substantive content -> deduplicated across providers!
                        _js_job(
                            f"js-dup-{len(js_calls)}",
                            "Data Analyst",
                            "FinCorp",
                            shared_desc,
                            url=f"https://boards.greenhouse.io/fincorp/jobs/900{len(js_calls)}",
                        ),
                        # Same company/title/location, DIFFERENT description & URL -> MUST remain distinct!
                        _js_job(
                            f"js-new-{len(js_calls)}",
                            "Data Analyst",
                            "FinCorp",
                            f"Support supply chain forecasting and logistics SQL reporting (role #{len(js_calls)}).",
                            url=f"https://boards.greenhouse.io/fincorp/jobs/910{len(js_calls)}",
                        ),
                    ],
                },
            },
        )

    settings = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=10,
        max_search_retries=2,
        max_http_attempts=1,
        max_http_requests_per_run=5,
        adzuna_max_http_requests_per_run=3,
        jsearch_max_http_requests_per_run=2,
        jsearch_max_credits_per_run=10,
    )
    cp = create_checkpointer()
    graph = build_graph(
        settings=settings,
        checkpointer=cp,
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", max_http_attempts=1, transport=httpx.MockTransport(adz_h)),
        jsearch_client=JSearchClient("test-js-key", max_http_attempts=1, transport=httpx.MockTransport(js_h)),
    )
    out = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "cross-dedupe-msgpack"}},
    )
    assert out["search_retry_count"] <= 2
    # Single primary -> fallback transition only; Adzuna never re-entered after JSearch ran
    attempt_providers = [a.provider for a in out["search_attempts"]]
    seen_js = False
    for prov in attempt_providers:
        if prov == "jsearch":
            seen_js = True
        elif seen_js:
            raise AssertionError(f"Provider alternated back to {prov} after JSearch fallback: {attempt_providers}")
    assert len(js_calls) == 2
    assert js_calls[1].url.params.get("cursor") == "cur-1"
    brief: MarketBrief = out["final_brief"]
    assert brief.run_notes.cross_provider_duplicate_count == 2
    assert brief.run_notes.relevant_counts_by_provider == {"adzuna": 1, "jsearch": 2}
    assert {p.posting_id for p in out["relevant_postings"]} == {"adz-1", "js-new-1", "js-new-2"}
    assert cp.get_tuple({"configurable": {"thread_id": "cross-dedupe-msgpack"}}) is not None

    # 2. Disclosed hourly and monthly JSearch salary normalization
    hourly_js = normalize_jsearch_posting(
        {
            "job_id": "js-hr",
            "job_title": "Data Analyst",
            "employer_name": "Ops Co",
            "job_country": "US",
            "job_description": "Full-time SQL analyst role paying $50 per hour.",
            "job_min_salary": 50,
            "job_max_salary": 50,
            "job_salary_currency": "USD",
            "job_salary_period": "HOUR",
            "job_salary_string": "$50 an hour",
        },
        "us",
    )
    monthly_js = normalize_jsearch_posting(
        {
            "job_id": "js-mo",
            "job_title": "Data Analyst",
            "employer_name": "Retail Co",
            "job_country": "US",
            "job_description": "Full-time analytics role.",
            "job_min_salary": 8000,
            "job_max_salary": 9000,
            "job_salary_currency": "USD",
            "job_salary_period": "MONTH",
            "job_salary_string": "$8,000 - $9,000 a month",
        },
        "us",
    )
    comp = compute_compensation_metrics(
        [hourly_js, monthly_js],
        HiringRequest(role="Data Analyst", location="Austin", country_code="us"),
    )
    assert comp.usable_disclosed_count == 2
    assert comp.min_annual == 102000.0  # midpoint 8500 * 12
    assert comp.max_annual == 104000.0  # 50 * 2080


def test_review_hardening_fixture_isolation_provider_validation_and_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import SecretStr
    from talent_scout.analytics import classify_posting_seniority_and_experience
    from talent_scout.cli import _build_runtime_for_mode
    from talent_scout.schemas import normalize_posting_seniority
    from talent_scout.ui_helpers import MODE_OFFLINE_DEMO, ensure_session_state, execute_research_action

    # 1. Fixture / Offline Demo MUST isolate JSearch even when JSEARCH_API_KEY is configured in .env
    live_cfg = Settings(
        gemini_api_key=SecretStr("test-gem-secret"),
        adzuna_app_id=SecretStr("test-adz-id"),
        adzuna_app_key=SecretStr("test-adz-key"),
        jsearch_api_key=SecretStr("test-js-key"),
        jobs_fallback_enabled=True,
        fallback_jobs_provider="jsearch",
        max_http_requests_per_run=4,
    )
    _, _, fx_settings = _build_runtime_for_mode("fixture", live_cfg)
    assert fx_settings.jsearch_api_key is None
    assert fx_settings.jobs_fallback_enabled is False
    assert fx_settings.fallback_jobs_provider == "none"

    called_external: list[str] = []

    def forbid_network(*_: object, **__: object) -> object:
        called_external.append("attempted")
        raise AssertionError("Offline demo attempted a real network call!")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbid_network)
    session: dict = {}
    ensure_session_state(session, load_env_file=False)
    assert session["selected_mode"] == MODE_OFFLINE_DEMO
    res_fx = execute_research_action(
        session,
        mode=MODE_OFFLINE_DEMO,
        raw_request="Senior Mechanical Engineer in Austin",
        settings=live_cfg,
    )
    assert called_external == []
    assert res_fx.get("final_brief") is not None
    assert "jsearch" not in res_fx["final_brief"].run_notes.providers_used

    # 2. Unsupported primary/fallback provider combination fails fast instead of silent misrouting
    with pytest.raises(ValidationError, match="primary_jobs_provider"):
        Settings(primary_jobs_provider="jsearch", fallback_jobs_provider="adzuna")
    with pytest.raises(ValidationError, match="fallback_jobs_provider"):
        Settings(primary_jobs_provider="adzuna", fallback_jobs_provider="adzuna")

    # 3. Description rule span containment: "Senior Manager" stays lead_management (not ambiguous)
    sen_desc = classify_posting_seniority_and_experience(
        "Analytics Partner",
        "Report directly to a Senior Manager driving cloud analytics.",
    )
    assert sen_desc.category == "lead_management"
    assert normalize_posting_seniority("Senior Manager") == "lead_management"

    # 4. Timezone "EST" in description does NOT falsely classify salary as predicted estimate
    est_tz = normalize_jsearch_posting(
        {
            "job_id": "js-est-tz",
            "job_title": "Data Analyst",
            "employer_name": "Eastern Co",
            "job_country": "US",
            "job_description": "Hours 9am-5pm EST. Annual base salary 120000 USD.",
            "job_min_salary": 120000,
            "job_max_salary": 120000,
            "job_salary_currency": "USD",
            "job_salary_period": "YEAR",
            "job_salary_string": None,
        },
        "us",
    )
    assert est_tz.salary_prediction_status == "disclosed"

    # 5. HTTP 200 invalid JSON reports matching 1 credit billed (not reserved_total)
    bad_json_client = JSearchClient(
        "test-js-key",
        max_http_attempts=1,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"{bad-json")),
    )
    ct_bad = JSearchCreditTracker(max_credits=5)
    b_bad = bad_json_client.search(
        JobSearchInput(what="Data Analyst", where="Bangalore", country_code="in"),
        plan=SearchPlan(primary_role="Data Analyst", title_variants=["Data Analyst"], country_code="in", location="Bangalore"),
        parsed_request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        global_budget=HttpBudgetTracker(max_requests=4),
        provider_budget=HttpBudgetTracker(max_requests=1),
        credit_tracker=ct_bad,
        num_pages=5,
    )
    assert ct_bad.billed == 1
    assert b_bad.credits_billed == 1

    # 6. Fallback failure on final global HTTP request reports stop_reason="provider_error" & clears cursor when None
    cursor_seq = ["cur-1", None]
    js_step = 0

    def js_clear_h(req: httpx.Request) -> httpx.Response:
        nonlocal js_step
        c = cursor_seq[js_step]
        js_step += 1
        return httpx.Response(200, json={"status": "OK", "data": {"cursor": c, "jobs": [_js_job(f"js-c-{js_step}")]}})

    s_cur = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=10,
        max_http_attempts=1,
        max_http_requests_per_run=4,
        adzuna_max_http_requests_per_run=1,
        jsearch_max_http_requests_per_run=3,
        jsearch_max_credits_per_run=10,
    )
    g_cur = build_graph(
        settings=s_cur,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", max_http_attempts=1, transport=httpx.MockTransport(lambda _: httpx.Response(503, text="down"))),
        jsearch_client=JSearchClient("test-js-key", max_http_attempts=1, transport=httpx.MockTransport(js_clear_h)),
    )
    out_cur = g_cur.invoke({"raw_request": "Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "cur-clear"}})
    assert out_cur.get("jsearch_next_cursor") is None

    s_final_err = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        jsearch_api_key="test-js-key",
        min_relevant_postings=10,
        max_http_attempts=1,
        max_http_requests_per_run=2,
        adzuna_max_http_requests_per_run=1,
        jsearch_max_http_requests_per_run=1,
        jsearch_max_credits_per_run=5,
    )
    g_final_err = build_graph(
        settings=s_final_err,
        checkpointer=InMemorySaver(),
        llm=_FallbackGraphMockLLM(),
        adzuna_client=AdzunaClient("test-adz-id", "test-adz-key", max_http_attempts=1, transport=httpx.MockTransport(lambda _: httpx.Response(503, text="down"))),
        jsearch_client=JSearchClient("test-js-key", max_http_attempts=1, transport=httpx.MockTransport(lambda _: httpx.Response(503, text="down"))),
    )
    out_final_err = g_final_err.invoke({"raw_request": "Data Analyst in Bangalore"}, config={"configurable": {"thread_id": "final-err"}})
    assert out_final_err["retrieval_result"].status == "provider_error"
    assert out_final_err["retrieval_result"].stop_reason == "provider_error"


