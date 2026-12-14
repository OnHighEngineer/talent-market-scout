"""TDD tests for AdzunaClient, HttpBudgetTracker, and search_adzuna_jobs @tool."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from talent_scout.config import Settings
from talent_scout.schemas import AdzunaSearchInput, JobPosting
from talent_scout.tools.adzuna import (
    AdzunaClient,
    HttpBudgetTracker,
    make_adzuna_search_tool,
    normalize_adzuna_posting,
)


def _sample_adzuna_payload(items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "__CLASS__": "Adzuna::API::Response::JobSearchResults",
        "count": 120,
        "mean": 1350000.0,
        "results": items
        if items is not None
        else [
            {
                "__CLASS__": "Adzuna::API::Response::Job",
                "id": "5969568911",
                "title": "Senior Data Analyst",
                "company": {"display_name": "Acme Analytics"},
                "location": {
                    "display_name": "Bangalore, Karnataka",
                    "area": ["India", "Karnataka", "Bangalore"],
                },
                "redirect_url": "https://www.adzuna.in/details/5969568911?se=abc",
                "adref": "adref-1",
                "created": "2026-12-01T09:00:00Z",
                "description": "Analyze SQL, Python, and Tableau dashboards for product teams.",
                "salary_min": 1200000,
                "salary_max": 1800000,
                "salary_is_predicted": "0",
                "contract_time": "full_time",
                "contract_type": "permanent",
            }
        ],
    }


def test_normalize_adzuna_posting_preserves_fields_and_prediction_flags() -> None:
    raw = {
        "id": "6002260179",
        "title": "Mechanical Engineer",
        "company": {"display_name": "Jobot"},
        "location": {
            "display_name": "Austin, Travis County",
            "area": ["US", "Texas", "Travis County", "Austin"],
        },
        "redirect_url": "https://www.adzuna.com/details/6002260179",
        "adref": "xyz",
        "created": "2026-12-10T12:00:00Z",
        "description": "CAD and SolidWorks design for thermal systems.",
        "salary_min": 111249.6,
        "salary_max": 111249.6,
        "salary_is_predicted": "1",
    }
    posting = normalize_adzuna_posting(raw, "US")
    assert posting.posting_id == "6002260179"
    assert posting.country_code == "us"
    assert posting.salary_is_predicted_raw == "1"
    assert posting.salary_prediction_status == "predicted"
    assert posting.salary_currency == "USD"
    assert posting.salary_period == "annual"
    assert posting.location_area == ["US", "Texas", "Travis County", "Austin"]


def test_http_budget_counts_attempts_before_request_and_blocks_exceeding_budget() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": "upstream busy"})

    client = AdzunaClient(
        app_id="test_app_id",
        app_key="test_app_key",
        max_http_attempts=3,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    budget = HttpBudgetTracker(max_requests=2)
    result = client.search(
        AdzunaSearchInput(what="Data Analyst", where="Bangalore", country_code="in"),
        budget=budget,
    )
    assert calls == 2
    assert budget.used == 2
    assert result.http_attempts_used == 2
    assert result.error is not None

    # A subsequent call must not make any outbound HTTP request.
    second = client.search(
        AdzunaSearchInput(what="Data Analyst", where="Bangalore", country_code="in", page=2),
        budget=budget,
    )
    assert calls == 2
    assert second.http_attempts_used == 0
    assert "budget" in (second.error or "").lower()


def test_auth_401_does_not_retry_and_redacts_secrets() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text=f"Invalid credentials for {request.url}")

    settings = Settings(adzuna_app_id="secret_id_999", adzuna_app_key="secret_key_888")
    client = AdzunaClient(
        app_id="secret_id_999",
        app_key="secret_key_888",
        max_http_attempts=3,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
        redact_settings=settings,
    )
    budget = HttpBudgetTracker(max_requests=3)
    result = client.search(
        AdzunaSearchInput(what="Data Analyst", where="Bangalore", country_code="in"),
        budget=budget,
    )
    assert calls == 1
    assert result.fatal_auth_error is True
    assert result.status_code == 401
    assert result.error is not None
    assert "secret_id_999" not in result.error
    assert "secret_key_888" not in result.error


def test_http_429_respects_retry_after_and_recovers_within_budget() -> None:
    calls = 0
    sleep_calls: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "rate limit"})
        return httpx.Response(200, json=_sample_adzuna_payload())

    client = AdzunaClient(
        app_id="id1",
        app_key="key1",
        max_http_attempts=2,
        max_retry_delay_seconds=5.0,
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep_calls.append,
    )
    budget = HttpBudgetTracker(max_requests=3)
    result = client.search(
        AdzunaSearchInput(what="Data Analyst", where="Bangalore", country_code="IN"),
        budget=budget,
    )
    assert calls == 2
    assert sleep_calls == [2.0]
    assert budget.used == 2
    assert result.status_code == 200
    assert len(result.postings) == 1
    assert result.postings[0].country_code == "in"


def test_timeout_retries_then_redacts_secrets_if_exhausted() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout(f"Timed out requesting {request.url}", request=request)

    settings = Settings(adzuna_app_id="id_secret_abc", adzuna_app_key="key_secret_def")
    client = AdzunaClient(
        app_id="id_secret_abc",
        app_key="key_secret_def",
        max_http_attempts=2,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
        redact_settings=settings,
    )
    budget = HttpBudgetTracker(max_requests=3)
    result = client.search(
        AdzunaSearchInput(what="Data Analyst", where="Bangalore", country_code="in"),
        budget=budget,
    )
    assert calls == 2
    assert budget.used == 2
    assert result.error is not None
    assert "id_secret_abc" not in result.error
    assert "key_secret_def" not in result.error


def test_langchain_tool_wrapper_returns_compact_summary_and_collects_postings() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/api/jobs/us/search/1"
        assert request.url.params["what"] == "Mechanical Engineer"
        assert request.url.params["where"] == "Austin"
        assert request.url.params["results_per_page"] == "50"
        return httpx.Response(200, json=_sample_adzuna_payload())

    client = AdzunaClient(
        app_id="id1",
        app_key="key1",
        transport=httpx.MockTransport(handler),
    )
    budget = HttpBudgetTracker(max_requests=3)
    collected: list[JobPosting] = []
    attempt_log: list[dict[str, Any]] = []
    tool = make_adzuna_search_tool(
        client=client,
        budget=budget,
        collector=collected,
        attempt_log=attempt_log,
    )

    summary_raw = tool.invoke(
        {
            "what": "Mechanical Engineer",
            "where": "Austin",
            "country_code": "US",
            "page": 1,
            "results_per_page": 50,
            "max_days_old": 30,
        }
    )
    summary = json.loads(summary_raw)
    assert summary["status_code"] == 200
    assert summary["returned_count"] == 1
    assert "description" not in summary_raw
    assert len(collected) == 1
    assert len(attempt_log) == 1


def test_too_many_redirects_is_caught_and_redacts_secrets() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TooManyRedirects(f"Redirect loop at {request.url}", request=request)

    settings = Settings(adzuna_app_id="redir_id_11", adzuna_app_key="redir_key_22")
    client = AdzunaClient(
        app_id="redir_id_11",
        app_key="redir_key_22",
        transport=httpx.MockTransport(handler),
        redact_settings=settings,
    )
    budget = HttpBudgetTracker(max_requests=2)
    result = client.search(
        AdzunaSearchInput(what="Data Analyst", where="Bangalore", country_code="in"),
        budget=budget,
    )
    assert result.error is not None
    assert "redir_id_11" not in result.error
    assert "redir_key_22" not in result.error


def test_malformed_salary_string_normalizes_to_none_without_crashing() -> None:
    posting = normalize_adzuna_posting(
        {
            "id": "bad-sal",
            "title": "Data Analyst",
            "salary_min": "",
            "salary_max": "N/A",
            "salary_is_predicted": "0",
        },
        "in",
    )
    assert posting.salary_min is None
    assert posting.salary_max is None


def test_client_search_redacts_secrets_in_posting_redirect_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "url-secret-1",
                        "title": "Data Analyst",
                        "location": {"display_name": "Bangalore", "area": ["India", "Bangalore"]},
                        "redirect_url": (
                            "https://www.adzuna.in/details/1"
                            "?utm_medium=api&utm_source=live_app_9911&app_key=live_key_7733"
                        ),
                        "description": "SQL analytics",
                    }
                ],
            },
        )

    settings = Settings(adzuna_app_id="live_app_9911", adzuna_app_key="live_key_7733")
    client = AdzunaClient(
        app_id="live_app_9911",
        app_key="live_key_7733",
        transport=httpx.MockTransport(handler),
        redact_settings=settings,
    )
    bundle = client.search(
        AdzunaSearchInput(what="Data Analyst", where="Bangalore", country_code="in"),
        budget=HttpBudgetTracker(max_requests=1),
    )
    assert len(bundle.postings) == 1
    url = bundle.postings[0].redirect_url
    assert "live_app_9911" not in url
    assert "live_key_7733" not in url
    assert "utm_source=[REDACTED]" in url
