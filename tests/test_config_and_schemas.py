"""Tests for application settings, secret redaction, schema normalization, and LLM factory."""

from __future__ import annotations

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI

from talent_scout.config import Settings, load_settings, redact_secrets
from talent_scout.llm import build_chat_model
from talent_scout.schemas import (
    AdzunaSearchInput,
    HiringRequest,
    JobPosting,
    normalize_country_code,
    normalize_prediction_flag,
)


def test_load_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "TARGET_POSTINGS",
        "MIN_RELEVANT_POSTINGS",
        "MAX_SEARCH_RETRIES",
        "MAX_TOOL_CALLS_PER_ROUND",
        "MAX_PAGES_PER_TOOL_CALL",
        "MAX_HTTP_REQUESTS_PER_RUN",
        "MAX_HTTP_ATTEMPTS",
        "BATCH_SIZE",
        "MAX_CLARIFICATION_ROUNDS",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings(load_env_file=False)
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.target_postings == 50
    assert settings.min_relevant_postings == 30
    assert settings.max_search_retries == 2
    assert settings.max_tool_calls_per_round == 1
    assert settings.max_pages_per_tool_call == 1
    assert settings.max_http_requests_per_run == 3
    assert settings.max_http_attempts == 2
    assert settings.batch_size == 25
    assert settings.max_clarification_rounds == 2


def test_redact_secrets_removes_credentials_from_urls_and_text() -> None:
    settings = Settings(
        gemini_api_key="gem_secret_12345",
        adzuna_app_id="app12345",
        adzuna_app_key="key98765",
    )
    raw = (
        "GET https://api.adzuna.com/v1/api/jobs/in/search/1"
        "?app_id=app12345&app_key=key98765&what=analyst failed with gem_secret_12345"
    )
    cleaned = redact_secrets(raw, settings)
    assert "app12345" not in cleaned
    assert "key98765" not in cleaned
    assert "gem_secret_12345" not in cleaned
    assert "what=analyst" in cleaned


@pytest.mark.parametrize(
    ("raw_code", "expected"),
    [
        ("IN", "in"),
        ("us", "us"),
        ("India", "in"),
        ("United States", "us"),
        ("USA", "us"),
        ("gb", "gb"),
    ],
)
def test_normalize_country_code_lowercases_and_maps_common_names(
    raw_code: str, expected: str
) -> None:
    assert normalize_country_code(raw_code) == expected


def test_normalize_country_code_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="Unsupported country code"):
        normalize_country_code("mars")


@pytest.mark.parametrize(
    ("raw_flag", "expected_status"),
    [
        ("0", "disclosed"),
        (0, "disclosed"),
        (False, "disclosed"),
        ("1", "predicted"),
        (1, "predicted"),
        (True, "predicted"),
        (None, "unknown"),
        ("", "unknown"),
        ("maybe", "unknown"),
        (2, "unknown"),
    ],
)
def test_normalize_prediction_flag_does_not_assume_unknown_is_disclosed(
    raw_flag: object, expected_status: str
) -> None:
    preserved_raw, status = normalize_prediction_flag(raw_flag)
    assert preserved_raw == raw_flag
    assert status == expected_status


def test_adzuna_search_input_enforces_verified_page_size_cap() -> None:
    valid = AdzunaSearchInput(
        what="Data Analyst", where="Bangalore", country_code="IN", results_per_page=50
    )
    assert valid.country_code == "in"
    with pytest.raises(ValueError):
        AdzunaSearchInput(
            what="Data Analyst", where="Bangalore", country_code="in", results_per_page=51
        )


def test_hiring_request_normalizes_country_and_preserves_defaults() -> None:
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="IN", currency="$")
    assert req.country_code == "in"
    assert req.currency == "USD"
    assert req.timeframe_days == 30


def test_job_posting_keeps_original_salary_fields_and_status() -> None:
    posting = JobPosting(
        posting_id="123",
        title="Mechanical Engineer",
        country_code="US",
        salary_min=95000.0,
        salary_max=115000.0,
        salary_is_predicted_raw="1",
        salary_prediction_status="predicted",
    )
    assert posting.country_code == "us"
    assert posting.salary_is_predicted_raw == "1"
    assert posting.salary_prediction_status == "predicted"


def test_build_chat_model_uses_public_profile_capabilities() -> None:
    # gemini-4-hydrogen reports temperature=False in public profile -> temperature omitted
    settings_h2 = Settings(
        gemini_api_key="dummy-key",
        gemini_model="gemini-4-hydrogen",
        gemini_timeout_seconds=45,
        gemini_temperature=0.3,
        gemini_thinking_level="low",
    )
    llm_h2 = build_chat_model(settings_h2)
    assert isinstance(llm_h2, ChatGoogleGenerativeAI)
    assert llm_h2.model == "gemini-4-hydrogen"
    assert llm_h2.timeout == 45
    assert llm_h2.temperature is None
    assert llm_h2.reasoning_effort == "low"

    # gemini-3.5-flash-lite defaults to gemini_temperature=None (no warning) and supports low
    settings_lite = Settings(
        gemini_api_key="dummy-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_thinking_level="low",
    )
    llm_lite = build_chat_model(settings_lite)
    assert llm_lite.temperature is None
    assert llm_lite.reasoning_effort == "low"

    # gemini-3.8-flash has no reasoning_effort_levels in public profile -> thinking_level omitted
    settings_38 = Settings(
        gemini_api_key="dummy-key",
        gemini_model="models/gemini-3.8-flash",
        gemini_thinking_level="low",
    )
    llm_38 = build_chat_model(settings_38)
    assert llm_38.temperature is None
    assert llm_38.reasoning_effort is None


def test_load_settings_handles_whitespace_model_and_placeholder_gemini_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "   ")
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("GOOGLE_API_KEY", "real-google-fallback-key")
    settings = load_settings(load_env_file=False)
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "real-google-fallback-key"


def test_country_default_currency_covers_all_supported_countries() -> None:
    from talent_scout.schemas import COUNTRY_DEFAULT_CURRENCY, SUPPORTED_ADZUNA_COUNTRIES

    assert SUPPORTED_ADZUNA_COUNTRIES.issubset(COUNTRY_DEFAULT_CURRENCY.keys())
