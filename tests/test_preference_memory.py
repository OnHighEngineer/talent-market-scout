"""TDD tests for Phase 4E LangGraph InMemoryStore user preference memory."""

from __future__ import annotations

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from talent_scout.schemas import HiringRequest, MarketBrief


def test_user_preferences_validation_and_rejection() -> None:
    from talent_scout.schemas import UserPreferences

    valid = UserPreferences(
        preferred_currency="usd",
        seniority="Junior",
        min_experience_years=0,
        max_experience_years=2,
        work_mode="remote",
        default_timeframe_days=14,
    )
    assert valid.preferred_currency == "USD"
    assert valid.seniority == "junior"
    assert valid.min_experience_years == 0
    assert valid.max_experience_years == 2
    assert valid.work_mode == "remote"
    assert valid.default_timeframe_days == 14

    # Alias currency normalization works cleanly
    inr_alias = UserPreferences(preferred_currency="₹")
    assert inr_alias.preferred_currency == "INR"

    # Reject invalid currency, inverted experience range, invalid bounds, invalid seniority, and extra fields/secrets
    with pytest.raises(ValidationError):
        UserPreferences(preferred_currency="FAKE")
    with pytest.raises(ValidationError):
        UserPreferences(preferred_currency="123")
    with pytest.raises(ValidationError):
        UserPreferences(min_experience_years=5, max_experience_years=2)
    with pytest.raises(ValidationError):
        UserPreferences(min_experience_years=-1)
    with pytest.raises(ValidationError):
        UserPreferences(max_experience_years=60)
    with pytest.raises(ValidationError):
        UserPreferences(default_timeframe_days=0)
    with pytest.raises(ValidationError):
        UserPreferences(default_timeframe_days=400)
    with pytest.raises(ValidationError):
        UserPreferences(work_mode="telepathic")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        UserPreferences(seniority="grandmaster")
    with pytest.raises(ValidationError):
        UserPreferences(api_key="sk-secret", raw_postings=[{"id": "1"}])  # type: ignore[call-arg]


def test_store_save_read_clear_and_namespace_isolation() -> None:
    from talent_scout.graph import create_store
    from talent_scout.memory import (
        clear_user_preferences,
        get_user_namespace,
        read_user_preferences,
        resolve_user_id,
        save_user_preferences,
    )
    from talent_scout.schemas import UserPreferences

    store = create_store()
    assert resolve_user_id({"user_id": "u-state"}, {"configurable": {"user_id": "u-cfg", "thread_id": "t1"}}) == "u-cfg"
    assert resolve_user_id({"user_id": "u-state"}, {"configurable": {"thread_id": "t1"}}) == "u-state"
    assert resolve_user_id({}, {"configurable": {"thread_id": "t-should-not-leak"}}) == "default"
    assert get_user_namespace("user_a") != get_user_namespace("user_b")

    prefs_a = UserPreferences(preferred_currency="USD", default_timeframe_days=14, work_mode="remote")
    save_user_preferences(store, "user_a", prefs_a)

    loaded_a = read_user_preferences(store, "user_a")
    assert loaded_a == prefs_a
    # Namespace isolation: unrelated user_b must not see user_a's preferences
    assert read_user_preferences(store, "user_b") is None

    # Clear memory removes user_a only
    save_user_preferences(store, "user_b", UserPreferences(preferred_currency="GBP"))
    assert clear_user_preferences(store, "user_a") is True
    assert read_user_preferences(store, "user_a") is None
    assert read_user_preferences(store, "user_b") == UserPreferences(preferred_currency="GBP")
    assert clear_user_preferences(store, "user_a") is False


def test_preference_precedence_and_explicit_save_intent_rules() -> None:
    from talent_scout.memory import (
        apply_preference_precedence,
        extract_explicit_request_overrides,
        parse_explicit_preference_save_command,
    )
    from talent_scout.schemas import UserPreferences

    saved = UserPreferences(
        preferred_currency="USD",
        seniority="junior",
        min_experience_years=0,
        max_experience_years=2,
        work_mode="remote",
        default_timeframe_days=14,
    )

    # 1. Generic request with no overrides inherits all saved preferences when memory_enabled=True
    llm_generic = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    ov_generic = extract_explicit_request_overrides("Data Analyst in Bangalore", llm_generic)
    merged_generic, applied_meta, _ = apply_preference_precedence(
        base_request=llm_generic,
        explicit_overrides=ov_generic,
        ui_overrides=None,
        saved_preferences=saved,
        memory_enabled=True,
    )
    assert merged_generic.currency == "USD"
    assert merged_generic.seniority == "junior"
    assert merged_generic.min_experience_years == 0
    assert merged_generic.max_experience_years == 2
    assert merged_generic.work_mode == "remote"
    assert merged_generic.timeframe_days == 14
    assert set(applied_meta["applied_from_store"]) >= {
        "currency",
        "seniority",
        "experience_years",
        "work_mode",
        "timeframe_days",
    }

    # 2. Current explicit request overrides memory cleanly (including dropping saved 0-2 yrs on "Senior")
    llm_explicit = HiringRequest(
        role="Senior Data Analyst",
        location="Bangalore",
        country_code="in",
        seniority="senior",
        work_mode="onsite",
        currency="INR",
        timeframe_days=7,
    )
    ov_explicit = extract_explicit_request_overrides(
        "Senior Data Analyst in Bangalore onsite paying INR last 7 days",
        llm_explicit,
    )
    merged_explicit, applied_exp, _ = apply_preference_precedence(
        base_request=llm_explicit,
        explicit_overrides=ov_explicit,
        ui_overrides=UserPreferences(preferred_currency="EUR", seniority="mid"),
        saved_preferences=saved,
        memory_enabled=True,
    )
    assert merged_explicit.currency == "INR"
    assert merged_explicit.seniority == "senior"
    assert merged_explicit.min_experience_years is None
    assert merged_explicit.max_experience_years is None
    assert merged_explicit.work_mode == "onsite"
    assert merged_explicit.timeframe_days == 7
    assert applied_exp["applied_from_store"] == []

    # 3. Current-run UI overrides beat saved Store memory when current request is silent
    merged_ui, applied_ui, _ = apply_preference_precedence(
        base_request=llm_generic,
        explicit_overrides=ov_generic,
        ui_overrides=UserPreferences(seniority="mid"),
        saved_preferences=saved,
        memory_enabled=True,
    )
    assert merged_ui.seniority == "mid"
    assert merged_ui.min_experience_years is None
    assert merged_ui.max_experience_years is None
    assert merged_ui.currency == "USD"  # Still came from Store

    # 4. Disabling memory blocks saved preferences cleanly
    merged_disabled, applied_dis, _ = apply_preference_precedence(
        base_request=llm_generic,
        explicit_overrides=ov_generic,
        ui_overrides=None,
        saved_preferences=saved,
        memory_enabled=False,
    )
    assert merged_disabled.currency is None
    assert merged_disabled.seniority is None
    assert merged_disabled.work_mode == "unspecified"
    assert merged_disabled.timeframe_days == 30
    assert applied_dis["applied_from_store"] == []

    # 5. Deterministic remember intent: ordinary hiring request returns None; explicit remember directive returns UserPreferences
    assert parse_explicit_preference_save_command("Data Analyst in Bangalore paying USD last 7 days") is None
    remembered = parse_explicit_preference_save_command(
        "Data Analyst in Bangalore. Remember USD currency, remote work, and 14 days search window as my defaults."
    )
    assert remembered is not None
    assert remembered.preferred_currency == "USD"
    assert remembered.work_mode == "remote"
    assert remembered.default_timeframe_days == 14

    # 6. CAD engineering titles must NOT be treated as Canadian Dollars, while explicit CAD currency works
    cad_eng_req = HiringRequest(role="CAD Engineer", location="Austin", country_code="us")
    ov_cad_eng = extract_explicit_request_overrides("CAD Engineer in Austin", cad_eng_req)
    assert ov_cad_eng["currency"] is None
    rem_cad = parse_explicit_preference_save_command("Remember CAD currency as my default.")
    assert rem_cad is not None and rem_cad.preferred_currency == "CAD"

    # 7. Comma-separated remember clause must NOT leak role seniority into preferences, and "14 days as my default" parses
    rem_comma = parse_explicit_preference_save_command(
        "Senior Data Analyst in Bangalore, remember USD currency and 14 days as my default."
    )
    assert rem_comma is not None
    assert rem_comma.preferred_currency == "USD"
    assert rem_comma.default_timeframe_days == 14
    assert rem_comma.seniority is None

    # 8. UI requested_seniority echoed by LLM stays attributed to "ui_override", preserving UI year bounds
    ov_ui_echo = extract_explicit_request_overrides(
        "Data Analyst in Bangalore",
        HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", seniority="junior"),
        ui_requested_seniority="junior",
    )
    assert ov_ui_echo["has_explicit_experience"] is False
    assert ov_ui_echo["seniority"] is None
    merged_echo, sum_echo, notes_echo = apply_preference_precedence(
        base_request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", seniority="junior"),
        explicit_overrides=ov_ui_echo,
        ui_overrides=UserPreferences(seniority="junior", min_experience_years=0, max_experience_years=2),
        saved_preferences=UserPreferences(seniority="senior", min_experience_years=5),
        memory_enabled=True,
    )
    assert merged_echo.seniority == "junior"
    assert merged_echo.min_experience_years == 0 and merged_echo.max_experience_years == 2
    assert sum_echo["sources"]["seniority"] == "ui_override"
    assert any("Current UI selection overrode" in n for n in notes_echo)
    assert "5+ yrs" in " ".join(
        apply_preference_precedence(
            base_request=llm_generic,
            explicit_overrides=ov_generic,
            ui_overrides=None,
            saved_preferences=UserPreferences(min_experience_years=5),
            memory_enabled=True,
        )[2]
    )


def test_cross_thread_graph_memory_currency_safety_overrides_and_clarify_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from talent_scout.cli import _FixtureLLM, _fixture_http_handler
    from talent_scout.config import Settings
    from talent_scout.graph import build_graph, create_checkpointer, create_store
    from talent_scout.memory import clear_user_preferences, read_user_preferences, save_user_preferences
    from talent_scout.rendering import render_market_brief_markdown
    from talent_scout.schemas import UserPreferences
    from talent_scout.tools.adzuna import AdzunaClient
    from talent_scout.tools.jsearch import JSearchClient

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    store = create_store()
    cp = create_checkpointer()
    settings = Settings(
        min_relevant_postings=1,
        max_search_retries=0,
        max_http_requests_per_run=3,
        max_clarification_rounds=2,
    )
    graph = build_graph(
        settings=settings,
        checkpointer=cp,
        store=store,
        llm=_FixtureLLM(),
        adzuna_client=AdzunaClient("fix-id", "fix-key", transport=httpx.MockTransport(_fixture_http_handler)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
    )

    # Thread 1: Explicit remember instruction writes preferences to LangGraph Store
    out1 = graph.invoke(
        {
            "raw_request": "Data Analyst in Bangalore. Remember USD currency, 14 days search window, and remote as my defaults.",
            "is_synthetic_fixture": True,
        },
        config={"configurable": {"thread_id": "t-save-1", "user_id": "csm-alice"}},
    )
    saved = read_user_preferences(store, "csm-alice")
    assert saved is not None
    assert saved.preferred_currency == "USD"
    assert saved.default_timeframe_days == 14
    assert saved.work_mode == "remote"

    # Also test incompatible currency disclosure: Bangalore INR postings NOT relabelled as USD
    brief1: MarketBrief = out1["final_brief"]
    assert brief1.compensation_metrics.target_currency == "USD"
    assert brief1.compensation_metrics.usable_disclosed_count == 0
    assert brief1.compensation_metrics.incompatible_currency_or_period_count >= 1
    assert any("INR" in lim and "USD" in lim for lim in brief1.compensation_metrics.limitations)

    # Thread 2 (DIFFERENT thread_id, SAME user_id): inherits saved preferences across runs
    out2 = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore", "is_synthetic_fixture": True},
        config={"configurable": {"thread_id": "t-reuse-2", "user_id": "csm-alice"}},
    )
    assert out2["parsed_request"].currency == "USD"
    assert out2["parsed_request"].work_mode == "remote"
    assert out2["parsed_request"].timeframe_days == 14
    assert out2["search_plan"].max_days_old == 14
    assert out2["search_plan"].work_mode == "remote"
    assert out2["search_attempts"][0].max_days_old == 14
    brief2: MarketBrief = out2["final_brief"]
    assert set(brief2.run_notes.remembered_preferences_applied) >= {"currency", "work_mode", "timeframe_days"}
    assert "Applied saved preferences" in render_market_brief_markdown(brief2)

    # Thread 3: One-time explicit request overrides memory AND must NOT mutate stored preferences
    out3 = graph.invoke(
        {
            "raw_request": "Senior Data Analyst in Bangalore onsite paying INR past 7 days",
            "is_synthetic_fixture": True,
        },
        config={"configurable": {"thread_id": "t-override-3", "user_id": "csm-alice"}},
    )
    assert out3["parsed_request"].currency == "INR"
    assert out3["parsed_request"].seniority == "senior"
    assert out3["parsed_request"].work_mode == "onsite"
    assert out3["parsed_request"].timeframe_days == 7
    assert out3["search_attempts"][0].max_days_old == 7
    # Stored defaults for csm-alice remain untouched!
    assert read_user_preferences(store, "csm-alice") == saved

    # Unrelated user_b sees zero preferences from csm-alice
    out_other_user = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore", "is_synthetic_fixture": True},
        config={"configurable": {"thread_id": "t-user-b", "user_id": "csm-bob"}},
    )
    assert out_other_user["parsed_request"].currency is None
    assert out_other_user["parsed_request"].timeframe_days == 30
    assert out_other_user["final_brief"].run_notes.remembered_preferences_applied == []

    # Memory disabled on csm-alice ignores stored preferences cleanly
    out_disabled = graph.invoke(
        {
            "raw_request": "Data Analyst in Bangalore",
            "memory_enabled": False,
            "is_synthetic_fixture": True,
        },
        config={"configurable": {"thread_id": "t-disabled", "user_id": "csm-alice"}},
    )
    assert out_disabled["parsed_request"].currency is None
    assert out_disabled["parsed_request"].timeframe_days == 30

    # Clarification & resume preserves preference memory without losing interrupt semantics
    save_user_preferences(
        store,
        "csm-clarify",
        UserPreferences(preferred_currency="USD", work_mode="hybrid", default_timeframe_days=14),
    )
    paused = graph.invoke(
        {"raw_request": "Engineer, Texas", "is_synthetic_fixture": True},
        config={"configurable": {"thread_id": "t-clarify-mem", "user_id": "csm-clarify"}},
    )
    assert paused.get("__interrupt__")
    resumed = graph.invoke(
        Command(resume="Mechanical Engineer, Austin only"),
        config={"configurable": {"thread_id": "t-clarify-mem", "user_id": "csm-clarify"}},
    )
    assert resumed["parsed_request"].role == "Mechanical Engineer"
    assert resumed["parsed_request"].currency == "USD"
    assert resumed["parsed_request"].work_mode == "hybrid"
    assert resumed["parsed_request"].timeframe_days == 14
    assert resumed["final_brief"].compensation_metrics.median_annual is not None

    # Clear memory removes csm-alice preferences cleanly for subsequent threads
    assert clear_user_preferences(store, "csm-alice") is True
    out_cleared = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore", "is_synthetic_fixture": True},
        config={"configurable": {"thread_id": "t-after-clear", "user_id": "csm-alice"}},
    )
    assert out_cleared["parsed_request"].currency is None
    assert out_cleared["parsed_request"].timeframe_days == 30

