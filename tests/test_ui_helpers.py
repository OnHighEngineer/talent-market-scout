"""TDD tests for conversational Streamlit session controller and progress streaming."""

from __future__ import annotations

import json
from typing import Any

from talent_scout.config import Settings
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import MarketBrief
from talent_scout.ui_helpers import (
    MODE_LIVE_RESEARCH,
    MODE_OFFLINE_DEMO,
    MODE_SAVED_LIVE,
    activate_saved_sample,
    cancel_clarification_action,
    check_live_readiness,
    compute_node_trace,
    ensure_session_state,
    execute_research_action,
    format_optional_money,
    get_export_payloads,
    load_saved_samples,
    start_new_research_thread,
    submit_clarification_action,
)


def test_ensure_session_state_defaults_nonbillable_and_isolates_checkpointers() -> None:
    sess_a: dict[str, Any] = {}
    sess_b: dict[str, Any] = {}

    ensure_session_state(sess_a, load_env_file=False)
    ensure_session_state(sess_b, load_env_file=False)

    assert sess_a["selected_mode"] == MODE_OFFLINE_DEMO
    assert sess_a["chat_messages"] == []
    assert sess_a["checkpointer"] is not sess_b["checkpointer"]
    assert sess_a["active_thread_id"] != sess_b["active_thread_id"]

    cp_before = sess_a["checkpointer"]
    tid_before = sess_a["active_thread_id"]
    ensure_session_state(sess_a, load_env_file=False)
    assert sess_a["checkpointer"] is cp_before
    assert sess_a["active_thread_id"] == tid_before


def test_saved_samples_hydrate_conversational_history_without_api_calls() -> None:
    samples = load_saved_samples()
    assert "clear_request" in samples
    assert "ambiguous_request" in samples

    blr = samples["clear_request"]
    aus = samples["ambiguous_request"]
    assert blr.raw_request == "Data Analyst, Bangalore"
    assert aus.raw_request == "Engineer, Texas"
    assert len(aus.clarification_history) == 1
    assert aus.brief.run_notes.budget_limited is True

    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)
    nonce_before = sess["live_approval_nonce"]
    loaded = activate_saved_sample(sess, "ambiguous_request")
    assert sess["live_approval_nonce"] > nonce_before
    assert sess["execution_status"] == "completed"
    assert sess["latest_brief"] == loaded.brief
    assert sess["active_mode"] == MODE_SAVED_LIVE

    msgs = sess["chat_messages"]
    assert msgs[0]["role"] == "user" and msgs[0]["content"] == "Engineer, Texas"
    assert msgs[1]["role"] == "assistant" and msgs[1]["kind"] == "clarification"
    assert msgs[2]["role"] == "user" and "Mechanical Engineer, Austin only" in msgs[2]["content"]
    assert msgs[3]["role"] == "assistant" and msgs[3]["kind"] == "report"
    assert msgs[3]["is_saved_sample"] is True


def test_offline_clear_streams_real_progress_and_records_chat_report() -> None:
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)
    events: list[str] = []

    execute_research_action(
        sess,
        mode=MODE_OFFLINE_DEMO,
        raw_request="Senior Data Analyst in Bangalore",
        on_progress=events.append,
    )

    assert sess["execution_status"] == "completed"
    assert "Understanding your request" in events
    assert "Searching job postings" in events
    assert "Preparing market brief" in events

    msgs = sess["chat_messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant" and msgs[1]["kind"] == "report"

    brief: MarketBrief = sess["latest_brief"]
    assert brief.run_notes.is_synthetic_fixture is True
    assert brief.run_notes.simulated_http_requests == 1
    assert brief.run_notes.actual_http_requests == 0

    trace = {
        row["node"]: row["status"]
        for row in compute_node_trace(sess["latest_state"]["executed_nodes"], sess["execution_status"])
    }
    assert trace["human_clarify"] == "Skipped"
    assert trace["write_brief"] == "Executed"


def test_offline_ambiguous_interrupts_resumes_conversational_rounds_on_same_thread() -> None:
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)

    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Engineer in Texas")
    assert sess["execution_status"] == "awaiting_clarification"
    tid = sess["active_thread_id"]
    assert len(sess["pending_interrupt"]["questions"]) == 2
    assert sess["chat_messages"][-1]["kind"] == "clarification"

    # Round 1 vague answer -> stays on same thread and appends round 2 questions
    submit_clarification_action(sess, answer="somewhere warm")
    assert sess["active_thread_id"] == tid
    assert sess["execution_status"] == "awaiting_clarification"
    assert sess["pending_interrupt"]["clarification_round"] == 2
    r2_trace = {
        row["node"]: row["status"]
        for row in compute_node_trace(sess["latest_state"]["executed_nodes"], sess["execution_status"])
    }
    assert r2_trace["human_clarify"] == "Interrupted / Waiting"

    # Round 2 specific answer -> resumes same thread cleanly to completed brief
    events: list[str] = []
    submit_clarification_action(
        sess,
        answer="Mechanical Engineer, Austin only",
        on_progress=events.append,
    )
    assert sess["active_thread_id"] == tid
    assert sess["execution_status"] == "completed"
    assert "Preparing market brief" in events
    brief: MarketBrief = sess["latest_brief"]
    assert brief.recommendations.suggested_job_title == "Mechanical Engineer"
    assert len(brief.run_notes.clarification_history) == 2
    assert sess["chat_messages"][-1]["kind"] == "report"


def test_offline_vague_answers_bound_to_incomplete_request_notice() -> None:
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)

    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Engineer in Texas")
    submit_clarification_action(sess, answer="unsure role")
    submit_clarification_action(sess, answer="still unsure location")

    assert sess["execution_status"] == "incomplete_request"
    assert sess["latest_brief"] is None
    assert sess["latest_result"].status == "incomplete_request"
    assert sess["chat_messages"][-1]["kind"] == "notice"


def test_reset_creates_new_thread_clears_chat_and_rotates_live_approval_nonce() -> None:
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)
    cp = sess["checkpointer"]
    nonce0 = sess["live_approval_nonce"]

    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Senior Data Analyst in Bangalore")
    tid1 = sess["active_thread_id"]
    nonce1 = sess["live_approval_nonce"]
    assert nonce1 > nonce0

    tid2 = start_new_research_thread(sess)
    assert tid2 != tid1
    assert sess["checkpointer"] is cp
    assert sess["chat_messages"] == []
    assert sess["execution_status"] == "idle"
    assert sess["latest_brief"] is None
    assert sess["live_approval_nonce"] > nonce1


def test_live_research_requires_fresh_approval_and_credentials_without_leaking_secrets() -> None:
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)
    called = False

    def _forbid_factory(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Live graph factory must not be invoked without approval & creds.")

    execute_research_action(
        sess,
        mode=MODE_LIVE_RESEARCH,
        raw_request="Data Analyst, Bangalore",
        confirm_live=False,
        graph_factory=_forbid_factory,
        settings=Settings(
            gemini_api_key="AIza_secret_test",
            adzuna_app_id="app_secret_test",
            adzuna_app_key="key_secret_test",
        ),
    )
    assert called is False
    assert sess["execution_status"] == "blocked"
    assert sess["chat_messages"] == []

    execute_research_action(
        sess,
        mode=MODE_LIVE_RESEARCH,
        raw_request="Data Analyst, Bangalore",
        confirm_live=True,
        graph_factory=_forbid_factory,
        settings=Settings(gemini_api_key=None, adzuna_app_id=None, adzuna_app_key=None),
    )
    assert called is False
    assert sess["execution_status"] == "blocked"
    assert "GEMINI_API_KEY" in (sess["error_message"] or "")

    ready, issues = check_live_readiness(
        Settings(
            gemini_api_key="AIza_super_secret_987",
            adzuna_app_id="adz_id_secret_654",
            adzuna_app_key="adz_key_secret_321",
        )
    )
    assert ready is True
    assert issues == []


def test_format_optional_money_and_downloads_preserve_missing_values() -> None:
    assert format_optional_money(None, "USD") == "N/A"
    assert format_optional_money(0.0, "USD") == "USD 0"
    assert format_optional_money(155000.0, "USD") == "USD 155,000"

    samples = load_saved_samples()
    brief = samples["clear_request"].brief
    json_str, md_str = get_export_payloads(brief)
    assert json.loads(json_str) == json.loads(render_market_brief_json(brief))
    assert md_str == render_market_brief_markdown(brief)


def test_multi_turn_chat_preserves_scrollback_and_allows_cancel_clarification() -> None:
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)

    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Senior Data Analyst in Bangalore")
    tid1 = sess["active_thread_id"]
    nonce1 = sess["live_approval_nonce"]
    assert len(sess["chat_messages"]) == 2

    # Second search in the same workspace keeps scrollback while rotating LangGraph thread & nonce
    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="software engineering in bengaluru")
    tid2 = sess["active_thread_id"]
    assert tid2 != tid1
    assert sess["live_approval_nonce"] > nonce1
    assert len(sess["chat_messages"]) == 4
    assert sess["chat_messages"][0]["content"] == "Senior Data Analyst in Bangalore"
    assert sess["chat_messages"][2]["content"] == "software engineering in bengaluru"
    assert sess["chat_messages"][3]["kind"] == "report"
    assert sess["latest_brief"].recommendations.suggested_job_title == "Software Engineer"

    # Interrupt then cancel clarification keeps chat scrollback while freeing composer for new topics
    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Engineer, Texas")
    assert sess["execution_status"] == "awaiting_clarification"
    cancel_clarification_action(sess)
    assert sess["execution_status"] == "idle"
    assert sess["pending_interrupt"] is None
    assert len(sess["chat_messages"]) == 6


def test_execute_research_forwards_optional_requested_seniority_and_preserves_nl_constraints() -> None:
    sess1: dict[str, Any] = {}
    ensure_session_state(sess1, load_env_file=False)
    execute_research_action(
        sess1,
        mode=MODE_OFFLINE_DEMO,
        raw_request="Junior Data Analyst, Bangalore, 0-2 years",
        requested_seniority="All experience levels",
    )
    brief1: MarketBrief = sess1["latest_brief"]
    assert brief1.seniority_metrics is not None
    assert brief1.seniority_metrics.is_targeted_scope is True
    assert brief1.seniority_metrics.target_seniority == "junior"
    assert brief1.seniority_metrics.target_min_years == 0 and brief1.seniority_metrics.target_max_years == 2
    assert brief1.run_notes.requested_scope.startswith("Junior")

    sess2: dict[str, Any] = {}
    ensure_session_state(sess2, load_env_file=False)
    execute_research_action(
        sess2,
        mode=MODE_OFFLINE_DEMO,
        raw_request="Data Analyst, Bangalore",
        requested_seniority="Junior",
    )
    brief2: MarketBrief = sess2["latest_brief"]
    assert brief2.seniority_metrics is not None
    assert brief2.seniority_metrics.target_seniority == "junior"
    assert brief2.seniority_metrics.conflicting_count == 0
    assert all(b.category != "senior" for b in brief2.seniority_metrics.distribution)


def test_real_llm_and_tool_call_events_stream_live_during_execution() -> None:
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)
    events: list[str] = []

    execute_research_action(
        sess,
        mode=MODE_OFFLINE_DEMO,
        raw_request="Senior Data Analyst in Bangalore",
        on_progress=events.append,
    )
    assert sess["execution_status"] == "completed"
    joined = "\n".join(events)
    assert "IntakeAssessment" in joined
    assert "SearchPlan" in joined
    assert "search_jobs" in joined
    assert "BatchExtractionResult" in joined
    assert "BriefDraft" in joined
    assert any("Hiring request understood" in ev or "Understanding your request" in ev for ev in events)


def test_session_store_lifecycle_and_preference_actions() -> None:
    from langgraph.store.memory import InMemoryStore
    from talent_scout.ui_helpers import (
        clear_session_preferences_action,
        get_session_preferences,
        save_session_preferences_action,
        set_memory_enabled_action,
    )

    sess_a: dict[str, Any] = {}
    sess_b: dict[str, Any] = {}
    ensure_session_state(sess_a, load_env_file=False)
    ensure_session_state(sess_b, load_env_file=False)

    assert isinstance(sess_a["store"], InMemoryStore)
    assert sess_a["user_id"] != sess_a["active_thread_id"]
    assert sess_a["user_id"] != sess_b["user_id"]
    assert sess_a["memory_enabled"] is True

    # Invalid preferences rejected cleanly without crashing
    ok_bad, msg_bad = save_session_preferences_action(sess_a, preferred_currency="BAD9", default_timeframe_days=14)
    assert ok_bad is False
    assert "currency" in msg_bad.lower() or "unsupported" in msg_bad.lower()
    assert get_session_preferences(sess_a) is None

    # Save valid preferences in sess_a -> preserved across new research thread rotation
    ok_good, _ = save_session_preferences_action(
        sess_a,
        preferred_currency="USD",
        seniority="Junior",
        min_experience_years=0,
        max_experience_years=2,
        work_mode="remote",
        default_timeframe_days=14,
    )
    assert ok_good is True
    tid_before = sess_a["active_thread_id"]
    uid_before = sess_a["user_id"]
    store_before = sess_a["store"]
    tid_after = start_new_research_thread(sess_a, clear_chat=True)
    assert tid_after != tid_before
    assert sess_a["user_id"] == uid_before
    assert sess_a["store"] is store_before
    assert get_session_preferences(sess_a) is not None
    assert get_session_preferences(sess_b) is None

    # Run offline search on sess_a -> applies remembered USD / junior / 0-2 / remote / 14d
    execute_research_action(sess_a, mode=MODE_OFFLINE_DEMO, raw_request="Data Analyst in Bangalore")
    brief_a = sess_a["latest_brief"]
    assert brief_a.compensation_metrics.target_currency == "USD"
    assert set(brief_a.run_notes.remembered_preferences_applied) >= {"currency", "work_mode", "timeframe_days"}

    # Disable memory -> ignores stored preferences cleanly on next thread
    set_memory_enabled_action(sess_a, False)
    execute_research_action(sess_a, mode=MODE_OFFLINE_DEMO, raw_request="Data Analyst in Bangalore")
    brief_dis = sess_a["latest_brief"]
    assert brief_dis.compensation_metrics.target_currency == "INR"
    assert brief_dis.run_notes.remembered_preferences_applied == []

    # Re-enable and clear memory -> deleted cleanly
    set_memory_enabled_action(sess_a, True)
    assert clear_session_preferences_action(sess_a) is True
    assert get_session_preferences(sess_a) is None
    execute_research_action(sess_a, mode=MODE_OFFLINE_DEMO, raw_request="Data Analyst in Bangalore")
    assert sess_a["latest_brief"].compensation_metrics.target_currency == "INR"

