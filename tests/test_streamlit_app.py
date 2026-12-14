"""Streamlit AppTest suite verifying the Phase 4B conversational workspace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from talent_scout.config import Settings
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import (
    BriefRecommendations,
    BriefRunNotes,
    CompensationMetrics,
    DemandMetrics,
    MarketBrief,
    SkillMetrics,
)
from talent_scout.ui_helpers import (
    MODE_LIVE_RESEARCH,
    MODE_OFFLINE_DEMO,
    start_new_research_thread,
)

_APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _all_text(at: AppTest, *, root: Any | None = None) -> str:
    node = at if root is None else root
    parts: list[str] = []
    for attr in ("title", "caption", "markdown", "info", "warning", "error", "success", "subheader", "header"):
        for item in getattr(node, attr, []):
            parts.append(str(getattr(item, "value", "")))
    for item in getattr(node, "metric", []):
        parts.append(f"{getattr(item, 'label', '')}: {getattr(item, 'value', '')}")
    return "\n".join(parts)


def test_home_screen_is_minimal_conversational_and_hides_raw_tech_strings() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    assert not at.exception
    main_text = _all_text(at, root=at.main)
    assert "TalentScout" in main_text
    assert "What market are you hiring in?" in main_text
    assert at.session_state["selected_mode"] == MODE_OFFLINE_DEMO
    assert at.session_state["chat_messages"] == []
    # Main workspace hides raw config & thread IDs; Settings expander stays collapsed by default
    assert "MAX_HTTP_REQUESTS_PER_RUN" not in main_text
    assert "Thread ID:" not in main_text
    settings_expanders = [e for e in at.sidebar.expander if getattr(e, "label", "") == "Settings"]
    assert len(settings_expanders) == 1
    assert settings_expanders[0].proto.expanded is False
    assert "JSearch configured:" in _all_text(at, root=at.sidebar)
    assert len(at.chat_input) == 1


def test_saved_reports_accessible_from_sidebar_without_api_calls() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    at.sidebar.button(key="saved_blr_btn").click().run()
    assert not at.exception
    blr_text = _all_text(at)
    assert "Data Analyst" in blr_text
    assert "INR 1,450,000" in blr_text
    assert "Adzuna" in blr_text

    at.sidebar.button(key="saved_aus_btn").click().run()
    assert not at.exception
    aus_text = _all_text(at)
    assert "Mechanical Engineer" in aus_text
    assert "USD 155,000" in aus_text
    assert "Mechanical Engineer, Austin only" in aus_text
    assert "http_budget_exhausted" in aus_text


def test_offline_clear_via_chat_input_and_rerun_stability() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    at.chat_input(key="chat_composer").set_value("Senior Data Analyst in Bangalore").run()
    assert not at.exception

    assert at.session_state["execution_status"] == "completed"
    brief: MarketBrief = at.session_state["latest_brief"]
    assert brief.run_notes.is_synthetic_fixture is True
    assert brief.run_notes.simulated_http_requests == 1
    assert brief.run_notes.actual_http_requests == 0

    tid_before = at.session_state["active_thread_id"]
    at.run()
    assert not at.exception
    assert at.session_state["active_thread_id"] == tid_before
    assert at.session_state["latest_brief"].run_notes.simulated_http_requests == 1

    rendered_json = render_market_brief_json(brief)
    rendered_md = render_market_brief_markdown(brief)
    assert json.loads(rendered_json)["run_notes"]["is_synthetic_fixture"] is True
    assert "SYNTHETIC FIXTURE DEMONSTRATION" in rendered_md


def test_offline_ambiguous_interrupts_and_resumes_conversational_thread() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    at.button(key="example_ambiguous_btn").click().run()
    assert not at.exception

    assert at.session_state["execution_status"] == "awaiting_clarification"
    tid1 = at.session_state["active_thread_id"]
    text_wait = _all_text(at)
    assert "specific engineering discipline" in text_wait
    assert "Engineer, Texas" in text_wait

    # Whitespace answer shows explicit warning while remaining awaiting_clarification on same thread
    at.chat_input(key="chat_composer").set_value("   ").run()
    assert not at.exception
    assert at.session_state["active_thread_id"] == tid1
    assert at.session_state["execution_status"] == "awaiting_clarification"
    warnings = [str(getattr(w, "value", "")) for w in at.warning]
    assert any("enter an answer" in w.lower() for w in warnings)

    # User answers naturally in the same chat composer -> resumes exact thread_id
    at.chat_input(key="chat_composer").set_value("Mechanical Engineer, Austin only").run()
    assert not at.exception
    assert at.session_state["active_thread_id"] == tid1
    assert at.session_state["execution_status"] == "completed"
    brief: MarketBrief = at.session_state["latest_brief"]
    assert brief.recommendations.suggested_job_title == "Mechanical Engineer"
    assert len(brief.run_notes.clarification_history) == 1

    # Section D expanders collapse by default and outlook note is not duplicated
    main_text = _all_text(at, root=at.main)
    assert "Evidence and methodology" in main_text
    assert main_text.count("does not measure candidate supply") <= 1
    report_expanders = [e for e in at.main.expander if "Market details" in e.label or "Evidence & methodology" in e.label]
    assert len(report_expanders) == 2
    assert all(exp.proto.expanded is False for exp in report_expanders)

    # Download buttons render with thread-scoped keys and matching export helpers
    dl_buttons = at.main.get("download_button")
    assert {getattr(b, "label", "") for b in dl_buttons} == {"Download Markdown", "Download JSON"}
    assert any(str(getattr(b, "key", "")).startswith(f"dl_md_{tid1}_") for b in dl_buttons)
    assert any(str(getattr(b, "key", "")).startswith(f"dl_json_{tid1}_") for b in dl_buttons)
    assert json.loads(render_market_brief_json(brief))["recommendations"]["suggested_job_title"] == "Mechanical Engineer"
    assert any(m.avatar == ":material/person:" for m in at.chat_message)
    assert any(m.avatar == ":material/analytics:" for m in at.chat_message)

    # In-report New research button creates a fresh thread cleanly and returns to home screen
    cp = at.session_state["checkpointer"]
    report_new_btns = [b for b in at.main.button if str(getattr(b, "key", "")).startswith("new_res_report_")]
    assert len(report_new_btns) == 1
    report_new_btns[0].click().run()
    assert not at.exception
    assert at.session_state["active_thread_id"] != tid1
    assert at.session_state["checkpointer"] is cp
    assert at.session_state["chat_messages"] == []
    assert "What market are you hiring in?" in _all_text(at)


def test_live_mode_gating_fresh_approval_and_no_secret_exposure() -> None:
    empty_settings = Settings(gemini_api_key=None, adzuna_app_id=None, adzuna_app_key=None)
    with patch("talent_scout.ui_helpers.load_settings", return_value=empty_settings):
        at_missing = AppTest.from_file(_APP_PATH, default_timeout=15).run()
        at_missing.sidebar.radio(key="mode_radio").set_value(MODE_LIVE_RESEARCH).run()
        assert not at_missing.exception
        assert at_missing.chat_input(key="chat_composer").disabled is True
        assert at_missing.button(key="example_clear_btn").disabled is True
        # Missing credentials keep composer locked even if awaiting_clarification
        at_missing.session_state["execution_status"] = "awaiting_clarification"
        at_missing.session_state["active_mode"] = MODE_LIVE_RESEARCH
        at_missing.run()
        assert at_missing.chat_input(key="chat_composer").disabled is True

    configured_settings = Settings(
        gemini_api_key="dummy-gemini-secret-xyz",
        adzuna_app_id="dummy-adzuna-id-123",
        adzuna_app_key="dummy-adzuna-secret-abc",
    )
    with patch("talent_scout.ui_helpers.load_settings", return_value=configured_settings):
        at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
        at.sidebar.radio(key="mode_radio").set_value(MODE_LIVE_RESEARCH).run()
        assert not at.exception

        # Initially unchecked: composer & examples disabled; main surface hides raw env names
        assert at.chat_input(key="chat_composer").disabled is True
        assert at.button(key="example_clear_btn").disabled is True
        assert "MAX_HTTP_REQUESTS_PER_RUN" not in _all_text(at, root=at.main)

        # Checking fresh approval unlocks composer; active clarification preserves continuity
        nonce0 = int(at.session_state["live_approval_nonce"])
        at.checkbox(key=f"live_confirm_{nonce0}").check().run()
        assert at.chat_input(key="chat_composer").disabled is False

        at.session_state["execution_status"] = "awaiting_clarification"
        at.session_state["active_mode"] = MODE_LIVE_RESEARCH
        at.run()
        assert at.chat_input(key="chat_composer").disabled is False

        # Mode drift safeguard: offline active_mode cannot unlock via live branch label
        at.session_state["active_mode"] = MODE_OFFLINE_DEMO
        at.run()
        assert "Resuming active approved live research thread." not in _all_text(at, root=at.main)

        # Starting a new research thread rotates live_approval_nonce and resets checkbox to unchecked
        start_new_research_thread(at.session_state)
        nonce1 = int(at.session_state["live_approval_nonce"])
        assert nonce1 > nonce0
        at.run()
        assert at.checkbox(key=f"live_confirm_{nonce1}").value is False
        assert at.chat_input(key="chat_composer").disabled is True

        rendered = _all_text(at)
        for secret in configured_settings.secret_values():
            assert secret not in rendered
        assert "dummy-adzuna-id-123" not in rendered


def test_incomplete_request_notice_preserves_collapsed_trace() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    at.chat_input(key="chat_composer").set_value("Engineer in Texas").run()
    assert at.session_state["execution_status"] == "awaiting_clarification"
    at.chat_input(key="chat_composer").set_value("unsure role").run()
    assert at.session_state["execution_status"] == "awaiting_clarification"
    at.chat_input(key="chat_composer").set_value("still unsure location").run()
    assert not at.exception
    assert at.session_state["execution_status"] == "incomplete_request"

    trace_expanders = [e for e in at.main.expander if "Technical execution trace" in e.label]
    assert len(trace_expanders) == 1
    assert trace_expanders[0].proto.expanded is False


def test_offline_clarify_pivot_to_software_engineering_in_bengaluru_and_multi_turn_scrollback() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=30).run()
    at.button(key="example_ambiguous_btn").click().run()
    assert at.session_state["execution_status"] == "awaiting_clarification"

    # Answering with specific role & city does NOT repeat identical questions
    at.chat_input(key="chat_composer").set_value("software engineering in bengaluru").run()
    assert not at.exception
    assert at.session_state["execution_status"] == "completed"
    brief1: MarketBrief = at.session_state["latest_brief"]
    assert brief1.recommendations.suggested_job_title == "Software Engineer"
    assert len(at.chat_message) >= 4

    # Asking a second clear market keeps previous messages for scrollback until New research
    at.chat_input(key="chat_composer").set_value("Senior Data Analyst in Bangalore").run()
    assert not at.exception
    assert at.session_state["execution_status"] == "completed"
    assert len(at.chat_message) >= 6
    text_all = _all_text(at, root=at.main)
    assert "Software Engineer" in text_all
    assert "Senior Data Analyst" in text_all

    # Cancel clarification resets input cleanly
    at.chat_input(key="chat_composer").set_value("Engineer, Texas").run()
    assert at.session_state["execution_status"] == "awaiting_clarification"
    at.button(key="cancel_clarify_btn").click().run()
    assert not at.exception
    assert at.session_state["execution_status"] == "idle"
    assert at.session_state["pending_interrupt"] is None


def test_compact_seniority_selector_scope_display_and_saved_sample_compatibility() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=30).run()
    sel = at.selectbox(key="seniority_scope_select")
    assert sel.value == "All experience levels"

    # Saved historical reports remain clean and note that seniority breakdown was unrecorded
    at.sidebar.button(key="saved_blr_btn").click().run()
    assert not at.exception
    saved_text = _all_text(at, root=at.main)
    assert "Seniority breakdown was not recorded" in saved_text
    assert "Research scope:" not in saved_text

    # Untargeted offline run shows Explicit levels rather than Confirmed scope matches
    at.sidebar.button(key="new_research_btn").click().run()
    at.chat_input(key="chat_composer").set_value("Data Analyst, Bangalore").run()
    assert not at.exception
    untargeted_text = _all_text(at, root=at.main)
    assert "Explicit levels:" in untargeted_text
    assert "Confirmed scope matches:" not in untargeted_text

    # New run with Junior selected targets junior population and displays scope & generation mode
    at.sidebar.button(key="new_research_btn").click().run()
    at.selectbox(key="seniority_scope_select").set_value("Junior").run()
    at.chat_input(key="chat_composer").set_value("Data Analyst, Bangalore").run()
    assert not at.exception
    brief: MarketBrief = at.session_state["latest_brief"]
    assert brief.seniority_metrics is not None
    assert brief.seniority_metrics.target_seniority == "junior"
    main_text = _all_text(at, root=at.main)
    assert "Research scope:" in main_text
    assert "Confirmed scope matches:" in main_text
    assert "Junior" in main_text
    assert brief.run_notes.report_generation_mode in {"accepted_llm_draft", "deterministic_fallback"}


def test_missing_compensation_and_limited_evidence_render_honestly_in_chat_report() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    zero_comp_brief = MarketBrief(
        summary="Retrieved 3 postings with missing salary disclosures.",
        insights=[],
        recommendations=BriefRecommendations(
            suggested_job_title="Cloud Analyst",
            salary_band="Unavailable (0 usable disclosed salaries; minimum 5 required)",
            top_skills=[],
        ),
        hiring_outlook="Competitive",
        outlook_reason="Provisional label: cannot be established from 3 retrieved postings.",
        outlook_is_provisional=True,
        demand_metrics=DemandMetrics(
            raw_retrieved_count=3,
            unique_relevant_count=3,
            successfully_analyzed_count=3,
            analysis_coverage_rate=1.0,
            distinct_known_employers=2,
            reference_utc="2026-12-13T12:00:00Z",
        ),
        compensation_metrics=CompensationMetrics(
            total_relevant_postings=3,
            missing_salary_count=3,
            target_currency="USD",
            confidence="Low",
            limitations=["Salary recommendation withheld: only 0 usable disclosed observation(s) (minimum 5 required)."],
        ),
        skill_metrics=SkillMetrics(
            denominator_analyzed_count=3,
            total_relevant_postings=3,
            confidence="Low",
        ),
        run_notes=BriefRunNotes(
            original_request="Cloud Analyst in Seattle",
            raw_retrieved_count=3,
            unique_relevant_count=3,
            successfully_analyzed_count=3,
            http_requests_used=1,
            actual_http_requests=0,
            simulated_http_requests=1,
            retrieval_status="limited_evidence",
            stop_reason="http_budget_exhausted",
            budget_limited=True,
            is_synthetic_fixture=True,
            errors_and_limitations=["Limited evidence warning: budget reached."],
        ),
    )
    at.session_state["execution_status"] = "completed"
    at.session_state["latest_brief"] = zero_comp_brief
    at.session_state["chat_messages"] = [
        {"role": "user", "kind": "text", "content": "Cloud Analyst in Seattle"},
        {
            "role": "assistant",
            "kind": "report",
            "brief": zero_comp_brief,
            "state": {"executed_nodes": ["intake_and_assess", "plan_search", "execute_search", "filter_and_dedupe", "analyze_batches", "aggregate_metrics", "write_brief"]},
            "telemetry": None,
            "is_saved_sample": False,
            "saved_timestamp": None,
            "saved_notes": None,
        },
    ]
    at.run()
    assert not at.exception
    rendered = _all_text(at)
    assert "Median annual salary: N/A" in rendered
    assert "Unavailable" in rendered
    assert "USD 0" not in rendered
    assert "limited_evidence" in rendered.lower() or "limited evidence" in rendered.lower()


def test_reference_ui_stages_and_visual_report_sections_render_cleanly() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    assert not at.exception
    home_text = _all_text(at, root=at.main)
    assert "Try an example" in home_text
    assert "Evidence-driven recruitment market intelligence" in home_text

    # Stage 3: clear run renders compact 5-section visual report inside conversation
    at.button(key="example_clear_btn").click().run()
    assert not at.exception
    report_text = _all_text(at, root=at.main)
    assert "1. Experience-level matching" in report_text
    assert "2. Most requested skills" in report_text
    assert "3. Compensation intelligence" in report_text
    assert "4. Hiring demand by posting age" in report_text
    assert "Top hiring employers" in report_text
    assert "5. Hiring recommendations" in report_text
    assert "Recently posted" in report_text

    # Charts rendered for experience matching, skills, compensation, disclosure, recency, employers
    vega_charts = at.main.get("arrow_vega_lite_chart") or at.main.get("vega_lite_chart")
    assert len(vega_charts) >= 5

    # Detailed tables/IDs/notes remain collapsed inside expanders
    report_expanders = [e for e in at.main.expander if "Market details" in e.label or "Evidence & methodology" in e.label]
    assert len(report_expanders) == 2
    assert all(exp.proto.expanded is False for exp in report_expanders)


def test_settings_research_preferences_cross_thread_save_clear_and_notice() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    assert not at.exception

    sidebar_text = _all_text(at, root=at.sidebar)
    assert "Research preferences" in sidebar_text
    assert at.sidebar.checkbox(key="remember_prefs_chk").value is True

    # Configure and save preferences inside sidebar Settings
    at.sidebar.selectbox(key="pref_currency_sel").select("USD")
    at.sidebar.selectbox(key="pref_work_mode_sel").select("remote")
    at.sidebar.selectbox(key="pref_days_sel").select("14 days").run()
    at.sidebar.button(key="save_prefs_btn").click().run()
    assert not at.exception
    assert at.session_state["store"] is not None
    after_save_sidebar = _all_text(at, root=at.sidebar)
    assert "Saved in Store: `Currency=USD, Work=remote, Window=14d`" in after_save_sidebar
    assert "Saved in Store: `None`" not in after_save_sidebar

    # Execute a research request on a new thread -> saved preferences apply and show concise notification
    at.button(key="example_clear_btn").click().run()
    assert not at.exception
    brief: MarketBrief = at.session_state["latest_brief"]
    assert brief.compensation_metrics.target_currency == "USD"
    assert set(brief.run_notes.remembered_preferences_applied) >= {"currency", "work_mode", "timeframe_days"}
    main_text = _all_text(at, root=at.main)
    assert "Applied saved preferences" in main_text
    assert "USD" in main_text

    # Clear memory -> next research run reverts to local market defaults (INR for Bangalore) and resets widgets
    at.sidebar.button(key="clear_prefs_btn").click().run()
    assert not at.exception
    assert at.sidebar.selectbox(key="pref_currency_sel").value == "Default (local market)"
    assert "Saved in Store: `None`" in _all_text(at, root=at.sidebar)
    at.chat_input(key="chat_composer").set_value("Data Analyst in Bangalore").run()
    assert not at.exception
    brief2: MarketBrief = at.session_state["latest_brief"]
    assert brief2.compensation_metrics.target_currency == "INR"
    assert brief2.run_notes.remembered_preferences_applied == []


def test_batch_telemetry_trace_renders_without_none_placeholders() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=30).run()
    at.button(key="example_clear_btn").click().run()
    assert not at.exception
    main_text = _all_text(at, root=at.main)
    assert "Batch telemetry:" in main_text
    assert "parallel_async_send" in main_text
    assert "None/None" not in main_text
    assert "5/0 posting(s)" not in main_text
    assert "(5/5 posting(s))" in main_text


