"""Conversational AI market intelligence workspace for TalentScout."""

from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st

from talent_scout.charts import (
    build_compensation_range_chart,
    build_disclosure_bar_chart,
    build_employers_bar_chart,
    build_experience_matching_donut_chart,
    build_recency_bar_chart,
    build_seniority_bar_chart,
    build_skills_bar_chart,
)
from talent_scout.config import Settings
from talent_scout.memory import format_experience_bounds_label
from talent_scout.schemas import MarketBrief
from talent_scout.ui_helpers import (
    MODE_LIVE_RESEARCH,
    MODE_OFFLINE_DEMO,
    MODE_SAVED_LIVE,
    PREF_CURRENCY_OPTIONS,
    PREF_WINDOW_OPTIONS,
    PREF_WORK_MODE_OPTIONS,
    SENIORITY_SELECTOR_OPTIONS,
    activate_saved_sample,
    cancel_clarification_action,
    check_live_readiness,
    clear_session_preferences_action,
    compute_node_trace,
    ensure_session_state,
    execute_research_action,
    format_optional_money,
    get_export_payloads,
    get_server_usage_snapshot,
    get_session_preferences,
    load_saved_samples,
    save_session_preferences_action,
    set_execution_options_action,
    set_memory_enabled_action,
    start_new_research_thread,
    submit_clarification_action,
    submit_plan_approval_action,
    sync_preference_widgets_from_store,
)

_USER_AVATAR = ":material/person:"
_AGENT_AVATAR = ":material/analytics:"

st.set_page_config(
    page_title="TalentScout",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      header[data-testid="stHeader"] {
        background: rgba(18, 18, 19, 0.90);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid #222226;
      }
      .stApp {
        background-color: #121213;
        color: #F4F4F5;
      }
      section[data-testid="stSidebar"] {
        background-color: #161618;
        border-right: 1px solid #27272A;
      }
      .stMainBlockContainer {
        max-width: 780px;
        padding-top: 3.5rem;
        padding-bottom: 5.5rem;
      }
      /* Keep structural outlines flat and crisp without nested ghost shadows */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #18181B;
        border: 1px solid #27272A !important;
        border-radius: 12px !important;
        box-shadow: none !important;
      }
      /* Conversation turn geometry: user prompt right-aligned pill, assistant crisp left-aligned */
      [data-testid="stChatMessage"] {
        background: transparent;
        padding: 0.65rem 0;
        gap: 0.75rem;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
        justify-content: flex-start;
        background: #0A0A0B;
        border: 1px solid #27272A;
        border-radius: 16px;
        padding: 0.7rem 1.05rem;
        margin: 0.45rem 0 0.75rem auto;
        width: fit-content;
        max-width: 78%;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {
        background-color: #1E1E22 !important;
        color: #D4D4D8 !important;
        border: 1px solid #2E2E34;
      }
      [data-testid="stChatMessageAvatarAssistant"] {
        background-color: #0D9488 !important;
        color: #FFFFFF !important;
      }
      .ts-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin: 0.25rem 0 0.75rem 0;
      }
      .ts-pill {
        display: inline-block;
        background: #1E1E22;
        border: 1px solid #2E2E34;
        color: #E4E4E7;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 12px;
        line-height: 1.5;
      }
      .ts-pill-teal {
        background: rgba(13, 148, 136, 0.16);
        border: 1px solid rgba(13, 148, 136, 0.42);
        color: #5EEAD4;
      }
      .ts-pill-amber {
        background: rgba(212, 163, 89, 0.14);
        border: 1px solid rgba(212, 163, 89, 0.38);
        color: #F3C47A;
      }
      .ts-pill-rose {
        background: rgba(225, 29, 72, 0.14);
        border: 1px solid rgba(225, 29, 72, 0.38);
        color: #FDA4AF;
      }
      .ts-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.65rem;
        margin-bottom: 0.65rem;
        border-bottom: 1px solid #27272A;
      }
      .ts-brand {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F4F4F5;
      }
      .ts-brand-sub {
        color: #94A3B8;
        font-size: 0.82rem;
        margin-left: 0.45rem;
      }
      .ts-status-done {
        color: #2DD4BF;
        font-size: 0.82rem;
        font-weight: 500;
      }
      .ts-status-wait {
        color: #F3C47A;
        font-size: 0.82rem;
        font-weight: 500;
      }
      .stMainBlockContainer:has(#ts-home-marker) h1 {
        text-align: center;
        margin-top: 1.5rem;
        margin-bottom: 0.25rem;
      }
      .ts-hero-sub {
        text-align: center;
        color: #A1A1AA;
        font-size: 0.96rem;
        margin-bottom: 1.5rem;
      }
      .ts-footer-tag {
        text-align: center;
        color: #94A3B8;
        font-size: 0.82rem;
        margin-top: 1.35rem;
      }
      .ts-scope-grid {
        display: grid;
        grid-template-columns: 140px 1fr;
        gap: 6px 12px;
        font-size: 0.88rem;
        padding: 0.15rem 0;
      }
      .ts-scope-k {
        color: #94A3B8;
      }
      .ts-scope-v {
        color: #F4F4F5;
        text-align: right;
        font-weight: 500;
      }
      .ts-legend-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 4px 0;
        font-size: 0.88rem;
        border-bottom: 1px solid #222226;
      }
      .ts-legend-row:last-child {
        border-bottom: none;
      }
      .ts-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 8px;
      }
      .stMetric [data-testid="stMetricLabel"] {
        color: #A1A1AA;
      }
      .stMetric [data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
        font-size: 1.55rem;
        line-height: 1.25;
        white-space: normal;
        overflow-wrap: anywhere;
        color: #F4F4F5;
      }
      div[data-testid="stDataFrame"] {
        font-variant-numeric: tabular-nums;
      }
      h1, h2, h3 {
        letter-spacing: -0.02em;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", (text or "brief").lower()).strip("-")
    return cleaned[:48] or "brief"


def _esc(text: Any) -> str:
    return html.escape(str(text or ""))


def _on_new_research() -> None:
    start_new_research_thread(st.session_state)
    st.session_state["active_mode"] = st.session_state.get("selected_mode", MODE_OFFLINE_DEMO)


def _on_mode_change() -> None:
    new_mode = st.session_state.get("mode_radio", MODE_OFFLINE_DEMO)
    old_mode = st.session_state.get("selected_mode", MODE_OFFLINE_DEMO)
    st.session_state["selected_mode"] = new_mode
    if new_mode != old_mode:
        start_new_research_thread(st.session_state)
        st.session_state["active_mode"] = new_mode


def _load_saved_report(sample_key: str) -> None:
    activate_saved_sample(st.session_state, sample_key)


def _render_sidebar(settings: Settings) -> str:
    saved_samples = load_saved_samples()
    with st.sidebar:
        st.markdown("**TalentScout**")
        st.caption("Recruitment market intelligence")
        st.button(
            "New research",
            key="new_research_btn",
            type="primary",
            on_click=_on_new_research,
            width="stretch",
        )

        st.divider()
        modes = (MODE_OFFLINE_DEMO, MODE_LIVE_RESEARCH)
        cur_mode = st.session_state.get("selected_mode", MODE_OFFLINE_DEMO)
        if cur_mode not in modes:
            cur_mode = MODE_OFFLINE_DEMO
            st.session_state["selected_mode"] = cur_mode

        mode = st.radio(
            "Research mode",
            options=list(modes),
            index=modes.index(cur_mode),
            key="mode_radio",
            on_change=_on_mode_change,
        )

        st.markdown("**Saved reports**")
        if "clear_request" in saved_samples:
            st.button(
                "Data Analyst, Bangalore",
                key="saved_blr_btn",
                on_click=_load_saved_report,
                args=("clear_request",),
                width="stretch",
            )
        if "ambiguous_request" in saved_samples:
            st.button(
                "Mechanical Engineer, Austin",
                key="saved_aus_btn",
                on_click=_load_saved_report,
                args=("ambiguous_request",),
                width="stretch",
            )

        st.divider()
        with st.expander("Settings", expanded=False):
            st.markdown("**Research preferences**")
            remember_val = st.checkbox(
                "Remember preferences",
                value=bool(st.session_state.get("memory_enabled", True)),
                key="remember_prefs_chk",
                help="Apply saved preferences across research threads in this session.",
            )
            if remember_val != bool(st.session_state.get("memory_enabled", True)):
                set_memory_enabled_action(st.session_state, remember_val)

            pref_curr = st.selectbox(
                "Preferred currency",
                options=list(PREF_CURRENCY_OPTIONS),
                key="pref_currency_sel",
            )
            pref_sen = st.selectbox(
                "Preferred seniority",
                options=["Any", *SENIORITY_SELECTOR_OPTIONS[1:]],
                key="pref_seniority_sel",
            )
            py1, py2 = st.columns(2)
            with py1:
                pref_min_y = st.number_input(
                    "Min years",
                    min_value=0,
                    max_value=50,
                    value=None,
                    step=1,
                    placeholder="Any",
                    key="pref_min_yrs_num",
                )
            with py2:
                pref_max_y = st.number_input(
                    "Max years",
                    min_value=0,
                    max_value=50,
                    value=None,
                    step=1,
                    placeholder="Any",
                    key="pref_max_yrs_num",
                )
            pref_work = st.selectbox(
                "Work arrangement",
                options=list(PREF_WORK_MODE_OPTIONS),
                key="pref_work_mode_sel",
            )
            pref_days = st.selectbox(
                "Default search period",
                options=list(PREF_WINDOW_OPTIONS),
                key="pref_days_sel",
            )

            def _on_clear_preferences() -> None:
                clear_session_preferences_action(st.session_state)
                for wk, default_v in (
                    ("pref_currency_sel", PREF_CURRENCY_OPTIONS[0]),
                    ("pref_seniority_sel", "Any"),
                    ("pref_min_yrs_num", None),
                    ("pref_max_yrs_num", None),
                    ("pref_work_mode_sel", PREF_WORK_MODE_OPTIONS[0]),
                    ("pref_days_sel", PREF_WINDOW_OPTIONS[0]),
                ):
                    if wk in st.session_state:
                        st.session_state[wk] = default_v

            pb1, pb2 = st.columns(2)
            with pb1:
                if st.button("Save preferences", key="save_prefs_btn", width="stretch"):
                    save_session_preferences_action(
                        st.session_state,
                        preferred_currency=pref_curr,
                        seniority=pref_sen,
                        min_experience_years=int(pref_min_y) if pref_min_y is not None else None,
                        max_experience_years=int(pref_max_y) if pref_max_y is not None else None,
                        work_mode=pref_work,
                        default_timeframe_days=pref_days,
                    )
            with pb2:
                st.button(
                    "Clear memory",
                    key="clear_prefs_btn",
                    on_click=_on_clear_preferences,
                    width="stretch",
                )

            saved_prefs = get_session_preferences(st.session_state)
            if saved_prefs is not None:
                active_mem = []
                if saved_prefs.preferred_currency:
                    active_mem.append(f"Currency={saved_prefs.preferred_currency}")
                if saved_prefs.seniority:
                    active_mem.append(f"Seniority={saved_prefs.seniority}")
                if saved_prefs.min_experience_years is not None or saved_prefs.max_experience_years is not None:
                    exp_lbl = format_experience_bounds_label(
                        saved_prefs.min_experience_years,
                        saved_prefs.max_experience_years,
                        unit="y",
                    ).replace(" ", "")
                    active_mem.append(f"Exp={exp_lbl}")
                if saved_prefs.work_mode:
                    active_mem.append(f"Work={saved_prefs.work_mode}")
                if saved_prefs.default_timeframe_days is not None:
                    active_mem.append(f"Window={saved_prefs.default_timeframe_days}d")
                mem_label = ", ".join(active_mem) if active_mem else "None set"
                st.caption(f"Saved in Store: `{mem_label}`")
            else:
                st.caption("Saved in Store: `None`")

            fb = st.session_state.get("preference_feedback")
            if isinstance(fb, (tuple, list)) and len(fb) == 2:
                level, msg = fb
                if level == "success":
                    st.success(str(msg))
                elif level == "error":
                    st.error(str(msg))
                else:
                    st.info(str(msg))
            st.caption("Session memory uses LangGraph InMemoryStore and resets on server restart.")

            st.divider()
            st.markdown("**Execution & approval controls**")
            cur_par = bool(
                st.session_state.get("ui_parallel_batch_analysis", settings.parallel_batch_analysis)
            )
            cur_plan_req = bool(
                st.session_state.get("ui_require_plan_approval", settings.require_plan_approval)
            )
            par_chk = st.checkbox(
                "Parallel batch analysis (async Send)",
                value=cur_par,
                key="parallel_batch_chk",
                help="Run token-aware batches asynchronously via LangGraph Send workers.",
            )
            plan_chk = st.checkbox(
                "Require search plan approval",
                value=cur_plan_req,
                key="plan_approval_chk",
                help="Pause after search planning so you can approve, edit, or cancel before fetching jobs.",
            )
            if par_chk != cur_par or plan_chk != cur_plan_req:
                settings = set_execution_options_action(
                    st.session_state,
                    parallel_batch_analysis=par_chk,
                    require_plan_approval=plan_chk,
                )

            st.divider()
            st.caption(f"Thread ID: `{st.session_state['active_thread_id']}`")
            st.caption(f"User ID: `{st.session_state.get('user_id', 'default')}`")
            st.caption(f"Status: `{st.session_state['execution_status']}`")
            fallback_lbl = (
                settings.fallback_jobs_provider
                if settings.jobs_fallback_enabled
                else "disabled"
            )
            jsearch_cfg = "Yes" if settings.is_jsearch_fallback_ready() else "No"
            st.caption(
                f"Primary provider: `{settings.primary_jobs_provider}` | "
                f"Fallback: `{fallback_lbl}` | JSearch configured: `{jsearch_cfg}`"
            )
            st.caption(
                f"Model: `{settings.gemini_model}` | Target postings: `{settings.target_postings}` | "
                f"MAX_HTTP_REQUESTS_PER_RUN={settings.max_http_requests_per_run} "
                f"(Adzuna={settings.adzuna_max_http_requests_per_run}, "
                f"JSearch={settings.jsearch_max_http_requests_per_run}, "
                f"JSearch credits={settings.jsearch_max_credits_per_run})"
            )
            st.caption(
                f"Batch execution: `{'parallel_async_send' if settings.parallel_batch_analysis else 'sequential'}` | "
                f"Max concurrency: `{settings.max_analysis_concurrency}` | "
                f"Max batch input tokens: `{settings.max_batch_input_tokens}` | "
                f"Max postings/batch: `{settings.batch_size}`"
            )
            hosted_lbl = "Yes" if settings.hosted_deployment else "No"
            if settings.hosted_deployment and settings.is_hosted_live_enabled():
                live_gate_lbl = "Public live enabled (shared server cap)"
            elif settings.hosted_deployment:
                live_gate_lbl = "Disabled in hosted mode"
            elif settings.is_shared_live_cap_enabled():
                live_gate_lbl = "Local (.env / shared server cap)"
            else:
                live_gate_lbl = "Local (.env / env)"
            st.caption(f"Hosted deployment: `{hosted_lbl}` | Live policy: `{live_gate_lbl}`")
            if settings.is_shared_live_cap_enabled():
                usage_snap = get_server_usage_snapshot(settings)
                win_lbl = (
                    f"{usage_snap.window_hours}h window"
                    if usage_snap.window_hours > 0
                    else "process lifetime"
                )
                st.caption(
                    f"Server live quota: `{usage_snap.runs_used}/{usage_snap.runs_limit}` runs | "
                    f"`{usage_snap.http_requests_used}/{usage_snap.http_requests_limit}` HTTP requests ({win_lbl})"
                )
            ready, missing = check_live_readiness(settings)
            if ready:
                st.caption("Live credentials: Configured in `.env` / deployment secrets.")
            else:
                st.caption(f"Missing live credentials: {', '.join(missing)}")
    return str(mode)


def _render_execution_trace_details(
    state: dict[str, Any],
    tel: Any,
    saved_notes: dict[str, Any] | None,
    trace_status: str,
    stream_events: list[str] | None = None,
) -> None:
    """Render collapsed technical node trace, real event stream, batch summary, and LLM telemetry."""
    executed_nodes = list(state.get("executed_nodes") or [])
    st.dataframe(compute_node_trace(executed_nodes, trace_status), width="stretch", hide_index=True)

    if stream_events:
        st.caption("Real streamed execution events:")
        for ev in stream_events:
            st.caption(f"- {ev}")

    batch_summary = state.get("batch_analysis")
    saved_batches = (saved_notes or {}).get("batch_analysis_summary")
    if batch_summary is not None:
        in_tot = (
            str(batch_summary.total_actual_input_tokens)
            if batch_summary.total_actual_input_tokens is not None
            else "N/A"
        )
        out_tot = (
            str(batch_summary.total_actual_output_tokens)
            if batch_summary.total_actual_output_tokens is not None
            else "N/A"
        )
        st.caption(
            f"Batch telemetry: mode=`{batch_summary.execution_mode}` | "
            f"Max concurrency={batch_summary.max_observed_concurrency}/{batch_summary.configured_max_concurrency} | "
            f"LLM calls={batch_summary.total_llm_calls} | Retries={batch_summary.total_retries} | "
            f"Tokens (est/in/out)={batch_summary.total_estimated_input_tokens}/"
            f"{in_tot}/{out_tot} "
            f"({batch_summary.token_count_method})"
        )
        if (
            batch_summary.context_limit_failures
            or batch_summary.rate_limit_failures
            or batch_summary.oversized_posting_ids
        ):
            st.caption(
                f"Batch limits: context_limit_failures={batch_summary.context_limit_failures}, "
                f"rate_limit_failures={batch_summary.rate_limit_failures}, "
                f"oversized_postings={len(batch_summary.oversized_posting_ids)}"
            )
        st.dataframe(
            [
                {
                    "Batch": b.batch_index,
                    "Status": b.status,
                    "Postings": b.posting_count,
                    "Analyzed": b.analyzed_count,
                    "Est. Tokens": b.estimated_input_tokens,
                    "Actual In/Out Tokens": (
                        "N/A"
                        if b.actual_input_tokens is None and b.actual_output_tokens is None
                        else f"{b.actual_input_tokens if b.actual_input_tokens is not None else 'N/A'}/"
                        f"{b.actual_output_tokens if b.actual_output_tokens is not None else 'N/A'}"
                    ),
                    "Duration (s)": round(b.duration_seconds, 2),
                    "LLM Calls": b.llm_calls,
                    "Retries": b.retries,
                    "Rejected Unverified Skills": b.rejected_unsupported_skills,
                    "Rejected Unverified Seniority": b.rejected_unverified_seniority,
                    "Error": b.error or "",
                }
                for b in batch_summary.batch_summaries
            ],
            width="stretch",
            hide_index=True,
        )
    elif saved_batches and saved_batches.get("batches"):
        st.dataframe(saved_batches["batches"], width="stretch", hide_index=True)

    if tel is not None:
        dur = f"{tel.duration_seconds:.2f}s" if tel.duration_seconds is not None else "Not measured"
        kind_lbl = "Simulated calls" if tel.is_simulated_llm else "Gemini calls"
        st.caption(f"Duration: {dur} | {kind_lbl}: {tel.llm_calls_total}")
        if tel.token_usage:
            st.json(tel.token_usage)


def _outlook_badge_html(outlook: str, is_provisional: bool) -> str:
    cls = "ts-pill-amber"
    if outlook == "Favourable":
        cls = "ts-pill-teal"
    elif outlook == "Hard to fill":
        cls = "ts-pill-rose"
    label = f"{outlook} (Provisional)" if is_provisional else outlook
    return f'<span class="ts-pill {cls}">{_esc(label)}</span>'


def _confidence_badge_html(confidence: str) -> str:
    cls = "ts-pill-amber"
    if confidence == "High":
        cls = "ts-pill-teal"
    elif confidence == "Low":
        cls = "ts-pill-amber"
    return f'<span class="ts-pill {cls}">{_esc(confidence)} confidence</span>'


def _render_market_report(
    msg: dict[str, Any],
    settings: Settings,
    idx: int,
) -> None:
    brief: MarketBrief = msg["brief"]
    state: dict[str, Any] = dict(msg.get("state") or {})
    tel = msg.get("telemetry")
    stream_events = list(msg.get("stream_events") or [])
    is_saved = bool(msg.get("is_saved_sample", False))
    saved_ts = msg.get("saved_timestamp")
    saved_notes = msg.get("saved_notes")

    d = brief.demand_metrics
    c = brief.compensation_metrics
    s = brief.skill_metrics
    rn = brief.run_notes
    sen_metrics = brief.seniority_metrics
    parsed = state.get("parsed_request")

    has_phase4c_meta = (sen_metrics is not None) or (rn.report_generation_mode != "unknown")

    role_label = (
        parsed.role
        if parsed is not None and getattr(parsed, "role", None)
        else brief.recommendations.suggested_job_title
    )
    if parsed is not None and getattr(parsed, "location", None):
        cc = (parsed.country_code or "").strip().upper()
        loc_label = f"{parsed.location} ({cc})" if cc else str(parsed.location)
    elif rn.search_attempts:
        att = rn.search_attempts[0]
        loc_label = f"{att.where} ({att.country_code.upper()})"
    else:
        loc_label = "Unspecified"

    # Quiet provenance caption
    if is_saved:
        st.caption(f"Saved live report (recorded `{saved_ts}`; loaded offline with 0 API calls).")
    elif rn.is_synthetic_fixture:
        st.caption("SYNTHETIC FIXTURE DEMONSTRATION (offline demo using 0 live API calls).")
    else:
        prov_label = " + ".join(
            "JSearch" if p == "jsearch" else "Adzuna"
            for p in (rn.providers_used or ["adzuna"])
        )
        st.caption(f"Live research report generated via Gemini and {prov_label}.")

    if rn.remembered_preferences_applied:
        applied_notes = [n for n in rn.preference_precedence_notes if n.startswith("Applied saved preferences")]
        notice_txt = (
            applied_notes[0]
            if applied_notes
            else f"Applied saved preferences from session memory: {', '.join(rn.remembered_preferences_applied)}."
        )
        st.info(notice_txt)

    if rn.retrieval_status == "limited_evidence" or rn.budget_limited or brief.outlook_is_provisional:
        reason = rn.stop_reason or "sparse sample"
        st.warning(
            f"Limited evidence (`{reason}`): interpret market counts and recommendations cautiously."
        )

    # Compact Research scope card on new runs (matched to Screen 2 completion context)
    if has_phase4c_meta and parsed is not None:
        days_window = rn.search_attempts[-1].max_days_old if rn.search_attempts else (parsed.timeframe_days or 30)
        with st.container(border=True):
            st.caption("Research scope")
            st.markdown(
                '<div class="ts-scope-grid">'
                f'<span class="ts-scope-k">Role</span><span class="ts-scope-v">{_esc(role_label)}</span>'
                f'<span class="ts-scope-k">Location</span><span class="ts-scope-v">{_esc(loc_label)}</span>'
                f'<span class="ts-scope-k">Experience</span><span class="ts-scope-v">{_esc(rn.requested_scope)}</span>'
                f'<span class="ts-scope-k">Search period</span><span class="ts-scope-v">Last {_esc(days_window)} days</span>'
                f'<span class="ts-scope-k">Currency</span><span class="ts-scope-v">{_esc(c.target_currency or "Local")}</span>'
                "</div>",
                unsafe_allow_html=True,
            )

    # Header & concise pills
    st.subheader(f"{role_label}, {loc_label}")
    if has_phase4c_meta:
        st.caption(f"Research scope: {rn.requested_scope}")

    period_lbl = (
        f"Last {rn.search_attempts[-1].max_days_old} days"
        if rn.search_attempts
        else "30-day window"
    )
    prov_lbl = (
        "Saved live report"
        if is_saved
        else ("Synthetic fixture" if rn.is_synthetic_fixture else "Live market data")
    )
    pill_items = [
        rn.requested_scope if has_phase4c_meta else "All levels (historical)",
        period_lbl,
        prov_lbl,
    ]
    st.markdown(
        '<div class="ts-pill-row">'
        + "".join(f'<span class="ts-pill">{_esc(p)}</span>' for p in pill_items)
        + "</div>",
        unsafe_allow_html=True,
    )

    st.write(brief.summary)

    # 2x2 KPI cards matching Screen 3 hierarchy (flat dark 1px cards, tabular figures)
    recent_val = str(d.recency_last_7_days) if d.valid_date_count > 0 else "N/A"
    if sen_metrics is not None and sen_metrics.is_targeted_scope:
        jobs_lbl = "Confirmed matching jobs"
        jobs_val = f"{sen_metrics.confirmed_match_count}"
    else:
        jobs_lbl = "Relevant jobs"
        jobs_val = str(d.unique_relevant_count)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        with st.container(border=True):
            st.metric(jobs_lbl, jobs_val)
    with r1c2:
        with st.container(border=True):
            st.metric("Hiring employers", str(d.distinct_known_employers))

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        with st.container(border=True):
            st.metric("Median annual salary", format_optional_money(c.median_annual, c.target_currency))
    with r2c2:
        with st.container(border=True):
            st.metric("Recently posted", recent_val)

    # Hiring outlook row with right-aligned status pill (keep supply disclaimer single!)
    out_left, out_right = st.columns([4, 1.4], vertical_alignment="center")
    with out_left:
        st.markdown("**Hiring outlook**")
        reason_lower = brief.outlook_reason.lower()
        if "does not measure candidate supply" in reason_lower or "not candidate supply" in reason_lower:
            st.caption(brief.outlook_reason)
        else:
            st.caption(f"{brief.outlook_reason} (Postings indicate employer demand, not candidate supply.)")
    with out_right:
        st.markdown(
            f'<div style="text-align:right;">{_outlook_badge_html(brief.hiring_outlook, brief.outlook_is_provisional)}</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # 1. Experience-level matching and distribution
    st.markdown("### 1. Experience-level matching")
    ring_chart = build_experience_matching_donut_chart(sen_metrics)
    sen_bar = build_seniority_bar_chart(sen_metrics)
    if ring_chart is not None and sen_metrics is not None:
        exp_left, exp_right = st.columns([1.2, 2], vertical_alignment="center")
        with exp_left:
            st.altair_chart(ring_chart, width="stretch")
        with exp_right:
            denom = sen_metrics.denominator_count
            if sen_metrics.is_targeted_scope:
                rows_html = [
                    ("#0D9488", f"Confirmed ({sen_metrics.requested_scope_label})", sen_metrics.confirmed_match_count),
                    ("#94A3B8", "Experience unknown", sen_metrics.unknown_experience_count),
                    ("#D4A359", "Conflicting experience", sen_metrics.conflicting_count),
                ]
                other_non_conf = max(0, sen_metrics.other_explicit_level_count - sen_metrics.conflicting_count)
                if other_non_conf > 0:
                    rows_html.append(("#64748B", "Other explicit levels", other_non_conf))
            else:
                explicit_cnt = max(0, denom - sen_metrics.unknown_experience_count)
                rows_html = [
                    ("#0D9488", "Explicit seniority / years", explicit_cnt),
                    ("#94A3B8", "Experience unknown", sen_metrics.unknown_experience_count),
                ]
            legend_markup = []
            for dot_col, lbl, cnt in rows_html:
                pct = (cnt / denom) * 100.0 if denom else 0.0
                legend_markup.append(
                    '<div class="ts-legend-row">'
                    f'<span><span class="ts-dot" style="background:{dot_col};"></span>{_esc(lbl)}</span>'
                    f'<span style="font-variant-numeric:tabular-nums;color:#F4F4F5;">{cnt} ({pct:.0f}%)</span>'
                    "</div>"
                )
            st.markdown("".join(legend_markup), unsafe_allow_html=True)

        if sen_bar is not None:
            st.altair_chart(sen_bar, width="stretch")

        if sen_metrics.is_targeted_scope:
            st.caption(
                f"Scope: {sen_metrics.requested_scope_label} | Confirmed scope matches: {sen_metrics.confirmed_match_count} | "
                f"Other explicit levels: {sen_metrics.other_explicit_level_count} | Unknown/unstated: {sen_metrics.unknown_experience_count}. "
                "Only confirmed matching postings contribute to targeted salary and skill recommendations."
            )
        else:
            explicit_cnt = max(0, sen_metrics.denominator_count - sen_metrics.unknown_experience_count)
            st.caption(
                f"Scope: {sen_metrics.requested_scope_label} | Explicit levels: {explicit_cnt}/{sen_metrics.denominator_count} | "
                f"Unknown/unstated: {sen_metrics.unknown_experience_count}"
            )
    elif is_saved or sen_metrics is None:
        st.caption("Seniority breakdown was not recorded in this saved historical report.")
    else:
        st.caption("Zero analyzed postings available to summarize seniority distribution.")

    st.divider()

    # 2. Most requested skills
    st.markdown("### 2. Most requested skills")
    skills_chart = build_skills_bar_chart(s)
    if skills_chart is not None:
        st.caption(f"Based on {s.denominator_analyzed_count} analyzed postings")
        st.altair_chart(skills_chart, width="stretch")
        st.caption(
            f"Skill mentions in available descriptions (up to 500 characters) | {s.confidence} confidence"
        )
        if s.scope_note:
            st.caption(s.scope_note)
    else:
        st.info(
            "No verified skills were extracted within the confirmed scope."
            if s.scope_note
            else "No verified skills were extracted from analyzed postings."
        )
        if s.scope_note:
            st.caption(s.scope_note)

    st.divider()

    # 3. Compensation intelligence
    st.markdown("### 3. Compensation intelligence")
    comp_l, comp_r = st.columns([3, 1.3], vertical_alignment="center")
    with comp_l:
        st.caption("Median annual compensation")
        st.markdown(f"#### {format_optional_money(c.median_annual, c.target_currency)}")
    with comp_r:
        st.markdown(
            f'<div style="text-align:right;">{_confidence_badge_html(c.confidence)}</div>',
            unsafe_allow_html=True,
        )

    comp_chart = build_compensation_range_chart(c)
    if comp_chart is not None:
        st.altair_chart(comp_chart, width="stretch")
        p25_str = format_optional_money(c.p25_annual, c.target_currency)
        p75_str = format_optional_money(c.p75_annual, c.target_currency)
        st.caption(f"Middle 50% salary range: {p25_str} to {p75_str}")
        if has_phase4c_meta and c.population_note:
            st.caption(c.population_note)
    else:
        st.info("No usable employer-disclosed compensation available in this sample.")
        if has_phase4c_meta and c.population_note:
            st.caption(c.population_note)

    st.markdown("**Salary evidence coverage**")
    coverage_bar = build_disclosure_bar_chart(c)
    if coverage_bar is not None:
        st.altair_chart(coverage_bar, width="stretch")
        usable_pct = (c.usable_disclosed_count / c.total_relevant_postings) * 100.0 if c.total_relevant_postings else 0.0
        scope_part = f" | Scope: {c.scope_label}" if has_phase4c_meta else ""
        st.caption(
            f"Usable disclosed: {c.usable_disclosed_count}/{c.total_relevant_postings} ({usable_pct:.1f}%) | "
            f"Predicted excluded: {c.predicted_count} | Missing: {c.missing_salary_count}{scope_part}"
        )
    else:
        st.caption("No postings available to summarize salary disclosure.")

    st.divider()

    # 4. Hiring demand by posting age & Top hiring employers
    st.markdown("### 4. Hiring demand by posting age")
    rec_chart = build_recency_bar_chart(d)
    if rec_chart is not None:
        st.altair_chart(rec_chart, width="stretch")
        date_span = f"{(d.oldest_posting_date or 'N/A')[:10]} to {(d.newest_posting_date or 'N/A')[:10]}"
        st.caption(
            f"Posting recency distribution, not a historical market trend. Date range: {date_span} | "
            f"Missing/invalid dates: {d.missing_or_invalid_date_count}"
        )
    else:
        st.caption("No valid posting timestamps available.")

    st.markdown("**Top hiring employers**")
    emp_chart = build_employers_bar_chart(d)
    if emp_chart is not None:
        st.altair_chart(emp_chart, width="stretch")
    else:
        st.caption("No known employers identified in this sample.")

    st.divider()

    # 5. Hiring recommendations inside clean 1px card matching Screen 5
    st.markdown("### 5. Hiring recommendations")
    with st.container(border=True):
        st.caption("Suggested job title")
        st.markdown(f"**{brief.recommendations.suggested_job_title}**")

        st.caption("Indicative salary band")
        st.markdown(f"**{brief.recommendations.salary_band}**")

        st.caption("Priority skills for your job description")
        if brief.recommendations.top_skills:
            st.markdown(
                '<div class="ts-pill-row">'
                + "".join(f'<span class="ts-pill">{_esc(sk)}</span>' for sk in brief.recommendations.top_skills)
                + "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Insufficient skill evidence extracted.")

        if c.limitations:
            st.caption("Evidence notes")
            for lim in c.limitations:
                st.caption(f"- {lim}")

    # Expandable progressive-disclosure sections (collapsed by default)
    st.subheader("Evidence and methodology")
    with st.expander("Market details: employers table, verified insights & posting references", expanded=False):
        st.markdown("**Employer posting counts & IDs**")
        if d.top_employers:
            emp_rows = [
                {
                    "Employer": emp.employer,
                    "Postings": emp.posting_count,
                    "Posting IDs": ", ".join(emp.posting_ids[:5]),
                }
                for emp in d.top_employers
            ]
            st.dataframe(emp_rows, width="stretch", hide_index=True)
        else:
            st.caption("No known employers in sample.")

        st.markdown("**Evidence-backed insights**")
        if brief.insights:
            for ins in brief.insights:
                denom_txt = f"/{ins.denominator}" if ins.denominator is not None else ""
                id_count = len(ins.supporting_posting_ids)
                sample_ids = ", ".join(ins.supporting_posting_ids[:10])
                id_note = f"showing 10 of {id_count}: {sample_ids}" if id_count > 10 else (sample_ids or "none")
                st.markdown(
                    f"- **[{ins.confidence}] ({ins.category})** {ins.finding} "
                    f"*(verified evidence: {ins.evidence_count}{denom_txt}; IDs: {id_note})*"
                )
        else:
            st.caption("No quantitative insights grounded from this sample.")

        st.markdown("**Permitted posting references**")
        if brief.source_urls:
            url_rows = [
                {
                    "Posting ID": ref.get("posting_id", ""),
                    "Title": ref.get("title", ""),
                    "Source URL": (
                        "Synthetic fixture record (no live URL)"
                        if rn.is_synthetic_fixture
                        else (ref.get("redirect_url") or "N/A")
                    ),
                }
                for ref in brief.source_urls
            ]
            st.dataframe(url_rows, width="stretch", hide_index=True)
        else:
            st.caption("No posting references available.")

    with st.expander("Evidence & methodology: search notes, trace & limitations", expanded=False):
        mode_part = f" | Report mode: `{rn.report_generation_mode}`" if has_phase4c_meta else ""
        fb_note = f" ({rn.report_fallback_reason})" if (has_phase4c_meta and rn.report_fallback_reason) else ""
        st.caption(
            f"Retrieval status: `{rn.retrieval_status or 'N/A'}` | Stop reason: `{rn.stop_reason or 'N/A'}` | "
            f"Budget limited: `{rn.budget_limited}` | HTTP requests: actual=`{rn.actual_http_requests}`, "
            f"simulated=`{rn.simulated_http_requests}`{mode_part}{fb_note}"
        )
        has_phase4d_meta = bool(
            rn.fallback_triggered
            or rn.jsearch_credits_reserved > 0
            or ("jsearch" in rn.providers_used)
            or rn.cross_provider_duplicate_count > 0
        )
        if has_phase4d_meta:
            prov_str = ", ".join(rn.providers_used) if rn.providers_used else "none"
            http_map = ", ".join(f"{k}={v}" for k, v in sorted(rn.http_requests_by_provider.items())) or "none"
            rel_map = ", ".join(f"{k}={v}" for k, v in sorted(rn.relevant_counts_by_provider.items())) or "none"
            cred_lbl = (
                f"reserved={rn.jsearch_credits_reserved}, "
                + (
                    "billed=unverified (timeout/504)"
                    if rn.jsearch_credits_unverified
                    else f"billed={rn.jsearch_credits_billed or 0}"
                )
            )
            fb_lbl = f"`{rn.fallback_trigger_reason}`" if rn.fallback_triggered else "not triggered"
            st.caption(
                f"Providers used: `{prov_str}` | Fallback: {fb_lbl} | HTTP by provider: `{http_map}` | "
                f"JSearch credits: `{cred_lbl}` | Relevant by provider: `{rel_map}` | "
                f"Cross-provider dupes: `{rn.cross_provider_duplicate_count}`"
            )
        if d.provider_reported_counts_by_query:
            st.caption(
                "Provider-reported match counts (sample queries, not summed): "
                + ", ".join(
                    f"'{q['what']}' in '{q['where']}' ({q['country_code']}): {q['provider_reported_count']}"
                    for q in d.provider_reported_counts_by_query
                )
            )
        if rn.clarification_history:
            st.markdown("**Clarification history**")
            st.dataframe(rn.clarification_history, width="stretch", hide_index=True)
        if rn.search_attempts:
            st.markdown("**Search attempts**")
            st.dataframe([a.model_dump() for a in rn.search_attempts], width="stretch", hide_index=True)
        if rn.assumptions:
            st.markdown("**Assumptions**")
            for item in rn.assumptions:
                st.markdown(f"- {item}")
        if rn.errors_and_limitations:
            st.markdown("**Errors & limitations**")
            for lim in rn.errors_and_limitations:
                st.markdown(f"- {lim}")

        st.markdown("**Technical execution trace**")
        trace_status = (
            "completed"
            if msg.get("kind") == "report"
            else str(st.session_state.get("execution_status") or "idle")
        )
        _render_execution_trace_details(state, tel, saved_notes, trace_status, stream_events=stream_events)

    st.caption(rn.provider_attribution)

    json_payload, md_payload = get_export_payloads(brief, redact_with_settings=settings)
    stem = f"{'fixture-' if rn.is_synthetic_fixture else ''}{_slug(brief.recommendations.suggested_job_title)}"
    tid_suffix = str(msg.get("thread_id") or st.session_state.get("active_thread_id") or "thread")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.download_button(
            "Download Markdown",
            data=md_payload,
            file_name=f"{stem}.md",
            mime="text/markdown",
            key=f"dl_md_{tid_suffix}_{idx}",
            width="stretch",
        )
    with a2:
        st.download_button(
            "Download JSON",
            data=json_payload,
            file_name=f"{stem}.json",
            mime="application/json",
            key=f"dl_json_{tid_suffix}_{idx}",
            width="stretch",
        )
    with a3:
        st.button(
            "New research",
            key=f"new_res_report_{tid_suffix}_{idx}",
            on_click=_on_new_research,
            width="stretch",
        )


def _update_status_after_run(status_box: Any, final_status: str) -> None:
    if final_status in {"provider_error", "blocked"}:
        status_box.update(label="Research stopped", state="error", expanded=False)
    elif final_status == "incomplete_request":
        status_box.update(label="Request remained incomplete", state="complete", expanded=False)
    elif final_status == "cancelled":
        status_box.update(label="Search plan cancelled", state="complete", expanded=False)
    elif final_status == "awaiting_clarification":
        status_box.update(label="Awaiting your clarification", state="complete", expanded=False)
    elif final_status == "awaiting_plan_approval":
        status_box.update(label="Awaiting search plan approval", state="complete", expanded=False)
    else:
        status_box.update(label="Research completed", state="complete", expanded=False)


def _handle_submission(
    prompt: str,
    *,
    mode: str,
    confirm_live: bool,
    requested_seniority: str | None = None,
) -> None:
    status = str(st.session_state.get("execution_status") or "idle")
    is_clarifying = status == "awaiting_clarification"

    effective_mode = mode
    if not is_clarifying and st.session_state.get("active_mode") != mode:
        st.session_state["active_mode"] = mode

    with st.chat_message("user", avatar=_USER_AVATAR):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=_AGENT_AVATAR):
        with st.status("Researching the hiring market...", expanded=True) as status_box:
            def _update_progress(label: str) -> None:
                status_box.update(label=label, state="running")
                status_box.write(label)

            if is_clarifying:
                submit_clarification_action(
                    st.session_state,
                    answer=prompt,
                    on_progress=_update_progress,
                )
            else:
                execute_research_action(
                    st.session_state,
                    mode=effective_mode,
                    raw_request=prompt,
                    requested_seniority=requested_seniority,
                    confirm_live=confirm_live,
                    on_progress=_update_progress,
                )

            final_status = str(st.session_state.get("execution_status") or "idle")
            _update_status_after_run(status_box, final_status)
    st.rerun()


def _handle_plan_decision(decision: str, edits: dict[str, Any] | None = None) -> None:
    user_label = (
        "Cancelled search plan."
        if decision == "cancel"
        else ("Approved search plan." if decision == "approve" else "Submitted edited search plan.")
    )
    with st.chat_message("user", avatar=_USER_AVATAR):
        st.markdown(user_label)

    with st.chat_message("assistant", avatar=_AGENT_AVATAR):
        with st.status("Resuming approved search workflow...", expanded=True) as status_box:
            def _update_progress(label: str) -> None:
                status_box.update(label=label, state="running")
                status_box.write(label)

            submit_plan_approval_action(
                st.session_state,
                decision=decision,
                edits=edits,
                on_progress=_update_progress,
            )
            final_status = str(st.session_state.get("execution_status") or "idle")
            _update_status_after_run(status_box, final_status)
    st.rerun()


def main() -> None:
    ensure_session_state(st.session_state)
    sync_preference_widgets_from_store(st.session_state)
    settings: Settings = st.session_state["settings_snapshot"]
    mode = _render_sidebar(settings)
    settings = st.session_state["settings_snapshot"]

    cur_exec_status = str(st.session_state.get("execution_status") or "idle")
    is_clarifying = cur_exec_status == "awaiting_clarification"
    is_plan_approval = cur_exec_status == "awaiting_plan_approval"
    confirm_live = False
    composer_disabled = False
    if mode == MODE_LIVE_RESEARCH:
        ready, missing = check_live_readiness(settings)
        if settings.hosted_deployment and not settings.is_hosted_live_enabled():
            st.info(
                "Live external API research is disabled in this public hosted deployment. "
                "Switch to **Offline demo** or open **Saved reports** in the sidebar to run "
                "all workflows without credentials."
            )
            composer_disabled = True
        elif not ready:
            setup_hint = (
                "deployment secrets" if settings.hosted_deployment else "`.env` or environment variables"
            )
            st.info(
                f"Add your Gemini and Adzuna API keys via {setup_hint} to run live market searches. "
                f"(Missing: {', '.join(missing)})"
            )
            composer_disabled = True
        elif (
            (is_clarifying or is_plan_approval)
            and st.session_state.get("active_mode") == MODE_LIVE_RESEARCH
            and (not settings.hosted_deployment or bool(st.session_state.get("_live_thread_authorized")))
        ):
            confirm_live = True
            st.caption("Resuming active approved live research thread.")
        else:
            cap_exhausted = False
            if settings.is_shared_live_cap_enabled():
                usage_snap = get_server_usage_snapshot(settings)
                win_lbl = (
                    f"rolling {usage_snap.window_hours}h window"
                    if usage_snap.window_hours > 0
                    else "server uptime"
                )
                st.caption(
                    f"Shared server live quota: {usage_snap.runs_used}/{usage_snap.runs_limit} runs · "
                    f"{usage_snap.http_requests_used}/{usage_snap.http_requests_limit} jobs HTTP calls ({win_lbl})."
                )
                if usage_snap.runs_exhausted or usage_snap.http_exhausted:
                    cap_exhausted = True
                    st.warning(
                        "Shared server live research limit reached. Switch to **Offline demo** or open "
                        "**Saved reports** in the sidebar to continue without API usage."
                    )
            if cap_exhausted:
                composer_disabled = True
            else:
                nonce = int(st.session_state.get("live_approval_nonce") or 0)
                if settings.is_jsearch_fallback_ready():
                    approval_label = (
                        f"Approve real external Gemini, Adzuna (up to {settings.adzuna_max_http_requests_per_run} HTTP), "
                        f"and JSearch fallback (up to {settings.jsearch_max_http_requests_per_run} HTTP / "
                        f"{settings.jsearch_max_credits_per_run} credits; global max {settings.max_http_requests_per_run} HTTP) calls."
                    )
                else:
                    approval_label = (
                        f"Approve real external Gemini and Adzuna calls "
                        f"(global max {settings.max_http_requests_per_run} HTTP requests) for this search."
                    )
                confirm_live = st.checkbox(
                    approval_label,
                    key=f"live_confirm_{nonce}",
                )
                composer_disabled = not confirm_live

    messages: list[dict[str, Any]] = list(st.session_state.get("chat_messages") or [])
    triggered_example: str | None = None

    if not messages:
        st.markdown(
            '<div id="ts-home-marker" class="ts-topbar">'
            f'<div><span class="ts-brand">TalentScout</span><span class="ts-brand-sub">{_esc(mode)}</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.title("What market are you hiring in?")
        st.markdown(
            '<div class="ts-hero-sub">Understand hiring demand, compensation and skills.</div>',
            unsafe_allow_html=True,
        )

        st.caption("Try an example")
        ex1, ex2 = st.columns(2)
        with ex1:
            if st.button(
                "Data Analyst\n\nBangalore, India",
                key="example_clear_btn",
                disabled=composer_disabled,
                width="stretch",
            ):
                triggered_example = "Data Analyst, Bangalore"
        with ex2:
            if st.button(
                "Engineer\n\nTexas, United States",
                key="example_ambiguous_btn",
                disabled=composer_disabled,
                width="stretch",
            ):
                triggered_example = "Engineer, Texas"
        st.markdown(
            '<div class="ts-footer-tag">Evidence-driven recruitment market intelligence</div>',
            unsafe_allow_html=True,
        )
    else:
        hdr_mode = (
            MODE_SAVED_LIVE
            if st.session_state.get("active_mode") == MODE_SAVED_LIVE
            else mode
        )
        cur_stat = str(st.session_state.get("execution_status") or "idle")
        if cur_stat == "completed":
            status_badge = '<span class="ts-status-done">Research completed ✓</span>'
        elif cur_stat == "awaiting_clarification":
            status_badge = '<span class="ts-status-wait">Awaiting clarification</span>'
        elif cur_stat == "awaiting_plan_approval":
            status_badge = '<span class="ts-status-wait">Awaiting plan approval</span>'
        else:
            status_badge = ""
        st.markdown(
            '<div class="ts-topbar">'
            f'<div><span class="ts-brand">TalentScout</span><span class="ts-brand-sub">{_esc(hdr_mode)}</span></div>'
            f'<div>{status_badge}</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        for idx, msg in enumerate(messages):
            role = msg.get("role", "assistant")
            kind = msg.get("kind", "text")
            avatar = _USER_AVATAR if role == "user" else _AGENT_AVATAR
            with st.chat_message(role, avatar=avatar):
                if kind == "text":
                    st.markdown(str(msg.get("content") or ""))
                elif kind == "clarification":
                    st.markdown("**TalentScout**")
                    st.markdown("Before I research the market, I need a little more information.")
                    for q_i, q in enumerate(msg.get("questions") or [], start=1):
                        st.markdown(f"**{q_i}. {q}**")
                    st.caption("Awaiting your clarification")
                elif kind == "plan_approval":
                    sp = dict(msg.get("search_plan") or {})
                    bs = dict(msg.get("budget_summary") or {})
                    variants_str = ", ".join(sp.get("title_variants") or [])
                    exp_bits = []
                    if sp.get("seniority"):
                        exp_bits.append(str(sp["seniority"]))
                    if sp.get("min_experience_years") is not None or sp.get("max_experience_years") is not None:
                        exp_bits.append(
                            f"{sp.get('min_experience_years') or 0}-{sp.get('max_experience_years') or '+'} yrs"
                        )
                    exp_str = ", ".join(exp_bits) if exp_bits else "All / unspecified"
                    adz_lim = bs.get("adzuna_max_http_requests_per_run", settings.adzuna_max_http_requests_per_run)
                    jsearch_lim = (
                        f"enabled (max {bs.get('jsearch_max_credits_per_run', settings.jsearch_max_credits_per_run)} credits)"
                        if bs.get("jsearch_fallback_enabled")
                        else "disabled"
                    )
                    st.markdown("**Search plan ready for approval**")
                    st.markdown(
                        f"- **Primary role:** {sp.get('primary_role', 'Unspecified')}\n"
                        f"- **Title variants:** {variants_str or 'N/A'}\n"
                        f"- **Seniority & experience:** {exp_str}\n"
                        f"- **Location:** {sp.get('location', 'Unspecified')} ({sp.get('country_code', '')})\n"
                        f"- **Search window:** {sp.get('max_days_old', 30)} days\n"
                        f"- **Target postings:** {sp.get('target_postings', 50)}\n"
                        f"- **Budgets:** Global max {bs.get('max_http_requests_per_run', settings.max_http_requests_per_run)} HTTP "
                        f"(Adzuna max {adz_lim}, JSearch fallback {jsearch_lim})"
                    )
                    if msg.get("validation_error"):
                        st.warning(str(msg["validation_error"]))
                    st.caption("Paused before calling any jobs API. Approve, edit, or cancel below.")
                elif kind == "notice":
                    n_status = str(msg.get("status") or "info")
                    content = str(msg.get("content") or "")
                    if n_status == "provider_error":
                        st.error(content)
                    else:
                        st.warning(content)
                    notice_state = msg.get("state")
                    notice_tel = msg.get("telemetry")
                    if notice_state is not None or notice_tel is not None:
                        with st.expander("Technical execution trace", expanded=False):
                            _render_execution_trace_details(
                                dict(notice_state or {}),
                                notice_tel,
                                None,
                                n_status,
                                stream_events=list(msg.get("stream_events") or []),
                            )
                elif kind == "report":
                    _render_market_report(msg, settings, idx)

    if is_clarifying:
        c_info, c_act = st.columns([4, 1], vertical_alignment="center")
        with c_info:
            st.caption("Reply below to clarify and resume the workflow, or cancel.")
        with c_act:
            st.button(
                "Cancel",
                key="cancel_clarify_btn",
                on_click=cancel_clarification_action,
                args=(st.session_state,),
                width="stretch",
            )

    if is_plan_approval:
        pending_plan_payload = dict(st.session_state.get("pending_interrupt") or {})
        plan_dict = dict(pending_plan_payload.get("search_plan") or {})
        attempt_idx = int(pending_plan_payload.get("attempt") or 1)
        tid_key = str(st.session_state.get("active_thread_id") or "thread")
        suffix = f"{tid_key}_{attempt_idx}"
        with st.container(border=True):
            st.markdown("**Approve or refine search parameters**")
            ep1, ep2 = st.columns(2)
            with ep1:
                edit_role = st.text_input(
                    "Primary role",
                    value=str(plan_dict.get("primary_role") or ""),
                    key=f"plan_role_in_{suffix}",
                )
            with ep2:
                edit_loc = st.text_input(
                    "Location",
                    value=str(plan_dict.get("location") or ""),
                    key=f"plan_loc_in_{suffix}",
                )
            edit_variants_raw = st.text_input(
                "Title variants (comma-separated)",
                value=", ".join(plan_dict.get("title_variants") or []),
                key=f"plan_variants_in_{suffix}",
            )
            ep3, ep4 = st.columns(2)
            with ep3:
                edit_days = st.number_input(
                    "Search window (days)",
                    min_value=1,
                    max_value=365,
                    value=int(plan_dict.get("max_days_old") or 30),
                    step=1,
                    key=f"plan_days_in_{suffix}",
                )
            with ep4:
                cur_target = int(plan_dict.get("target_postings") or settings.target_postings)
                edit_target = st.number_input(
                    "Target postings",
                    min_value=1,
                    max_value=max(settings.target_postings, cur_target),
                    value=cur_target,
                    step=1,
                    key=f"plan_target_in_{suffix}",
                )
            b_app, b_ed, b_can = st.columns(3)
            with b_app:
                approve_clicked = st.button(
                    "Approve & run search",
                    key="approve_plan_btn",
                    type="primary",
                    disabled=composer_disabled,
                    width="stretch",
                )
            with b_ed:
                edit_clicked = st.button(
                    "Apply edits & run",
                    key="edit_plan_btn",
                    disabled=composer_disabled,
                    width="stretch",
                )
            with b_can:
                cancel_clicked = st.button(
                    "Cancel",
                    key="cancel_plan_btn",
                    disabled=composer_disabled,
                    width="stretch",
                )

        if approve_clicked:
            _handle_plan_decision("approve")
        elif edit_clicked:
            parsed_variants = [v.strip() for v in edit_variants_raw.split(",") if v.strip()]
            _handle_plan_decision(
                "edit",
                edits={
                    "primary_role": edit_role.strip(),
                    "title_variants": parsed_variants,
                    "location": edit_loc.strip(),
                    "max_days_old": int(edit_days),
                    "target_postings": int(edit_target),
                },
            )
        elif cancel_clicked:
            _handle_plan_decision("cancel")

    if (
        st.session_state.get("execution_status") in {"blocked", "awaiting_clarification"}
        and st.session_state.get("error_message")
    ):
        st.warning(st.session_state["error_message"])

    selected_seniority: str | None = None
    if not is_clarifying and not is_plan_approval:
        c_scope, _ = st.columns([2, 3])
        with c_scope:
            selected_seniority = st.selectbox(
                "Experience scope (optional)",
                options=list(SENIORITY_SELECTOR_OPTIONS),
                index=0,
                key="seniority_scope_select",
                disabled=composer_disabled,
            )

    placeholder = (
        "Approve, edit, or cancel the search plan above before fetching jobs..."
        if is_plan_approval
        else (
            "Reply to TalentScout (e.g., Mechanical Engineer, Austin only)..."
            if is_clarifying
            else "What market are you hiring in? (e.g., Data Analyst, Bangalore)"
        )
    )
    user_prompt = st.chat_input(
        placeholder=placeholder,
        key="chat_composer",
        disabled=composer_disabled or is_plan_approval,
    )

    submitted = triggered_example or user_prompt
    if submitted:
        _handle_submission(
            submitted,
            mode=mode,
            confirm_live=confirm_live,
            requested_seniority=selected_seniority,
        )


if __name__ == "__main__":
    main()
