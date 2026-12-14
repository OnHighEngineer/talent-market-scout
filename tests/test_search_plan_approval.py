"""TDD tests for the second HITL pause (search plan approval) and Settings UI toggles."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from streamlit.testing.v1 import AppTest

from talent_scout import cli
from talent_scout.config import Settings
from talent_scout.graph import build_graph, create_checkpointer, create_store, run_coro_sync
from talent_scout.schemas import (
    BatchExtractionResult,
    BriefDraft,
    ExtractedSkill,
    HiringRequest,
    IntakeAssessment,
    MarketBrief,
    MarketInsight,
    PostingExtraction,
    SearchPlan,
)
from talent_scout.tools.adzuna import AdzunaClient
from talent_scout.tools.jsearch import JSearchClient
from talent_scout.ui_helpers import (
    MODE_OFFLINE_DEMO,
    ensure_session_state,
    execute_research_action,
    set_execution_options_action,
    submit_clarification_action,
    submit_plan_approval_action,
)


class _TwoPauseTestLLM:
    """Offline test LLM supporting both clarification and editable search-plan approval."""

    def __init__(self) -> None:
        self.tool_call_args: list[dict[str, Any]] = []

    def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
        if schema is IntakeAssessment:
            return RunnableLambda(self._intake)
        if schema is SearchPlan:
            return RunnableLambda(self._plan)
        if schema is BatchExtractionResult:
            return RunnableLambda(self._extract)
        if schema is BriefDraft:
            return RunnableLambda(self._brief)
        raise AssertionError(f"Unexpected schema: {schema}")

    def bind_tools(self, tools: list[Any], **_: Any) -> RunnableLambda:
        return RunnableLambda(self._tool)

    @staticmethod
    def _intake(messages: Any) -> IntakeAssessment:
        txt = str(getattr(messages[-1], "content", messages[-1]))
        low = txt.lower()
        if "junior data analyst" in low and "bangalore" in low:
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role="Junior Data Analyst",
                    discipline="Data",
                    location="Bangalore",
                    country_code="in",
                    seniority="junior",
                    min_experience_years=0,
                    max_experience_years=2,
                ),
            )
        if "mechanical engineer" in low and "austin" in low:
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role="Mechanical Engineer",
                    discipline="Mechanical",
                    location="Austin, Texas",
                    country_code="us",
                ),
            )
        if "senior data analyst" in low and "bangalore" in low:
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role="Senior Data Analyst",
                    discipline="Data",
                    location="Bangalore",
                    country_code="in",
                    seniority="senior",
                ),
            )
        return IntakeAssessment(
            is_clear=False,
            parsed_request=HiringRequest(
                role="Engineer",
                discipline="Engineering",
                location="Texas",
                country_code="us",
            ),
            clarification_questions=[
                "Which specific engineering discipline are you hiring for?",
                "Should the search cover all of Texas or a specific city such as Austin?",
            ],
        )

    @staticmethod
    def _plan(messages: Any) -> SearchPlan:
        txt = str(getattr(messages[-1], "content", messages[-1]))
        m = json.loads(txt.split("HiringRequest: ", 1)[1].split("\n", 1)[0])
        return SearchPlan(
            primary_role=m["role"],
            title_variants=[m["role"]],
            country_code=m["country_code"],
            location=m["location"],
            seniority=m.get("seniority"),
            min_experience_years=m.get("min_experience_years"),
            max_experience_years=m.get("max_experience_years"),
            max_days_old=int(m.get("timeframe_days") or 30),
            target_postings=50,
            rationale="Initial search plan.",
        )

    def _tool(self, messages: Any) -> AIMessage:
        txt = str(getattr(messages[-1], "content", messages[-1]))
        plan = json.loads(txt.split("SearchPlan: ", 1)[1].split("\n", 1)[0])
        variants = list(plan.get("title_variants") or [])
        what = variants[0] if variants else plan["primary_role"]
        args = {
            "what": what,
            "where": plan["location"],
            "country_code": plan["country_code"],
            "page": 1,
            "results_per_page": min(50, int(plan.get("target_postings") or 50)),
            "max_days_old": int(plan["max_days_old"]),
        }
        self.tool_call_args.append(args)
        return AIMessage(
            content="",
            tool_calls=[{"id": "call_plan_1", "name": "search_jobs", "args": args}],
        )

    @staticmethod
    def _extract(messages: Any) -> BatchExtractionResult:
        txt = str(getattr(messages[-1], "content", messages[-1]))
        import re

        ids = re.findall(r'<untrusted_job_posting id="([^"]+)">', txt)
        return BatchExtractionResult(
            extractions=[
                PostingExtraction(
                    posting_id=pid,
                    skills=[ExtractedSkill(skill="Python", evidence_snippet="Python")],
                    seniority="junior" if "junior" in txt.lower() else "unknown",
                )
                for pid in ids
            ]
        )

    @staticmethod
    def _brief(messages: Any) -> BriefDraft:
        txt = str(getattr(messages[-1], "content", messages[-1]))
        import re

        m_ids = re.search(r"Valid all_posting_ids(?:\s*\(sample\))?:\s*(\[[^\]]*\])", txt)
        ids = [s.strip().strip("'\"") for s in m_ids.group(1).strip("[]").split(",") if s.strip()] if m_ids else ["p-1"]
        n = len(ids)
        return BriefDraft(
            summary=f"Analyzed {n} verified postings cleanly.",
            insights=[
                MarketInsight(
                    category="demand",
                    finding=f"Found {n} relevant postings.",
                    confidence="Low",
                    evidence_count=n,
                    denominator=n,
                    supporting_posting_ids=ids,
                )
            ],
            suggested_job_title="Mechanical Engineer" if "mechanical" in txt.lower() else "Data Analyst",
            salary_band_note="Unavailable",
            top_skills=["Python"],
            hiring_outlook="Competitive",
            outlook_reason=f"Provisional outlook based on {n} postings.",
        )


def _mock_jobs_transport(http_calls: list[httpx.Request]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(request)
        if "/in/" in request.url.path:
            what_low = str(request.url.params.get("what") or "").lower()
            is_senior = "senior" in what_low
            title = "Senior Data Analyst" if is_senior else "Junior Data Analyst"
            desc = (
                "Senior Data Analyst role with Python and SQL."
                if is_senior
                else "Junior Data Analyst role with Python and SQL (0-2 years)."
            )
            rows = [
                {
                    "id": f"in-{i}",
                    "title": title,
                    "company": {"display_name": f"Co {i}"},
                    "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
                    "redirect_url": f"https://jobs.example/in/{i}",
                    "created": "2026-12-10T10:00:00Z",
                    "description": desc,
                    "salary_is_predicted": "0",
                }
                for i in range(1, 3)
            ]
        else:
            rows = [
                {
                    "id": f"us-{i}",
                    "title": "Mechanical Engineer",
                    "company": {"display_name": f"MechCo {i}"},
                    "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
                    "redirect_url": f"https://jobs.example/us/{i}",
                    "created": "2026-12-10T10:00:00Z",
                    "description": "Mechanical Engineer role using SolidWorks and Python.",
                    "salary_is_predicted": "0",
                }
                for i in range(1, 3)
            ]
        return httpx.Response(200, json={"count": len(rows), "results": rows})

    return httpx.MockTransport(_handler)


def test_clear_request_pauses_before_jobs_api_and_resumes_with_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    http_calls: list[httpx.Request] = []
    llm = _TwoPauseTestLLM()
    settings = Settings(
        require_plan_approval=True,
        parallel_batch_analysis=True,
        min_relevant_postings=1,
        max_search_retries=0,
        max_http_requests_per_run=3,
    )
    graph = build_graph(
        settings=settings,
        checkpointer=create_checkpointer(),
        store=create_store(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=_mock_jobs_transport(http_calls)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
        parallel_batch_analysis=True,
    )
    cfg = {"configurable": {"thread_id": "plan-clear-1", "user_id": "u1"}, "max_concurrency": 2}

    paused = run_coro_sync(
        lambda: graph.ainvoke({"raw_request": "Senior Data Analyst in Bangalore"}, config=cfg)
    )
    assert "__interrupt__" in paused
    # Zero jobs API calls occurred prior to approval!
    assert len(http_calls) == 0
    assert llm.tool_call_args == []
    payload = paused["__interrupt__"][0].value
    assert payload["interrupt_type"] == "search_plan_approval"
    assert payload["search_plan"]["primary_role"] == "Senior Data Analyst"
    assert payload["search_plan"]["country_code"] == "in"
    assert set(payload["allowed_actions"]) == {"approve", "edit", "cancel"}

    resumed = run_coro_sync(lambda: graph.ainvoke(Command(resume={"action": "approve"}), config=cfg))
    assert "__interrupt__" not in resumed
    assert len(http_calls) == 1
    assert "approve_search_plan" in resumed["executed_nodes"]
    assert "analyze_batch_worker" in resumed["executed_nodes"]
    assert resumed["final_brief"] is not None


def test_both_pauses_same_thread_with_validated_edits_and_constraint_protection() -> None:
    http_calls: list[httpx.Request] = []
    llm = _TwoPauseTestLLM()
    settings = Settings(
        require_plan_approval=True,
        min_relevant_postings=1,
        max_search_retries=0,
        max_http_requests_per_run=3,
        target_postings=50,
    )
    graph = build_graph(
        settings=settings,
        checkpointer=create_checkpointer(),
        store=create_store(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=_mock_jobs_transport(http_calls)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
        parallel_batch_analysis=True,
    )
    cfg = {"configurable": {"thread_id": "two-pauses-1", "user_id": "u1"}, "max_concurrency": 2}

    # Pause 1: Hiring clarification
    p1 = run_coro_sync(lambda: graph.ainvoke({"raw_request": "Engineer, Texas"}, config=cfg))
    assert "__interrupt__" in p1
    p1_val = p1["__interrupt__"][0].value
    assert p1_val["interrupt_type"] == "clarification"
    assert len(p1_val["questions"]) == 2
    assert len(http_calls) == 0

    # Resume Pause 1 -> pauses at Pause 2: SearchPlan approval (still zero HTTP calls)
    p2 = run_coro_sync(
        lambda: graph.ainvoke(Command(resume="Mechanical Engineer, Austin only"), config=cfg)
    )
    assert "__interrupt__" in p2
    p2_val = p2["__interrupt__"][0].value
    assert p2_val["interrupt_type"] == "search_plan_approval"
    assert p2_val["search_plan"]["primary_role"] == "Mechanical Engineer"
    assert "Austin" in p2_val["search_plan"]["location"]
    assert len(http_calls) == 0

    # Invalid edit attempts MUST be rejected cleanly without making any API call
    bad_country = run_coro_sync(
        lambda: graph.ainvoke(
            Command(resume={"action": "edit", "edits": {"country_code": "in"}}),
            config=cfg,
        )
    )
    assert "__interrupt__" in bad_country
    assert bad_country["__interrupt__"][0].value["interrupt_type"] == "search_plan_approval"
    assert "country_code" in (bad_country["__interrupt__"][0].value.get("validation_error") or "")
    assert len(http_calls) == 0

    bad_budget = run_coro_sync(
        lambda: graph.ainvoke(
            Command(resume={"action": "edit", "edits": {"target_postings": 999, "max_days_old": 500}}),
            config=cfg,
        )
    )
    assert "__interrupt__" in bad_budget
    assert bad_budget["__interrupt__"][0].value.get("validation_error")
    assert len(http_calls) == 0

    # Valid edit -> approved and executes updated tool/HTTP parameters while keeping budgets intact
    done = run_coro_sync(
        lambda: graph.ainvoke(
            Command(
                resume={
                    "action": "edit",
                    "edits": {
                        "title_variants": ["Mechanical Design Engineer", "Mechanical Engineer"],
                        "max_days_old": 14,
                        "target_postings": 20,
                    },
                }
            ),
            config=cfg,
        )
    )
    assert "__interrupt__" not in done
    assert len(http_calls) == 1
    assert llm.tool_call_args[0]["what"] == "Mechanical Design Engineer"
    assert llm.tool_call_args[0]["max_days_old"] == 14
    assert llm.tool_call_args[0]["results_per_page"] == 20
    assert http_calls[0].url.params["max_days_old"] == "14"
    assert done["final_brief"].recommendations.suggested_job_title == "Mechanical Engineer"
    assert len(done["clarification_history"]) == 1


def test_edit_rejects_conflicting_seniority_and_cancel_stops_without_api_calls() -> None:
    http_calls: list[httpx.Request] = []
    llm = _TwoPauseTestLLM()
    settings = Settings(require_plan_approval=True, min_relevant_postings=1, max_search_retries=0)
    graph = build_graph(
        settings=settings,
        checkpointer=create_checkpointer(),
        store=create_store(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=_mock_jobs_transport(http_calls)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
        parallel_batch_analysis=True,
    )
    cfg = {"configurable": {"thread_id": "cancel-or-drift", "user_id": "u1"}}

    paused = run_coro_sync(
        lambda: graph.ainvoke({"raw_request": "Junior Data Analyst in Bangalore (0-2 years)"}, config=cfg)
    )
    assert paused["__interrupt__"][0].value["interrupt_type"] == "search_plan_approval"

    # Attempt to smuggle Senior variant or tamper with budget keys
    re_paused = run_coro_sync(
        lambda: graph.ainvoke(
            Command(
                resume={
                    "action": "edit",
                    "edits": {"title_variants": ["Senior Data Analyst"]},
                }
            ),
            config=cfg,
        )
    )
    assert "__interrupt__" in re_paused
    assert re_paused["__interrupt__"][0].value.get("validation_error")
    assert len(http_calls) == 0

    cancelled = run_coro_sync(
        lambda: graph.ainvoke(Command(resume={"action": "cancel"}), config=cfg)
    )
    assert "__interrupt__" not in cancelled
    assert len(http_calls) == 0
    assert cancelled["retrieval_result"].status == "cancelled"
    assert cancelled["retrieval_result"].stop_reason == "plan_cancelled_by_user"
    assert cancelled.get("final_brief") is None


def test_ui_helpers_cli_and_streamlit_settings_toggles_and_plan_approval() -> None:
    # 1. UI helper toggles & two-pause workflow on same session thread
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)
    set_execution_options_action(
        sess,
        parallel_batch_analysis=False,
        require_plan_approval=True,
    )
    assert sess["settings_snapshot"].parallel_batch_analysis is False
    assert sess["settings_snapshot"].require_plan_approval is True

    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Engineer, Texas")
    assert sess["execution_status"] == "awaiting_clarification"
    tid = sess["active_thread_id"]

    submit_clarification_action(sess, answer="Mechanical Engineer, Austin only")
    assert sess["active_thread_id"] == tid
    assert sess["execution_status"] == "awaiting_plan_approval"
    assert sess["pending_interrupt"]["interrupt_type"] == "search_plan_approval"

    submit_plan_approval_action(
        sess,
        decision="edit",
        edits={"max_days_old": 14, "target_postings": 15},
    )
    assert sess["active_thread_id"] == tid
    assert sess["execution_status"] == "completed"
    brief: MarketBrief = sess["latest_brief"]
    assert brief.run_notes.batch_execution_mode == "sequential"
    assert brief.run_notes.search_attempts[0].max_days_old == 14

    # Toggle back to parallel async Send and cancel at plan approval -> zero HTTP simulated calls
    set_execution_options_action(sess, parallel_batch_analysis=True, require_plan_approval=True)
    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Data Analyst, Bangalore")
    assert sess["execution_status"] == "awaiting_plan_approval"
    submit_plan_approval_action(sess, decision="cancel")
    assert sess["execution_status"] == "cancelled"
    assert sess["latest_result"].http_requests_used == 0

    # 2. CLI --approve-plan executes both pauses interactively on same thread
    answers = iter(
        [
            "Mechanical Engineer, Austin only",
            '{"action": "edit", "edits": {"max_days_old": 7}}',
        ]
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(
            ["--mode", "fixture", "--approve-plan", "--request", "Engineer, Texas", "--json"],
            input_fn=lambda _prompt: next(answers),
        )
    assert rc == 0
    cli_payload = json.loads("{" + buf.getvalue().split("{", 1)[1])
    assert cli_payload["run_notes"]["search_attempts"][0]["max_days_old"] == 7

    # 3. Streamlit AppTest Settings toggles + inline plan approval UI (edit, approve, cancel, sequential switch)
    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30).run()
    assert not at.exception
    assert at.sidebar.checkbox(key="parallel_batch_chk").value is True
    assert at.sidebar.checkbox(key="plan_approval_chk").value is False

    at.sidebar.checkbox(key="parallel_batch_chk").uncheck().run()
    at.sidebar.checkbox(key="plan_approval_chk").check().run()
    at.button(key="example_clear_btn").click().run()
    assert not at.exception
    assert at.session_state["execution_status"] == "awaiting_plan_approval"
    assert any("Search plan" in m or "Primary role" in m for m in [el.value for el in at.main.markdown])

    # Apply valid edits through inline UI controls
    tid_ui = at.session_state["active_thread_id"]
    at.main.number_input(key=f"plan_days_in_{tid_ui}_1").set_value(14).run()
    at.button(key="edit_plan_btn").click().run()
    assert not at.exception
    assert at.session_state["execution_status"] == "completed"
    ui_brief: MarketBrief = at.session_state["latest_brief"]
    assert ui_brief.run_notes.batch_execution_mode == "sequential"
    assert ui_brief.run_notes.search_attempts[0].max_days_old == 14

    # Cancel a second workflow at plan approval cleanly via Cancel button
    at.chat_input(key="chat_composer").set_value("Senior Data Analyst in Bangalore").run()
    assert at.session_state["execution_status"] == "awaiting_plan_approval"
    at.button(key="cancel_plan_btn").click().run()
    assert not at.exception
    assert at.session_state["execution_status"] == "cancelled"
    assert at.session_state["latest_result"].http_requests_used == 0


def test_bounded_invalid_plan_edits_and_location_narrowing_rules() -> None:
    http_calls: list[httpx.Request] = []
    llm = _TwoPauseTestLLM()
    settings = Settings(require_plan_approval=True, min_relevant_postings=1, max_search_retries=0)
    graph = build_graph(
        settings=settings,
        checkpointer=create_checkpointer(),
        store=create_store(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=_mock_jobs_transport(http_calls)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
    )

    # Bounded invalid edit attempts terminate safely without touching jobs APIs
    cfg_bound = {"configurable": {"thread_id": "bound-edits-1", "user_id": "u1"}}
    p = run_coro_sync(
        lambda: graph.ainvoke({"raw_request": "Senior Data Analyst in Bangalore"}, config=cfg_bound)
    )
    assert p["__interrupt__"][0].value["interrupt_type"] == "search_plan_approval"
    for _ in range(2):
        step = run_coro_sync(
            lambda: graph.ainvoke(
                Command(resume={"action": "edit", "edits": {"location": "Mumbai"}}),
                config=cfg_bound,
            )
        )
        assert "__interrupt__" in step
    final_bound = run_coro_sync(
        lambda: graph.ainvoke(
            Command(resume={"action": "edit", "edits": {"max_http_requests_per_run": 99}}),
            config=cfg_bound,
        )
    )
    assert "__interrupt__" not in final_bound
    assert len(http_calls) == 0
    assert final_bound["retrieval_result"].status == "incomplete_request"
    assert final_bound["retrieval_result"].stop_reason == "plan_approval_invalid_edits"



def test_review_fixes_plan_edit_persistence_clamping_and_location_rules() -> None:
    import ast
    from talent_scout.nodes.search import _validate_tool_call, plan_search, validate_search_plan_edits

    # 1. Exactly one SearchPlanEdits definition in schemas.py
    schemas_src = (Path(__file__).resolve().parents[1] / "src" / "talent_scout" / "schemas.py").read_text(
        encoding="utf-8"
    )
    cls_names = [
        node.name
        for node in ast.parse(schemas_src).body
        if isinstance(node, ast.ClassDef) and node.name == "SearchPlanEdits"
    ]
    assert len(cls_names) == 1

    # 2. Broadening retries preserve approved primary_role & target_postings
    settings = Settings(target_postings=50, max_pages_per_tool_call=1)
    parsed = HiringRequest(
        role="Mechanical Engineer",
        discipline="Mechanical",
        location="Austin, Texas",
        country_code="us",
    )
    edited_plan = SearchPlan(
        primary_role="Mechanical Design Engineer",
        title_variants=["Mechanical Design Engineer", "Mechanical Engineer"],
        country_code="us",
        location="Austin, Texas",
        max_days_old=14,
        target_postings=15,
    )
    retried = plan_search(
        {
            "parsed_request": parsed,
            "search_plan": edited_plan,
            "search_retry_count": 0,
            "plan_approval_status": "approved",
            "attempted_queries": [],
        },
        llm=_TwoPauseTestLLM(),
        settings=settings,
    )
    next_plan: SearchPlan = retried["search_plan"]
    assert next_plan.target_postings == 15
    assert next_plan.primary_role == "Mechanical Design Engineer"

    # 3. _validate_tool_call rejects results_per_page > min(50, plan.target_postings)
    ok_call, ok_err = _validate_tool_call(
        {
            "name": "search_jobs",
            "args": {
                "what": "Mechanical Design Engineer",
                "where": "Austin, Texas",
                "country_code": "us",
                "page": 1,
                "results_per_page": 15,
                "max_days_old": 14,
            },
        },
        edited_plan,
        parsed,
        settings,
        set(),
    )
    assert ok_call is not None and ok_err is None
    bad_call, bad_err = _validate_tool_call(
        {
            "name": "search_jobs",
            "args": {
                "what": "Mechanical Design Engineer",
                "where": "Austin, Texas",
                "country_code": "us",
                "page": 1,
                "results_per_page": 50,
                "max_days_old": 14,
            },
        },
        edited_plan,
        parsed,
        settings,
        set(),
    )
    assert bad_call is None and bad_err is not None and "results_per_page" in bad_err

    # 4. City-to-state broadening rejected; parsed=None falls back to plan.location; broad regions narrow cleanly
    _, _, broad_err = validate_search_plan_edits(
        edited_plan, parsed, {"location": "Texas"}, settings
    )
    assert broad_err is not None
    blr_plan = SearchPlan(
        primary_role="Data Analyst",
        title_variants=["Data Analyst"],
        country_code="in",
        location="Bangalore",
        target_postings=50,
    )
    _, _, none_parsed_err = validate_search_plan_edits(
        blr_plan, None, {"location": "Mumbai"}, settings
    )
    assert none_parsed_err is not None

    ca_req = HiringRequest(role="Engineer", discipline="Engineering", location="California", country_code="us")
    ca_plan = SearchPlan(
        primary_role="Engineer",
        title_variants=["Engineer"],
        country_code="us",
        location="California",
        target_postings=50,
    )
    narrowed_plan, narrowed_req, narrow_err = validate_search_plan_edits(
        ca_plan, ca_req, {"location": "San Jose, CA"}, settings
    )
    assert narrow_err is None
    assert narrowed_plan is not None and narrowed_plan.location == "San Jose, CA"
    assert narrowed_req is not None and narrowed_req.location == "San Jose, CA"

    _, _, cross_state_err = validate_search_plan_edits(
        ca_plan, ca_req, {"location": "Austin, Texas"}, settings
    )
    assert cross_state_err is not None

    # 5. Mid-clarification toggle of require_plan_approval affects active clarified thread
    sess: dict[str, Any] = {}
    ensure_session_state(sess, load_env_file=False)
    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Engineer, Texas")
    assert sess["execution_status"] == "awaiting_clarification"
    set_execution_options_action(sess, require_plan_approval=True)
    submit_clarification_action(sess, answer="Mechanical Engineer, Austin only")
    assert sess["execution_status"] == "awaiting_plan_approval"
