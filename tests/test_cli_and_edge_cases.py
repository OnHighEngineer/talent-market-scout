"""TDD tests for CLI modes, location drift guard, and intake programmatic override."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from talent_scout.cli import main as cli_main
from talent_scout.config import Settings
from talent_scout.graph import build_phase1_graph
from talent_scout.schemas import HiringRequest, IntakeAssessment, SearchPlan
from talent_scout.tools.adzuna import AdzunaClient


class _LocalScriptedLLM:
    def __init__(self, intake_fn: Any, plan_fn: Any = None, tool_fn: Any = None) -> None:
        self._intake_fn = intake_fn
        self._plan_fn = plan_fn
        self._tool_fn = tool_fn

    def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
        if schema is IntakeAssessment:
            return RunnableLambda(self._intake_fn)
        return RunnableLambda(self._plan_fn)

    def bind_tools(self, tools: list[Any], **_: Any) -> RunnableLambda:
        return RunnableLambda(self._tool_fn)


def _local_settings(**overrides: Any) -> Settings:
    base = dict(
        gemini_api_key="gem-secret",
        gemini_model="gemini-3.5-flash-lite",
        adzuna_app_id="adz-id",
        adzuna_app_key="adz-key",
        min_relevant_postings=1,
    )
    base.update(overrides)
    return Settings(**base)


def _austin_posting(pid: str) -> dict[str, Any]:
    return {
        "id": pid,
        "title": "Mechanical Engineer",
        "company": {"display_name": "Austin Thermal"},
        "location": {
            "display_name": "Austin, Travis County",
            "area": ["US", "Texas", "Travis County", "Austin"],
        },
        "redirect_url": f"https://www.adzuna.com/details/{pid}",
        "created": "2026-12-10T00:00:00Z",
        "description": "CAD thermal design",
        "salary_min": 100000,
        "salary_max": 120000,
        "salary_is_predicted": "0",
    }


def test_tool_validator_rejects_city_drift_within_same_state() -> None:
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [_austin_posting("austin-1")],
            },
        )

    turns = 0

    def tool_fn(_: Any) -> AIMessage:
        nonlocal turns
        turns += 1
        if turns == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "drift_dallas",
                        "name": "search_adzuna_jobs",
                        "args": {
                            "what": "Mechanical Engineer",
                            "where": "Dallas, Texas",
                            "country_code": "us",
                            "page": 1,
                            "results_per_page": 50,
                            "max_days_old": 30,
                        },
                    }
                ],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "valid_austin",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Mechanical Engineer",
                        "where": "Austin, Texas",
                        "country_code": "us",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        )

    llm = _LocalScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(
                role="Mechanical Engineer",
                discipline="mechanical",
                location="Austin, Texas",
                country_code="us",
            ),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Mechanical Engineer",
            title_variants=["Mechanical Engineer"],
            country_code="us",
            location="Austin, Texas",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=tool_fn,
    )
    graph = build_phase1_graph(
        settings=_local_settings(min_relevant_postings=1),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=httpx.MockTransport(handler)),
    )
    out = graph.invoke(
        {"raw_request": "Mechanical Engineer in Austin, Texas"},
        config={"configurable": {"thread_id": "city-drift"}},
    )
    assert turns == 2
    assert http_calls == 1
    assert [p.posting_id for p in out["retrieval_result"].relevant_postings] == ["austin-1"]


def test_programmatic_intake_guard_overrides_overconfident_llm_on_ambiguous_request() -> None:
    # LLM erroneously claims is_clear=True for "Engineer in Texas"
    llm = _LocalScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
            clarification_questions=[],
        )
    )
    graph = build_phase1_graph(
        settings=_local_settings(),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=httpx.MockTransport(lambda _: httpx.Response(200))),
    )
    out = graph.invoke(
        {"raw_request": "Engineer in Texas"},
        config={"configurable": {"thread_id": "override-ambiguous"}},
    )
    assert "__interrupt__" in out
    assert len(out["__interrupt__"][0].value["questions"]) >= 1


def test_cli_fixture_mode_handles_clear_and_ambiguous_flows() -> None:
    buf_clear = io.StringIO()
    with redirect_stdout(buf_clear):
        rc_clear = cli_main(["--mode", "fixture", "--request", "Senior Data Analyst in Bangalore"])
    assert rc_clear == 0
    out_clear = buf_clear.getvalue()
    assert "FIXTURE MODE" in out_clear
    assert "Status:" in out_clear
    assert "Senior Data Analyst" in out_clear

    buf_amb = io.StringIO()
    answers = iter(["Mechanical Engineer, Austin only"])
    with redirect_stdout(buf_amb):
        rc_amb = cli_main(
            ["--mode", "fixture", "--request", "Engineer in Texas"],
            input_fn=lambda _: next(answers),
        )
    assert rc_amb == 0
    out_amb = buf_amb.getvalue()
    assert "Clarification Round 1" in out_amb
    assert "Mechanical Engineer" in out_amb
    assert "Austin" in out_amb


def test_cli_live_mode_blocks_without_explicit_approval() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(["--mode", "live", "--request", "Data Analyst in Bangalore"])
    assert rc != 0
    assert "--approve-live" in buf.getvalue()


def test_relevance_filter_rejects_description_only_match_and_seniority_in_role() -> None:
    from talent_scout.nodes.filtering import is_relevant_posting
    from talent_scout.schemas import JobPosting

    req = HiringRequest(
        role="Senior Mechanical Engineer",
        location="Austin, Texas",
        country_code="us",
        seniority=None,
    )
    plan = SearchPlan(
        primary_role="Senior Mechanical Engineer",
        title_variants=["Senior Mechanical Engineer", "Mechanical Engineer"],
        country_code="us",
        location="Austin, Texas",
        max_days_old=30,
        target_postings=50,
    )
    facilities_posting = JobPosting(
        posting_id="f1",
        title="Facilities Coordinator",
        location_display="Austin, TX",
        location_area=["US", "Texas", "Austin"],
        country_code="us",
        description_snippet="Coordinate building HVAC and mechanical systems with vendors.",
    )
    intern_posting = JobPosting(
        posting_id="f2",
        title="Mechanical Engineering Intern",
        location_display="Austin, TX",
        location_area=["US", "Texas", "Austin"],
        country_code="us",
        description_snippet="Summer mechanical CAD internship.",
    )
    valid_posting = JobPosting(
        posting_id="f3",
        title="Mechanical Engineer",
        location_display="Austin, TX",
        location_area=["US", "Texas", "Austin"],
        country_code="us",
        description_snippet="Design thermal assemblies.",
    )
    assert is_relevant_posting(facilities_posting, req, plan) is False
    assert is_relevant_posting(intern_posting, req, plan) is False
    assert is_relevant_posting(valid_posting, req, plan) is True


def test_tool_validator_enforces_max_days_old_and_multiword_city_subset() -> None:
    from talent_scout.nodes.search import _validate_tool_call

    req = HiringRequest(role="Data Analyst", location="New York", country_code="us")
    plan = SearchPlan(
        primary_role="Data Analyst",
        title_variants=["Data Analyst"],
        country_code="us",
        location="New York",
        max_days_old=30,
        target_postings=50,
    )
    settings = _local_settings()

    _, err_city = _validate_tool_call(
        {
            "name": "search_adzuna_jobs",
            "args": {
                "what": "Data Analyst",
                "where": "New Delhi",
                "country_code": "us",
                "page": 1,
                "results_per_page": 50,
                "max_days_old": 30,
            },
        },
        plan,
        req,
        settings,
        set(),
    )
    assert err_city is not None

    _, err_days = _validate_tool_call(
        {
            "name": "search_adzuna_jobs",
            "args": {
                "what": "Data Analyst",
                "where": "New York",
                "country_code": "us",
                "page": 1,
                "results_per_page": 50,
                "max_days_old": 365,
            },
        },
        plan,
        req,
        settings,
        set(),
    )
    assert err_days is not None


def test_plan_search_filters_conflicting_llm_title_variants() -> None:
    from talent_scout.nodes.search import plan_search

    llm = _LocalScriptedLLM(
        intake_fn=lambda _: None,
        plan_fn=lambda _: SearchPlan(
            primary_role="Senior Mechanical Engineer",
            title_variants=[
                "Senior Mechanical Engineer",
                "Software Engineer",
                "Junior Mechanical Engineer",
                "Mechanical Design Engineer",
            ],
            country_code="us",
            location="Austin, Texas",
            seniority="senior",
            max_days_old=30,
            target_postings=50,
        ),
    )
    out = plan_search(
        {
            "parsed_request": HiringRequest(
                role="Senior Mechanical Engineer",
                discipline="mechanical",
                location="Austin, Texas",
                country_code="us",
                seniority="senior",
            )
        },
        llm=llm,
        settings=_local_settings(),
    )
    variants = out["search_plan"].title_variants
    assert "Software Engineer" not in variants
    assert "Junior Mechanical Engineer" not in variants
    assert "Mechanical Design Engineer" in variants


def test_intake_country_inference_word_boundaries_and_modified_umbrella_role() -> None:
    from talent_scout.nodes.intake import _infer_country_code, _validate_request_clarity

    assert _infer_country_code("Fukuoka") is None
    assert _infer_country_code("Lausanne") is None
    assert _infer_country_code("Austin, USA") == "us"

    _, reasons = _validate_request_clarity(
        HiringRequest(role="Senior Engineer", location="Texas", country_code="us"),
        "Senior Engineer in Texas",
        [],
    )
    assert any("broad" in r.lower() for r in reasons)


def test_auth_401_halts_graph_with_provider_error_status() -> None:
    llm = _LocalScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Data Analyst",
            title_variants=["Data Analyst"],
            country_code="in",
            location="Bangalore",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "auth_1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Data Analyst",
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
    )
    graph = build_phase1_graph(
        settings=_local_settings(max_search_retries=2, max_http_requests_per_run=5),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=AdzunaClient(
            "bad-id",
            "bad-key",
            transport=httpx.MockTransport(lambda _: httpx.Response(401, text="Unauthorized")),
        ),
    )
    out = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "auth-halt"}},
    )
    assert out["retrieval_result"].status == "provider_error"
    assert out["retrieval_result"].stop_reason == "fatal_provider_error"
    assert out["retrieval_result"].http_requests_used == 1


def test_checkpointer_resumes_cleanly_under_strict_msgpack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.types import Command
    from talent_scout.graph import create_checkpointer

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    cp = create_checkpointer()

    def intake_fn(inp: Any) -> IntakeAssessment:
        if "Mechanical Engineer, Austin only" in str(inp):
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role="Mechanical Engineer",
                    discipline="mechanical",
                    location="Austin, Texas",
                    country_code="us",
                ),
            )
        return IntakeAssessment(
            is_clear=False,
            parsed_request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
            clarification_questions=["Which discipline?", "Which city?"],
        )

    llm = _LocalScriptedLLM(
        intake_fn=intake_fn,
        plan_fn=lambda _: SearchPlan(
            primary_role="Mechanical Engineer",
            title_variants=["Mechanical Engineer"],
            country_code="us",
            location="Austin, Texas",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "strict_1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Mechanical Engineer",
                        "where": "Austin, Texas",
                        "country_code": "us",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
    )
    graph = build_phase1_graph(
        settings=_local_settings(min_relevant_postings=1),
        checkpointer=cp,
        llm=llm,
        adzuna_client=AdzunaClient(
            "id",
            "key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"count": 1, "results": [_austin_posting("s1")]})
            ),
        ),
    )
    cfg = {"configurable": {"thread_id": "strict-msgpack-thread"}}
    paused = graph.invoke({"raw_request": "Engineer in Texas"}, config=cfg)
    assert "__interrupt__" in paused
    resumed = graph.invoke(Command(resume="Mechanical Engineer, Austin only"), config=cfg)
    assert resumed["retrieval_result"].status == "completed"


def test_two_postings_without_fixture_override_do_not_satisfy_threshold_30() -> None:
    from talent_scout.nodes.filtering import evaluate_search_termination
    from talent_scout.schemas import JobPosting

    settings = _local_settings(min_relevant_postings=30, max_search_retries=2, max_http_requests_per_run=3)
    state = {
        "relevant_postings": [
            JobPosting(posting_id="1", title="Data Analyst", country_code="in"),
            JobPosting(posting_id="2", title="Data Analyst", country_code="in"),
        ],
        "http_requests_used": 1,
        "search_retry_count": 0,
        "provider_failure_fatal": False,
    }
    should_stop, reason = evaluate_search_termination(state, settings)
    assert should_stop is False
    assert reason == ""


@pytest.mark.parametrize(
    ("title", "variants", "expected"),
    [
        ("Product Data Analyst", ["Data Analyst", "Product Data Analyst"], True),
        ("BI Analyst", ["Data Analyst", "BI Analyst"], True),
        ("Analytics Engineer", ["Data Analyst", "Analytics Engineer"], True),
        ("Mechanical Design Engineer", ["Mechanical Engineer", "Mechanical Design Engineer"], True),
        ("Quantitative Researcher", ["Data Analyst", "BI Analyst"], False),
    ],
)
def test_representative_compatible_title_variants_filtering(
    title: str, variants: list[str], expected: bool
) -> None:
    from talent_scout.nodes.filtering import is_relevant_posting
    from talent_scout.schemas import JobPosting

    is_mech = "Mechanical" in variants[0]
    req = HiringRequest(
        role="Mechanical Engineer" if is_mech else "Data Analyst",
        discipline="mechanical" if is_mech else "data",
        location="Austin, Texas" if is_mech else "Bangalore",
        country_code="us" if is_mech else "in",
    )
    plan = SearchPlan(
        primary_role=req.role or "",
        title_variants=variants,
        country_code=req.country_code or "us",
        location=req.location or "",
        max_days_old=30,
        target_postings=50,
    )
    posting = JobPosting(
        posting_id="v-1",
        title=title,
        location_display="Austin, TX" if is_mech else "Bangalore, Karnataka",
        location_area=["US", "Texas", "Austin"] if is_mech else ["India", "Karnataka", "Bangalore"],
        country_code="us" if is_mech else "in",
        description_snippet=f"Hiring {title} with domain tooling.",
    )
    assert is_relevant_posting(posting, req, plan) is expected


def test_cli_fixture_handles_clarification_pivot_to_software_engineering_in_bengaluru() -> None:
    buf_amb = io.StringIO()
    answers = iter(["software engineering in bengaluru"])
    with redirect_stdout(buf_amb):
        rc = cli_main(
            ["--mode", "fixture", "--request", "Engineer, Texas"],
            input_fn=lambda _: next(answers),
        )
    assert rc == 0
    output = buf_amb.getvalue()
    assert "Clarification Round 1" in output
    assert "Clarification Round 2" not in output
    assert "Software Engineer" in output
    assert "Bengaluru" in output


def test_cli_fixture_partial_clarification_does_not_repeat_answered_discipline() -> None:
    from talent_scout.cli import _FixtureLLM
    from langchain_core.messages import HumanMessage

    llm = _FixtureLLM()
    assess = llm.with_structured_output(IntakeAssessment)
    prompt = (
        "Original hiring request:\nEngineer, Texas\n\n"
        "Clarification history:\n"
        "Round 1 | Q: Which specific engineering discipline are you hiring for? | "
        "Should the search cover all of Texas or a specific city such as Austin? | A: software engineering"
    )
    res = assess.invoke([HumanMessage(content=prompt)])
    assert res.is_clear is False
    joined = " ".join(res.clarification_questions).lower()
    assert "discipline" not in joined
    assert "texas" in joined or "austin" in joined or "city" in joined
