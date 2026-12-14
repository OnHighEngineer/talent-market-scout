"""Compiled StateGraph TDD tests covering all 16 Phase 1 acceptance scenarios."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import build_phase1_graph
from talent_scout.schemas import HiringRequest, IntakeAssessment, SearchPlan
from talent_scout.tools.adzuna import AdzunaClient


class ScriptedLLM:
    """Test double implementing with_structured_output and bind_tools via Runnables."""

    def __init__(
        self,
        *,
        intake_fn: Callable[[Any], IntakeAssessment],
        plan_fn: Callable[[Any], SearchPlan] | None = None,
        tool_fn: Callable[[Any], AIMessage] | None = None,
    ) -> None:
        self._intake_fn = intake_fn
        self._plan_fn = plan_fn
        self._tool_fn = tool_fn
        self.tool_inputs: list[Any] = []

    def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
        if schema is IntakeAssessment:
            return RunnableLambda(self._intake_fn)
        if schema is SearchPlan:
            assert self._plan_fn is not None
            return RunnableLambda(self._plan_fn)
        raise AssertionError(f"Unexpected structured schema: {schema}")

    def bind_tools(self, tools: list[Any], **_: Any) -> RunnableLambda:
        def _run(messages: Any) -> AIMessage:
            self.tool_inputs.append(messages)
            assert self._tool_fn is not None
            return self._tool_fn(messages)

        return RunnableLambda(_run)


def _settings(**overrides: Any) -> Settings:
    base = dict(
        gemini_api_key="gem-secret-token",
        gemini_model="gemini-3.5-flash-lite",
        adzuna_app_id="adz-secret-id",
        adzuna_app_key="adz-secret-key",
        target_postings=50,
        min_relevant_postings=3,
        max_search_retries=2,
        max_tool_calls_per_round=1,
        max_pages_per_tool_call=1,
        max_http_requests_per_run=3,
        max_http_attempts=2,
        batch_size=25,
        max_clarification_rounds=2,
    )
    base.update(overrides)
    return Settings(**base)


def _posting(
    pid: str,
    title: str = "Senior Data Analyst",
    company: str = "Acme",
    city: str = "Bangalore",
    area: list[str] | None = None,
    desc: str = "SQL Python analytics role",
    url: str | None = None,
) -> dict[str, Any]:
    return {
        "id": pid,
        "title": title,
        "company": {"display_name": company},
        "location": {
            "display_name": f"{city}, Region",
            "area": area or ["India", "Karnataka", city],
        },
        "redirect_url": url if url is not None else f"https://www.adzuna.in/details/{pid}",
        "created": "2026-12-01T00:00:00Z",
        "description": desc,
        "salary_min": 1000000,
        "salary_max": 1500000,
        "salary_is_predicted": "0",
    }


def test_clear_request_skips_clarification_and_normalizes_country() -> None:
    observed_paths: list[str] = []

    def http_handler(request: httpx.Request) -> httpx.Response:
        observed_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "count": 3,
                "results": [_posting("1"), _posting("2"), _posting("3")],
            },
        )

    llm = ScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(
                role="Senior Data Analyst",
                location="Bangalore",
                country_code="IN",
                seniority="senior",
            ),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Senior Data Analyst",
            title_variants=["Senior Data Analyst"],
            country_code="IN",
            location="Bangalore",
            seniority="senior",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Senior Data Analyst",
                        "where": "Bangalore",
                        "country_code": "IN",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
    )

    settings = _settings(min_relevant_postings=3)
    client = AdzunaClient("id", "key", transport=httpx.MockTransport(http_handler))
    graph = build_phase1_graph(settings=settings, checkpointer=InMemorySaver(), llm=llm, adzuna_client=client)

    out = graph.invoke(
        {"raw_request": "Senior Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "clear-1"}},
    )
    assert "human_clarify" not in out["executed_nodes"]
    assert observed_paths == ["/v1/api/jobs/in/search/1"]
    assert out["retrieval_result"].status == "completed"
    assert len(out["retrieval_result"].relevant_postings) == 3


def test_ambiguous_request_interrupts_resumes_same_thread_and_updates_tool_args() -> None:
    observed_queries: list[dict[str, str]] = []

    def http_handler(request: httpx.Request) -> httpx.Response:
        observed_queries.append(
            {
                "path": request.url.path,
                "what": request.url.params["what"],
                "where": request.url.params["where"],
            }
        )
        return httpx.Response(
            200,
            json={
                "count": 2,
                "results": [
                    _posting(
                        "m1",
                        title="Mechanical Engineer",
                        city="Austin",
                        area=["US", "Texas", "Travis County", "Austin"],
                        desc="Thermal CAD HVAC design.",
                    ),
                    _posting(
                        "m2",
                        title="Mechanical Design Engineer",
                        city="Austin",
                        area=["US", "Texas", "Travis County", "Austin"],
                        desc="SolidWorks mechanical assemblies.",
                    ),
                ],
            },
        )

    def intake_fn(prompt_input: Any) -> IntakeAssessment:
        text = str(prompt_input)
        if "Mechanical Engineer, Austin only" in text:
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
            clarification_questions=[
                "Which engineering discipline (e.g. software, mechanical, civil)?",
                "Do you want all of Texas or a specific city such as Austin?",
            ],
        )

    llm = ScriptedLLM(
        intake_fn=intake_fn,
        plan_fn=lambda _: SearchPlan(
            primary_role="Mechanical Engineer",
            title_variants=["Mechanical Engineer", "Mechanical Design Engineer"],
            country_code="us",
            location="Austin, Texas",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_mech",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Mechanical Engineer",
                        "where": "Austin, Texas",
                        "country_code": "US",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    },
                }
            ],
        ),
    )

    settings = _settings(min_relevant_postings=2)
    client = AdzunaClient("id", "key", transport=httpx.MockTransport(http_handler))
    checkpointer = InMemorySaver()
    graph = build_phase1_graph(settings=settings, checkpointer=checkpointer, llm=llm, adzuna_client=client)
    cfg = {"configurable": {"thread_id": "thread-ambiguous-1"}}

    paused = graph.invoke({"raw_request": "Engineer in Texas"}, config=cfg)
    assert "__interrupt__" in paused
    assert len(paused["__interrupt__"][0].value["questions"]) == 2
    snapshot = graph.get_state(cfg)
    assert snapshot.next == ("human_clarify",)

    resumed = graph.invoke(Command(resume="Mechanical Engineer, Austin only"), config=cfg)
    assert "human_clarify" in resumed["executed_nodes"]
    assert observed_queries == [
        {
            "path": "/v1/api/jobs/us/search/1",
            "what": "Mechanical Engineer",
            "where": "Austin, Texas",
        }
    ]
    assert resumed["retrieval_result"].status == "completed"
    assert len(resumed["retrieval_result"].clarification_history) == 1


def test_vague_clarification_answers_are_bounded_to_incomplete_request() -> None:
    llm = ScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=False,
            parsed_request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
            clarification_questions=["Which discipline?", "Which city in Texas?"],
        )
    )
    client = AdzunaClient("id", "key", transport=httpx.MockTransport(lambda _: httpx.Response(200)))
    graph = build_phase1_graph(
        settings=_settings(max_clarification_rounds=2),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=client,
    )
    cfg = {"configurable": {"thread_id": "thread-vague"}}

    out = graph.invoke({"raw_request": "Engineer in Texas"}, config=cfg)
    assert "__interrupt__" in out
    out = graph.invoke(Command(resume="not sure"), config=cfg)
    assert "__interrupt__" in out
    out = graph.invoke(Command(resume="still whatever"), config=cfg)
    assert "__interrupt__" not in out
    assert out["retrieval_result"].status == "incomplete_request"
    assert out["retrieval_result"].stop_reason == "clarification_limit_reached"
    assert len(out["retrieval_result"].clarification_history) == 2


def test_invalid_tool_arguments_trigger_bounded_recovery_and_reject_bad_calls() -> None:
    http_calls = 0

    def http_handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={"count": 1, "results": [_posting("valid1")]})

    tool_turns = 0

    def tool_fn(_: Any) -> AIMessage:
        nonlocal tool_turns
        tool_turns += 1
        if tool_turns == 1:
            # Invalid: wrong location ("Mumbai") and out-of-range results_per_page (99)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "bad_1",
                        "name": "search_adzuna_jobs",
                        "args": {
                            "what": "Data Analyst",
                            "where": "Mumbai",
                            "country_code": "in",
                            "page": 1,
                            "results_per_page": 99,
                            "max_days_old": 30,
                        },
                    }
                ],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "good_2",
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
        )

    llm = ScriptedLLM(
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
        tool_fn=tool_fn,
    )
    client = AdzunaClient("id", "key", transport=httpx.MockTransport(http_handler))
    graph = build_phase1_graph(
        settings=_settings(min_relevant_postings=1),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=client,
    )
    out = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "invalid-tool-recovery"}},
    )
    assert tool_turns == 2
    assert http_calls == 1
    assert len(out["retrieval_result"].relevant_postings) == 1


def test_dedupes_id_url_fingerprint_while_preserving_distinct_openings() -> None:
    # 1) Same posting_id -> deduped
    # 2) Missing IDs but same canonical URL (ignoring tracking query param) -> deduped
    # 3) Missing IDs and URLs, same company/title/location, same description -> deduped
    # 4) Different IDs (201, 202), SAME company/title/location -> BOTH preserved!
    # 5) Missing IDs/URLs, SAME company/title/location, DIFFERENT descriptions -> BOTH preserved!
    items = [
        _posting("100", title="Data Analyst", url="https://www.adzuna.in/details/100?se=1"),
        _posting("100", title="Data Analyst", url="https://www.adzuna.in/details/100?se=2"),
        _posting("", title="Data Analyst", url="https://www.adzuna.in/details/999?se=one", desc="Role A"),
        _posting("", title="Data Analyst", url="https://www.adzuna.in/details/999?se=two", desc="Role A"),
        _posting("", title="Data Analyst", company="Beta", url="", desc="SQL team A"),
        _posting("", title="Data Analyst", company="Beta", url="", desc="SQL team A"),
        _posting("201", title="Data Analyst", company="SameCo", desc="Team Alpha"),
        _posting("202", title="Data Analyst", company="SameCo", desc="Team Beta"),
        _posting("", title="Data Analyst", company="Gamma", url="", desc="Different description one"),
        _posting("", title="Data Analyst", company="Gamma", url="", desc="Different description two"),
    ]

    llm = ScriptedLLM(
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
                    "id": "call_dedupe",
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

    client = AdzunaClient(
        "id",
        "key",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 10, "results": items})),
    )
    graph = build_phase1_graph(
        settings=_settings(min_relevant_postings=7),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=client,
    )
    out = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "dedupe-check"}},
    )
    res = out["retrieval_result"]
    assert res.filter_stats.raw_count == 10
    assert res.filter_stats.duplicate_count == 3
    assert res.filter_stats.relevant_count == 7
    assert {"201", "202"}.issubset({p.posting_id for p in res.relevant_postings})


def test_broadening_stops_at_max_two_retries_and_preserves_data_on_partial_failure() -> None:
    round_calls = 0

    def http_handler(request: httpx.Request) -> httpx.Response:
        nonlocal round_calls
        round_calls += 1
        if round_calls == 1:
            return httpx.Response(200, json={"count": 1, "results": [_posting("keep-1")]})
        if round_calls == 2:
            return httpx.Response(200, json={"count": 1, "results": [_posting("keep-2")]})
        # Round 3 (retry 2) fails transiently and exhausts HTTP budget!
        return httpx.Response(503, text="Service unavailable")

    plan_calls = 0

    def plan_fn(_: Any) -> SearchPlan:
        nonlocal plan_calls
        plan_calls += 1
        variants = ["Data Analyst", "Business Data Analyst", "Reporting Analyst"]
        return SearchPlan(
            primary_role="Data Analyst",
            title_variants=[variants[min(plan_calls - 1, 2)]],
            country_code="in",
            location="Bangalore",
            max_days_old=30 if plan_calls == 1 else (60 if plan_calls == 2 else 90),
            target_postings=50,
        )

    tool_calls = 0

    def tool_fn(_: Any) -> AIMessage:
        nonlocal tool_calls
        tool_calls += 1
        titles = ["Data Analyst", "Business Data Analyst", "Reporting Analyst"]
        days = [30, 60, 90]
        idx = min(tool_calls - 1, 2)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"c_{tool_calls}",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": titles[idx],
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": days[idx],
                    },
                }
            ],
        )

    llm = ScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        ),
        plan_fn=plan_fn,
        tool_fn=tool_fn,
    )
    settings = _settings(
        min_relevant_postings=10,
        max_search_retries=2,
        max_http_requests_per_run=3,
        max_http_attempts=2,
    )
    client = AdzunaClient(
        "secret_app_id",
        "secret_app_key",
        max_http_attempts=2,
        transport=httpx.MockTransport(http_handler),
        sleep_fn=lambda _: None,
        redact_settings=settings,
    )
    graph = build_phase1_graph(
        settings=settings,
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=client,
    )
    out = graph.invoke(
        {"raw_request": "Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "broaden-budget"}},
    )
    assert plan_calls <= 3  # initial + max 2 retries
    assert round_calls == 3  # hard HTTP budget cap of 3
    res = out["retrieval_result"]
    assert res.http_requests_used == 3
    assert [p.posting_id for p in res.relevant_postings] == ["keep-1", "keep-2"]
    assert res.status == "limited_evidence"
    assert "secret_app_id" not in " ".join(res.errors)
    assert "secret_app_key" not in " ".join(res.errors)


def test_empty_results_terminate_honestly_with_limited_evidence() -> None:
    call_idx = 0

    def tool_fn(_: Any) -> AIMessage:
        nonlocal call_idx
        call_idx += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"call_empty_{call_idx}",
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": "Nuclear Fusion Data Analyst",
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30 * call_idx,
                    },
                }
            ],
        )

    llm = ScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(
                role="Nuclear Fusion Data Analyst",
                location="Bangalore",
                country_code="in",
            ),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Nuclear Fusion Data Analyst",
            title_variants=["Nuclear Fusion Data Analyst"],
            country_code="in",
            location="Bangalore",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=tool_fn,
    )
    client = AdzunaClient(
        "id",
        "key",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 0, "results": []})),
    )
    graph = build_phase1_graph(
        settings=_settings(min_relevant_postings=5, max_search_retries=2, max_http_requests_per_run=10),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=client,
    )
    out = graph.invoke(
        {"raw_request": "Nuclear Fusion Data Analyst in Bangalore"},
        config={"configurable": {"thread_id": "empty-res"}},
    )
    res = out["retrieval_result"]
    assert call_idx == 3  # 1 initial + max 2 broadening retries, even with 10 HTTP budget
    assert res.status == "limited_evidence"
    assert res.relevant_postings == []
    assert res.filter_stats.relevant_count == 0
    assert res.stop_reason == "search_retries_exhausted"


def test_relevance_filter_rejects_wrong_discipline_seniority_and_location() -> None:
    items = [
        _posting(
            "ok-1",
            title="Senior Mechanical Engineer",
            city="Austin",
            area=["US", "Texas", "Travis County", "Austin"],
            desc="HVAC thermal systems",
        ),
        _posting(
            "bad-role",
            title="Senior Software Engineer",
            city="Austin",
            area=["US", "Texas", "Travis County", "Austin"],
            desc="Backend Python Kubernetes",
        ),
        _posting(
            "bad-loc",
            title="Senior Mechanical Engineer",
            city="Dallas",
            area=["US", "Texas", "Dallas County", "Dallas"],
            desc="HVAC thermal systems",
        ),
        _posting(
            "bad-sen",
            title="Mechanical Engineering Intern",
            city="Austin",
            area=["US", "Texas", "Travis County", "Austin"],
            desc="Summer internship",
        ),
    ]
    llm = ScriptedLLM(
        intake_fn=lambda _: IntakeAssessment(
            is_clear=True,
            parsed_request=HiringRequest(
                role="Senior Mechanical Engineer",
                discipline="mechanical",
                location="Austin, Texas",
                country_code="us",
                seniority="senior",
            ),
        ),
        plan_fn=lambda _: SearchPlan(
            primary_role="Senior Mechanical Engineer",
            title_variants=["Senior Mechanical Engineer", "Mechanical Engineer"],
            country_code="us",
            location="Austin, Texas",
            seniority="senior",
            max_days_old=30,
            target_postings=50,
        ),
        tool_fn=lambda _: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_filter",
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
    client = AdzunaClient(
        "id",
        "key",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"count": 4, "results": items})),
    )
    graph = build_phase1_graph(
        settings=_settings(min_relevant_postings=1),
        checkpointer=InMemorySaver(),
        llm=llm,
        adzuna_client=client,
    )
    out = graph.invoke(
        {"raw_request": "Senior Mechanical Engineer in Austin, Texas"},
        config={"configurable": {"thread_id": "relevance-check"}},
    )
    res = out["retrieval_result"]
    assert [p.posting_id for p in res.relevant_postings] == ["ok-1"]
    assert res.filter_stats.irrelevant_count == 3
    assert res.filter_stats.relevant_count == 1
