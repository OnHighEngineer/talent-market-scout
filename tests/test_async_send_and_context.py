"""TDD tests for Phase 4F async Send fan-out, token-aware batching, and context engineering."""

from __future__ import annotations

import pytest

from talent_scout.config import Settings, load_settings
from talent_scout.schemas import JobPosting


def _make_posting(pid: str, desc: str, *, source: str = "jsearch") -> JobPosting:
    return JobPosting(
        posting_id=pid,
        source=source,
        title=f"Data Engineer {pid}",
        company="Acme Analytics",
        location_display="Austin, TX",
        country_code="us",
        description_snippet=desc,
    )


def test_phase4f_settings_defaults_and_token_aware_batch_splitting() -> None:
    from talent_scout.nodes.analyze import (
        TOKEN_ESTIMATE_SAFETY_MARGIN,
        estimate_batch_prompt_tokens,
        plan_token_aware_batches,
    )

    s = load_settings(load_env_file=False)
    assert s.batch_size == 25
    assert s.max_batch_input_tokens == 12000
    assert s.max_analysis_concurrency == 2
    assert s.parallel_batch_analysis is True

    # Short descriptions respect max 25 postings/batch across 50, 250, 450
    for total in (50, 250, 450):
        short_posts = [_make_posting(f"s-{i}", "Python SQL dbt Snowflake in Austin.") for i in range(total)]
        planned = plan_token_aware_batches(short_posts, settings=s)
        assert all(1 <= len(b.postings) <= 25 for b in planned)
        assert sum(len(b.postings) for b in planned) == total
        assert all(b.estimated_input_tokens <= s.max_batch_input_tokens for b in planned)

    # Long JSearch descriptions (4,500 chars each) split well below BATCH_SIZE=25 and preserve full description text
    long_desc = ("Python, SQL, Snowflake, Kafka, Kubernetes, dbt distributed streaming architecture. " * 60).strip()
    assert len(long_desc) > 4000
    long_posts = [_make_posting(f"l-{i}", long_desc, source="jsearch") for i in range(15)]
    planned_long = plan_token_aware_batches(long_posts, settings=s)
    assert len(planned_long) >= 3  # Split dynamically because 15 * 4,500 chars exceeds 12,000 est tokens
    assert all(len(b.postings) < 25 for b in planned_long)
    assert all(b.estimated_input_tokens <= s.max_batch_input_tokens for b in planned_long)
    # Full JSearch descriptions remain intact (never clipped to 500 chars!)
    for b in planned_long:
        assert all(len(p.description_snippet) == len(long_desc) for p in b.postings)

    # Token estimator accounts for instructions, schema/metadata overhead, and conservative margin
    assert TOKEN_ESTIMATE_SAFETY_MARGIN >= 1.1
    one_est = estimate_batch_prompt_tokens([long_posts[0]])
    two_est = estimate_batch_prompt_tokens(long_posts[:2])
    assert two_est > one_est > 1000


def test_single_oversized_posting_handled_explicitly_without_discarding_evidence() -> None:
    from talent_scout.nodes.analyze import plan_token_aware_batches

    # 60,000-char single posting (>12,000 est. tokens alone) with distinct end-of-posting skill requirement
    huge_desc = (
        "Introductory company background boilerplate text. " * 1150
        + " Required skills near end: Terraform, Apache Iceberg, and BigQuery."
    )
    assert len(huge_desc) > 55000
    postings = [
        _make_posting("norm-1", "SQL and Python analytics role."),
        _make_posting("huge-1", huge_desc, source="jsearch"),
        _make_posting("norm-2", "dbt and Looker BI role."),
    ]
    settings = Settings(batch_size=25, max_batch_input_tokens=12000)
    planned = plan_token_aware_batches(postings, settings=settings)

    # Huge posting isolated in its own singleton batch; prompt text bounded with head+tail while state retains full text
    huge_batches = [b for b in planned if any(p.posting_id == "huge-1" for p in b.postings)]
    assert len(huge_batches) == 1
    hb = huge_batches[0]
    assert len(hb.postings) == 1
    assert "huge-1" in hb.oversized_posting_ids
    assert "huge-1" in hb.truncated_posting_ids
    assert len(hb.prompt_snippets_by_id["huge-1"]) < len(huge_desc)
    assert "Terraform" in hb.prompt_snippets_by_id["huge-1"]  # Tail preserved!
    assert len(postings[1].description_snippet) == len(huge_desc)  # Original state posting untouched
    assert sum(len(b.postings) for b in planned) == 3


class _DelayedAsyncParityLLM:
    """Async-capable structured + tool mock measuring real worker concurrency and auditing prompts."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.02,
        fail_batch_errors: dict[int, Exception] | None = None,
    ) -> None:
        self.delay_seconds = delay_seconds
        self.fail_batch_errors = dict(fail_batch_errors or {})
        self.active_extract = 0
        self.peak_extract = 0
        self.aggregate_observed_before_done = False
        self.audited_prompts: dict[str, list[dict]] = {
            "IntakeAssessment": [],
            "SearchPlan": [],
            "ToolSelect": [],
            "BatchExtractionResult": [],
            "BriefDraft": [],
        }

    def with_structured_output(self, schema: type, **_: object):
        outer = self
        name = getattr(schema, "__name__", str(schema))

        class _Structured:
            def invoke(self, messages, config=None):
                return outer._run_sync(name, schema, messages)

            async def ainvoke(self, messages, config=None):
                import asyncio

                if name == "BatchExtractionResult":
                    outer.active_extract += 1
                    outer.peak_extract = max(outer.peak_extract, outer.active_extract)
                    try:
                        await asyncio.sleep(outer.delay_seconds)
                        return outer._run_sync(name, schema, messages, is_async=True)
                    finally:
                        outer.active_extract -= 1
                return outer._run_sync(name, schema, messages, is_async=True)

        return _Structured()

    def bind_tools(self, tools, **_: object):
        outer = self
        if any(getattr(t, "name", "") == "" for t in tools):
            raise AssertionError("Expected named tool")

        class _Bound:
            def invoke(self, messages, config=None):
                import json
                import re
                from langchain_core.messages import AIMessage

                prompt = str(getattr(messages[-1], "content", messages[-1]))
                outer.audited_prompts["ToolSelect"].append(
                    {"system": str(getattr(messages[0], "content", "")), "prompt": prompt}
                )
                m = re.search(r"SearchPlan:\s*(\{.*?\})\n", prompt)
                p_obj = json.loads(m.group(1)) if m else {}
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_parity_1",
                            "name": "search_jobs",
                            "args": {
                                "what": p_obj.get("primary_role", "Data Engineer"),
                                "where": p_obj.get("location", "Austin"),
                                "country_code": p_obj.get("country_code", "us"),
                                "page": 1,
                                "results_per_page": min(50, int(p_obj.get("target_postings") or 50)),
                                "max_days_old": int(p_obj.get("max_days_old", 30)),
                            },
                        }
                    ],
                )

        return _Bound()

    def _run_sync(self, name: str, schema: type, messages, *, is_async: bool = False):
        import re
        from talent_scout.schemas import (
            BatchExtractionResult,
            BriefDraft,
            ExtractedSkill,
            HiringRequest,
            IntakeAssessment,
            MarketInsight,
            PostingExtraction,
            SearchPlan,
        )

        sys_txt = str(getattr(messages[0], "content", ""))
        prompt = str(getattr(messages[-1], "content", ""))
        self.audited_prompts[name].append({"system": sys_txt, "prompt": prompt})

        if name == "IntakeAssessment":
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role="Data Engineer",
                    discipline="data",
                    location="Austin",
                    country_code="us",
                ),
            )
        if name == "SearchPlan":
            return SearchPlan(
                primary_role="Data Engineer",
                title_variants=["Data Engineer"],
                country_code="us",
                location="Austin",
                max_days_old=30,
                target_postings=50,
            )
        if name == "BatchExtractionResult":
            ids = re.findall(r'<untrusted_job_posting id="([^"]+)">', prompt)
            for pid in ids:
                if pid.startswith("rate-") and 1 in self.fail_batch_errors:
                    raise self.fail_batch_errors[1]
                if pid.startswith("ctx-") and 2 in self.fail_batch_errors:
                    raise self.fail_batch_errors[2]
            if ids:
                first_num = int(re.findall(r"\d+", ids[0])[-1]) if re.findall(r"\d+", ids[0]) else 0
                batch_guess = first_num // 25
                if batch_guess in self.fail_batch_errors:
                    raise self.fail_batch_errors[batch_guess]
            exts = []
            for pid in ids:
                exts.append(
                    PostingExtraction(
                        posting_id=pid,
                        skills=[
                            ExtractedSkill(skill="Python", evidence_snippet="Python"),
                            ExtractedSkill(skill="SQL", evidence_snippet="SQL"),
                        ],
                    )
                )
            res = BatchExtractionResult(extractions=exts)
            # Attach usage_metadata for actual token usage observability test
            object.__setattr__(
                res,
                "__dict__",
                {**res.__dict__, "usage_metadata": {"input_tokens": 120 * len(ids), "output_tokens": 40 * len(ids)}},
            )
            return res

        # BriefDraft
        return BriefDraft(
            summary="Synthetic parity brief for Data Engineer in Austin with deterministic skills and pay.",
            insights=[],
            suggested_job_title="Data Engineer",
            salary_band_note="Unavailable",
            top_skills=["Python", "SQL"],
            hiring_outlook="Competitive",
            outlook_reason="Synthetic demand outlook; postings measure employer demand only.",
        )


@pytest.mark.parametrize("total_postings", [50, 250, 450])
def test_sequential_vs_parallel_async_send_parity_and_bounded_concurrency(total_postings: int) -> None:
    import asyncio
    import json
    import httpx
    from talent_scout.graph import build_graph, create_checkpointer, create_store, run_coro_sync
    from talent_scout.schemas import MarketBrief
    from talent_scout.tools.adzuna import AdzunaClient
    from talent_scout.tools.jsearch import JSearchClient

    # Serve `total_postings` across JSearch-style long descriptions (>500 chars) on 1 mocked Adzuna page
    long_desc = (
        "Build Python and SQL pipelines, Kafka consumers, and Snowflake tables in Austin. " * 9
    ).strip()
    assert len(long_desc) > 650

    def big_http(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": total_postings,
                "results": [
                    {
                        "id": f"p-{i:03d}",
                        "title": "Data Engineer",
                        "company": {"display_name": f"Employer {i % 12}"},
                        "location": {"display_name": "Austin, Texas", "area": ["US", "Texas", "Austin"]},
                        "redirect_url": f"https://jobs.example/us/{i}",
                        "created": "2026-12-10T10:00:00Z",
                        "description": long_desc,
                        "salary_min": 110000 + (i % 5) * 10000,
                        "salary_max": 140000 + (i % 5) * 10000,
                        "salary_is_predicted": "0",
                    }
                    for i in range(total_postings)
                ],
            },
        )

    s = Settings(
        target_postings=total_postings,
        min_relevant_postings=1,
        max_search_retries=0,
        max_http_requests_per_run=3,
        batch_size=25,
        max_batch_input_tokens=12000,
        max_analysis_concurrency=2,
    )

    seq_llm = _DelayedAsyncParityLLM(delay_seconds=0.0)
    seq_graph = build_graph(
        settings=s,
        checkpointer=create_checkpointer(),
        store=create_store(),
        llm=seq_llm,
        adzuna_client=AdzunaClient("id", "key", transport=httpx.MockTransport(big_http)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
        parallel_batch_analysis=False,
    )
    seq_out = seq_graph.invoke(
        {"raw_request": "Data Engineer in Austin"},
        config={"configurable": {"thread_id": f"seq-{total_postings}", "user_id": "u1"}},
    )

    par_llm = _DelayedAsyncParityLLM(delay_seconds=0.015)
    par_graph = build_graph(
        settings=s,
        checkpointer=create_checkpointer(),
        store=create_store(),
        llm=par_llm,
        adzuna_client=AdzunaClient("id", "key", transport=httpx.MockTransport(big_http)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
        parallel_batch_analysis=True,
    )
    par_out = run_coro_sync(
        lambda: par_graph.ainvoke(
            {"raw_request": "Data Engineer in Austin"},
            config={
                "configurable": {"thread_id": f"par-{total_postings}", "user_id": "u1"},
                "max_concurrency": s.max_analysis_concurrency,
            },
        )
    )

    seq_ba = seq_out["batch_analysis"]
    par_ba = par_out["batch_analysis"]
    assert seq_ba.execution_mode == "sequential"
    assert par_ba.execution_mode == "parallel_async_send"
    assert seq_ba.analyzed_posting_ids == par_ba.analyzed_posting_ids
    assert len(par_ba.analyzed_posting_ids) == total_postings
    assert seq_ba.total_estimated_input_tokens == par_ba.total_estimated_input_tokens
    assert par_llm.peak_extract == 2  # True async concurrency reached 2 and stayed bounded <= 2!
    assert par_ba.max_observed_concurrency <= 2
    assert par_ba.total_llm_calls == len(par_ba.batch_summaries)
    assert par_ba.total_actual_input_tokens == total_postings * 120
    assert par_ba.total_actual_output_tokens == total_postings * 40
    assert par_out["executed_nodes"].count("aggregate_metrics") == 1

    # Output metric parity
    sb: MarketBrief = seq_out["final_brief"]
    pb: MarketBrief = par_out["final_brief"]
    assert sb.demand_metrics.unique_relevant_count == pb.demand_metrics.unique_relevant_count == total_postings
    assert sb.compensation_metrics.median_annual == pb.compensation_metrics.median_annual
    assert [(sk.skill, sk.posting_count) for sk in sb.skill_metrics.skills] == [
        (sk.skill, sk.posting_count) for sk in pb.skill_metrics.skills
    ]

    # Context engineering audit across ALL 5 LLM calls: minimal context only, compact writer IDs!
    assert "results" not in json.dumps(par_llm.audited_prompts["IntakeAssessment"])
    assert long_desc not in par_llm.audited_prompts["SearchPlan"][0]["prompt"]
    assert long_desc not in par_llm.audited_prompts["ToolSelect"][0]["prompt"]
    for b_prompt in par_llm.audited_prompts["BatchExtractionResult"]:
        assert "ComputedMetrics" not in b_prompt["prompt"]
        assert "HiringRequest" not in b_prompt["prompt"]
    writer_prompt = par_llm.audited_prompts["BriefDraft"][0]["prompt"]
    assert long_desc not in writer_prompt  # Report writer never receives raw descriptions!
    if total_postings == 450:
        assert len(writer_prompt) < 12000  # Compacted IDs keep 450-posting writer prompt bounded!


def test_send_partial_rate_limit_context_limit_recovery_duplicate_dedupe_and_loop_safety() -> None:
    import asyncio
    from talent_scout.graph import close_llm_async_clients, run_coro_sync
    from talent_scout.nodes.analyze import merge_batch_worker_results
    from talent_scout.schemas import (
        BatchExecutionSummary,
        BatchWorkerResult,
        ExtractedSkill,
        PostingExtraction,
    )

    # 1. Duplicate prevention & batch_index sorting on recovery worker outputs
    posts = [_make_posting(f"p-{i}", "Python SQL") for i in range(4)]
    wr2 = BatchWorkerResult(
        batch_index=2,
        extractions=[PostingExtraction(posting_id="p-3", skills=[ExtractedSkill(skill="Python", evidence_snippet="Python")])],
        analyzed_posting_ids=["p-3"],
        summary=BatchExecutionSummary(batch_index=2, posting_ids=["p-3"], posting_count=1, status="succeeded", analyzed_count=1, estimated_input_tokens=500, llm_calls=1, started_at=0.2, finished_at=0.3),
    )
    wr0 = BatchWorkerResult(
        batch_index=0,
        extractions=[PostingExtraction(posting_id="p-0", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")])],
        analyzed_posting_ids=["p-0"],
        summary=BatchExecutionSummary(batch_index=0, posting_ids=["p-0"], posting_count=1, status="succeeded", analyzed_count=1, estimated_input_tokens=500, llm_calls=1, started_at=0.0, finished_at=0.1),
    )
    wr1_fail = BatchWorkerResult(
        batch_index=1,
        failed_posting_ids=["p-1", "p-2"],
        summary=BatchExecutionSummary(batch_index=1, posting_ids=["p-1", "p-2"], posting_count=2, status="failed", error="429", rate_limit_failures=1, estimated_input_tokens=600, llm_calls=1, started_at=0.0, finished_at=0.12),
    )
    wr1_recovered_dup = BatchWorkerResult(
        batch_index=1,
        extractions=[
            PostingExtraction(posting_id="p-1", skills=[ExtractedSkill(skill="Python", evidence_snippet="Python")]),
            PostingExtraction(posting_id="p-2", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]),
        ],
        analyzed_posting_ids=["p-1", "p-2"],
        summary=BatchExecutionSummary(batch_index=1, posting_ids=["p-1", "p-2"], posting_count=2, status="succeeded", analyzed_count=2, retries=1, rate_limit_failures=1, estimated_input_tokens=600, llm_calls=2, started_at=0.1, finished_at=0.2),
    )
    merged = merge_batch_worker_results(posts, [wr2, wr1_fail, wr0, wr1_recovered_dup], execution_mode="parallel_async_send")
    assert [s.batch_index for s in merged.batch_summaries] == [0, 1, 2]
    assert merged.analyzed_posting_ids == ["p-0", "p-1", "p-2", "p-3"]
    assert merged.failed_posting_ids == []
    assert merged.rate_limit_failures == 1

    # 2. Asynchronous batch worker classifies context-limit & rate-limit failures cleanly while keeping healthy batches
    async def run_mixed_failures() -> dict:
        from talent_scout.nodes.analyze import analyze_batch_worker

        s = Settings(batch_size=2, max_batch_input_tokens=12000)
        err_llm = _DelayedAsyncParityLLM(
            delay_seconds=0.0,
            fail_batch_errors={
                1: RuntimeError("HTTP 429 RESOURCE_EXHAUSTED quota exceeded"),
                2: RuntimeError("maximum context length exceeded: 413"),
            },
        )
        ok = await analyze_batch_worker(
            {"batch_index": 0, "worker_postings": [_make_posting("ok-0", "Python SQL")]},
            llm=err_llm,
            settings=s,
        )
        r_rate = await analyze_batch_worker(
            {"batch_index": 1, "worker_postings": [_make_posting("rate-1", "Python SQL")]},
            llm=err_llm,
            settings=s,
        )
        r_ctx = await analyze_batch_worker(
            {"batch_index": 2, "worker_postings": [_make_posting("ctx-2", "Python SQL")]},
            llm=err_llm,
            settings=s,
        )
        all_wr = ok["batch_worker_results"] + r_rate["batch_worker_results"] + r_ctx["batch_worker_results"]
        return {"merged": merge_batch_worker_results([_make_posting("ok-0", "Python SQL"), _make_posting("rate-1", "Python SQL"), _make_posting("ctx-2", "Python SQL")], all_wr, settings=s)}

    # run_coro_sync inside an already-running loop avoids nested loop crash!
    async def outer_loop_check() -> dict:
        return run_coro_sync(run_mixed_failures)

    out_mix = asyncio.run(outer_loop_check())
    m = out_mix["merged"]
    assert m.analyzed_posting_ids == ["ok-0"]
    assert set(m.failed_posting_ids) == {"rate-1", "ctx-2"}
    assert m.rate_limit_failures == 2  # 2 attempts
    assert m.context_limit_failures == 2  # 2 attempts

    # 3. Model async cleanup runs cleanly inside owning event loop twice in a row
    closed_loops: list[int] = []

    class _DummyCleanup:
        async def aclose(self) -> None:
            closed_loops.append(id(asyncio.get_running_loop()))

    class _DummyModel:
        def _ensure_client_cleanup(self):
            return _DummyCleanup()

    run_coro_sync(lambda: close_llm_async_clients(_DummyModel()))
    run_coro_sync(lambda: close_llm_async_clients(_DummyModel()))
    assert len(closed_loops) == 2


def test_streamlit_async_send_resume_live_loop_isolation_and_cli_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import json
    from unittest.mock import patch
    from talent_scout import cli
    from talent_scout.rendering import render_market_brief_markdown
    from talent_scout.ui_helpers import (
        MODE_LIVE_RESEARCH,
        MODE_OFFLINE_DEMO,
        compute_node_trace,
        ensure_session_state,
        execute_research_action,
        submit_clarification_action,
    )

    # 1. Streamlit controller runs parallel Send async workflow + ObservabilityLLMProxy.ainvoke + interrupt/resume
    sess: dict = {}
    ensure_session_state(sess, load_env_file=False)
    events: list[str] = []
    out_clear = execute_research_action(
        sess,
        mode=MODE_OFFLINE_DEMO,
        raw_request="Data Analyst in Bangalore",
        on_progress=events.append,
    )
    assert out_clear["batch_analysis"].execution_mode == "parallel_async_send"
    assert "analyze_batch_worker" in out_clear["executed_nodes"]
    assert any("LLM call: extracting batch" in ev for ev in events)
    trace = {r["node"]: r["status"] for r in compute_node_trace(out_clear["executed_nodes"], "completed")}
    assert trace["analyze_batches"] == "Executed"
    md = render_market_brief_markdown(out_clear["final_brief"])
    assert "parallel_async_send" in md

    # Same-thread interrupt + resume on async graph preserves checkpointer & store cleanly
    execute_research_action(sess, mode=MODE_OFFLINE_DEMO, raw_request="Engineer, Texas")
    assert sess["execution_status"] == "awaiting_clarification"
    resumed = submit_clarification_action(sess, answer="Mechanical Engineer, Austin only")
    assert sess["execution_status"] == "completed"
    assert resumed["batch_analysis"].execution_mode == "parallel_async_send"
    assert resumed["final_brief"].recommendations.suggested_job_title == "Mechanical Engineer"

    # 2. Live mode constructs fresh ChatGoogleGenerativeAI per async run and closes transports on owning loop
    created_models: list[object] = []

    class _TrackedAsyncModel(_DelayedAsyncParityLLM):
        def __init__(self) -> None:
            super().__init__(delay_seconds=0.0)
            self.closed_on_loop: int | None = None
            created_models.append(self)

        def _ensure_client_cleanup(self):
            model = self

            class _Cleanup:
                async def aclose(self) -> None:
                    model.closed_on_loop = id(asyncio.get_running_loop())

            return _Cleanup()

    monkeypatch.setattr("talent_scout.ui_helpers.build_chat_model", lambda _settings: _TrackedAsyncModel())
    live_sess: dict = {}
    ensure_session_state(live_sess, load_env_file=False)
    live_settings = Settings(
        gemini_api_key="test-gem-secret",
        adzuna_app_id="test-adz-id",
        adzuna_app_key="test-adz-key",
        min_relevant_postings=1,
        max_search_retries=0,
    )
    with patch("talent_scout.tools.adzuna.httpx.Client.get") as mock_get:
        import httpx

        mock_get.return_value = httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "live-async-1",
                        "title": "Data Engineer",
                        "company": {"display_name": "Acme"},
                        "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
                        "redirect_url": "https://jobs.example/live-async-1",
                        "created": "2026-12-10T10:00:00Z",
                        "description": "Python and SQL data engineer in Austin.",
                        "salary_is_predicted": "0",
                    }
                ],
            },
        )
        execute_research_action(
            live_sess,
            mode=MODE_LIVE_RESEARCH,
            raw_request="Data Engineer in Austin",
            confirm_live=True,
            settings=live_settings,
        )
        execute_research_action(
            live_sess,
            mode=MODE_LIVE_RESEARCH,
            raw_request="Data Engineer in Austin",
            confirm_live=True,
            settings=live_settings,
        )

    assert len(created_models) == 2
    assert created_models[0].closed_on_loop is not None
    assert created_models[1].closed_on_loop is not None
    assert created_models[0] is not created_models[1]

    # 3. CLI runs parallel async Send execution end-to-end
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(["--mode", "fixture", "--request", "Data Analyst, Bangalore", "--json"])
    assert rc == 0
    payload = json.loads(buf.getvalue().split("\n", 1)[1])
    assert payload["run_notes"]["batch_execution_mode"] == "parallel_async_send"
    assert payload["run_notes"]["batch_count"] >= 1
    assert payload["run_notes"]["report_generation_mode"] == "accepted_llm_draft"

    # 4. Live CLI constructs live LLM and closes async transports on owning loop
    cli_models: list[_TrackedAsyncModel] = []

    class _CliTrackedModel(_TrackedAsyncModel):
        def __init__(self) -> None:
            super().__init__()
            cli_models.append(self)

    monkeypatch.setattr("talent_scout.cli.build_chat_model", lambda _s: _CliTrackedModel())
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-secret")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-adz-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-adz-key")
    monkeypatch.setenv("MIN_RELEVANT_POSTINGS", "1")
    monkeypatch.setenv("MAX_SEARCH_RETRIES", "0")
    monkeypatch.setenv("JOBS_FALLBACK_ENABLED", "false")
    buf_live = io.StringIO()
    with patch("talent_scout.tools.adzuna.httpx.Client.get") as mock_get:
        import httpx

        mock_get.return_value = httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "live-cli-1",
                        "title": "Data Engineer",
                        "company": {"display_name": "Acme"},
                        "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
                        "redirect_url": "https://jobs.example/live-cli-1",
                        "created": "2026-12-10T10:00:00Z",
                        "description": "Python and SQL data engineer in Austin.",
                        "salary_is_predicted": "0",
                    }
                ],
            },
        )
        with redirect_stdout(buf_live):
            rc_live = cli.main(
                ["--mode", "live", "--approve-live", "--request", "Data Engineer in Austin", "--json"]
            )
    assert rc_live == 0
    assert len(cli_models) == 1
    assert cli_models[0].closed_on_loop is not None


@pytest.mark.parametrize("max_conc", [1, 2, 4])
def test_explicit_max_concurrency_and_strict_msgpack_parallel_send(
    monkeypatch: pytest.MonkeyPatch,
    max_conc: int,
) -> None:
    import httpx
    from talent_scout.config import Settings
    from talent_scout.graph import build_graph, create_checkpointer, create_store, run_coro_sync
    from talent_scout.tools.adzuna import AdzunaClient
    from talent_scout.tools.jsearch import JSearchClient

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    total_postings = 8
    results = [
        {
            "id": f"conc-{max_conc}-{i}",
            "title": "Data Engineer",
            "company": {"display_name": f"Co {i}"},
            "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
            "redirect_url": f"https://jobs.example/conc-{max_conc}-{i}",
            "created": "2026-12-10T10:00:00Z",
            "description": "Python, SQL, Spark ETL data engineering role in Austin, Texas.",
            "salary_is_predicted": "0",
        }
        for i in range(total_postings)
    ]

    def _http(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": total_postings, "results": results})

    s = Settings(
        target_postings=total_postings,
        min_relevant_postings=1,
        max_search_retries=0,
        max_http_requests_per_run=3,
        batch_size=1,
        max_batch_input_tokens=12000,
        max_analysis_concurrency=max_conc,
    )
    llm = _DelayedAsyncParityLLM(delay_seconds=0.04)
    graph = build_graph(
        settings=s,
        checkpointer=create_checkpointer(),
        store=create_store(),
        llm=llm,
        adzuna_client=AdzunaClient("id", "key", transport=httpx.MockTransport(_http)),
        jsearch_client=JSearchClient(api_key=None, transport=httpx.MockTransport(lambda _: httpx.Response(503))),
        parallel_batch_analysis=True,
    )
    out = run_coro_sync(
        lambda: graph.ainvoke(
            {"raw_request": "Data Engineer in Austin"},
            config={"configurable": {"thread_id": f"strict-{max_conc}", "user_id": "u1"}, "max_concurrency": max_conc},
        )
    )
    ba = out["batch_analysis"]
    assert llm.peak_extract == max_conc
    assert ba.max_observed_concurrency == max_conc
    assert ba.configured_max_concurrency == max_conc
    assert len(ba.analyzed_posting_ids) == total_postings


def test_review_fixes_stream_detail_tokens_typeerror_and_partial_tiebreak() -> None:
    import asyncio
    from talent_scout.nodes.analyze import _ainvoke_with_optional_usage, merge_batch_worker_results
    from talent_scout.rendering import render_market_brief_markdown
    from talent_scout.schemas import (
        BatchExecutionSummary,
        BatchWorkerResult,
        BriefRecommendations,
        BriefRunNotes,
        CompensationMetrics,
        DemandMetrics,
        ExtractedSkill,
        JobPosting,
        MarketBrief,
        PostingExtraction,
        SkillMetrics,
    )
    from talent_scout.ui_helpers import _format_node_detail
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    wr = BatchWorkerResult(
        batch_index=0,
        analyzed_posting_ids=["p1", "p2"],
        summary=BatchExecutionSummary(
            batch_index=0,
            posting_ids=["p1", "p2"],
            posting_count=2,
            status="succeeded",
            analyzed_count=2,
        ),
    )
    detail = _format_node_detail("analyze_batch_worker", {"batch_worker_results": [wr]})
    assert detail == "Batch 1 analyzed (2/2 posting(s))"

    # Internal TypeError inside ainvoke must NOT be swallowed as a missing config parameter
    calls = 0

    class _InternalTypeErrorModel:
        async def ainvoke(self, messages, *, config=None):
            nonlocal calls
            calls += 1
            raise TypeError("internal serializer error")

    with pytest.raises(TypeError, match="internal serializer error"):
        asyncio.run(_ainvoke_with_optional_usage(_InternalTypeErrorModel(), [], UsageMetadataCallbackHandler()))
    assert calls == 1

    # Partial tie-breaking prefers higher analyzed_count at equal status rank
    p1 = JobPosting(posting_id="p1", title="DE", country_code="us", description_snippet="Python SQL", redirect_url="https://x/1")
    p2 = JobPosting(posting_id="p2", title="DE", country_code="us", description_snippet="Python SQL", redirect_url="https://x/2")
    w_small = BatchWorkerResult(
        batch_index=0,
        extractions=[PostingExtraction(posting_id="p1", skills=[ExtractedSkill(skill="Python", evidence_snippet="Python")])],
        analyzed_posting_ids=["p1"],
        failed_posting_ids=["p2"],
        summary=BatchExecutionSummary(batch_index=0, posting_ids=["p1", "p2"], posting_count=2, status="partial", analyzed_count=1),
    )
    w_bigger = BatchWorkerResult(
        batch_index=0,
        extractions=[
            PostingExtraction(posting_id="p1", skills=[ExtractedSkill(skill="Python", evidence_snippet="Python")]),
            PostingExtraction(posting_id="p2", skills=[ExtractedSkill(skill="SQL", evidence_snippet="SQL")]),
        ],
        analyzed_posting_ids=["p1", "p2"],
        summary=BatchExecutionSummary(batch_index=0, posting_ids=["p1", "p2"], posting_count=2, status="partial", analyzed_count=2),
    )
    merged = merge_batch_worker_results([p1, p2], [w_bigger, w_small], execution_mode="parallel_async_send")
    assert merged.analyzed_posting_ids == ["p1", "p2"]

    # Markdown telemetry avoids literal None for missing actual token counts
    brief = MarketBrief(
        summary="Sample brief summary.",
        insights=[],
        demand_metrics=DemandMetrics(reference_utc="2026-12-10T00:00:00Z"),
        compensation_metrics=CompensationMetrics(target_currency="INR"),
        skill_metrics=SkillMetrics(),
        recommendations=BriefRecommendations(
            suggested_job_title="Data Analyst",
            salary_band="Unavailable",
            top_skills=["SQL"],
        ),
        hiring_outlook="Competitive",
        outlook_reason="Sample outlook rationale.",
        outlook_is_provisional=True,
        run_notes=BriefRunNotes(
            original_request="Data Analyst",
            batch_execution_mode="parallel_async_send",
            batch_count=1,
            actual_batch_input_tokens=None,
            actual_batch_output_tokens=None,
        ),
    )
    md = render_market_brief_markdown(brief)
    assert "actual_input_tokens=None" not in md
    assert "actual_output_tokens=None" not in md


def test_on_progress_runs_on_caller_thread_never_worker_thread() -> None:
    import threading
    from talent_scout.config import Settings
    from talent_scout.ui_helpers import MODE_OFFLINE_DEMO, ensure_session_state, execute_research_action

    caller_tid = threading.get_ident()
    seen_threads: list[tuple[str, int]] = []

    ss: dict = {}
    ensure_session_state(ss)
    settings = Settings(parallel_batch_analysis=True)

    execute_research_action(
        ss,
        raw_request="Senior Data Analyst in Bangalore",
        mode=MODE_OFFLINE_DEMO,
        settings=settings,
        on_progress=lambda label: seen_threads.append((label, threading.get_ident())),
    )

    assert ss["execution_status"] == "completed"
    assert len(seen_threads) >= 5
    off_thread = [(lbl, tid) for lbl, tid in seen_threads if tid != caller_tid]
    assert off_thread == [], f"Callbacks invoked on worker threads: {off_thread}"
