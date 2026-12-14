"""Phase 5 tests for deployment portability, Streamlit secrets, and hosted live-research gates."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from talent_scout import config as config_mod
from talent_scout import ui_helpers as uh
from talent_scout.cli import main as cli_main
from talent_scout.config import (
    Settings,
    SharedLiveUsageTracker,
    authorize_live_execution,
    load_settings,
    redact_secrets,
    reset_shared_live_usage_tracker,
)
from talent_scout.graph import build_graph, create_checkpointer
from talent_scout.schemas import (
    AdzunaSearchInput,
    BriefDraft,
    BriefRecommendations,
    HiringRequest,
    IntakeAssessment,
    SearchPlan,
)
from talent_scout.tools.adzuna import AdzunaClient


@pytest.fixture(autouse=True)
def _reset_shared_live_tracker() -> Any:
    reset_shared_live_usage_tracker()
    yield
    reset_shared_live_usage_tracker()


def test_portable_samples_and_env_resolution_without_editable_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate non-editable site-packages install where __file__ parents[2] lacks repo root files.
    fake_site_pkg = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    fake_site_pkg.mkdir(parents=True)
    repo_root = Path(__file__).resolve().parents[1]

    monkeypatch.chdir(repo_root)
    with patch.object(uh, "_REPO_ROOT", fake_site_pkg):
        resolved = uh.resolve_samples_root()
        assert resolved == repo_root / "samples"
        samples = uh.load_saved_samples()
        assert set(samples.keys()) == {"clear_request", "ambiguous_request"}

    # Simulate running from a subdirectory under a project workspace containing .env
    proj = tmp_path / "proj"
    sub = proj / "subdir"
    sub.mkdir(parents=True)
    (proj / ".env").write_text("GEMINI_MODEL=gemini-3.5-flash-lite\n", encoding="utf-8")
    (proj / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.chdir(sub)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    with patch.object(config_mod, "_REPO_ROOT", fake_site_pkg):
        env_file = config_mod.resolve_env_path()
        assert env_file == proj / ".env"


def test_load_settings_reads_streamlit_secrets_and_server_cap_without_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "HOSTED_DEPLOYMENT",
        "ALLOW_HOSTED_LIVE_RESEARCH",
        "SERVER_LIVE_CAP_ENABLED",
        "SERVER_LIVE_MAX_RUNS",
        "SERVER_LIVE_MAX_HTTP_REQUESTS",
        "SERVER_LIVE_WINDOW_HOURS",
    ):
        monkeypatch.delenv(key, raising=False)

    fake_secrets = {
        "GEMINI_API_KEY": "gem_cloud_secret_123",
        "ADZUNA_APP_ID": "adz_cloud_id_456",
        "ADZUNA_APP_KEY": "adz_cloud_key_789",
        "HOSTED_DEPLOYMENT": True,
        "ALLOW_HOSTED_LIVE_RESEARCH": False,
        "SERVER_LIVE_MAX_RUNS": 7,
        "SERVER_LIVE_MAX_HTTP_REQUESTS": 21,
        "SERVER_LIVE_WINDOW_HOURS": 12,
    }

    class _FakeStreamlitModule:
        secrets = fake_secrets

    with patch.dict("sys.modules", {"streamlit": _FakeStreamlitModule()}):
        settings = load_settings(load_env_file=False, use_streamlit_secrets=True)

    assert settings.hosted_deployment is True
    assert settings.allow_hosted_live_research is False
    assert settings.is_hosted_live_enabled() is False
    assert settings.is_shared_live_cap_enabled() is True
    assert settings.server_live_max_runs == 7
    assert settings.server_live_max_http_requests == 21
    assert settings.server_live_window_hours == 12
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "gem_cloud_secret_123"
    assert not hasattr(settings, "live_research_access_token")
    assert "gem_cloud_secret_123" not in redact_secrets(
        "auth failed for key gem_cloud_secret_123", settings
    )

    # Nested [secrets] table + hosted env detection + broken secrets exception fallback
    class _NestedSecrets(dict):
        pass

    class _NestedStreamlit:
        secrets = {
            "secrets": _NestedSecrets(
                {
                    "GEMINI_API_KEY": "nested_gem_key",
                    "ALLOW_HOSTED_LIVE_RESEARCH": "true",
                }
            )
        }

    monkeypatch.setenv("STREAMLIT_SHARING_MODE", "1")
    with patch.dict("sys.modules", {"streamlit": _NestedStreamlit()}):
        nested_settings = load_settings(load_env_file=False, use_streamlit_secrets=True)
    assert nested_settings.hosted_deployment is True
    assert nested_settings.allow_hosted_live_research is True
    assert nested_settings.is_hosted_live_enabled() is True
    assert nested_settings.gemini_api_key is not None
    assert nested_settings.gemini_api_key.get_secret_value() == "nested_gem_key"
    monkeypatch.delenv("STREAMLIT_SHARING_MODE", raising=False)

    class _MissingSecrets:
        @property
        def secrets(self) -> Any:
            raise FileNotFoundError("No secrets.toml")

    with patch.dict("sys.modules", {"streamlit": _MissingSecrets()}):
        fallback_settings = load_settings(load_env_file=False, use_streamlit_secrets=True)
    assert fallback_settings.hosted_deployment is False


def test_authorize_live_execution_and_backend_boundary_lock_hosted_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hosted_default = Settings(
        hosted_deployment=True,
        allow_hosted_live_research=False,
        gemini_api_key="gem_secret",
        adzuna_app_id="adz_id",
        adzuna_app_key="adz_key",
    )
    ok, err = authorize_live_execution(hosted_default, confirm_live=True)
    assert ok is False
    assert err is not None and "disabled" in err.lower()

    # Enabled public hosted research succeeds with explicit confirmation + server creds, NO access token needed.
    hosted_public = hosted_default.model_copy(update={"allow_hosted_live_research": True})
    ok_unconfirmed, err_unconfirmed = authorize_live_execution(hosted_public, confirm_live=False)
    assert ok_unconfirmed is False
    assert err_unconfirmed is not None and "approve" in err_unconfirmed.lower()

    ok_pub, err_pub = authorize_live_execution(hosted_public, confirm_live=True)
    assert ok_pub is True and err_pub is None

    # UI helper blocks direct calls in hosted mode when ALLOW_HOSTED_LIVE_RESEARCH=false.
    sess: dict[str, Any] = {}
    uh.ensure_session_state(sess, load_env_file=False)
    called = False

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Graph must not execute when hosted live research is locked.")

    uh.execute_research_action(
        sess,
        mode=uh.MODE_LIVE_RESEARCH,
        raw_request="Data Analyst, Bangalore",
        confirm_live=True,
        graph_factory=_forbid,
        settings=hosted_default,
    )
    assert called is False
    assert sess["execution_status"] == "blocked"

    # Forged resume states in hosted mode also fail closed for clarify & plan approval.
    sess["active_mode"] = uh.MODE_LIVE_RESEARCH
    sess["settings_snapshot"] = hosted_default
    uh.submit_clarification_action(
        sess,
        answer="Mechanical Engineer, Austin",
        graph_factory=_forbid,
        settings=hosted_default,
    )
    assert called is False
    assert sess["execution_status"] == "blocked"
    uh.submit_plan_approval_action(
        sess,
        decision="approve",
        graph_factory=_forbid,
        settings=hosted_default,
    )
    assert called is False
    assert sess["execution_status"] == "blocked"

    # CLI refuses live execution when hosted deployment locks live research.
    buf = io.StringIO()
    with patch("talent_scout.cli.load_settings", return_value=hosted_default):
        with redirect_stdout(buf):
            rc = cli_main(["--mode", "live", "--approve-live", "--request", "Data Analyst in Bangalore"])
    assert rc != 0
    assert "disabled" in buf.getvalue().lower()

    # build_graph refuses live authorization when ALLOW_HOSTED_LIVE_RESEARCH=false AND blocks early
    # at intake_and_assess without invoking Gemini, even if is_synthetic_fixture=True is forged in state.
    with pytest.raises(PermissionError):
        build_graph(
            settings=hosted_default,
            checkpointer=create_checkpointer(),
            allow_live_execution=True,
        )

    http_calls = 0

    def _forbid_http(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={"count": 0, "results": []})

    class _ForbidAllLLM:
        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            raise AssertionError(f"Hosted guard must halt before calling LLM ({schema}).")

        def bind_tools(self, tools: list[Any], **_: Any) -> RunnableLambda:
            raise AssertionError("Hosted guard must halt before calling bind_tools.")

    graph = build_graph(
        settings=hosted_default,
        checkpointer=create_checkpointer(),
        llm=_ForbidAllLLM(),
        adzuna_client=AdzunaClient("id", "key", transport=httpx.MockTransport(_forbid_http)),
        stop_after_retrieval=True,
    )
    for forged_flag in (False, True):
        out = graph.invoke(
            {"raw_request": "Data Analyst in Bangalore", "is_synthetic_fixture": forged_flag},
            config={"configurable": {"thread_id": f"direct-hosted-guard-{forged_flag}"}},
        )
        assert http_calls == 0
        assert out["retrieval_result"].status == "provider_error"
        assert "disabled" in (out["retrieval_result"].errors[0]).lower()
        assert out["executed_nodes"] == ["intake_and_assess"]


def test_shared_server_wide_usage_cap_enforced_across_sessions_resumes_and_concurrency() -> None:
    now_holder = [1000.0]
    tracker = SharedLiveUsageTracker(clock=lambda: now_holder[0])
    settings = Settings(
        hosted_deployment=True,
        allow_hosted_live_research=True,
        server_live_cap_enabled=False,  # Hosted deployments always enforce shared cap.
        server_live_max_runs=2,
        server_live_max_http_requests=2,
        server_live_window_hours=24,
        max_http_requests_per_run=3,
        max_search_retries=2,
        min_relevant_postings=30,
        gemini_api_key="gem_secret",
        adzuna_app_id="adz_id",
        adzuna_app_key="adz_key",
    )
    assert settings.is_shared_live_cap_enabled() is True

    # Thread-safe concurrent run acquisition allows strictly <= server_live_max_runs.
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(
                lambda i: tracker.acquire_run_slot(settings, thread_id=f"race-{i}"),
                range(8),
            )
        )
    allowed_count = sum(1 for ok, _, _ in results if ok)
    assert allowed_count == 2
    snap = tracker.snapshot(settings)
    assert snap.runs_used == 2
    assert snap.runs_remaining == 0

    # Thread-safe concurrent outbound HTTP consumption allows strictly <= server_live_max_http_requests.
    def _try_http(_: int) -> bool:
        try:
            tracker.consume_http_request(settings)
            return True
        except config_mod.ServerUsageLimitError:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        http_results = list(pool.map(_try_http, range(8)))
    assert sum(1 for ok in http_results if ok) == 2
    assert tracker.snapshot(settings).http_requests_used == 2

    # Rolling window expires old entries cleanly.
    now_holder[0] += (24 * 3600) + 1.0
    snap_after_expiry = tracker.snapshot(settings)
    assert snap_after_expiry.runs_used == 0
    assert snap_after_expiry.runs_remaining == 2
    assert snap_after_expiry.http_requests_used == 0
    assert snap_after_expiry.http_requests_remaining == 2

    # End-to-end across two separate sessions: Session 1 pauses on clarification, Session 2 consumes
    # the 2nd run slot + remaining HTTP cap, Session 3 is blocked without calling Gemini/Adzuna,
    # while Session 1 STILL completes its paused thread via Command(resume=...).
    http_calls = 0

    class _DualSessionLLM:
        def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
            if schema is IntakeAssessment:
                def _assess(msgs: Any) -> IntakeAssessment:
                    txt = str(getattr(msgs[-1], "content", msgs[-1]))
                    if "Clarification history:" in txt and "Mechanical Engineer" in txt:
                        return IntakeAssessment(
                            is_clear=True,
                            parsed_request=HiringRequest(
                                role="Mechanical Engineer",
                                discipline="mechanical",
                                location="Austin, Texas",
                                country_code="us",
                            ),
                        )
                    if "Engineer, Texas" in txt:
                        return IntakeAssessment(
                            is_clear=False,
                            parsed_request=HiringRequest(
                                role="Engineer",
                                location="Texas",
                                country_code="us",
                            ),
                            clarification_questions=[
                                "Which engineering discipline?",
                                "Austin or all of Texas?",
                            ],
                        )
                    return IntakeAssessment(
                        is_clear=True,
                        parsed_request=HiringRequest(
                            role="Data Analyst",
                            discipline="data",
                            location="Bangalore",
                            country_code="in",
                        ),
                    )

                return RunnableLambda(_assess)
            if schema is SearchPlan:
                def _plan(msgs: Any) -> SearchPlan:
                    txt = str(getattr(msgs[-1], "content", msgs[-1]))
                    if "Austin" in txt:
                        return SearchPlan(
                            primary_role="Mechanical Engineer",
                            title_variants=["Mechanical Engineer"],
                            country_code="us",
                            location="Austin, Texas",
                            max_days_old=30,
                            target_postings=50,
                        )
                    return SearchPlan(
                        primary_role="Data Analyst",
                        title_variants=["Data Analyst", "Senior Data Analyst"],
                        country_code="in",
                        location="Bangalore",
                        max_days_old=30,
                        target_postings=50,
                    )

                return RunnableLambda(_plan)
            if schema is BriefDraft:
                return RunnableLambda(
                    lambda _: BriefDraft(
                        summary="Summary grounded in sample.",
                        insights=[],
                        recommendations=BriefRecommendations(
                            suggested_job_title="Role",
                            salary_band="Insufficient disclosed salary data",
                            top_skills=[],
                        ),
                        hiring_outlook="Provisional / Moderate",
                        outlook_reason="Small sample.",
                    )
                )
            from talent_scout.schemas import BatchExtractionResult

            return RunnableLambda(lambda _: BatchExtractionResult(extractions=[]))

        def bind_tools(self, tools: list[Any], **_: Any) -> RunnableLambda:
            def _pick(msgs: Any) -> Any:
                from langchain_core.messages import AIMessage

                txt = str(getattr(msgs[-1], "content", msgs[-1]))
                if "Austin" in txt:
                    args = {
                        "what": "Mechanical Engineer",
                        "where": "Austin, Texas",
                        "country_code": "us",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    }
                else:
                    # Vary query on broadening round to exercise the shared server-wide HTTP cap.
                    broadened = "Already attempted query keys: ['adzuna|" in txt
                    args = {
                        "what": "Senior Data Analyst" if broadened else "Data Analyst",
                        "where": "Bangalore",
                        "country_code": "in",
                        "page": 1,
                        "results_per_page": 50,
                        "max_days_old": 30,
                    }
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "tc_shared_1", "name": "search_jobs", "args": args}],
                )

            return RunnableLambda(_pick)

    def _mock_http(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if "/in/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "results": [
                        {
                            "id": f"in-{http_calls}",
                            "title": "Data Analyst",
                            "company": {"display_name": "Acme India"},
                            "location": {"display_name": "Bangalore", "area": ["India", "Karnataka", "Bangalore"]},
                            "redirect_url": "https://jobs.example/in-1",
                            "created": "2026-12-10T10:00:00Z",
                            "description": "SQL and Python analyst in Bangalore.",
                            "salary_is_predicted": "0",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": f"us-{http_calls}",
                        "title": "Mechanical Engineer",
                        "company": {"display_name": "Acme US"},
                        "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
                        "redirect_url": "https://jobs.example/us-1",
                        "created": "2026-12-10T10:00:00Z",
                        "description": "CAD and FEA mechanical engineer in Austin.",
                        "salary_is_predicted": "0",
                    }
                ],
            },
        )

    adzuna_shared = AdzunaClient("adz_id", "adz_key", transport=httpx.MockTransport(_mock_http))
    checkpointer = create_checkpointer()
    graph = build_graph(
        settings=settings,
        checkpointer=checkpointer,
        llm=_DualSessionLLM(),
        adzuna_client=adzuna_shared,
        allow_live_execution=True,
        usage_tracker=tracker,
        stop_after_retrieval=True,
    )

    # Run 1 (Session A): ambiguous request pauses at human_clarify (reserves 1/2 run slots).
    from langgraph.types import Command

    r1 = graph.invoke(
        {"raw_request": "Engineer, Texas"},
        config={"configurable": {"thread_id": "sess-a"}},
    )
    assert "__interrupt__" in r1
    assert tracker.snapshot(settings).runs_used == 1

    # Run 2 (Session B): consumes slot 2/2 and both shared HTTP requests (2/2) despite per-run cap=3 & retries=2!
    r2 = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "sess-b"}},
    )
    assert http_calls == 2
    assert tracker.snapshot(settings).runs_used == 2
    assert tracker.snapshot(settings).http_requests_used == 2
    assert r2["retrieval_result"].stop_reason == "server_usage_cap_exhausted"

    # Run 3 (Session C): blocked immediately at intake_and_assess before calling LLM or Adzuna!
    r3 = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "sess-c"}},
    )
    assert http_calls == 2
    assert r3["retrieval_result"].status == "provider_error"
    assert r3["retrieval_result"].stop_reason == "server_usage_cap_exhausted"

    # Session A resumes cleanly on its already-admitted thread without consuming a 3rd run slot or overflowing HTTP!
    r1_resumed = graph.invoke(
        Command(resume="Mechanical Engineer, Austin"),
        config={"configurable": {"thread_id": "sess-a"}},
    )
    assert http_calls == 2  # Server HTTP cap prevented any extra HTTP call!
    assert tracker.snapshot(settings).runs_used == 2
    assert r1_resumed["retrieval_result"].stop_reason == "server_usage_cap_exhausted"


def test_hosted_streamlit_app_keeps_offline_open_and_allows_public_live_with_shared_cap() -> None:
    hosted_default = Settings(
        hosted_deployment=True,
        allow_hosted_live_research=False,
        gemini_api_key="gem_secret_hosted",
        adzuna_app_id="adz_id_hosted",
        adzuna_app_key="adz_key_hosted",
    )
    with patch("talent_scout.ui_helpers.load_settings", return_value=hosted_default):
        at = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=20,
        ).run()
        assert not at.exception
        # Anonymous visitors start in Offline demo cleanly and can execute synthetic demos.
        at.button(key="example_clear_btn").click().run()
        assert not at.exception
        assert at.session_state["latest_brief"] is not None

        # Switching to Live research shows disabled notice and locks controls without leaking keys.
        at.sidebar.radio(key="mode_radio").set_value(uh.MODE_LIVE_RESEARCH).run()
        assert not at.exception
        assert at.chat_input(key="chat_composer").disabled is True
        assert at.button(key="example_clear_btn").disabled is True
        rendered = "\n".join(el.value for el in at.main.info)
        assert "disabled" in rendered.lower()
        full_dump = "\n".join(
            [*(m.value for m in at.main.markdown), *(c.value for c in at.sidebar.caption)]
        )
        assert "gem_secret_hosted" not in full_dump
        assert "adz_key_hosted" not in full_dump

    # Hosted public live research enabled when ALLOW_HOSTED_LIVE_RESEARCH=true: NO access-token input!
    hosted_public = Settings(
        hosted_deployment=True,
        allow_hosted_live_research=True,
        server_live_max_runs=1,
        server_live_max_http_requests=3,
        gemini_api_key=SecretStr("gem_secret_hosted2"),
        adzuna_app_id=SecretStr("adz_id_hosted2"),
        adzuna_app_key=SecretStr("adz_key_hosted2"),
    )
    with patch("talent_scout.ui_helpers.load_settings", return_value=hosted_public):
        at2 = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=20,
        ).run()
        at2.sidebar.radio(key="mode_radio").set_value(uh.MODE_LIVE_RESEARCH).run()
        assert not at2.exception
        # No operator token text input exists in UI.
        assert not [ti for ti in at2.text_input if ti.key == "live_access_token_in"]
        # Explicit confirmation checkbox is still required before sending.
        assert at2.chat_input(key="chat_composer").disabled is True
        nonce0 = int(at2.session_state["live_approval_nonce"])
        at2.checkbox(key=f"live_confirm_{nonce0}").check().run()
        assert at2.chat_input(key="chat_composer").disabled is False
        caption_txt = "\n".join(c.value for c in at2.main.caption)
        assert "1" in caption_txt and "quota" in caption_txt.lower()

        # Simulate another visitor consuming the shared server-wide run cap.
        from talent_scout.config import get_shared_live_usage_tracker

        get_shared_live_usage_tracker().acquire_run_slot(hosted_public, thread_id="other-visitor-1")
        at2_blocked = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=20,
        ).run()
        at2_blocked.sidebar.radio(key="mode_radio").set_value(uh.MODE_LIVE_RESEARCH).run()
        assert at2_blocked.chat_input(key="chat_composer").disabled is True
        assert any("limit" in w.value.lower() for w in at2_blocked.main.warning)
        # Offline demo remains completely open even when live server cap is exhausted.
        at2_blocked.sidebar.radio(key="mode_radio").set_value(uh.MODE_OFFLINE_DEMO).run()
        assert at2_blocked.chat_input(key="chat_composer").disabled is False


def test_public_submission_script_excludes_private_and_secret_artifacts(tmp_path: Path) -> None:
    import importlib.util
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "prepare_public_submission.py"
    spec = importlib.util.spec_from_file_location("prepare_public_submission", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "public_export"
    exported = mod.export_public_tree(source_root=repo_root, target_root=out_dir)
    assert exported["file_count"] > 20
    assert (out_dir / "app.py").exists()
    assert (out_dir / "pyproject.toml").exists()
    assert (out_dir / "uv.lock").exists()
    assert (out_dir / "samples" / "clear_request" / "brief.json").exists()
    assert (out_dir / "samples" / "ambiguous_request" / "brief.json").exists()
    assert not (out_dir / ".env").exists()
    assert not (out_dir / ".streamlit" / "secrets.toml").exists()
    assert not (out_dir / "docs" / "INTERVIEW_PREP.md").exists()
    assert not (out_dir / "docs" / "superpowers").exists()

    findings = mod.audit_public_directory(out_dir)
    assert findings == []

    # Negative audit checks: planted personal paths, API keys, and unprefixed secrets.toml fail.
    bad_dir = tmp_path / "bad_export"
    mod.export_public_tree(source_root=repo_root, target_root=bad_dir)
    leaked_path = "C:" + "\\Users\\" + "alice\\secret.txt"
    leaked_key = "AIza" + "SyDummyRealKeyPattern1234567890"
    (bad_dir / "leak.txt").write_text(f"{leaked_path} {leaked_key}", encoding="utf-8")
    (bad_dir / "secrets.toml").write_text('GEMINI_API_KEY = "x"\n', encoding="utf-8")
    bad_findings = mod.audit_public_directory(bad_dir)
    assert any("Local machine" in msg for msg in bad_findings)
    assert any("API key" in msg for msg in bad_findings)
    assert any("secrets.toml" in msg for msg in bad_findings)

    # Verify standalone single-commit Git repository materialization succeeds cleanly.
    repo_out = tmp_path / "public_repo"
    tracked = mod.materialize_clean_repo(source_root=repo_root, target_dir=repo_out)
    assert "app.py" in tracked
    assert "docs/INTERVIEW_PREP.md" not in tracked
    cnt = subprocess.check_output(
        ["git", "rev-list", "--count", "HEAD"], cwd=str(repo_out), text=True
    ).strip()
    assert cnt == "1"
