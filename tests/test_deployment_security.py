"""Phase 5 tests for deployment portability, Streamlit secrets, and hosted live-research gates."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic import SecretStr
import httpx
import pytest
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from talent_scout import config as config_mod
from talent_scout import ui_helpers as uh
from talent_scout.cli import main as cli_main
from talent_scout.config import (
    Settings,
    authorize_live_execution,
    load_settings,
    redact_secrets,
)
from talent_scout.graph import build_graph, create_checkpointer
from talent_scout.schemas import AdzunaSearchInput, HiringRequest, IntakeAssessment, SearchPlan
from talent_scout.tools.adzuna import AdzunaClient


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


def test_load_settings_reads_streamlit_secrets_and_redacts_access_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "HOSTED_DEPLOYMENT",
        "ALLOW_HOSTED_LIVE_RESEARCH",
        "LIVE_RESEARCH_ACCESS_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)

    fake_secrets = {
        "GEMINI_API_KEY": "gem_cloud_secret_123",
        "ADZUNA_APP_ID": "adz_cloud_id_456",
        "ADZUNA_APP_KEY": "adz_cloud_key_789",
        "HOSTED_DEPLOYMENT": True,
        "ALLOW_HOSTED_LIVE_RESEARCH": False,
        "LIVE_RESEARCH_ACCESS_TOKEN": "op_tok_secret_999",
    }

    class _FakeStreamlitModule:
        secrets = fake_secrets

    with patch.dict("sys.modules", {"streamlit": _FakeStreamlitModule()}):
        settings = load_settings(load_env_file=False, use_streamlit_secrets=True)

    assert settings.hosted_deployment is True
    assert settings.allow_hosted_live_research is False
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "gem_cloud_secret_123"
    assert settings.live_research_access_token is not None
    assert "op_tok_secret_999" in settings.secret_values()
    assert "op_tok_secret_999" not in redact_secrets(
        "auth failed for token op_tok_secret_999", settings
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

    # Enabled without LIVE_RESEARCH_ACCESS_TOKEN must still fail closed.
    hosted_no_tok = hosted_default.model_copy(
        update={"allow_hosted_live_research": True, "live_research_access_token": None}
    )
    ok_no_tok, err_no_tok = authorize_live_execution(hosted_no_tok, confirm_live=True)
    assert ok_no_tok is False
    assert err_no_tok is not None and "LIVE_RESEARCH_ACCESS_TOKEN" in err_no_tok

    # Enabled WITH token checks constant-time equality.
    hosted_locked = hosted_default.model_copy(
        update={
            "allow_hosted_live_research": True,
            "live_research_access_token": SecretStr("secret-pass-42"),
        }
    )
    ok_bad, _ = authorize_live_execution(hosted_locked, confirm_live=True, access_token="wrong")
    assert ok_bad is False
    ok_good, err_good = authorize_live_execution(
        hosted_locked, confirm_live=True, access_token="secret-pass-42"
    )
    assert ok_good is True and err_good is None

    # UI helper blocks direct calls in hosted mode, while Offline demo remains accessible.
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

    # CLI refuses live execution when hosted deployment locks live research OR when
    # LIVE_RESEARCH_ACCESS_TOKEN exists only in env and caller omits --live-token.
    buf = io.StringIO()
    with patch("talent_scout.cli.load_settings", return_value=hosted_default):
        with redirect_stdout(buf):
            rc = cli_main(["--mode", "live", "--approve-live", "--request", "Data Analyst in Bangalore"])
    assert rc != 0
    assert "disabled" in buf.getvalue().lower()

    buf_tok = io.StringIO()
    monkeypatch.setenv("LIVE_RESEARCH_ACCESS_TOKEN", "secret-pass-42")
    with patch("talent_scout.cli.load_settings", return_value=hosted_locked):
        with redirect_stdout(buf_tok):
            rc_no_tok = cli_main(["--mode", "live", "--approve-live", "--request", "Data Analyst in Bangalore"])
    assert rc_no_tok != 0
    assert "token" in buf_tok.getvalue().lower()

    # build_graph refuses live authorization without matching token AND blocks early
    # at intake_and_assess without invoking Gemini, even if is_synthetic_fixture=True is forged in state.
    with pytest.raises(PermissionError):
        build_graph(
            settings=hosted_locked,
            checkpointer=create_checkpointer(),
            allow_live_execution=True,
            live_access_token="wrong-token",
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


def test_hosted_streamlit_app_keeps_offline_open_and_gates_live_research() -> None:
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

    # Hosted live research unlocked explicitly only with valid operator token + checkbox
    hosted_locked = Settings(
        hosted_deployment=True,
        allow_hosted_live_research=True,
        live_research_access_token=SecretStr("op-token-77"),
        gemini_api_key=SecretStr("gem_secret_hosted2"),
        adzuna_app_id=SecretStr("adz_id_hosted2"),
        adzuna_app_key=SecretStr("adz_key_hosted2"),
    )
    with patch("talent_scout.ui_helpers.load_settings", return_value=hosted_locked):
        at2 = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=20,
        ).run()
        at2.sidebar.radio(key="mode_radio").set_value(uh.MODE_LIVE_RESEARCH).run()
        assert at2.chat_input(key="chat_composer").disabled is True
        nonce0 = int(at2.session_state["live_approval_nonce"])
        at2.checkbox(key=f"live_confirm_{nonce0}").check().run()
        # Checkbox alone without operator token keeps composer disabled!
        assert at2.chat_input(key="chat_composer").disabled is True
        at2.text_input(key="live_access_token_in").input("op-token-77").run()
        assert at2.chat_input(key="chat_composer").disabled is False
        rendered_locked = "\n".join(m.value for m in at2.main.markdown)
        assert "op-token-77" not in rendered_locked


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
