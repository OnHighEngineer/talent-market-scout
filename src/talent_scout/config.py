"""Application configuration, portable secrets lookup, hosted gating, and redaction."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, model_validator

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SECRET_QUERY_RE = re.compile(r"(app_id|app_key|api_key|x-api-key|key)=([^&\s]+)", re.IGNORECASE)


def _clean_secret(value: str | None) -> SecretStr | None:
    if not value:
        return None
    trimmed = str(value).strip()
    if not trimmed or trimmed.startswith("your_"):
        return None
    return SecretStr(trimmed)


def is_hosted_environment() -> bool:
    """Detect common hosted deployment runtimes without assuming Windows or local paths."""
    for env_key in ("STREAMLIT_SHARING_MODE", "IS_STREAMLIT_CLOUD", "STREAMLIT_CLOUD"):
        val = (os.getenv(env_key) or "").strip()
        if val and val.lower() not in {"0", "false", "no", "off"}:
            return True
    try:
        return Path("/mount/src").is_dir()
    except OSError:
        return False


def resolve_env_path(env_path: Path | None = None) -> Path | None:
    """Locate .env portably across editable checkouts and non-editable site-packages installs."""
    if env_path is not None:
        return env_path if env_path.is_file() else None

    cwd = Path.cwd()
    candidates: list[Path] = [cwd]
    for parent in cwd.parents:
        candidates.append(parent)
        if (parent / "pyproject.toml").is_file() or (parent / ".git").exists():
            break
    if _REPO_ROOT not in candidates:
        candidates.append(_REPO_ROOT)

    for directory in candidates:
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def _read_streamlit_secret(name: str) -> str | None:
    """Read an optional key from st.secrets when Streamlit is active without leaking or failing."""
    st_mod = sys.modules.get("streamlit")
    if st_mod is None:
        return None
    try:
        secrets = getattr(st_mod, "secrets", None)
        if secrets is None:
            return None
        val: Any = None
        if name in secrets:
            val = secrets[name]
        elif "secrets" in secrets:
            nested = secrets["secrets"]
            if isinstance(nested, Mapping) and name in nested:
                val = nested[name]
        if val is None:
            return None
        if isinstance(val, bool):
            return "true" if val else "false"
        return str(val)
    except Exception:
        return None


def _setting_raw(name: str, *, use_streamlit_secrets: bool) -> str | None:
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip():
        return env_val
    if use_streamlit_secrets:
        secret_val = _read_streamlit_secret(name)
        if secret_val is not None and secret_val.strip():
            return secret_val
    return None


def _int_setting(name: str, default: int, *, use_streamlit_secrets: bool) -> int:
    raw = _setting_raw(name, use_streamlit_secrets=use_streamlit_secrets)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _bool_setting(name: str, default: bool, *, use_streamlit_secrets: bool) -> bool:
    raw = _setting_raw(name, use_streamlit_secrets=use_streamlit_secrets)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    return default


def _opt_float_setting(name: str, *, use_streamlit_secrets: bool) -> float | None:
    raw = _setting_raw(name, use_streamlit_secrets=use_streamlit_secrets)
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


class Settings(BaseModel):
    """Runtime settings for Gemini, Adzuna, optional JSearch fallback, and hosted access gates."""

    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_timeout_seconds: int = Field(default=60, ge=1)
    gemini_max_retries: int = Field(default=1, ge=0)
    gemini_thinking_level: str | None = None
    gemini_temperature: float | None = None

    adzuna_app_id: SecretStr | None = None
    adzuna_app_key: SecretStr | None = None

    jsearch_api_key: SecretStr | None = None
    primary_jobs_provider: Literal["adzuna", "jsearch"] = "adzuna"
    fallback_jobs_provider: Literal["jsearch", "adzuna", "none"] = "jsearch"
    jobs_fallback_enabled: bool = True
    adzuna_max_http_requests_per_run: int = Field(default=3, ge=0)
    jsearch_max_http_requests_per_run: int = Field(default=1, ge=0)
    jsearch_max_credits_per_run: int = Field(default=5, ge=0)

    target_postings: int = Field(default=50, ge=1)
    min_relevant_postings: int = Field(default=30, ge=1)
    max_search_retries: int = Field(default=2, ge=0)
    max_tool_calls_per_round: int = Field(default=1, ge=1)
    max_pages_per_tool_call: int = Field(default=1, ge=1)
    max_http_requests_per_run: int = Field(default=3, ge=1)
    max_http_attempts: int = Field(default=2, ge=1)
    batch_size: int = Field(default=25, ge=1)
    max_batch_input_tokens: int = Field(default=12000, ge=500)
    max_analysis_concurrency: int = Field(default=2, ge=1, le=8)
    parallel_batch_analysis: bool = True
    require_plan_approval: bool = False
    max_clarification_rounds: int = Field(default=2, ge=0)

    hosted_deployment: bool = False
    allow_hosted_live_research: bool = False
    server_live_cap_enabled: bool = False
    server_live_max_runs: int = Field(default=5, ge=1)
    server_live_max_http_requests: int = Field(default=15, ge=1)
    server_live_window_hours: int = Field(default=24, ge=0)

    @model_validator(mode="after")
    def _validate_provider_pairing(self) -> "Settings":
        if self.primary_jobs_provider != "adzuna":
            raise ValueError(
                "Only primary_jobs_provider='adzuna' is supported in the current architecture."
            )
        if self.fallback_jobs_provider not in {"jsearch", "none"}:
            raise ValueError(
                "Only fallback_jobs_provider='jsearch' or 'none' is supported with primary_jobs_provider='adzuna'."
            )
        return self

    def is_jsearch_fallback_ready(self) -> bool:
        """True when JSearch fallback is enabled, configured with credentials, and budgeted."""
        return (
            self.jobs_fallback_enabled
            and self.fallback_jobs_provider == "jsearch"
            and self.jsearch_api_key is not None
            and self.jsearch_max_http_requests_per_run > 0
            and self.jsearch_max_credits_per_run > 0
        )

    def is_hosted_live_enabled(self) -> bool:
        """True when deployment permits live research (local always allowed; hosted requires ALLOW_HOSTED_LIVE_RESEARCH)."""
        if not self.hosted_deployment:
            return True
        return self.allow_hosted_live_research

    def is_shared_live_cap_enabled(self) -> bool:
        """True when shared server-wide live limits apply (always enforced in hosted mode)."""
        return bool(self.hosted_deployment or self.server_live_cap_enabled)

    def secret_values(self) -> list[str]:
        """Return non-empty raw secret strings for redaction only."""
        values: list[str] = []
        for field in (
            self.gemini_api_key,
            self.adzuna_app_id,
            self.adzuna_app_key,
            self.jsearch_api_key,
        ):
            if field is not None:
                val = (
                    field.get_secret_value()
                    if isinstance(field, SecretStr)
                    else str(field)
                )
                if val:
                    values.append(val)
        return values


class ServerUsageLimitError(RuntimeError):
    """Raised when the shared server-wide live research quota is exhausted."""


@dataclass(frozen=True)
class ServerUsageSnapshot:
    """Thread-safe snapshot of shared server-wide live usage within the active window."""

    runs_used: int
    runs_limit: int
    runs_remaining: int
    http_requests_used: int
    http_requests_limit: int
    http_requests_remaining: int
    window_hours: int

    @property
    def runs_exhausted(self) -> bool:
        return self.runs_remaining <= 0

    @property
    def http_exhausted(self) -> bool:
        return self.http_requests_remaining <= 0


class SharedLiveUsageTracker:
    """Thread-safe in-process quota tracker shared across all server sessions."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._run_events: dict[str, float] = {}
        self._http_timestamps: deque[float] = deque()

    def _prune_locked(self, now: float, window_hours: int) -> None:
        if window_hours <= 0:
            return
        cutoff = now - (float(window_hours) * 3600.0)
        expired_threads = [tid for tid, ts in self._run_events.items() if ts < cutoff]
        for tid in expired_threads:
            del self._run_events[tid]
        while self._http_timestamps and self._http_timestamps[0] < cutoff:
            self._http_timestamps.popleft()

    def _snapshot_locked(self, settings: Settings) -> ServerUsageSnapshot:
        runs_used = len(self._run_events)
        http_used = len(self._http_timestamps)
        runs_limit = int(settings.server_live_max_runs)
        http_limit = int(settings.server_live_max_http_requests)
        return ServerUsageSnapshot(
            runs_used=runs_used,
            runs_limit=runs_limit,
            runs_remaining=max(0, runs_limit - runs_used),
            http_requests_used=http_used,
            http_requests_limit=http_limit,
            http_requests_remaining=max(0, http_limit - http_used),
            window_hours=int(settings.server_live_window_hours),
        )

    def _cap_error_for_snapshot(self, snap: ServerUsageSnapshot) -> str | None:
        if snap.runs_exhausted:
            return (
                f"Shared server-wide live research limit reached ({snap.runs_used}/{snap.runs_limit} runs). "
                "Use Offline demo or Saved reports."
            )
        if snap.http_exhausted:
            return (
                f"Shared server-wide outbound jobs API limit reached "
                f"({snap.http_requests_used}/{snap.http_requests_limit} HTTP requests). "
                "Use Offline demo or Saved reports."
            )
        return None

    def snapshot(self, settings: Settings) -> ServerUsageSnapshot:
        now = float(self._clock())
        with self._lock:
            self._prune_locked(now, settings.server_live_window_hours)
            return self._snapshot_locked(settings)

    def can_start_or_resume_run(
        self,
        settings: Settings,
        *,
        thread_id: str | None = None,
    ) -> tuple[bool, str | None, ServerUsageSnapshot]:
        """Non-mutating pre-flight check allowing already-admitted active threads to resume."""
        now = float(self._clock())
        clean_tid = (thread_id or "").strip()
        with self._lock:
            self._prune_locked(now, settings.server_live_window_hours)
            snap = self._snapshot_locked(settings)
            if clean_tid and clean_tid in self._run_events:
                return True, None, snap
            err = self._cap_error_for_snapshot(snap)
            return (err is None), err, snap

    def acquire_run_slot(
        self,
        settings: Settings,
        *,
        thread_id: str,
    ) -> tuple[bool, str | None, ServerUsageSnapshot]:
        """Atomically reserve one shared run slot (idempotent for an active thread_id)."""
        clean_tid = thread_id.strip()
        if not clean_tid:
            raise ValueError("acquire_run_slot requires a non-empty thread_id.")
        now = float(self._clock())
        with self._lock:
            self._prune_locked(now, settings.server_live_window_hours)
            if clean_tid in self._run_events:
                return True, None, self._snapshot_locked(settings)
            snap = self._snapshot_locked(settings)
            err = self._cap_error_for_snapshot(snap)
            if err is not None:
                return False, err, snap
            self._run_events[clean_tid] = now
            return True, None, self._snapshot_locked(settings)

    def remaining_http_requests(self, settings: Settings) -> int:
        now = float(self._clock())
        with self._lock:
            self._prune_locked(now, settings.server_live_window_hours)
            return max(0, int(settings.server_live_max_http_requests) - len(self._http_timestamps))

    def consume_http_request(self, settings: Settings) -> int:
        now = float(self._clock())
        with self._lock:
            self._prune_locked(now, settings.server_live_window_hours)
            limit = int(settings.server_live_max_http_requests)
            used = len(self._http_timestamps)
            if used >= limit:
                raise ServerUsageLimitError(
                    f"Shared server-wide outbound HTTP cap exhausted ({used}/{limit})."
                )
            self._http_timestamps.append(now)
            return max(0, limit - len(self._http_timestamps))

    def reset(self) -> None:
        with self._lock:
            self._run_events.clear()
            self._http_timestamps.clear()


_SHARED_LIVE_USAGE_TRACKER = SharedLiveUsageTracker()


def get_shared_live_usage_tracker() -> SharedLiveUsageTracker:
    """Return process-wide shared live usage tracker across server sessions."""
    return _SHARED_LIVE_USAGE_TRACKER


def reset_shared_live_usage_tracker() -> None:
    """Reset the process-wide shared live usage tracker (intended for isolated test suites)."""
    _SHARED_LIVE_USAGE_TRACKER.reset()


def authorize_live_execution(
    settings: Settings,
    *,
    confirm_live: bool,
    thread_id: str | None = None,
    usage_tracker: SharedLiveUsageTracker | None = None,
    check_shared_cap: bool = True,
) -> tuple[bool, str | None]:
    """Enforce hosted live-research flags, explicit approval, credentials, and shared server quota."""
    if settings.hosted_deployment and not settings.allow_hosted_live_research:
        return (
            False,
            "Hosted live research is disabled on this deployment; use Offline demo or Saved reports.",
        )

    if not confirm_live:
        return (
            False,
            "Approve real Gemini and Adzuna API calls before starting live research.",
        )

    missing: list[str] = []
    if settings.gemini_api_key is None:
        missing.append("GEMINI_API_KEY (or GOOGLE_API_KEY)")
    if settings.adzuna_app_id is None:
        missing.append("ADZUNA_APP_ID")
    if settings.adzuna_app_key is None:
        missing.append("ADZUNA_APP_KEY")
    if missing:
        return (
            False,
            "Add missing credentials via .env or deployment secrets before running live research: "
            + ", ".join(missing)
            + ".",
        )

    if check_shared_cap and settings.is_shared_live_cap_enabled():
        tracker = usage_tracker or get_shared_live_usage_tracker()
        ok_cap, cap_err, _ = tracker.can_start_or_resume_run(settings, thread_id=thread_id)
        if not ok_cap:
            return False, cap_err

    return True, None


def load_settings(
    env_path: Path | None = None,
    *,
    load_env_file: bool = True,
    use_streamlit_secrets: bool | None = None,
) -> Settings:
    """Load configuration from environment variables, optional .env file, and Streamlit st.secrets."""
    if load_env_file:
        target = resolve_env_path(env_path)
        if target is not None:
            load_dotenv(dotenv_path=target, override=False)

    allow_secrets = load_env_file if use_streamlit_secrets is None else use_streamlit_secrets

    gemini_key_secret = _clean_secret(
        _setting_raw("GEMINI_API_KEY", use_streamlit_secrets=allow_secrets)
    ) or _clean_secret(_setting_raw("GOOGLE_API_KEY", use_streamlit_secrets=allow_secrets))
    model_name = (
        _setting_raw("GEMINI_MODEL", use_streamlit_secrets=allow_secrets) or ""
    ).strip() or "gemini-3.5-flash-lite"
    thinking_level = (
        _setting_raw("GEMINI_THINKING_LEVEL", use_streamlit_secrets=allow_secrets) or ""
    ).strip() or None
    jsearch_key_secret = _clean_secret(
        _setting_raw("JSEARCH_API_KEY", use_streamlit_secrets=allow_secrets)
    )

    raw_primary = (
        _setting_raw("PRIMARY_JOBS_PROVIDER", use_streamlit_secrets=allow_secrets) or "adzuna"
    ).strip().lower()
    if raw_primary not in {"adzuna", "jsearch"}:
        raise ValueError(f"Unsupported PRIMARY_JOBS_PROVIDER={raw_primary!r}.")
    primary_provider: Literal["adzuna", "jsearch"] = raw_primary  # type: ignore[assignment]
    raw_fallback = (
        _setting_raw("FALLBACK_JOBS_PROVIDER", use_streamlit_secrets=allow_secrets) or "jsearch"
    ).strip().lower()
    if raw_fallback not in {"jsearch", "adzuna", "none"}:
        raise ValueError(f"Unsupported FALLBACK_JOBS_PROVIDER={raw_fallback!r}.")
    fallback_provider: Literal["jsearch", "adzuna", "none"] = raw_fallback  # type: ignore[assignment]
    fallback_enabled = _bool_setting(
        "JOBS_FALLBACK_ENABLED", True, use_streamlit_secrets=allow_secrets
    )
    jsearch_max_http = _int_setting(
        "JSEARCH_MAX_HTTP_REQUESTS_PER_RUN", 1, use_streamlit_secrets=allow_secrets
    )
    jsearch_max_credits = _int_setting(
        "JSEARCH_MAX_CREDITS_PER_RUN", 5, use_streamlit_secrets=allow_secrets
    )

    fallback_active = (
        fallback_enabled
        and fallback_provider == "jsearch"
        and jsearch_key_secret is not None
        and jsearch_max_http > 0
        and jsearch_max_credits > 0
    )
    default_global_http = 4 if fallback_active else 3

    hosted_default = is_hosted_environment()
    hosted_deployment = _bool_setting(
        "HOSTED_DEPLOYMENT", hosted_default, use_streamlit_secrets=allow_secrets
    )
    allow_hosted_live = _bool_setting(
        "ALLOW_HOSTED_LIVE_RESEARCH", False, use_streamlit_secrets=allow_secrets
    )
    server_cap_enabled = _bool_setting(
        "SERVER_LIVE_CAP_ENABLED", hosted_deployment, use_streamlit_secrets=allow_secrets
    )
    server_max_runs = _int_setting(
        "SERVER_LIVE_MAX_RUNS", 5, use_streamlit_secrets=allow_secrets
    )
    server_max_http = _int_setting(
        "SERVER_LIVE_MAX_HTTP_REQUESTS", 15, use_streamlit_secrets=allow_secrets
    )
    server_window_hours = _int_setting(
        "SERVER_LIVE_WINDOW_HOURS", 24, use_streamlit_secrets=allow_secrets
    )

    return Settings(
        gemini_api_key=gemini_key_secret,
        gemini_model=model_name,
        gemini_timeout_seconds=_int_setting(
            "GEMINI_TIMEOUT_SECONDS", 60, use_streamlit_secrets=allow_secrets
        ),
        gemini_max_retries=_int_setting(
            "GEMINI_MAX_RETRIES", 1, use_streamlit_secrets=allow_secrets
        ),
        gemini_thinking_level=thinking_level,
        gemini_temperature=_opt_float_setting(
            "GEMINI_TEMPERATURE", use_streamlit_secrets=allow_secrets
        ),
        adzuna_app_id=_clean_secret(
            _setting_raw("ADZUNA_APP_ID", use_streamlit_secrets=allow_secrets)
        ),
        adzuna_app_key=_clean_secret(
            _setting_raw("ADZUNA_APP_KEY", use_streamlit_secrets=allow_secrets)
        ),
        jsearch_api_key=jsearch_key_secret,
        primary_jobs_provider=primary_provider,
        fallback_jobs_provider=fallback_provider,
        jobs_fallback_enabled=fallback_enabled,
        adzuna_max_http_requests_per_run=_int_setting(
            "ADZUNA_MAX_HTTP_REQUESTS_PER_RUN", 3, use_streamlit_secrets=allow_secrets
        ),
        jsearch_max_http_requests_per_run=jsearch_max_http,
        jsearch_max_credits_per_run=jsearch_max_credits,
        target_postings=_int_setting("TARGET_POSTINGS", 50, use_streamlit_secrets=allow_secrets),
        min_relevant_postings=_int_setting(
            "MIN_RELEVANT_POSTINGS", 30, use_streamlit_secrets=allow_secrets
        ),
        max_search_retries=_int_setting(
            "MAX_SEARCH_RETRIES", 2, use_streamlit_secrets=allow_secrets
        ),
        max_tool_calls_per_round=_int_setting(
            "MAX_TOOL_CALLS_PER_ROUND", 1, use_streamlit_secrets=allow_secrets
        ),
        max_pages_per_tool_call=_int_setting(
            "MAX_PAGES_PER_TOOL_CALL", 1, use_streamlit_secrets=allow_secrets
        ),
        max_http_requests_per_run=_int_setting(
            "MAX_HTTP_REQUESTS_PER_RUN",
            default_global_http,
            use_streamlit_secrets=allow_secrets,
        ),
        max_http_attempts=_int_setting("MAX_HTTP_ATTEMPTS", 2, use_streamlit_secrets=allow_secrets),
        batch_size=_int_setting("BATCH_SIZE", 25, use_streamlit_secrets=allow_secrets),
        max_batch_input_tokens=_int_setting(
            "MAX_BATCH_INPUT_TOKENS", 12000, use_streamlit_secrets=allow_secrets
        ),
        max_analysis_concurrency=_int_setting(
            "MAX_ANALYSIS_CONCURRENCY", 2, use_streamlit_secrets=allow_secrets
        ),
        parallel_batch_analysis=_bool_setting(
            "PARALLEL_BATCH_ANALYSIS", True, use_streamlit_secrets=allow_secrets
        ),
        require_plan_approval=_bool_setting(
            "REQUIRE_PLAN_APPROVAL", False, use_streamlit_secrets=allow_secrets
        ),
        max_clarification_rounds=_int_setting(
            "MAX_CLARIFICATION_ROUNDS", 2, use_streamlit_secrets=allow_secrets
        ),
        hosted_deployment=hosted_deployment,
        allow_hosted_live_research=allow_hosted_live,
        server_live_cap_enabled=server_cap_enabled,
        server_live_max_runs=server_max_runs,
        server_live_max_http_requests=server_max_http,
        server_live_window_hours=server_window_hours,
    )


def redact_secrets(text: str, settings: Settings | None = None) -> str:
    """Strip query credentials and configured secrets from logs or error text."""
    sanitized = _SECRET_QUERY_RE.sub(r"\1=[REDACTED]", text)
    if settings is not None:
        for secret in settings.secret_values():
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized
