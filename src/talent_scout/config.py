"""Application configuration, portable secrets lookup, hosted gating, and redaction."""

from __future__ import annotations

import hmac
import os
import re
import sys
from collections.abc import Mapping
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
    live_research_access_token: SecretStr | None = None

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
        """True if deployment permits live research (locally always allowed; hosted requires flag + token)."""
        if not self.hosted_deployment:
            return True
        return self.allow_hosted_live_research and self.live_research_access_token is not None

    def secret_values(self) -> list[str]:
        """Return non-empty raw secret strings for redaction only."""
        values: list[str] = []
        for field in (
            self.gemini_api_key,
            self.adzuna_app_id,
            self.adzuna_app_key,
            self.jsearch_api_key,
            self.live_research_access_token,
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


def verify_live_access_token(settings: Settings, access_token: str | None) -> bool:
    """Verify operator access token in constant time without disclosing configured values."""
    raw = settings.live_research_access_token
    expected = (
        (raw.get_secret_value() if isinstance(raw, SecretStr) else str(raw)).strip()
        if raw is not None
        else ""
    )
    provided = (access_token or "").strip()
    if not expected or not provided:
        return False
    return hmac.compare_digest(provided, expected)


def authorize_live_execution(
    settings: Settings,
    *,
    confirm_live: bool,
    access_token: str | None = None,
) -> tuple[bool, str | None]:
    """Enforce hosted live-research locks, operator access control, explicit approval, and credentials."""
    if settings.hosted_deployment:
        if not settings.allow_hosted_live_research:
            return (
                False,
                "Hosted live research is disabled on this deployment; use Offline demo or Saved reports.",
            )
        if settings.live_research_access_token is None:
            return (
                False,
                "Hosted live research is locked because LIVE_RESEARCH_ACCESS_TOKEN is not configured.",
            )
        if not verify_live_access_token(settings, access_token):
            return (
                False,
                "Valid operator access token required to execute live research on this hosted deployment.",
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
    live_access_token = _clean_secret(
        _setting_raw("LIVE_RESEARCH_ACCESS_TOKEN", use_streamlit_secrets=allow_secrets)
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
        live_research_access_token=live_access_token,
    )


def redact_secrets(text: str, settings: Settings | None = None) -> str:
    """Strip query credentials and configured secrets from logs or error text."""
    sanitized = _SECRET_QUERY_RE.sub(r"\1=[REDACTED]", text)
    if settings is not None:
        for secret in settings.secret_values():
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized
