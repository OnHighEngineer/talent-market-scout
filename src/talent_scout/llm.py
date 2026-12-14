"""Gemini LLM factory using public model profile capabilities and configuration."""

from __future__ import annotations

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from talent_scout.config import Settings


def build_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Build ChatGoogleGenerativeAI passing only parameters supported by the model profile."""
    api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
    base_kwargs: dict[str, Any] = {
        "model": settings.gemini_model,
        "timeout": settings.gemini_timeout_seconds,
        "max_retries": settings.gemini_max_retries,
    }
    if api_key:
        base_kwargs["google_api_key"] = api_key

    probe = ChatGoogleGenerativeAI(**base_kwargs)
    profile = getattr(probe, "profile", None) or {}

    if settings.gemini_temperature is not None and profile.get("temperature", True) is not False:
        base_kwargs["temperature"] = settings.gemini_temperature

    levels = profile.get("reasoning_effort_levels")
    if (
        settings.gemini_thinking_level
        and isinstance(levels, (list, tuple))
        and settings.gemini_thinking_level in levels
    ):
        base_kwargs["thinking_level"] = settings.gemini_thinking_level

    return ChatGoogleGenerativeAI(**base_kwargs)
