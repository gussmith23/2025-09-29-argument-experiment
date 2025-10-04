"""Helpers for configuring real LLM clients used by :class:`LLMAgent`."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

from .agents import LLMClient, Message


_DEFAULT_ENV_VARS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


@dataclass
class LLMSettings:
    """Configuration bundle for constructing an LLM client callable."""

    provider: str
    model: str
    api_key: Optional[str] = None
    api_key_env: Optional[str] = None
    request_timeout: Optional[float] = None
    default_generation: Dict[str, Any] = field(
        default_factory=lambda: {"temperature": 0.2, "max_tokens": 512}
    )
    client_kwargs: Dict[str, Any] = field(default_factory=dict)

    def resolve_api_key(self) -> str:
        """Return the API key, consulting common environment variables."""

        if self.api_key:
            return self.api_key

        env_candidates = []
        if self.api_key_env:
            env_candidates.append(self.api_key_env)

        default_env = _DEFAULT_ENV_VARS.get(self.provider.lower())
        if default_env:
            env_candidates.append(default_env)

        for env_name in env_candidates:
            if env_name and os.getenv(env_name):
                return os.environ[env_name]

        if not env_candidates:
            raise RuntimeError(
                "No environment variable specified for the API key. "
                "Provide `api_key` or `api_key_env`."
            )

        joined = ", ".join(env_candidates)
        raise RuntimeError(
            f"API key for provider '{self.provider}' not found. Expected one of: {joined}."
        )

    def generation_kwargs(self) -> Dict[str, Any]:
        """Return a copy of the default generation parameters."""

        return dict(self.default_generation)


def create_llm_client(settings: LLMSettings) -> LLMClient:
    """Create an LLM client callable compatible with :class:`LLMAgent`."""

    provider = settings.provider.lower()
    if provider == "openai":
        return _create_openai_client(settings)
    if provider == "anthropic":
        return _create_anthropic_client(settings)
    raise ValueError(f"Unsupported LLM provider: {settings.provider}")


def _create_openai_client(settings: LLMSettings) -> LLMClient:
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Install the `openai` package to use the OpenAI provider."
        ) from exc

    api_key = settings.resolve_api_key()
    client = OpenAI(api_key=api_key, **settings.client_kwargs)
    model_name = settings.model

    def _call(messages: Sequence[Message], **kwargs: Any) -> str:
        payload = [
            {"role": message.role, "content": message.content}
            for message in messages
        ]

        params: Dict[str, Any] = {**settings.default_generation, **kwargs}
        params = {key: value for key, value in params.items() if value is not None}
        if settings.request_timeout is not None and "timeout" not in params:
            params["timeout"] = settings.request_timeout

        response = client.chat.completions.create(
            model=model_name,
            messages=payload,
            **params,
        )
        message = response.choices[0].message
        content = getattr(message, "content", None) or ""
        return content.strip()

    return _call


def _create_anthropic_client(settings: LLMSettings) -> LLMClient:
    try:
        import anthropic  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Install the `anthropic` package to use the Anthropic provider."
        ) from exc

    api_key = settings.resolve_api_key()
    client = anthropic.Anthropic(api_key=api_key, **settings.client_kwargs)
    model_name = settings.model

    def _call(messages: Sequence[Message], **kwargs: Any) -> str:
        system_segments = [msg.content for msg in messages if msg.role == "system"]
        system_prompt = "\n\n".join(system_segments) if system_segments else None

        dialogue = [
            {
                "role": msg.role,
                "content": [{"type": "text", "text": msg.content}],
            }
            for msg in messages
            if msg.role in {"user", "assistant"}
        ]

        params: Dict[str, Any] = {**settings.default_generation, **kwargs}
        params = {key: value for key, value in params.items() if value is not None}
        if "max_tokens" in params and "max_output_tokens" not in params:
            params["max_output_tokens"] = params.pop("max_tokens")
        if settings.request_timeout is not None and "timeout" not in params:
            params["timeout"] = settings.request_timeout

        response = client.messages.create(
            model=model_name,
            system=system_prompt,
            messages=dialogue,
            **params,
        )

        text_chunks = []
        for item in response.content:
            if getattr(item, "type", None) == "text":
                text_chunks.append(getattr(item, "text", ""))
            elif isinstance(item, dict) and item.get("type") == "text":
                text_chunks.append(item.get("text", ""))

        return "".join(text_chunks).strip()

    return _call
