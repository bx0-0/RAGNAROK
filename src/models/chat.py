"""Pydantic models for /v1/chat/completions."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from src.models.shared import ChatMessage
from src.config import THINK_LEVEL_MAP


class ToolFunction(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class Tool(BaseModel):
    type: str = "function"
    function: ToolFunction


class ChatCompletionRequest(BaseModel):
    # Unknown client params are kept (not rejected); the route reports
    # any it cannot honour instead of silently dropping them.
    model_config = ConfigDict(extra="allow")

    messages: list[ChatMessage]

    @field_validator("messages")
    @classmethod
    def _reject_empty_messages(cls, v):
        if not v:
            raise ValueError("messages must not be empty")
        return v
    model: str | None = None
    stream: bool = False
    tools: list[Tool] | None = None
    tool_choice: str | None = None
    # None = model default (don't send `think` to Ollama)
    thinking: bool | None = None
    # OpenAI/DeepSeek-style: none | minimal | low | medium | high | xhigh
    reasoning_effort: str | None = None
    # ── User-editable generation parameters (per request) ──
    # Ollama-style `options{}` (num_ctx, num_predict, temperature, ...)
    # and/or OpenAI-style top-level fields below. Per-request values
    # override the server defaults from config/settings.env.
    options: dict[str, Any] | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    max_tokens: int | None = None          # -> options.num_predict
    max_completion_tokens: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None  # -> options.repeat_penalty
    # Context-size spellings, all -> options.num_ctx:
    num_ctx: int | None = None
    ctx: int | None = None
    context: int | None = None
    context_length: int | None = None
    max_context: int | None = None

    def to_ollama_payload(
        self,
        active_model: str,
        keep_alive: str,
        ollama_opts: dict[str, Any],
        messages_converted: list[dict],
    ) -> dict[str, Any]:
        """Convert this request into an Ollama chat kwargs dict."""
        # tool_choice: ollama.AsyncClient.chat() ignores this kwarg;
        # the model handles tool selection automatically when tools are present.
        opts = dict(ollama_opts)
        # Per-request user parameters override server defaults:
        # options{} first, then explicit top-level fields win.
        if self.options:
            opts.update({k: v for k, v in self.options.items()
                         if v is not None})
        for field in ("temperature", "top_p", "top_k", "min_p", "seed",
                      "stop", "presence_penalty", "frequency_penalty"):
            value = getattr(self, field)
            if value is not None:
                opts[field] = value
        if self.repetition_penalty is not None:
            opts["repeat_penalty"] = self.repetition_penalty
        max_tokens = (self.max_tokens if self.max_tokens is not None
                      else self.max_completion_tokens)
        if max_tokens is not None:
            opts["num_predict"] = max_tokens
        for field in ("num_ctx", "ctx", "context", "context_length",
                      "max_context"):
            value = getattr(self, field)
            if value is not None:
                opts["num_ctx"] = value
        payload = {
            "model": active_model,
            "messages": messages_converted,
            "keep_alive": keep_alive,
            "options": opts,
        }
        # ── think: top-level Ollama field (not options.thinking) ──
        # reasoning_effort wins over thinking if both are set.
        # Levels are mapped via THINK_LEVEL_MAP (src/config.py) — single edit point.
        # If neither is set, `think` is omitted → Ollama uses the model default.
        if self.reasoning_effort is not None:
            level = self.reasoning_effort.strip().lower()
            payload["think"] = THINK_LEVEL_MAP.get(level, True)
        elif self.thinking is not None:
            payload["think"] = self.thinking
        if self.tools:
            payload["tools"] = [t.model_dump() for t in self.tools]
        return payload


def build_chat_kwargs(payload: dict[str, Any], stream: bool = False) -> dict[str, Any]:
    """Build the ollama.AsyncClient.chat() kwargs dict from an Ollama payload.

    Single source of truth so the non-stream (routes/chat.py) and stream
    (streaming.py) paths cannot drift apart. Only keys present in ``payload``
    are forwarded; ``stream`` is always set.

    NB: ``tool_choice`` is intentionally NOT forwarded — the ollama client
    does not accept it, and Ollama defaults to "auto" when tools are present.
    """
    kwargs: dict[str, Any] = {
        "model": payload["model"],
        "messages": payload["messages"],
        "stream": stream,
    }
    if payload.get("keep_alive"):
        kwargs["keep_alive"] = payload["keep_alive"]
    if payload.get("options"):
        kwargs["options"] = payload["options"]
    if "think" in payload:
        kwargs["think"] = payload["think"]
    if payload.get("tools"):
        kwargs["tools"] = payload["tools"]
    return kwargs
