"""Strata engine support: request-parameter mapping + OpenAI proxy helpers.

Strata serves one model over an OpenAI-compatible API (default
http://127.0.0.1:8080). RAGNAROK stays the public gateway: same tunnel,
same /v1/models, same /v1/chat/completions.

Parameter policy (never reject because of an unsupported parameter):
supported parameters are mapped to their Strata/OpenAI equivalent;
anything else is dropped, named in ``warnings`` (log + response header
``X-RAGNAROK-Ignored-Params`` + ``warnings`` field on non-stream JSON),
and the request continues normally.

Context (ctx): Strata fixes the context window at launch
(``strata launch --context 32k|64k|128k``), so ``NUM_CTX``/``--num-ctx``
is mapped to that bucket by scripts/install_strata.sh. A per-request
ctx at or below the launched context is accepted (already covered);
a larger one cannot grow the window mid-flight, so it is reported as
ignored-with-notice instead of silently pretending it applied.
"""

from __future__ import annotations

import json
from typing import Any

# Fixed Strata model ids RAGNAROK will launch (Qwen4-35B-A3B packs).
STRATA_MODELS = (
    "qwen4-35b-a3b-compact",
    "qwen4-35b-a3b-balanced",
    "qwen4-35b-a3b-ultra",
)

# Launch context buckets Strata accepts, smallest first.
STRATA_CONTEXT_BUCKETS = (32768, 65536, 131072)


def strata_context_bucket(num_ctx: int) -> int:
    """Smallest Strata launch context covering ``num_ctx`` (capped)."""
    for bucket in STRATA_CONTEXT_BUCKETS:
        if num_ctx <= bucket:
            return bucket
    return STRATA_CONTEXT_BUCKETS[-1]


def strata_context_flag(num_ctx: int) -> str:
    return {32768: "32k", 65536: "64k", 131072: "128k"}[
        strata_context_bucket(num_ctx)
    ]


# ── Parameter mapping tables ──────────────────────────────────────────
# OpenAI-style top-level params passed through unchanged to Strata.
_PASSTHROUGH = (
    "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty",
    "seed", "stop", "reasoning_effort", "chat_template_kwargs",
    "tools", "tool_choice", "stream_options", "response_format",
)
# Ollama `options{}` / alias name -> Strata/OpenAI name.
_ALIASES = {
    "num_predict": "max_tokens",
    "max_completion_tokens": "max_tokens",
    "repeat_penalty": "repetition_penalty",
}
# Context-size spellings (handled specially, see module docstring).
_CTX_NAMES = ("num_ctx", "ctx", "context", "context_length",
              "max_context", "max_context_length", "n_ctx")
# Known-but-unsupported names, named explicitly in warnings/docs.
# (Any other unknown name is also ignored-with-notice, generically.)
UNSUPPORTED_PARAMS = (
    "keep_alive", "num_batch", "num_gpu", "num_thread", "flash_attn",
    "draft_num_predict", "mirostat", "mirostat_eta", "mirostat_tau",
    "tfs_z", "typical_p", "repeat_last_n", "penalize_newline",
    "logit_bias", "logprobs", "top_logprobs", "n", "modalities",
    "audio", "parallel_tool_calls", "user", "metadata", "store",
    "service_tier", "prediction", "web_search_options",
)

_RANGES = {  # param -> (min, max); out-of-range = ignored-with-notice
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "min_p": (0.0, 1.0),
    "presence_penalty": (-2.0, 2.0),
    "frequency_penalty": (-2.0, 2.0),
    "repetition_penalty": (0.0, 2.0),
}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def build_strata_payload(raw: dict, *, model: str,
                         configured_ctx: int,
                         default_max_tokens: int | None = None,
                         ) -> tuple[dict, list[str]]:
    """Map a client chat request to a Strata OpenAI payload.

    Returns ``(payload, warnings)``. Never raises for an unsupported or
    malformed *parameter* — it is dropped and named in ``warnings``.
    (``messages`` itself is validated by the caller.)
    """
    warnings: list[str] = []
    ignored: list[str] = []

    def ignore(name: str, why: str = "not supported by Strata") -> None:
        if name not in ignored:
            ignored.append(name)
        warnings.append(f"parameter '{name}' ignored: {why}; "
                        f"request continued without it")

    payload: dict[str, Any] = {
        "model": model,
        "messages": raw.get("messages") or [],
        "stream": bool(raw.get("stream", False)),
    }
    if raw.get("model") and raw["model"] != model:
        ignore("model", f"Strata serves one loaded model ('{model}'); "
                        f"'{raw['model']}' is not loaded")

    # Flatten Ollama-style options{} under top-level keys (top wins).
    merged: dict[str, Any] = {}
    options = raw.get("options")
    if options is not None:
        if isinstance(options, dict):
            merged.update(options)
        else:
            ignore("options", "must be an object")
    for key, value in raw.items():
        if key not in ("messages", "model", "stream", "options"):
            merged[key] = value

    ctx_seen: int | None = None
    unlimited = False
    for name, value in merged.items():
        if value is None:
            continue
        target = _ALIASES.get(name, name)
        if name in _CTX_NAMES:
            if _is_number(value) and int(value) > 0:
                ctx_seen = max(ctx_seen or 0, int(value))
            else:
                ignore(name, "context size must be a positive number")
        elif target == "max_tokens":
            if _is_number(value) and int(value) == -1:
                unlimited = True  # Ollama num_predict=-1 = no cap
            elif _is_number(value) and int(value) > 0:
                payload["max_tokens"] = int(value)
            else:
                ignore(name, "must be a positive number of tokens")
        elif name == "thinking":
            if isinstance(value, bool):
                kwargs = dict(payload.get("chat_template_kwargs") or {})
                kwargs.setdefault("enable_thinking", value)
                payload["chat_template_kwargs"] = kwargs
            else:
                ignore(name, "must be true or false")
        elif target in _PASSTHROUGH:
            if target in _RANGES:
                lo, hi = _RANGES[target]
                if not _is_number(value) or not (lo <= float(value) <= hi):
                    ignore(name, f"must be a number in [{lo}, {hi}]")
                    continue
            if target == "top_k" and not (_is_number(value)
                                          and int(value) >= 0):
                ignore(name, "must be a non-negative integer")
                continue
            if target == "seed" and not _is_number(value):
                ignore(name, "must be a number")
                continue
            payload[target] = value
        elif name == "n" and value == 1:
            continue  # single completion is what Strata returns anyway
        else:
            ignore(name)

    if ctx_seen is not None:
        launched = strata_context_bucket(configured_ctx)
        if ctx_seen > launched:
            for name in _CTX_NAMES:
                if name in merged:
                    ignore(name, f"requested ctx={ctx_seen} exceeds the "
                                 f"Strata launch context ({launched}); "
                                 f"restart with --num-ctx {ctx_seen} "
                                 f"(max 131072) to raise it")
        # ctx <= launched context: accepted, already covered by launch.

    if "max_tokens" not in payload and default_max_tokens and not unlimited:
        payload["max_tokens"] = int(default_max_tokens)
    return payload, warnings


def ignored_param_names(warnings: list[str]) -> list[str]:
    names = []
    for w in warnings:
        if w.startswith("parameter '") and "'" in w[11:]:
            names.append(w[11:].split("'", 1)[0])
    return names


def unsupported_response(feature: str) -> dict:
    """501 body for Ollama-only features in Strata mode."""
    return {"error": {
        "message": f"{feature} is not available in Strata mode "
                   f"(ENGINE=strata); restart with --engine ollama "
                   f"to use it",
        "type": "not_implemented",
        "code": "STRATA_UNSUPPORTED",
        "param": None,
    }}


async def proxy_chat(client, payload: dict, warnings: list[str],
                     request_id: str):
    """Proxy one chat request to Strata, streaming or not.

    ``client`` is an httpx.AsyncClient bound to the Strata base URL.
    Returns a FastAPI Response/StreamingResponse. Imported lazily so
    the mapping above stays unit-testable with the stdlib alone.
    """
    from fastapi.responses import Response, StreamingResponse

    from src.logging import logger

    headers = {}
    names = ignored_param_names(warnings)
    if names:
        headers["X-RAGNAROK-Ignored-Params"] = ",".join(names)
        for w in warnings:
            logger.warning(f"[{request_id}] Strata: {w}")

    if payload.get("stream"):
        async def gen():
            try:
                async with client.stream(
                        "POST", "/v1/chat/completions",
                        json=payload) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
            except Exception as e:  # upstream died mid-stream
                body = {"error": {"message": f"Strata upstream error: {e}",
                                  "type": "upstream_error"}}
                yield b"data: " + json.dumps(body).encode() + b"\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers=headers)

    try:
        resp = await client.post("/v1/chat/completions", json=payload)
    except Exception as e:
        body = {"error": {"message": f"Strata upstream error: {e}",
                          "type": "upstream_error"}}
        return Response(status_code=502, content=json.dumps(body),
                        media_type="application/json", headers=headers)
    content = resp.content
    if warnings and resp.status_code == 200:
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                data["warnings"] = warnings
                content = json.dumps(data).encode()
        except (ValueError, TypeError):
            pass  # pass upstream body through untouched
    return Response(status_code=resp.status_code, content=content,
                    media_type=resp.headers.get("content-type",
                                                "application/json"),
                    headers=headers)
