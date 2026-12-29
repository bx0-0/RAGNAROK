"""Slim app orchestrator — config, state, routes, lifespan, entry point."""

import asyncio
import contextlib

import httpx
import ollama
import uvloop
import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from src.config import (
    ENGINE,
    STRATA_BASE_URL,
    MODEL_NAME,
    MAX_CONCURRENT,
    MODEL_NUM_CTX,
    OLLAMA_BASE_URL,
    PORT,
    _MODEL_LIST,
    HTTP_CONNECT_TIMEOUT,
    HTTP_READ_TIMEOUT,
    HTTP_WRITE_TIMEOUT,
    HTTP_POOL_TIMEOUT,
    MAX_CONNECTIONS,
    MAX_KEEPALIVE_CONNECTIONS,
    KEEPALIVE_EXPIRY,
    TTS_ENABLED,
    GC_IDLE_TIMEOUT,
    GC_SWEEP_INTERVAL,
)
from src.state import GatewayState, _warmup
from src.gc import ModelGC
from src.routes import register_routers
from src.model_manager import ModelManager
from src.repair_manager import RepairManager
from src.routes.models import repair_validation_error
from src.logging import logger, _open_log_fh, _log_fh as _gw_log_fh


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    state = GatewayState()
    _timeout = httpx.Timeout(connect=HTTP_CONNECT_TIMEOUT, read=HTTP_READ_TIMEOUT, write=HTTP_WRITE_TIMEOUT, pool=HTTP_POOL_TIMEOUT)
    _limits = httpx.Limits(
        max_connections=MAX_CONNECTIONS,
        max_keepalive_connections=MAX_KEEPALIVE_CONNECTIONS,
        keepalive_expiry=KEEPALIVE_EXPIRY,
    )
    if ENGINE == "strata":
        # Plain HTTP client to Strata's OpenAI API; no Ollama client,
        # no model manager / repair, and GC never runs (Strata owns
        # the single loaded model; unload/repair/embeddings -> 501).
        state.http_client = httpx.AsyncClient(
            base_url=STRATA_BASE_URL, timeout=_timeout, limits=_limits)
        state.models = None
        state.repairs = None
        state.warmup_task = asyncio.create_task(_warmup(state))
        app.state.gw = state
        _open_log_fh()
        app.state.gc = None
        print(f"\n{'='*60}\n  RAGNAROK (engine=strata)\n"
              f"  Model: {MODEL_NAME}\n  Strata: {STRATA_BASE_URL}\n"
              f"  Port: {PORT}\n  Context: {MODEL_NUM_CTX}\n"
              f"  GC: off (Strata mode)\n{'='*60}\n", flush=True)
        yield
        state.warmup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await state.warmup_task
        await state.http_client.aclose()
        if _gw_log_fh is not None:
            _gw_log_fh.flush()
            _gw_log_fh.close()
        return
    state.http_client = ollama.AsyncClient(
        host=OLLAMA_BASE_URL,
        timeout=httpx.Timeout(connect=HTTP_CONNECT_TIMEOUT, read=HTTP_READ_TIMEOUT, write=HTTP_WRITE_TIMEOUT, pool=HTTP_POOL_TIMEOUT),
        limits=httpx.Limits(
            max_connections=MAX_CONNECTIONS,
            max_keepalive_connections=MAX_KEEPALIVE_CONNECTIONS,
            keepalive_expiry=KEEPALIVE_EXPIRY,
        ),
        follow_redirects=True,
    )
    state.warmup_task = asyncio.create_task(_warmup(state))

    # Centralized model lifecycle + explicit repair (user-driven).
    state.models = ModelManager(state.http_client)
    state.repairs = RepairManager(state.models)

    # Rebuild any prior repair mappings from Ollama's stored metadata so a
    # successful repair stays reachable after a restart (best-effort, non-fatal).
    _n = await state.repairs.reconstruct_from_ollama()
    if _n:
        logger.info(f"Restored {_n} repair mapping(s) from Ollama.")

    app.state.gw = state
    _open_log_fh()

    # Start ModelGC background sweep
    gc = ModelGC.get(idle_timeout=GC_IDLE_TIMEOUT, sweep_interval=GC_SWEEP_INTERVAL)
    await gc.start()
    app.state.gc = gc

    banner = (
        f"\n{'='*60}\n"
        f"  \033[1m\033[0;31m🐉 RAGNAROK\033[0m\n"
        f"  \033[1m\033[0;36mGPU Model Gateway\033[0m\n"
        f"{'='*60}\n"
        f"  \033[0;90mModels:\033[0m    {_MODEL_LIST}\n"
        f"  \033[0;90mDefault:\033[0m   {MODEL_NAME}\n"
        f"  \033[0;90mPort:\033[0m      {PORT}\n"
        f"  \033[0;90mConcurrent:\033[0m {MAX_CONCURRENT}\n"
        f"  \033[0;90mContext:\033[0m   {MODEL_NUM_CTX}\n"
        f"  \033[0;90mTTS enabled:\033[0m {TTS_ENABLED}\n"
        f"  \033[0;90mGC timeout:\033[0m  {GC_IDLE_TIMEOUT:.0f}s\n"
        f"{'='*60}\n"
    )
    print(banner, flush=True)
    logger.info("FastAPI starting up...")
    logger.info(f"Warming up model '{MODEL_NAME}' in background.")

    yield

    for task in (state.warmup_task,):
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    await state.http_client.aclose()
    # Stop GC and unload all transient models on shutdown
    await gc.stop()
    if _gw_log_fh is not None:
        _gw_log_fh.flush()
        _gw_log_fh.close()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_routers(app)
# The repair endpoint is the only route with a Pydantic body; keep its
# validation errors in RAGNAROK's 400 error shape (FastAPI default is 422).
app.exception_handlers[RequestValidationError] = repair_validation_error


def run_server():
    uvloop.install()
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        log_level="warning",
        http="httptools",
        loop="uvloop",
        timeout_keep_alive=300,
        access_log=False,
    )


