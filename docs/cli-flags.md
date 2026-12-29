# ⚙️ Configuration & CLI Flags

All flags override `config/settings.env` values. Repeat `--model` to load multiple models.

## Model & GPU

| Flag | Description | Default |
|---|---|---|
| `--engine <ollama\|strata>` | Inference engine (see Strata section below) | `ollama` |
| `--model <name>` | Ollama model or `hf.co/...` (repeatable for multi-model) | `qwen3.5:9b` |
| `--max-concurrent <n>` | Max simultaneous requests before 429 rejection | `2` |
| `--num-ctx <n>` | Context window in tokens | `16384` |
| `--num-predict <n>` | Max tokens to generate per response | `16384` |
| `--num-batch <n>` | Decoding batch size for throughput tuning | `500` |
| `--draft-num-predict <n>` | Draft tokens per step for MTP speculative decoding (sent as an Ollama option) | `4` |
| `--flash-attn <bool>` | Enable flash attention (reduces VRAM usage) | `True` |
| `--num-gpu <n>` | GPU layers (-1 = all on GPU, 0 = CPU only) | `-1` |
| `--keep-alive <dur>` | Keep model in RAM after last request (`60m`, `-1` = forever) | `60m` |

## Server

| Flag | Description | Default |
|---|---|---|
| `--port <n>` | FastAPI listening port | `8000` |
| `--debug` | Enable debug-level logging | off |
| `--verbose-log` | Live request log printed to terminal in real-time | off |

## TTS

| Flag | Description | Default |
|---|---|---|
| `--tts-enabled <bool>` | Enable or disable all TTS endpoints | `true` |
| `--tts-engine <name>` | Default engine when `"model"` is omitted: `omnivoice` or `inflect` | `omnivoice` |
| `--tts-device <gpu>` | OmniVoice device placement: `cuda` or `cpu` | `cuda` |
| `--tts-variant <v>` | Inflect model size: `nano` (~16MB) or `micro` (~38MB) | `nano` |
| `--gc-timeout <s>` | Seconds before an idle model is auto-evicted (0 = never) | `600` |

## Tunnel

| Flag | Description | Default |
|---|---|---|
| `--tunnel <list>` | Tunnel(s), comma list in try-order: `trycloudflare`, `pinggy`, `bore`, `localhost` (localhost.run) | `trycloudflare` |
| `--all_tunnels <bool>` | If a tunnel fails its health check, kill it and try the next in the list | `false` |

```bash
# Default (unchanged): Cloudflare quick tunnel
bash start.sh --model qwen3.6:35b

# Pinggy only (no account; free tunnel expires after 60 min and the
# URL changes on reconnect — the watchdog prints the new URL)
bash start.sh --model qwen3.6:35b --tunnel pinggy

# Fallback chain: try pinggy, then bore, then localhost, then Cloudflare
bash start.sh --model qwen3.6:35b --tunnel pinggy,bore,localhost,trycloudflare --all_tunnels true
```

Notes: `bore` gives a plain `http://bore.pub:<random-port>` endpoint (no
HTTPS). `localhost` (localhost.run) needs outbound TCP 22 and its free
tier throttles large requests hard. With `--all_tunnels false` (default)
only the first listed tunnel is tried and failure is loud.

## settings.env Reference

Edit `config/settings.env` for persistent configuration. CLI flags take precedence:

```env
# === Model ===
MODEL_NAME=qwen3.6:35b
MAX_CONCURRENT=3
NUM_CTX=100000
NUM_PREDICT=16384
NUM_BATCH=3000
DRAFT_NUM_PREDICT=4
FLASH_ATTN=True
KEEP_ALIVE=60m

# === Server ===
PORT=8000

# === TTS ===
TTS_ENABLED=true
TTS_DEFAULT_ENGINE=omnivoice
TTS_OMNIVOICE_DEVICE=cuda
TTS_INFLECT_VARIANT=nano
TTS_MAX_CHARS=5000
TTS_MIN_GPU_FREE_GB=7

# === GC ===
GC_IDLE_TIMEOUT=600
GC_SWEEP_INTERVAL=60
```

### Config Resolution Order

Values are resolved in this priority (highest first):

1. **CLI flag** on `bash start.sh` command line
2. **settings.env** file (`source config/settings.env`)
3. **Hardcoded default** in `start.sh` variable declaration

---

## ragnrok CLI

The `ragnrok` command (repo root) is a lightweight Bash CLI. No Python CLI framework or new dependencies — `create` reuses the gateway's existing `ModelManager.create_from_modelfile` (the `ollama create -f` path that accepts the custom `RENDERER` / `PARSER` directives).

| Command | Description |
|---|---|
| `ragnrok hf --download REPO [FILE...] [--max-workers N]` | Download file(s) from a Hugging Face repo into RAGNAROK storage |
| `ragnrok --list` | List RAGNAROK-managed files (NAME / TYPE / SIZE), with LOCATION at the bottom |
| `ragnrok create model.gguf [--parser NAME] [--render NAME] [--name NAME]` | Create an Ollama model from a local GGUF (removes the source `.gguf` on success) |
| `ragnrok create --mtp model.gguf [assoc...] [--parser NAME] [--render NAME] [--name NAME]` | MTP / associated-file mode: first file is the main model, the rest are associated files |

### Flags

| Flag | Requires value | Description |
|---|---|---|
| `--download` | REPO (then optional FILE...) | `hf` subcommand — repository to download |
| `--max-workers N` | yes | Parallel download workers |
| `--mtp` | no (mode flag) | Treats 2nd+ positionals as associated files (generic pass-through; does not classify them). Also adds `PARAMETER draft_num_predict 4` to the Modelfile |
| `--parser NAME` | **yes** | Set the PARSER (a renderer/parser name); validated as a simple identifier |
| `--render NAME` | **yes** | Set the RENDERER (a renderer/parser name); validated as a simple identifier |
| `--name NAME` | **yes** | Override the derived Ollama model name |

> `--parser` / `--render` take an **explicit value** (e.g. `qwen3.8`) — they are not boolean toggles. Values are validated as a simple identifier (alnum, dot, dash, underscore).
>
> **`create` housekeeping:** the CLI auto-installs the Python `ollama` dependency and auto-starts `ollama serve` when missing (reusing `scripts/setup.sh`). On a successful create, the source `.gguf` file(s) are removed from storage (weights now live in Ollama's model store); set `RAGNROK_KEEP_GGUF=1` to keep them.
>
> **Storage location:** Kaggle → `/kaggle/working/.ragnrok`, Colab → `/tmp/.ragnrok`, local → `~/.ragnrok`. Override with `RAGNROK_STORAGE_DIR`.

## Strata engine (`--engine strata`)

```bash
bash start.sh --engine strata --model qwen4-35b-a3b-compact
# fixed models only: qwen4-35b-a3b-compact | qwen4-35b-a3b-balanced | qwen4-35b-a3b-ultra
```

`ENGINE=ollama|strata` in `config/settings.env` (default `ollama`,
unchanged behaviour); `--engine` overrides it. Strata (pinned
v0.2.44, `scripts/install_strata.sh`) serves one model over its local
OpenAI API at `127.0.0.1:8080` (`STRATA_BASE_URL`); RAGNAROK proxies
chat (streaming included) to it, so the tunnel URL, `/v1/models` and
`/v1/chat/completions` are exactly the same as in Ollama mode.
Embeddings, model repair and model unload return **501** in Strata
mode, and GC does not run. `--num-ctx`/`NUM_CTX` maps to Strata's
launch context bucket (`32k`/`64k`/`128k`, smallest covering bucket,
capped at 128k with a warning).

### Per-request parameters in Strata mode

Users may edit generation parameters per request (OpenAI-style
top-level fields and/or Ollama-style `options{}`; top-level wins).
**An unsupported parameter never rejects the request** — it is
dropped, named in the `X-RAGNAROK-Ignored-Params` response header,
the `warnings` field (non-streaming JSON) and the server log, and
generation continues normally.

Accepted / mapped:

| Parameter | Mapped to |
|---|---|
| `model` (the loaded fixed model) | Strata `model` |
| `messages`, `stream`, `tools`, `tool_choice`, `stream_options`, `response_format` | passed through |
| `temperature`, `top_p`, `top_k`, `min_p` | passed through (range-checked) |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | passed through |
| `seed`, `stop` | passed through |
| `max_tokens`, `max_completion_tokens`, `options.num_predict` | `max_tokens` (`num_predict: -1` = no cap) |
| `options.repeat_penalty` | `repetition_penalty` |
| `reasoning_effort` | passed through |
| `thinking` (bool) | `chat_template_kwargs.enable_thinking` |
| `chat_template_kwargs` | passed through |
| `num_ctx` / `ctx` / `context` / `context_length` / `max_context` / `max_context_length` / `n_ctx` (top-level or in `options{}`), at or below the launch context | accepted — covered by the launch context chosen from `--num-ctx` |

Ignored with notice (request still succeeds): a ctx larger than the
launch context (restart with a bigger `--num-ctx`, max 131072, to
raise it), a `model` other than the loaded one, `keep_alive`,
`num_batch`, `num_gpu`, `num_thread`, `flash_attn`,
`draft_num_predict`, `mirostat`, `mirostat_eta`, `mirostat_tau`,
`tfs_z`, `typical_p`, `repeat_last_n`, `penalize_newline`,
`logit_bias`, `logprobs`, `top_logprobs`, `n` (values other than 1),
`modalities`, `audio`, `parallel_tool_calls`, `user`, `metadata`,
`store`, `service_tier`, `prediction`, `web_search_options`, any
other unknown parameter, and any supported parameter sent with a
malformed/out-of-range value.

In Ollama mode the same per-request fields override the server
defaults: `options{}` is merged over `model_opts`, `max_tokens` →
`options.num_predict`, the ctx spellings above → `options.num_ctx`,
and `repetition_penalty` → `options.repeat_penalty`.
