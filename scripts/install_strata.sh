#!/bin/bash
#
# Install Strata (pinned) and launch the selected Qwen4-35B-A3B pack.
# Strata serves an OpenAI-compatible API on 127.0.0.1:8080; RAGNAROK
# proxies to it, so the public tunnel URL and /v1/models are unchanged.
#
# Context: NUM_CTX (first value) maps to Strata's launch context
# bucket --context 32k|64k|128k (smallest bucket that covers it,
# capped at 128k with a warning). Per-request ctx cannot grow it.
#

set -e

STRATA_VERSION="v0.2.44"
STRATA_PORT=8080
export PATH="$HOME/.local/bin:$PATH"

# ── Fixed models only ──
case "$MODEL_NAME" in
    qwen4-35b-a3b-compact)  PACK=compact ;;
    qwen4-35b-a3b-balanced) PACK=balanced ;;
    qwen4-35b-a3b-ultra)    PACK=ultra ;;
    *) echo "  Strata mode serves one fixed model only:"
       echo "    qwen4-35b-a3b-compact | qwen4-35b-a3b-balanced | qwen4-35b-a3b-ultra"
       echo "  Got: $MODEL_NAME"
       exit 1 ;;
esac

# ── NUM_CTX -> Strata --context bucket ──
CTX_FIRST=$(echo "${NUM_CTX:-16384}" | awk '{print $1}')
if [ "$CTX_FIRST" -le 32768 ] 2>/dev/null; then
    CONTEXT=32k
elif [ "$CTX_FIRST" -le 65536 ]; then
    CONTEXT=64k
elif [ "$CTX_FIRST" -le 131072 ]; then
    CONTEXT=128k
else
    CONTEXT=128k
    echo "  ⚠️  NUM_CTX=$CTX_FIRST exceeds Strata's max launch context;"
    echo "      launching with --context 128k (131072) instead."
fi
echo "  ├─ Engine: strata $STRATA_VERSION, model: $MODEL_NAME"
echo "  ├─ Context: NUM_CTX=$CTX_FIRST -> strata --context $CONTEXT"

# ── Already serving the right model? Reuse it. ──
if curl -s --connect-timeout 3 --max-time 5 "http://127.0.0.1:${STRATA_PORT}/v1/models" 2>/dev/null \
        | grep -q "$MODEL_NAME"; then
    echo "  └─ Strata already serving $MODEL_NAME on :$STRATA_PORT"
    exit 0
fi

# ── Install pinned Strata terminal (no admin rights needed) ──
if ! command -v strata >/dev/null 2>&1; then
    echo "  ├─ Installing Strata $STRATA_VERSION ..."
    TMP_INSTALL=$(mktemp /tmp/strata-install.XXXXXX.sh)
    curl -fsSL --connect-timeout 15 --max-time 300 \
        "https://github.com/Niko1221/Strata/releases/download/${STRATA_VERSION}/install.sh" \
        -o "$TMP_INSTALL"
    sh "$TMP_INSTALL"
    rm -f "$TMP_INSTALL"
    export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v strata >/dev/null 2>&1; then
    echo "  ❌ strata command not found after install (PATH=$PATH)"
    exit 1
fi

# ── Launch: downloads engine+model (tens of GB), starts the server
#    on 127.0.0.1 only, no API key (RAGNAROK is the public gateway),
#    prints addresses and returns; the server keeps running. ──
echo "  ├─ Launching Strata (first run downloads the model) ..."
strata launch --family qwen4-35b-a3b --model "$PACK" \
    --context "$CONTEXT" --vision off \
    --access local --no-api-key --port "$STRATA_PORT" \
    --yes --no-tui

# ── Wait until the OpenAI API answers ──
echo -n "  ├─ Waiting for Strata API on 127.0.0.1:$STRATA_PORT "
READY=0
for i in $(seq 1 "${STRATA_READY_WAIT:-180}"); do
    if curl -s --connect-timeout 3 --max-time 5 -o /dev/null -w "%{http_code}" \
            "http://127.0.0.1:${STRATA_PORT}/v1/models" 2>/dev/null \
            | grep -q "200"; then
        READY=1; break
    fi
    printf "."
    sleep 10
done
echo ""
if [ "$READY" -ne 1 ]; then
    echo "  ❌ Strata API did not become ready (check: strata launch --status)"
    exit 1
fi
echo "  └─ Strata ready: $MODEL_NAME at http://127.0.0.1:$STRATA_PORT/v1"
