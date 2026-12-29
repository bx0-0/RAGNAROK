#!/bin/bash
#
# RAGNAROK — Main Launcher
#

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
BLUE='\033[0;34m'
BOLD='\033[1m'
DIM='\033[2m'
WHITE='\033[1;37m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="$SCRIPT_DIR/config/settings.env"

ENGINE=ollama
STRATA_BASE_URL="http://127.0.0.1:8080"
MODEL_NAME="qwen3.5:9b"
MAX_CONCURRENT=1
NUM_CTX=16384
NUM_PREDICT=16384
NUM_BATCH=500
DRAFT_NUM_PREDICT=4
FLASH_ATTN=True
NUM_GPU=-1
KEEP_ALIVE="60m"
PORT=8000
DEBUG_MODE=False
VERBOSE_LOG=False
TTS_ENABLED=True
TTS_DEFAULT_ENGINE=omnivoice
TTS_OMNIVOICE_DEVICE=cuda
TTS_INFLECT_VARIANT=nano
TTS_MAX_CHARS=5000
# OmniVoice & Inflect param defaults live in src/models/tts.py (per-request)
GC_IDLE_TIMEOUT=600
GC_SWEEP_INTERVAL=60
TUNNEL=trycloudflare
ALL_TUNNELS=false

if [ -f "$CONFIG_FILE" ]; then
    echo -e "${CYAN}📄 Loading config from $CONFIG_FILE${NC}"
    source "$CONFIG_FILE"
fi

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            shift
            MODEL_NAME=""
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                if [ -z "$MODEL_NAME" ]; then
                    MODEL_NAME="$1"
                else
                    MODEL_NAME="$MODEL_NAME $1"
                fi
                shift
            done
            ;;
        --engine)         ENGINE="$2"; shift 2 ;;
        --max-concurrent) MAX_CONCURRENT="$2"; shift 2 ;;
        --num-ctx)        NUM_CTX=""; shift; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do NUM_CTX="${NUM_CTX}${NUM_CTX:+ }$1"; shift; done ;;
        --num-predict)    NUM_PREDICT="$2"; shift 2 ;;
        --num-batch)      NUM_BATCH="$2"; shift 2 ;;
        --draft-num-predict) DRAFT_NUM_PREDICT="$2"; shift 2 ;;
        --flash-attn)     FLASH_ATTN="$2"; shift 2 ;;
        --num-gpu)        NUM_GPU="$2"; shift 2 ;;
        --keep-alive)     KEEP_ALIVE="$2"; shift 2 ;;
        --port)           PORT="$2"; shift 2 ;;
        --tts-enabled)    TTS_ENABLED="$2"; shift 2 ;;
        --tts-engine)     TTS_DEFAULT_ENGINE="$2"; shift 2 ;;
        --tts-device)     TTS_OMNIVOICE_DEVICE="$2"; shift 2 ;;
        --tts-variant)    TTS_INFLECT_VARIANT="$2"; shift 2 ;;
        --tts-max-chars)  TTS_MAX_CHARS="$2"; shift 2 ;;
        --gc-timeout)     GC_IDLE_TIMEOUT="$2"; shift 2 ;;
        --tunnel)         TUNNEL="$2"; shift 2 ;;
        --all_tunnels|--all-tunnels) ALL_TUNNELS="$2"; shift 2 ;;
        --debug)          DEBUG_MODE=True; shift ;;
        --verbose-log)    VERBOSE_LOG="$2"; shift 2 ;;
        --help)
            echo "Usage: bash start.sh [OPTIONS]"
            echo "  --engine <ollama|strata>        Inference engine (default: ollama)"
            echo "                                  strata: one fixed model only:"
            echo "                                  qwen4-35b-a3b-compact|balanced|ultra"
            echo "  --model <model1> [model2] ...   Model(s) to load"
            echo "                                  Regular: qwen3.5:9b, llama3.1:8b"
            echo "                                  HuggingFace GGUF: hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
            echo "                                              hf.co/user/repo:Q8_0"
            echo "  --num-ctx <ctx...>               Context size."
            echo "                                  One value applies to all models."
            echo "                                  Or provide one value per model."
            echo "  --max-concurrent <n>          Max simultaneous requests (default: 2)"
            echo "  --num-predict <n>             Max tokens to generate per response (default: 16384)"
            echo "  --num-batch <n>               Decoding batch size (default: 500)"
            echo "  --draft-num-predict <n>      Draft tokens for speculative decoding (default: 4)"
            echo "  --flash-attn <true|false>     Flash attention (default: true)"
            echo "  --num-gpu <n>                 GPU layers, -1 = all (default: -1)"
            echo "  --keep-alive <dur>            Keep model in RAM after idle (default: 60m)"
            echo "  --port <n>                    FastAPI port (default: 8000)"
            echo "  --debug                       Enable debug-level logging"
            echo "  --verbose-log <true|false>    Live request log to terminal (default: false)"
            echo "  --tts-enabled <true|false>       Enable TTS endpoint (default: true)"
            echo "  --tts-engine <omnivoice|inflect> Default TTS engine (default: omnivoice)"
            echo "  --tts-device <cuda|cpu>          OmniVoice device (default: cuda)"
            echo "  --tts-variant <nano|micro>       Inflect variant (default: nano)"
            echo "  --tts-max-chars <n>             Max chars per TTS request (default: 5000)"
            echo "  --gc-timeout <seconds>           GC idle eviction timeout (default: 600)"
            echo "  --tunnel <list>                  Tunnel(s), comma list in try-order:"
            echo "                                   trycloudflare (default), pinggy, bore, localhost"
            echo "                                   e.g. --tunnel pinggy,bore,trycloudflare"
            echo "  --all_tunnels <true|false>       Try next tunnel if one fails (default: false)"
            exit 0
            ;;
        *) echo -e "${RED}Unknown option: $1${NC}"; exit 1 ;;
    esac
done

# ── Engine validation ──
ENGINE=$(echo "$ENGINE" | tr '[:upper:]' '[:lower:]')
if [ "$ENGINE" != "ollama" ] && [ "$ENGINE" != "strata" ]; then
    echo -e "${RED}--engine must be ollama or strata (got: $ENGINE)${NC}"; exit 1
fi
if [ "$ENGINE" = "strata" ]; then
    case "$MODEL_NAME" in
        qwen4-35b-a3b-compact|qwen4-35b-a3b-balanced|qwen4-35b-a3b-ultra) ;;
        *) echo -e "${RED}Strata mode serves one fixed model only: qwen4-35b-a3b-compact, qwen4-35b-a3b-balanced or qwen4-35b-a3b-ultra (got: $MODEL_NAME)${NC}"
           echo -e "${YELLOW}Example: bash start.sh --engine strata --model qwen4-35b-a3b-compact${NC}"; exit 1 ;;
    esac
fi

# Extract the first model as default
FIRST_MODEL=$(echo "$MODEL_NAME" | awk '{print $1}')

# Convert HF names to display-friendly aliases for banner + logs
# hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q5_K_M → Qwen3.6-35B-A3B-GGUF:UD-Q5_K_M
DISPLAY_MODELS=""
for M in $MODEL_NAME; do
    if [[ "$M" == hf.co/* ]]; then
        SHORT=$(echo "$M" | sed 's|hf\.co/[^/]*/||')
        DISPLAY_MODELS="$DISPLAY_MODELS$SHORT"
    else
        DISPLAY_MODELS="$DISPLAY_MODELS$M"
    fi
    DISPLAY_MODELS="$DISPLAY_MODELS "
done

export ENGINE STRATA_BASE_URL MODEL_NAME FIRST_MODEL MAX_CONCURRENT NUM_CTX NUM_PREDICT NUM_BATCH DRAFT_NUM_PREDICT
export FLASH_ATTN NUM_GPU KEEP_ALIVE PORT DEBUG_MODE VERBOSE_LOG
export TTS_ENABLED TTS_DEFAULT_ENGINE TTS_OMNIVOICE_DEVICE TTS_INFLECT_VARIANT TTS_MAX_CHARS
export GC_IDLE_TIMEOUT GC_SWEEP_INTERVAL
export TUNNEL ALL_TUNNELS
export SERVER_LOG_FILE TUNNEL_LOG_FILE URL_FILE OLLAMA_PULL_LOG REQUEST_LOG_FILE

clear
echo ""

# ─── Rainbow ASCII Banner ───
echo -e "${RED} _  .-')     ('-.                     .-') _    ('-.     _  .-')               .-. .-')   ${NC}"
echo -e "${RED} ( \( -O )   ( OO ).-.                ( OO ) )  ( OO ).-.( \( -O )              \  ( OO )   ${NC}"
echo -e "${GREEN}  ,------.   / . --. /  ,----.    ,--./ ,--,'   / . --. / ,------.  .-'),-----. ,--. ,--.   ${NC}"
echo -e "${GREEN}  |   \`. '  | \-.  \  '  .-./-') |   \ |  |\   | \-.  \  |   \`. '( OO'  .-.  '|  .'   /   ${NC}"
echo -e "${YELLOW}  |  /  | |.-'-'  |  | |  |_( O- )|    \|  | ).-'-'  |  | |  /  | |/   |  | |  ||      /,  ${NC}"
echo -e "${YELLOW}  |  |_.' | \| |_.'  | |  | .--, \|  .     |/  \| |_.'  | |  |_.' |\_) |  |\|  ||     ' _) ${NC}"
echo -e "${BLUE}  |  .  '.'  |  .-.  |(|  | '. (_/|  |\    |    |  .-.  | |  .  '.'  \ |  | |  ||  .   \   ${NC}"
echo -e "${BLUE}  |  |\  \   |  | |  | |  '--'  | |  | \   |    |  | |  | |  |\  \    \`'  '-'  '|  |\   \  ${NC}"
echo -e "${MAGENTA}  \`--' '--'  \`--' \`--'  \`------'  \`--'  \`--'    \`--' \`--' \`--' '--'     \`-----' \`--' '--' ${NC}"
echo ""
echo -e "  ${CYAN}${BOLD}GPU Model Gateway${NC}"
echo -e "  ${DIM}Engine: ${GREEN}${ENGINE}${DIM} — public OpenAI-compatible API on Kaggle & Colab GPUs${NC}"
echo ""
echo -e "  ${DIM}Models: ${GREEN}${DISPLAY_MODELS}${DIM}    |    Port: ${YELLOW}${PORT}${NC}"
echo -e "  ${DIM}Context: ${GREEN}${NUM_CTX}${DIM}    |    GPU: ${YELLOW}${NUM_GPU}${DIM}    |    Flash: ${YELLOW}${FLASH_ATTN}${NC}"
echo ""

# ─── Step 1 ───
echo -e "${BOLD}${WHITE}[1/4]${NC} ${DIM}Installing dependencies...${NC}"
bash "$SCRIPT_DIR/scripts/setup.sh"

# ─── Step 2 ───
if [ "$ENGINE" = "strata" ]; then
    echo -e "${BOLD}${WHITE}[2/4]${NC} ${DIM}Preparing Strata & model (GC off, embeddings/repair/unload return 501)...${NC}"
    bash "$SCRIPT_DIR/scripts/install_strata.sh"
else
    echo -e "${BOLD}${WHITE}[2/4]${NC} ${DIM}Preparing Ollama & model(s)...${NC}"
    bash "$SCRIPT_DIR/scripts/install_model.sh"
fi

# ─── Step 2.5 — TTS models (non-fatal) ───
if [ "$TTS_ENABLED" = "true" ] || [ "$TTS_ENABLED" = "True" ]; then
    echo ""
    bash "$SCRIPT_DIR/scripts/install_tts.sh" 2>/dev/null || true
    # Read Inflect model path into env var so engine finds it without re-downloading
    if [ -f /tmp/inflect_model_dir.txt ]; then
        export TTS_INFLECT_MODEL_DIR="$(cat /tmp/inflect_model_dir.txt)"
    fi
fi

# ─── Step 3 ───
echo -e "${BOLD}${WHITE}[3/4]${NC} ${DIM}Starting FastAPI server...${NC}"
cd "$SCRIPT_DIR"
pkill -f "src.server" 2>/dev/null || true
fuser -k "${PORT}/tcp" 2>/dev/null || true
sleep 1

# Detached (own session, no stdin) so interrupting/ending the
# notebook cell does not kill the gateway with its process group.
setsid nohup python3 -m src > "${SERVER_LOG_FILE}" 2>&1 < /dev/null &
SERVER_PID=$!
echo -e "  ${DIM}PID: ${YELLOW}${SERVER_PID}${NC}"

if [ "$VERBOSE_LOG" = "True" ] || [ "$VERBOSE_LOG" = "true" ]; then
    echo -e "  ${DIM}[verbose-log enabled — request log appears after tunnel setup]${NC}"
fi

echo -ne "  ${DIM}Waiting for server${NC}"
READY=0
for i in $(seq 1 30); do
    sleep 2
    printf "${CYAN}.${NC}"
    if curl -s -o /dev/null -w "%{http_code}" "http://localhost:${PORT}/v1/models" 2>/dev/null | grep -q "200"; then
        READY=1
        break
    fi
done
if [ "$READY" -ne 1 ]; then
    echo ""
    echo -e "  ${RED}❌ Server failed to start${NC}"
    echo -e "  ${YELLOW}Last 30 lines of server log:${NC}"
    tail -30 "${SERVER_LOG_FILE}" 2>/dev/null
    kill $SERVER_PID 2>/dev/null || true
    exit 1
fi
echo -e " ${GREEN}✅${NC}"

# ─── Step 4 ───
echo -e "${BOLD}${WHITE}[4/4]${NC} ${DIM}Creating tunnel (${TUNNEL}, all_tunnels=${ALL_TUNNELS})...${NC}"
bash "$SCRIPT_DIR/scripts/tunnel_orchestrate.sh"
