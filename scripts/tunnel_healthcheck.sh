#!/bin/bash
#
# Health checks: server readiness + model warmup + model status.
# Requires: PORT, MODEL_NAME from env.
#

source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/tunnel_common.sh"

check_server_ready() {
    local port="${PORT:-8000}"
    echo -ne "  ├─ Waiting for server on port $port"
    for i in $(seq 1 30); do
        sleep 2
        printf "\033[0;36m.\033[0m"
        if curl -s --connect-timeout 3 --max-time 5 -o /dev/null -w "%{http_code}" \
               "http://localhost:$port/v1/models" 2>/dev/null | grep -qE "200|429"; then
            echo " ✅"
            return 0
        fi
    done
    echo ""
    echo "  ❌ Server not responding on port $port after 60s"
    echo "  Check: curl http://localhost:$port/v1/models"
    exit 1
}

wait_model_warmup() {
    local port="${PORT:-8000}"
    echo -ne "  ├─ Waiting for model warmup"
    for i in $(seq 1 180); do
        STATUS=$(_get_health_status)
        if [ "$STATUS" = "ready" ]; then
            echo " ✅"
            return 0
        fi
        sleep 2
        printf "\033[0;36m.\033[0m"
    done
    echo ""
    echo "  ⚠️  Model warmup didn't finish in time — proceeding anyway"
    return 0
}

show_model_status() {
    # Never fatal: this is only a status display. It must not exit the
    # launcher (tunnel_orchestrate.sh runs under `set -e`, and a failing
    # command substitution here used to kill the whole cell in strata
    # mode, where no Ollama server is running and `ollama ps` fails).
    echo -ne "  ├─ Checking model status"
    if [ "${ENGINE:-ollama}" = "strata" ]; then
        local base="${STRATA_BASE_URL:-http://127.0.0.1:8080}" code="" attempt
        for attempt in 1 2 3; do
            code=$(curl -s --connect-timeout 3 --max-time 5 -o /dev/null \
                -w "%{http_code}" "${base}/v1/models" 2>/dev/null || true)
            [ "$code" = "200" ] && break
            sleep 2
        done
        if [ "$code" = "200" ]; then
            echo " ✅"
            echo -e "  \033[0;36m\033[1m│\033[0m \033[0;32mStrata: ${MODEL_NAME:-model} at ${base}/v1\033[0m"
        else
            echo " ⚠️  (Strata /v1/models answered '${code:-no response}' — continuing anyway)"
        fi
        return 0
    fi
    OLLAMA_PS=$(timeout 10 ollama ps 2>/dev/null || true)
    if [ -n "$OLLAMA_PS" ]; then
        echo " ✅"
        echo ""
        echo -e "  \033[0;36m\033[1m┌── Loaded Model\033[0m"
        HEADR=$(echo "$OLLAMA_PS" | head -1)
        echo -e "  \033[0;36m\033[1m│\033[0m \033[2m${HEADR}\033[0m"
        BODY=$(echo "$OLLAMA_PS" | tail -n +2)
        echo -e "  \033[0;36m\033[1m│\033[0m \033[0;32m${BODY}\033[0m"
        echo -e "  \033[0;36m\033[1m└──────────────────\033[0m"
        echo ""
    else
        echo " ⚠️"
    fi
    return 0
}
