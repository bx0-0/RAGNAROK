#!/bin/bash
#
# Background watchdog: monitors tunnel process, restarts if it dies.
# Checks backend health before restarting.
# Requires: PORT, URL_FILE, TUNNEL_LOG_FILE env vars.
#
# Usage: run_tunnel_watchdog <tunnel_pid>
#

source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/tunnel_common.sh"
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/tunnel_start.sh"

# ── Print the RAGNAROK online banner ──
print_ragnarok_banner() {
    local url="$1"
    local model_names="$2"
    local port="${PORT:-8000}"
    local first_model=$(echo "$model_names" | awk '{print $1}')

    local display_models=""
    for M in ${MODEL_NAME:-qwen3.5:9b}; do
        if [[ "$M" == hf.co/* ]]; then
            SHORT=$(echo "$M" | sed 's|hf\.co/[^/]*/||')
            display_models="$display_models $SHORT"
        else
            display_models="$display_models $M"
        fi
    done

    local sep
    sep=$(printf '=%.0s' $(seq 1 56))

    echo ""
    echo -e "\033[0;35m\033[1m  ${sep}\033[0m"
    echo -e "\033[0;32m\033[1m        🔥  RAGNAROK IS ONLINE  🔥         \033[0m"
    echo -e "\033[0;35m\033[1m  ${sep}\033[0m"
    echo -e "\033[0;36m\033[1m  Endpoint\033[2m  \033[1;33m${url}/v1\033[0m"
    echo -e "\033[0;36m\033[1m  Models\033[2m    \033[0;32m${display_models}\033[0m"
    echo -e "\033[0;36m\033[1m  Default\033[2m   \033[0;32m${first_model:-qwen3.5:9b}\033[0m"
    echo -e "\033[0;36m\033[1m  Port\033[2m      \033[1;37m${port}\033[0m"

    local hf_found=0
    for M in $MODEL_NAME; do
        if [[ "$M" == hf.co/* ]]; then
            hf_found=1
            break
        fi
    done
    if [ "$hf_found" -eq 1 ]; then
        echo ""
        echo -e "  \033[1;33mℹ️  HF models use short aliases. Use the 'Models' name above, not hf.co/...\033[0m"
    fi
    echo -e "\033[0;35m\033[1m  ${sep}\033[0m"
    echo -e "\033[2m  curl \033[1;33m${url}/v1/models\033[2m\033[0m"
    echo -e "\033[0;35m\033[1m  ${sep}\033[0m"
    echo ""
}

run_tunnel_watchdog() {
    local tunnel_pid="$1"
    local active_type="${2:-${ACTIVE_TUNNEL:-trycloudflare}}"
    local port="${PORT:-8000}"
    local restart_count=0
    local public_fails=0
    local names
    names=$(_parse_tunnel_list "${TUNNEL:-trycloudflare}") || names="trycloudflare"

    while true; do
        sleep 15
        # Dead process (e.g. Pinggy free 60-min expiry closes the ssh),
        # or public URL stops answering while the process lingers.
        local dead=0
        if ! kill -0 "$tunnel_pid" 2>/dev/null; then
            dead=1
        else
            local cur_url http_code
            cur_url=$(cat "${URL_FILE}" 2>/dev/null || true)
            if [ -n "$cur_url" ]; then
                http_code=$(curl -s -o /dev/null -w "%{http_code}" \
                    --connect-timeout 5 --max-time 10 \
                    "${cur_url}/v1/models" 2>/dev/null || true)
                if [ "$http_code" = "200" ] || [ "$http_code" = "429" ]; then
                    public_fails=0
                else
                    public_fails=$((public_fails + 1))
                    [ "$public_fails" -ge 3 ] && dead=1
                fi
            fi
        fi
        [ "$dead" -eq 0 ] && continue

        restart_count=$((restart_count + 1))
        public_fails=0
        echo "⚠️  Tunnel (${active_type}) died/expired (restart #${restart_count}), checking backend..."

        local backend_up=0
        for _ in $(seq 1 5); do
            if curl -s -o /dev/null -w "%{http_code}" \
                   "http://localhost:${port}/v1/models" 2>/dev/null | grep -q "200"; then
                backend_up=1; break
            fi
            sleep 1
        done
        if [ "$backend_up" -eq 0 ]; then
            echo "  ❌ Backend on port ${port} is DOWN. Not restarting tunnel."
            echo "  Check: curl http://localhost:${port}/health"
            tail -10 "${TUNNEL_LOG_FILE}" 2>/dev/null || true
            exit 1
        fi

        if grep -q "429" "${TUNNEL_LOG_FILE}" 2>/dev/null; then
            echo "  ⚠️  Rate limited (429), waiting 30s..."
            sleep 30
        fi
        _kill_tunnel_pid "$tunnel_pid"
        sleep 2

        # Restart the same type first (Pinggy gets a NEW url — republish
        # it loudly). With --all_tunnels true, fall through the list.
        local order="$active_type"
        if [ "${ALL_TUNNELS:-false}" = "true" ] || [ "${ALL_TUNNELS:-false}" = "True" ]; then
            local t
            for t in $names; do
                [ "$t" != "$active_type" ] && order="$order $t"
            done
        fi
        local restarted=0 type
        for type in $order; do
            if try_one_tunnel "$type"; then
                tunnel_pid="$TUNNEL_PID"
                active_type="$ACTIVE_TUNNEL"
                echo ""
                echo "  🔗 NEW TUNNEL URL (${active_type}): ${PUBLIC_URL}/v1"
                print_ragnarok_banner "$PUBLIC_URL" "${MODEL_NAME:-}"
                restarted=1
                break
            fi
        done
        if [ "$restarted" -eq 0 ]; then
            echo "  ❌ Tunnel restart failed for: $order"
            tail -10 "${TUNNEL_LOG_FILE}" 2>/dev/null || true
            exit 1
        fi
    done
}
