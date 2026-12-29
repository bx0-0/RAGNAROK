#!/bin/bash
# Tunnel arg parsing + fallback-chain tests (mocked tunnel processes).
# Run: bash tests/test_tunnels.sh
set -u
cd "$(dirname "$0")/.."
export PORT=18099
export TUNNEL_LOG_FILE=/tmp/ragnarok-test-tunnel.log
export URL_FILE=/tmp/ragnarok-test-url.txt
source scripts/tunnel_start.sh

FAIL=0
check() { # name expected actual
    if [ "$2" = "$3" ]; then echo "ok - $1"; else
        echo "FAIL - $1: expected [$2] got [$3]"; FAIL=1; fi
}

# ── Name normalization / list parsing ──
check "default list" "trycloudflare" "$(_parse_tunnel_list "")"
check "aliases" "pinggy
bore
localhost
trycloudflare" "$(_parse_tunnel_list "Pinggy, bore, localhost.run, cloudflare")"
_parse_tunnel_list "pinggy,nope" >/dev/null 2>&1
check "unknown tunnel rejected" "1" "$?"

# ── URL extraction per type ──
echo "https://abc-def.free.pinggy.net" > "$TUNNEL_LOG_FILE"
check "pinggy url" "https://abc-def.free.pinggy.net" "$(_extract_url_for_type pinggy)"
echo "https://cc5e9b8da07205.app.lhr.life tunneled" > "$TUNNEL_LOG_FILE"
check "localhost url" "https://cc5e9b8da07205.app.lhr.life" "$(_extract_url_for_type localhost)"
echo "listening at bore.pub:54321" > "$TUNNEL_LOG_FILE"
check "bore url" "http://bore.pub:54321" "$(_extract_url_for_type bore)"
echo "https://pct-drums.trycloudflare.com" > "$TUNNEL_LOG_FILE"
check "trycloudflare url" "https://pct-drums.trycloudflare.com" "$(_extract_url_for_type trycloudflare)"

# ── Fallback chain with mocked tunnels ──
# pinggy: URL appears but health check fails. bore: healthy.
_exec_tunnel_type() {
    : > "$TUNNEL_LOG_FILE"
    case "$1" in
        pinggy) echo "https://dead.free.pinggy.net" >> "$TUNNEL_LOG_FILE" ;;
        bore)   echo "listening at bore.pub:54321" >> "$TUNNEL_LOG_FILE" ;;
        *)      echo "https://ok.trycloudflare.com" >> "$TUNNEL_LOG_FILE" ;;
    esac
    sleep 30 > /dev/null 2>&1 &
    TUNNEL_CHILD_PID=$!
}
_verify_tunnel_endpoint() {
    case "$1" in *pinggy*) return 1 ;; *) return 0 ;; esac
}

TUNNEL="pinggy,bore" ALL_TUNNELS=true start_tunnels 2>/dev/null
check "all_tunnels falls through to bore" "bore" "$ACTIVE_TUNNEL"
check "fallback url" "http://bore.pub:54321" "$PUBLIC_URL"
_kill_tunnel_pid "$TUNNEL_PID"

TUNNEL="pinggy,bore" ALL_TUNNELS=false start_tunnels 2>/dev/null
check "all_tunnels=false fails loudly, no fallback" "1" "$?"

TUNNEL="trycloudflare" ALL_TUNNELS=false start_tunnels 2>/dev/null
check "default trycloudflare still works" "trycloudflare" "$ACTIVE_TUNNEL"
_kill_tunnel_pid "$TUNNEL_PID"

# ── Model status must never kill the launcher (set -e regression) ──
# In strata mode no Ollama server runs, so `ollama ps` fails; the old
# show_model_status propagated that failure and the cell stopped at
# "Checking model status". It must check Strata /v1/models instead
# and always return 0, even when Strata is unreachable.
source scripts/tunnel_healthcheck.sh
( set -e; ENGINE=strata STRATA_BASE_URL=http://127.0.0.1:9 MODEL_NAME=qwen4-35b-a3b-compact show_model_status >/dev/null 2>&1; echo survived )
check "strata status check never exits launcher" "0" "$?"
( set -e; ENGINE=ollama show_model_status >/dev/null 2>&1; echo survived )
check "ollama status check never exits launcher" "0" "$?"
grep -q 'skipping zstd/Ollama' scripts/setup.sh
check "setup skips Ollama install in strata mode" "0" "$?"

[ "$FAIL" -eq 0 ] && echo "ALL TUNNEL TESTS PASSED" || echo "SOME TESTS FAILED"
exit "$FAIL"
