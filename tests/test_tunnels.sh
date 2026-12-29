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
# Real cloudflared log shape: precheck lines first, then the boxed URL.
cat > "$TUNNEL_LOG_FILE" <<'LOG'
2026-12-29T14:08:07Z INF precheck component="DNS Resolution" status=pass target=region1.v2.argotunnel.com
2026-12-29T14:08:08Z INF |  Your quick Tunnel has been created! Visit it at (it may take some time to be reachable):  |
2026-12-29T14:08:08Z INF |  https://brave-otter-1234.trycloudflare.com                                            |
2026-12-29T14:08:09Z INF Registered tunnel connection connIndex=0 protocol=quic
LOG
check "trycloudflare url from real log" "https://brave-otter-1234.trycloudflare.com" "$(_extract_url_for_type trycloudflare)"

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
_wait_for_tunnel_registration() { return 0; }
_tunnel_local_diagnostics() { return 0; }

TUNNEL="pinggy,bore" ALL_TUNNELS=true start_tunnels 2>/dev/null
check "all_tunnels falls through to bore" "bore" "$ACTIVE_TUNNEL"
check "fallback url" "http://bore.pub:54321" "$PUBLIC_URL"
_kill_tunnel_pid "$TUNNEL_PID"

TUNNEL="pinggy,bore" ALL_TUNNELS=false start_tunnels 2>/dev/null
check "all_tunnels=false still falls back when primary dead" "bore" "$ACTIVE_TUNNEL"
_kill_tunnel_pid "$TUNNEL_PID"
TUNNEL="pinggy" ALL_TUNNELS=false TUNNEL_NO_FALLBACK=true start_tunnels 2>/dev/null
check "TUNNEL_NO_FALLBACK=true fails loudly" "1" "$?"

TUNNEL="trycloudflare" ALL_TUNNELS=false start_tunnels 2>/dev/null
check "default trycloudflare still works" "trycloudflare" "$ACTIVE_TUNNEL"
_kill_tunnel_pid "$TUNNEL_PID"

# ── Quick-tunnel DNS retry: fresh hostname per attempt ──
# A registered quick tunnel whose name never publishes (NXDOMAIN)
# must be retried with a NEW tunnel up to 3 times before pinggy.
CF_COUNT_FILE=/tmp/ragnarok-test-cf-count
_exec_tunnel_type() {
    : > "$TUNNEL_LOG_FILE"
    case "$1" in
        pinggy) echo "https://ok.free.pinggy.net" >> "$TUNNEL_LOG_FILE" ;;
        *)  local n=$(( $(cat "$CF_COUNT_FILE") + 1 )); echo "$n" > "$CF_COUNT_FILE"
            echo "https://name-${n}.trycloudflare.com" >> "$TUNNEL_LOG_FILE" ;;
    esac
    sleep 30 > /dev/null 2>&1 &
    TUNNEL_CHILD_PID=$!
}
# First two Cloudflare names never publish, third one does.
_verify_tunnel_endpoint() {
    case "$1" in
        *name-1*|*name-2*) return 1 ;;
        *) return 0 ;;
    esac
}
echo 0 > "$CF_COUNT_FILE"
TUNNEL="trycloudflare" ALL_TUNNELS=false CLOUDFLARE_RETRY_DELAY=0 start_tunnels 2>/dev/null
check "cloudflare retries fresh tunnels until DNS publishes" "trycloudflare" "$ACTIVE_TUNNEL"
check "cloudflare used third hostname" "https://name-3.trycloudflare.com" "$PUBLIC_URL"
check "cloudflare attempted 3 tunnels" "3" "$(cat "$CF_COUNT_FILE")"
_kill_tunnel_pid "$TUNNEL_PID"
# All Cloudflare attempts fail: pinggy fallback still wins.
_verify_tunnel_endpoint() {
    case "$1" in *trycloudflare*) return 1 ;; *) return 0 ;; esac
}
echo 0 > "$CF_COUNT_FILE"
TUNNEL="trycloudflare" ALL_TUNNELS=false CLOUDFLARE_RETRY_DELAY=0 start_tunnels 2>/dev/null
check "pinggy fallback after cloudflare retries exhausted" "pinggy" "$ACTIVE_TUNNEL"
check "cloudflare exhausted exactly 3 attempts" "3" "$(cat "$CF_COUNT_FILE")"
_kill_tunnel_pid "$TUNNEL_PID"
# Attempts are configurable and clamped.
_verify_tunnel_endpoint() { return 0; }
echo 0 > "$CF_COUNT_FILE"
TUNNEL="trycloudflare" ALL_TUNNELS=false CLOUDFLARE_TUNNEL_ATTEMPTS=1 CLOUDFLARE_RETRY_DELAY=0 start_tunnels 2>/dev/null
check "CLOUDFLARE_TUNNEL_ATTEMPTS=1 means one tunnel" "1" "$(cat "$CF_COUNT_FILE")"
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

# ── Patient tunnel verification (trycloudflare propagation) ──
# Restore the real verifier (mocked above) and mock curl instead:
# edge answers 530 for a while, then /health succeeds.
source scripts/tunnel_common.sh
export TUNNEL_VERIFY_INTERVAL=0
CURL_COUNT_FILE=/tmp/ragnarok-test-curl-count
echo 0 > "$CURL_COUNT_FILE"
curl() {
    local out="" url="" prev=""
    for a in "$@"; do
        [ "$prev" = "-o" ] && out="$a"
        prev="$a"; url="$a"
    done
    local n=$(( $(cat "$CURL_COUNT_FILE") + 1 )); echo "$n" > "$CURL_COUNT_FILE"
    if [ "${CURL_MODE:-ok}" = "dead" ]; then
        echo 'error code: 1033' > "$out"; printf '530'
    elif [ "$n" -le 4 ]; then
        echo '{"error":"edge not ready"}' > "$out"; printf '530'
    elif [ "${CURL_MODE:-ok}" = "forbidden" ]; then
        echo 'forbidden' > "$out"; printf '403'
    else
        echo '{"status":"ready"}' > "$out"; printf '200'
    fi
}
echo 0 > "$CURL_COUNT_FILE"; CURL_MODE=ok _verify_tunnel_endpoint "https://x.trycloudflare.com" 10 2>/dev/null
check "verify retries past 530 until healthy" "0" "$?"
echo 0 > "$CURL_COUNT_FILE"; CURL_MODE=forbidden _verify_tunnel_endpoint "https://x.trycloudflare.com" 10 2>/dev/null
check "verify accepts 403 as reachable origin" "0" "$?"
echo 0 > "$CURL_COUNT_FILE"
VERIFY_LOG=$(CURL_MODE=dead _verify_tunnel_endpoint "https://x.trycloudflare.com" 3 2>&1)
check "verify failure returns 1" "1" "$?"
case "$VERIFY_LOG" in *"530"*"1033"*) check "verify logs last status/body" "yes" "yes" ;;
    *) check "verify logs last status/body" "yes" "no: $VERIFY_LOG" ;; esac
sleep 0.1 & DEAD_PID=$!; wait "$DEAD_PID" 2>/dev/null
_verify_tunnel_endpoint "https://x.trycloudflare.com" 10 "$DEAD_PID" >/dev/null 2>&1
check "verify aborts if tunnel process died" "1" "$?"
# curl 000 from inside Kaggle + registered tunnel = accept with warning
cat > "$TUNNEL_LOG_FILE" <<'LOG'
2026-12-29T14:08:08Z INF |  https://brave-otter-1234.trycloudflare.com  |
2026-12-29T14:08:09Z INF Registered tunnel connection connIndex=0 protocol=quic
LOG
curl() { echo "curl: (6) Could not resolve host" >&2; printf '000'; return 6; }
sleep 30 > /dev/null 2>&1 & LIVE_PID=$!
VERIFY_LOG=$(_verify_tunnel_endpoint "https://brave-otter-1234.trycloudflare.com" 2 "$LIVE_PID" 2>&1)
check "000 self-check with registered tunnel accepted" "0" "$?"
case "$VERIFY_LOG" in *"Tunnel URL: https://brave-otter-1234.trycloudflare.com"*"Could not resolve host"*) check "verify prints URL and curl error" "yes" "yes" ;;
    *) check "verify prints URL and curl error" "yes" "no: $VERIFY_LOG" ;; esac
_kill_tunnel_pid "$LIVE_PID"
# cloudflared must use http2 + IPv4 origin, and registration is required
grep -q 'CLOUDFLARED_PROTOCOL:-http2' scripts/tunnel_common.sh
check "cloudflared forced to http2 by default" "0" "$?"
grep -q 'http://127.0.0.1:${port}' scripts/tunnel_common.sh
check "cloudflared origin is 127.0.0.1 not localhost" "0" "$?"
echo "Your quick Tunnel has been created! https://x.trycloudflare.com" > "$TUNNEL_LOG_FILE"
_tunnel_registered; check "created-only log is NOT registered" "1" "$?"
echo "INF Registered tunnel connection connIndex=0 protocol=http2" >> "$TUNNEL_LOG_FILE"
_tunnel_registered; check "registered log detected" "0" "$?"
sleep 30 > /dev/null 2>&1 & LIVE_PID=$!
_wait_for_tunnel_registration "$LIVE_PID" 4 >/dev/null 2>&1
check "registration wait passes when registered" "0" "$?"
echo "Your quick Tunnel has been created!" > "$TUNNEL_LOG_FILE"
_wait_for_tunnel_registration "$LIVE_PID" 2 >/dev/null 2>&1
check "registration wait fails when never registered" "1" "$?"
_kill_tunnel_pid "$LIVE_PID"
grep -q 'CLOUDFLARE_VERIFY_ATTEMPTS:-20' scripts/tunnel_start.sh
check "cloudflare attempts verify patiently per fresh tunnel" "0" "$?"
grep -q 'CLOUDFLARE_TUNNEL_ATTEMPTS:-3' scripts/tunnel_start.sh
check "cloudflare retries 3 fresh tunnels by default" "0" "$?"

# ── Watchdog must not restart on internal DNS failure ──
# Kaggle cannot resolve its own trycloudflare hostname (curl 000),
# so the old watchdog killed a working tunnel after 3 public-URL
# probes. Alive check is process-only; watchdog source must contain
# no public-URL curl.
source scripts/tunnel_watchdog.sh
sleep 30 > /dev/null 2>&1 & LIVE_PID=$!
_tunnel_alive "$LIVE_PID"; check "watchdog sees live tunnel process" "0" "$?"
_kill_tunnel_pid "$LIVE_PID"; sleep 0.2
_tunnel_alive "$LIVE_PID" 2>/dev/null; check "watchdog sees dead tunnel process" "1" "$?"
if grep -A3 'run_tunnel_watchdog()' scripts/tunnel_watchdog.sh >/dev/null && \
   sed -n '/^run_tunnel_watchdog/,$p' scripts/tunnel_watchdog.sh | grep -q 'cur_url\|public_fails'; then
    check "watchdog never probes public URL" "yes" "no"
else
    check "watchdog never probes public URL" "yes" "yes"
fi


# ── Quick-tunnel name never published in public DNS ──
# Registered + local 200 but NXDOMAIN outside = dead URL. Verify must
# FAIL so start_tunnels falls back to pinggy/bore, not publish it.
cat > "$TUNNEL_LOG_FILE" <<'LOG'
2026-12-29T14:26:27Z INF Registered tunnel connection connIndex=0 protocol=http2
LOG
curl() {
    case "$*" in
        *dns-query*|*dns.google*) printf '{"Status":3}' ;;
        *) echo "curl: (6) Could not resolve host" >&2; printf '000'; return 6 ;;
    esac
}
sleep 30 > /dev/null 2>&1 & LIVE_PID=$!
VERIFY_LOG=$(_verify_tunnel_endpoint "https://ghost-name.trycloudflare.com" 6 "$LIVE_PID" 2>&1)
check "NXDOMAIN quick-tunnel verify fails for fallback" "1" "$?"
case "$VERIFY_LOG" in *"not in public DNS"*) check "NXDOMAIN reason printed" "yes" "yes" ;;
    *) check "NXDOMAIN reason printed" "yes" "no: $VERIFY_LOG" ;; esac
# Same, but public DNS has the record: accept despite internal DNS.
curl() {
    case "$*" in
        *dns-query*|*dns.google*) printf '{"Status":0,"Answer":[{"type":1,"data":"203.0.113.7"}]}' ;;
        *) echo "curl: (6) Could not resolve host" >&2; printf '000'; return 6 ;;
    esac
}
_verify_tunnel_endpoint "https://real-name.trycloudflare.com" 6 "$LIVE_PID" >/dev/null 2>&1
check "public-DNS record accepts despite internal DNS fail" "0" "$?"
_kill_tunnel_pid "$LIVE_PID"
# Detached lifecycle: server, tunnels, watchdog survive cell end.
grep -q 'setsid nohup ./cloudflared' scripts/tunnel_common.sh
check "cloudflared detached with setsid/nohup" "0" "$?"
grep -q 'setsid nohup python3 -m src' start.sh
check "gateway server detached with setsid/nohup" "0" "$?"
grep -q 'setsid nohup bash -c' scripts/tunnel_orchestrate.sh
check "watchdog detached with setsid/nohup" "0" "$?"
grep -q -- '--http-host-header' scripts/tunnel_common.sh
check "cloudflared pins origin Host header" "0" "$?"

[ "$FAIL" -eq 0 ] && echo "ALL TUNNEL TESTS PASSED" || echo "SOME TESTS FAILED"
exit "$FAIL"
