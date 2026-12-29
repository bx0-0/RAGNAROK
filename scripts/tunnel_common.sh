#!/bin/bash
#
# tunnel_common.sh — Shared helpers for all tunnel scripts.
# Source this instead of duplicating cloudflared launch / URL extraction logic.
#
# Required env vars (set by config/settings.env or start.sh):
#   PORT, TUNNEL_LOG_FILE, URL_FILE
#

# ── Launch a new cloudflared tunnel process ──
# Returns the PID on stdout. Handles 429 rate-limit backoff automatically.
_launch_cloudflared() {
    local port="${PORT:-8000}"
    _exec_cloudflared "$port"
    local pid=$!
    sleep 4

    if ! kill -0 "$pid" 2>/dev/null; then
        local log_content
        log_content=$(cat "${TUNNEL_LOG_FILE}" 2>/dev/null || true)
        if echo "$log_content" | grep -q "429"; then
            echo "" >&2
            echo "  ⚠️  Cloudflare rate limited (429). Waiting 30s before retry..." >&2
            pkill -9 -f cloudflared 2>/dev/null || true
            sleep 30
            _launch_cloudflared  # recurse
            return
        else
            echo "" >&2
            echo "  ❌ cloudflared failed to start" >&2
            echo "$log_content" >&2
            exit 1
        fi
    fi
    echo "$pid"
}

# ── Raw exec (no wait, no retry) — for watchdog inline restarts ──
_exec_cloudflared() {
    local port="${1:-${PORT:-8000}}"
    # Force HTTP/2 over TCP by default: QUIC (UDP 7844) is unreliable
    # on Kaggle/Colab networks — precheck can pass yet the tunnel
    # never registers, so the printed URL never opens from outside.
    # 127.0.0.1 (not localhost) avoids an IPv6 ::1 origin miss when
    # the gateway binds IPv4 0.0.0.0 only.
    # setsid+nohup+closed stdin: survive the notebook cell ending /
    # being interrupted (Kaggle kills the cell's process group; a
    # plain `&` child dies with it and the URL goes dead outside
    # even though it registered and local checks were 200).
    setsid nohup ./cloudflared tunnel \
        --protocol "${CLOUDFLARED_PROTOCOL:-http2}" \
        --url "http://127.0.0.1:${port}" \
        --http-host-header "127.0.0.1" \
        --metrics 127.0.0.1:8282 \
        --no-autoupdate \
        > "${TUNNEL_LOG_FILE}" 2>&1 < /dev/null &
}

# ── Has cloudflared actually registered with the edge? ──
# "Your quick Tunnel has been created" only means a hostname was
# allocated; without a registered connection the URL is dead from
# outside (error 1033 / NXDOMAIN), so never accept that alone.
_tunnel_registered() {
    grep -qiE 'Registered tunnel connection|Connection .* registered' \
        "${TUNNEL_LOG_FILE}" 2>/dev/null
}

# ── Wait until cloudflared registers; print diagnostics ──
_wait_for_tunnel_registration() {
    local pid="${1:-}" timeout="${2:-${TUNNEL_REGISTER_TIMEOUT:-60}}"
    local elapsed=0
    while [ "$elapsed" -lt "$timeout" ]; do
        if _tunnel_registered; then
            echo "  ├─ cloudflared registered: $(grep -iE 'Registered tunnel connection' "${TUNNEL_LOG_FILE}" | tail -1)" >&2
            return 0
        fi
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "  ├─ ❌ cloudflared died before registering" >&2
            tail -10 "${TUNNEL_LOG_FILE}" 2>/dev/null >&2 || true
            return 1
        fi
        sleep 2; elapsed=$((elapsed + 2))
    done
    echo "  ├─ ❌ cloudflared never registered within ${timeout}s (protocol=${CLOUDFLARED_PROTOCOL:-http2}); URL would not open from outside" >&2
    grep -iE 'ERR|Failed|Retrying|Switching|Registered' "${TUNNEL_LOG_FILE}" 2>/dev/null | tail -10 >&2 || true
    return 1
}

# ── Local origin diagnostics (proves FastAPI side before blaming tunnel) ──
_tunnel_local_diagnostics() {
    local port="${PORT:-8000}" path code
    for path in /health /v1/models; do
        code=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 3 --max-time 5 \
               "http://127.0.0.1:${port}${path}" 2>/dev/null || echo 000)
        echo "  ├─ local GET http://127.0.0.1:${port}${path} -> ${code}" >&2
    done
}

# ── Wait for the tunnel URL to appear in logs ──
# Prints URL on stdout; returns 1 on timeout.
_wait_for_tunnel_url() {
    local timeout="${1:-60}"
    local elapsed=0

    while [ "$elapsed" -lt "$timeout" ]; do
        local found_url
        found_url=$(_extract_url_from_logs)
        if [ -n "$found_url" ]; then
            _write_url_file "$found_url"
            echo "$found_url"
            return 0
        fi
        sleep 2
        elapsed=$((elapsed + 2))
        printf "\033[0;36m.\033[0m" >&2
    done
    return 1
}

# ── Extract URL from cloudflared log file ──
_extract_url_from_logs() {
    _extract_url_for_type "${ACTIVE_TUNNEL:-trycloudflare}"
}

# ── Normalize a tunnel name (aliases -> canonical) ──
# trycloudflare | pinggy | bore | localhost (localhost.run)
_normalize_tunnel_name() {
    case "$(echo "$1" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')" in
        trycloudflare|cloudflare|cf) echo "trycloudflare" ;;
        pinggy) echo "pinggy" ;;
        bore) echo "bore" ;;
        localhost|localhost.run|localhostrun|lhr) echo "localhost" ;;
        *) echo "" ;;
    esac
}

# ── Parse a comma list into normalized names, one per line ──
# Returns 1 (and prints the bad name to stderr) on an unknown tunnel.
_parse_tunnel_list() {
    local raw="${1:-trycloudflare}" item name
    local IFS=','
    for item in $raw; do
        name=$(_normalize_tunnel_name "$item")
        if [ -z "$name" ]; then
            echo "Unknown tunnel: $item (valid: trycloudflare, pinggy, bore, localhost)" >&2
            return 1
        fi
        echo "$name"
    done
}

# ── Extract the public URL for a tunnel type from its log ──
_extract_url_for_type() {
    case "$1" in
        pinggy)
            grep -oP 'https://[a-zA-Z0-9_\-\.]+\.free\.pinggy\.net' \
                "${TUNNEL_LOG_FILE}" 2>/dev/null | head -1 || true ;;
        localhost)
            grep -oP 'https://[a-zA-Z0-9_\-]+\.app\.lhr\.life' \
                "${TUNNEL_LOG_FILE}" 2>/dev/null | tail -1 || true ;;
        bore)
            local hp
            hp=$(grep -oP 'listening at \K[^[:space:]]+' \
                "${TUNNEL_LOG_FILE}" 2>/dev/null | tail -1 || true)
            [ -n "$hp" ] && echo "http://${hp}" || true ;;
        *)
            grep -oP 'https://[a-zA-Z0-9_\-]+\.trycloudflare\.com' \
                "${TUNNEL_LOG_FILE}" 2>/dev/null | tail -1 || true ;;
    esac
}

# ── Download bore binary if missing (like cloudflared in setup.sh) ──
_ensure_bore() {
    if [ -x "./bore" ]; then return 0; fi
    echo "  ├─ Downloading bore..." >&2
    local url="https://github.com/ekzhang/bore/releases/download/v0.5.2/bore-v0.5.2-x86_64-unknown-linux-musl.tar.gz"
    if curl -fsSL "$url" -o /tmp/bore.tar.gz 2>/dev/null && tar -xzf /tmp/bore.tar.gz -C . bore 2>/dev/null; then
        chmod +x ./bore
        return 0
    fi
    echo "  ❌ Could not download bore" >&2
    return 1
}

# ── Raw exec of one tunnel type; sets TUNNEL_CHILD_PID ──
# NOTE: not run in a subshell, so $! is the real tunnel process.
_exec_tunnel_type() {
    local type="$1" port="${PORT:-8000}"
    : > "${TUNNEL_LOG_FILE}"
    case "$type" in
        pinggy)
            # No account. Free tunnels expire after 60 minutes and the
            # URL changes on every reconnect (watchdog republishes it).
            setsid nohup ssh -p 443 -T \
                -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
                -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
                -o ExitOnForwardFailure=yes -o ConnectTimeout=15 \
                -R "0:localhost:${port}" free.pinggy.io \
                > "${TUNNEL_LOG_FILE}" 2>&1 < /dev/null &
            ;;
        localhost)
            # localhost.run, no account (nokey). Needs outbound TCP 22.
            setsid nohup ssh -T \
                -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
                -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
                -o ExitOnForwardFailure=yes -o ConnectTimeout=15 \
                -R "80:localhost:${port}" nokey@localhost.run \
                > "${TUNNEL_LOG_FILE}" 2>&1 < /dev/null &
            ;;
        bore)
            _ensure_bore || return 1
            setsid nohup ./bore local "${port}" --to bore.pub \
                > "${TUNNEL_LOG_FILE}" 2>&1 < /dev/null &
            ;;
        *)
            _exec_cloudflared "$port"
            ;;
    esac
    TUNNEL_CHILD_PID=$!
}

# ── Kill a tunnel process (and its children) ──
_kill_tunnel_pid() {
    local pid="$1"
    [ -n "$pid" ] || return 0
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill "$pid" 2>/dev/null || true
    sleep 1
    kill -9 "$pid" 2>/dev/null || true
}

# ── Wait for URL of a given type; prints URL, 1 on timeout/death ──
_wait_for_tunnel_url_type() {
    local type="$1" pid="$2" timeout="${3:-60}" elapsed=0 found_url
    while [ "$elapsed" -lt "$timeout" ]; do
        found_url=$(_extract_url_for_type "$type")
        if [ -n "$found_url" ]; then
            _write_url_file "$found_url"
            echo "$found_url"
            return 0
        fi
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            return 1
        fi
        sleep 2
        elapsed=$((elapsed + 2))
        printf "\033[0;36m.\033[0m" >&2
    done
    return 1
}

# ── Write URL to file ──
_write_url_file() {
    echo "$1" > "${URL_FILE}"
}


# ── Does the hostname exist in PUBLIC DNS? ──
# Quick-tunnel names are provisioned asynchronously: cloudflared can
# register and local origin checks can be 200 while the
# *.trycloudflare.com record is still NXDOMAIN for the whole
# internet (known provisioning delays), so the URL "does not open
# from outside". The notebook resolver cannot tell us (it fails for
# these names inside Kaggle either way), so ask public DNS-over-
# HTTPS resolvers directly. Returns 0 = record exists, 1 = NXDOMAIN
# / no answer (name not published), 2 = DoH unreachable (unknown).
_public_dns_resolves() {
    local host="$1" resp
    resp=$(curl -s --connect-timeout 5 --max-time 10 \
        -H 'accept: application/dns-json' \
        "https://cloudflare-dns.com/dns-query?name=${host}&type=A" 2>/dev/null) || resp=""
    if [ -z "$resp" ]; then
        resp=$(curl -s --connect-timeout 5 --max-time 10 \
            "https://dns.google/resolve?name=${host}&type=A" 2>/dev/null) || resp=""
    fi
    [ -n "$resp" ] || return 2
    printf '%s' "$resp" | python3 -c '
import sys, json
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(2)
if d.get("Answer"):
    sys.exit(0)
sys.exit(1)
'
}

# ── Surface origin-side errors from the tunnel log ──
_tunnel_origin_errors() {
    local lines
    lines=$(grep -iE 'ERR|Unable to reach the origin|connection refused|Retrying connection' \
        "${TUNNEL_LOG_FILE}" 2>/dev/null | tail -5 || true)
    if [ -n "$lines" ]; then
        echo "  ├─ tunnel log errors:" >&2
        printf '%s\n' "$lines" | sed 's/^/  │   /' >&2
    fi
}

# ── Verify the tunnel endpoint responds ──
# trycloudflare hostnames often need well over 30s for DNS/edge
# propagation after the URL is printed, even though the local server
# is already healthy. Killing the tunnel after ~15 quick tries (the
# old behaviour) threw away working tunnels, so verify patiently:
# alternate /health and /v1/models, log the last status/body seen,
# and only give up after TUNNEL_VERIFY_ATTEMPTS tries. 401/403/429
# also prove the request reached an HTTP origin, so they count as
# reachable. Optional $3 = tunnel PID; abort early only if it died.
_verify_tunnel_endpoint() {
    local url="$1"
    local max_attempts="${2:-${TUNNEL_VERIFY_ATTEMPTS:-45}}"
    local pid="${3:-}"
    local interval="${TUNNEL_VERIFY_INTERVAL:-2}"
    local attempt path http_code body_file body_snippet last="no response yet"
    local curl_err_file curl_rc curl_err saw_http=0 dns_fails=0
    echo "" >&2
    echo "  ├─ Tunnel URL: ${url}" >&2
    body_file=$(mktemp "${TMPDIR:-/tmp}/ragnarok-verify.XXXXXX" 2>/dev/null || echo /tmp/ragnarok-verify.$$)
    curl_err_file=$(mktemp "${TMPDIR:-/tmp}/ragnarok-verify-err.XXXXXX" 2>/dev/null || echo /tmp/ragnarok-verify-err.$$)

    for attempt in $(seq 1 "$max_attempts"); do
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "" >&2
            echo "  ├─ Tunnel process exited during verification (last: ${last})" >&2
            rm -f "$body_file" "$curl_err_file"
            return 1
        fi
        if [ $((attempt % 2)) -eq 1 ]; then path="/health"; else path="/v1/models"; fi
        http_code=$(curl -sS -o "$body_file" -w "%{http_code}" \
                     --connect-timeout 5 --max-time 10 \
                     "${url}${path}" 2>"$curl_err_file"); curl_rc=$?
        curl_err=$(head -c 200 "$curl_err_file" 2>/dev/null | tr '\n\r' '  ' || true)
        [ -n "$http_code" ] && [ "$http_code" != "000" ] && saw_http=1
        [ "$curl_rc" -eq 6 ] && dns_fails=$((dns_fails + 1))
        # Inside Kaggle the hostname may never resolve locally even
        # though the tunnel is registered and fine from outside;
        # do not burn 90s proving that five times is enough.
        if [ "$dns_fails" -ge 5 ] && _tunnel_registered; then
            # Registered + local 200 is NOT proof the name exists
            # outside: quick-tunnel DNS provisioning can lag or
            # never land, leaving an NXDOMAIN URL. Ask public DNS.
            local host="${url#https://}"; host="${host%%/*}"
            _public_dns_resolves "$host"; local dns_rc=$?
            if [ "$dns_rc" -eq 0 ]; then
                echo "" >&2
                echo "  ├─ ⚠️  Self-check cannot resolve ${url} inside this notebook," >&2
                echo "  │   but public DNS has the record and cloudflared is registered." >&2
                rm -f "$body_file" "$curl_err_file"
                return 0
            elif [ "$dns_rc" -eq 2 ]; then
                echo "" >&2
                echo "  ├─ ⚠️  Public DNS check unreachable; cloudflared is registered," >&2
                echo "  │   publishing ${url} for outside test." >&2
                rm -f "$body_file" "$curl_err_file"
                return 0
            fi
            # NXDOMAIN in public DNS: keep waiting for provisioning
            # until attempts run out, then fail so the caller falls
            # back to pinggy/bore instead of publishing a dead URL.
            if [ $((dns_fails % 10)) -eq 5 ]; then
                echo "" >&2
                echo "  ├─ ${host} not in public DNS yet (quick-tunnel provisioning); waiting..." >&2
                echo -ne "  ├─ Verifying endpoint" >&2
            fi
        fi
        body_snippet=$(head -c 160 "$body_file" 2>/dev/null | tr '\n\r' '  ' || true)
        last="GET ${url}${path} -> ${http_code:-000} (curl exit ${curl_rc}${curl_err:+: ${curl_err}})${body_snippet:+ body: ${body_snippet}}"
        case "$http_code" in
            200|401|403|429)
                rm -f "$body_file" "$curl_err_file"
                return 0
                ;;
        esac
        if [ $((attempt % 10)) -eq 0 ]; then
            echo "" >&2
            echo "  ├─ Still verifying (${attempt}/${max_attempts}, last: ${last})" >&2
            echo -ne "  ├─ Verifying endpoint" >&2
        fi
        sleep "$interval"
        printf "\033[0;36m.\033[0m" >&2
    done
    echo "" >&2
    echo "  ├─ Verification gave up after ${max_attempts} tries (last: ${last})" >&2
    # Kaggle often cannot resolve/reach its own trycloudflare hostname
    # from inside the notebook (curl 000 / DNS) even though the tunnel
    # is registered and reachable from outside. If we never got any
    # HTTP answer, the process is alive and cloudflared logged a
    # registered connection, accept with a loud warning instead of
    # killing a probably-working tunnel.
    local final_host="${url#https://}"; final_host="${final_host%%/*}"
    _public_dns_resolves "$final_host"; local final_dns_rc=$?
    if [ "$final_dns_rc" -eq 1 ]; then
        echo "  ├─ ❌ ${final_host} never appeared in public DNS; URL would not open from outside" >&2
        _tunnel_origin_errors
        rm -f "$body_file" "$curl_err_file"
        return 1
    fi
    if [ "$saw_http" -eq 0 ] && [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null \
       && _tunnel_registered "${TUNNEL_LOG_FILE}" 2>/dev/null; then
        echo "  ├─ ⚠️  Self-check could not reach ${url} from inside this notebook," >&2
        echo "  │   but the tunnel process is alive and registered with Cloudflare." >&2
        echo "  │   Publishing the URL anyway; test it from outside Kaggle." >&2
        rm -f "$body_file" "$curl_err_file"
        return 0
    fi
    rm -f "$body_file" "$curl_err_file"
    return 1
}

# ── Extract health status from /health endpoint (robust) ──
# Uses python3 one-liner instead of fragile grep/cut.
_get_health_status() {
    local port="${PORT:-8000}"
    python3 -c "
import sys, json
try:
    data = open('/dev/stdin').read()
    status = json.loads(data).get('status', '')
    print(status)
except Exception:
    print('')
" < <(curl -s --connect-timeout 3 --max-time 5 "http://localhost:${port}/health" 2>/dev/null || true)
}
