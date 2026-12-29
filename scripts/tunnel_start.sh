#!/bin/bash
#
# Start a tunnel (trycloudflare | pinggy | bore | localhost) with an
# optional fallback chain.
# Requires: PORT, URL_FILE, TUNNEL_LOG_FILE env vars.
#
#   TUNNEL      comma list in try-order, e.g. "pinggy,bore,trycloudflare"
#               (default: trycloudflare — unchanged behaviour)
#   ALL_TUNNELS true  = if a tunnel fails its health check, kill it and
#                       try the next one in the list
#               false = only the first tunnel, fail loudly (default)
#

source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/tunnel_common.sh"

# ── Try ONE tunnel type: launch, wait for URL, verify /v1/models ──
# On success sets TUNNEL_PID, PUBLIC_URL, ACTIVE_TUNNEL; returns 0.
# On failure kills the process and returns 1.
try_one_tunnel() {
    local type="$1"
    echo -ne "  ├─ Starting ${type} tunnel" >&2
    if ! _exec_tunnel_type "$type"; then
        echo " ❌" >&2
        return 1
    fi
    local pid="$TUNNEL_CHILD_PID"
    local url
    url=$(_wait_for_tunnel_url_type "$type" "$pid" 60) || url=""
    if [ -z "$url" ]; then
        echo " ❌ (no URL)" >&2
        tail -5 "${TUNNEL_LOG_FILE}" 2>/dev/null >&2 || true
        _kill_tunnel_pid "$pid"
        return 1
    fi
    echo "" >&2
    echo "  ├─ ${type} URL: ${url}" >&2
    _tunnel_local_diagnostics
    if [ "$type" = "trycloudflare" ]; then
        echo -ne "  ├─ Waiting for cloudflared registration" >&2
        if ! _wait_for_tunnel_registration "$pid"; then
            _kill_tunnel_pid "$pid"
            return 1
        fi
    fi
    echo -ne "  ├─ Verifying ${type} endpoint" >&2
    sleep 2
    # Patient verify (~90s+): trycloudflare DNS/edge propagation can
    # lag far behind the printed URL; do not kill a live tunnel early.
    if ! _verify_tunnel_endpoint "$url" "${TUNNEL_VERIFY_ATTEMPTS:-45}" "$pid"; then
        echo " ❌ (health check failed)" >&2
        _tunnel_origin_errors
        _kill_tunnel_pid "$pid"
        return 1
    fi
    echo " ✅" >&2
    TUNNEL_PID="$pid"
    PUBLIC_URL="$url"
    ACTIVE_TUNNEL="$type"
    export TUNNEL_PID PUBLIC_URL ACTIVE_TUNNEL
    return 0
}

# ── Try one tunnel type, retrying fresh quick tunnels ──
# Cloudflare quick-tunnel DNS provisioning is asynchronous and can
# lag or never land for a given hostname (registered + local 200,
# yet NXDOMAIN for the whole internet; known delays since Dec 2026,
# cloudflared issue 1835). One dead name must not lose Cloudflare
# entirely: kill it and roll a NEW quick tunnel (new hostname) up
# to CLOUDFLARE_TUNNEL_ATTEMPTS times (default 3) before the caller
# falls back to pinggy/bore. Each attempt verifies for fewer tries
# than a lone tunnel (CLOUDFLARE_VERIFY_ATTEMPTS, default 20) so
# three attempts cost about what one patient 45-try verify did.
# A named tunnel would avoid this but needs a Cloudflare account +
# domain + token, so it stays opt-in future work, not the default.
try_tunnel_type() {
    local type="$1"
    if [ "$type" != "trycloudflare" ]; then
        try_one_tunnel "$type"
        return $?
    fi
    local attempts="${CLOUDFLARE_TUNNEL_ATTEMPTS:-3}"
    case "$attempts" in ''|*[!0-9]*) attempts=3 ;; esac
    [ "$attempts" -lt 1 ] && attempts=1
    [ "$attempts" -gt 5 ] && attempts=5
    local verify="${TUNNEL_VERIFY_ATTEMPTS:-${CLOUDFLARE_VERIFY_ATTEMPTS:-20}}"
    local attempt
    for attempt in $(seq 1 "$attempts"); do
        [ "$attempts" -gt 1 ] && \
            echo "  ├─ Cloudflare quick tunnel attempt ${attempt}/${attempts} (fresh hostname each time)" >&2
        if TUNNEL_VERIFY_ATTEMPTS="$verify" try_one_tunnel "$type"; then
            return 0
        fi
        if [ "$attempt" -lt "$attempts" ]; then
            echo "  ├─ Quick-tunnel name did not publish; rolling a new one..." >&2
            sleep "${CLOUDFLARE_RETRY_DELAY:-5}"
        fi
    done
    echo "  ├─ Cloudflare quick tunnel failed ${attempts} time(s); falling back" >&2
    return 1
}

# ── Start tunnels honouring TUNNEL list + ALL_TUNNELS ──
start_tunnels() {
    local list_raw="${TUNNEL:-trycloudflare}"
    local all="${ALL_TUNNELS:-false}"
    local names
    names=$(_parse_tunnel_list "$list_raw") || return 1

    local first=1 type tried=" "
    for type in $names; do
        if [ "$first" -eq 0 ] && [ "$all" != "true" ] && [ "$all" != "True" ]; then
            break
        fi
        first=0
        tried="${tried}${type} "
        if try_tunnel_type "$type"; then
            return 0
        fi
        if [ "$all" = "true" ] || [ "$all" = "True" ]; then
            echo "  ├─ ${type} failed, trying next tunnel..." >&2
        fi
    done
    # A dead primary tunnel helps nobody: even with all_tunnels=false,
    # fall back to the other free tunnels unless explicitly disabled.
    if [ "${TUNNEL_NO_FALLBACK:-false}" != "true" ]; then
        for type in pinggy bore localhost trycloudflare; do
            case "$tried" in *" ${type} "*) continue ;; esac
            echo "  ├─ Primary tunnel failed; falling back to ${type}..." >&2
            if try_tunnel_type "$type"; then
                return 0
            fi
        done
    fi
    echo "❌ No tunnel could be established (tried: ${list_raw}, all_tunnels=${all})" >&2
    return 1
}

# ── Back-compat wrappers (old names) ──
start_tunnel() {
    _exec_tunnel_type "${ACTIVE_TUNNEL:-trycloudflare}"
    echo "$TUNNEL_CHILD_PID"
}
wait_for_tunnel_url() { _wait_for_tunnel_url "${1:-60}"; }
verify_tunnel_endpoint() { _verify_tunnel_endpoint "$1"; }
