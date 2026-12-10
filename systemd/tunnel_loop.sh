#!/usr/bin/env bash
# Keep the Pi camera tunnel alive.
#
# A phone hotspot drops associations now and then; a bare `ssh -N` dies with the
# socket and never comes back, which the dashboard shows as "camera error" until
# somebody restarts the stack. This loop reconnects within a second or two and
# logs every drop, so a flaky link costs a blink instead of the whole session.
#
# Usage: tunnel_loop.sh <user@host> <local-port> <remote-port>
set -uo pipefail

PI="${1:?usage: tunnel_loop.sh user@host local_port remote_port}"
LOCAL_PORT="${2:-8095}"
REMOTE_PORT="${3:-8095}"

DROP_COUNT=0

while true; do
    started=$(date +%s)
    ssh -N \
        -o BatchMode=yes \
        -o ExitOnForwardFailure=yes \
        -o ConnectTimeout=5 \
        -o ServerAliveInterval=5 \
        -o ServerAliveCountMax=3 \
        -o TCPKeepAlive=yes \
        -o Compression=no \
        -o IPQoS=throughput \
        -c aes128-gcm@openssh.com \
        -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
        "${PI}"
    rc=$?

    elapsed=$(( $(date +%s) - started ))
    DROP_COUNT=$(( DROP_COUNT + 1 ))
    printf '[%s] tunnel down rc=%d after %ds (drop #%d); reconnecting\n' \
        "$(date +%H:%M:%S)" "${rc}" "${elapsed}" "${DROP_COUNT}" >&2

    # Stay up: one second is enough for the Wi-Fi to reassociate; if ssh died
    # instantly (port still held, host unreachable) back off a little more.
    if [ "${elapsed}" -le 2 ]; then sleep 2; else sleep 1; fi
done
