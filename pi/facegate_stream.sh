#!/usr/bin/env bash
# FaceGate Pi camera sender.
#
# Streams the Raspberry Pi camera as an MJPEG HTTP stream bound to loopback.
# Intended to be launched over SSH (stdin), so nothing is installed on the Pi:
#
#   ssh pi@HOST "bash -s -- 8080 640 480 60" < pi/facegate_stream.sh
#
# The laptop reaches it through an SSH local port-forward:
#
#   ssh -N -L 8080:127.0.0.1:8080 pi@HOST
#
# No port is exposed on the LAN and no credentials are stored on the Pi.
set -uo pipefail

PORT="${1:-8080}"
WIDTH="${2:-640}"
HEIGHT="${3:-480}"
FPS="${4:-60}"

CHILD=0

cleanup() {
    if [ "${CHILD}" -ne 0 ]; then
        kill -TERM -- "-${CHILD}" 2>/dev/null || true
        sleep 0.3
        kill -KILL -- "-${CHILD}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM HUP

echo "[facegate-stream] starting on 127.0.0.1:${PORT} (${WIDTH}x${HEIGHT}@${FPS}fps)" >&2
echo "FACE_GATE_STREAM_PID=$$" >&2

while true; do
    setsid bash -c '
        set -o pipefail
        exec -a facegate-cam libcamera-vid -t 0 --inline --codec mjpeg \
            --width '"${WIDTH}"' --height '"${HEIGHT}"' --framerate '"${FPS}"' \
            -o - \
        | exec -a facegate-stream ffmpeg -hide_banner -loglevel error \
            -f mjpeg -i - -c copy -f mpjpeg -listen 1 \
            "http://127.0.0.1:'"${PORT}"'/stream.mjpg"
    ' &
    CHILD=$!
    wait "${CHILD}" || true
    CHILD=0
    echo "[facegate-stream] pipeline ended; restarting in 1s" >&2
    sleep 1
done
