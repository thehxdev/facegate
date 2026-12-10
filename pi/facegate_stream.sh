#!/usr/bin/env bash
# FaceGate Pi camera sender.
#
# Streams the Raspberry Pi camera as an MJPEG HTTP stream bound to loopback.
# Intended to be launched over SSH (stdin), so nothing is installed on the Pi:
#
#   ssh pi@HOST "bash -s -- 8095 640 480 30 72" < pi/facegate_stream.sh
#
# The laptop reaches it through an SSH local port-forward:
#
#   ssh -N -L 8095:127.0.0.1:8095 pi@HOST
#
# No port is exposed on the LAN and no credentials are stored on the Pi.
set -uo pipefail

PORT="${1:-8095}"
WIDTH="${2:-640}"
HEIGHT="${3:-480}"
# 30 fps keeps the airtime low enough for a 2.4 GHz hotspot; the detector does
# not need more, and every extra frame is another chance for a retransmit.
FPS="${4:-30}"
# MJPEG quality: 72 is visually indistinguishable from 80 at 640x480 but ~35%
# smaller, which matters far more on Wi-Fi than on disk.
QUALITY="${5:-72}"

CHILD=0

cleanup() {
    if [ "${CHILD}" -ne 0 ]; then
        kill -TERM -- "-${CHILD}" 2>/dev/null || true
        sleep 0.3
        kill -KILL -- "-${CHILD}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM HUP

echo "[facegate-stream] starting on 127.0.0.1:${PORT} (${WIDTH}x${HEIGHT}@${FPS}fps, q=${QUALITY})" >&2
echo "FACE_GATE_STREAM_PID=$$" >&2

while true; do
    setsid bash -c '
        set -o pipefail
        exec -a facegate-cam libcamera-vid -t 0 --inline --codec mjpeg \
            --width '"${WIDTH}"' --height '"${HEIGHT}"' --framerate '"${FPS}"' \
            --quality '"${QUALITY}"' \
            -o - \
        | exec -a facegate-mjpeg python3 /tmp/facegate_mjpeg.py '"${PORT}"' 127.0.0.1
    ' &
    CHILD=$!

    # ffmpeg 4.3 occasionally never opens its HTTP listen socket: the mjpeg
    # demuxer keeps rescanning a partial first frame while the camera streams
    # into the pipe, so the process stays alive but never binds. Nothing can
    # connect to it, and it would sit there forever. Watchdog: if the port is
    # not listening after 15 s, restart the pipeline.
    ready=0
    for _ in $(seq 1 30); do
        if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then ready=1; break; fi
        kill -0 "${CHILD}" 2>/dev/null || break
        sleep 0.5
    done
    if [ "${ready}" -eq 0 ]; then
        echo "[facegate-stream] no listener after 15s; restarting pipeline" >&2
        kill -TERM -- "-${CHILD}" 2>/dev/null || true
        sleep 0.5
        kill -KILL -- "-${CHILD}" 2>/dev/null || true
    fi

    wait "${CHILD}" || true
    CHILD=0
    echo "[facegate-stream] pipeline ended; restarting in 1s" >&2
    sleep 1
done
