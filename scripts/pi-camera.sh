#!/usr/bin/env bash
# Start/stop the FaceGate Pi camera link (SSH tunnel + loopback MJPEG sender).
#
# Nothing is installed on the Pi: libcamera-vid and ffmpeg are preinstalled on
# Raspberry Pi OS, and the sender script is fed over SSH stdin.
#
# Usage:
#   PI_HOST=pi@10.108.168.231 ./scripts/pi-camera.sh start
#   ./scripts/pi-camera.sh status
#   ./scripts/pi-camera.sh stop
#
# Environment overrides: PI_HOST, LOCAL_PORT, REMOTE_PORT, WIDTH, HEIGHT, FPS.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${FACE_GATE_WORK_DIR:-$(cd "${REPO_DIR}/.." && pwd)}"
RUN_DIR="${WORK_DIR}/run"
LOG_DIR="${WORK_DIR}/logs"

PI_HOST="${PI_HOST:-pi@10.108.168.231}"
LOCAL_PORT="${LOCAL_PORT:-8080}"
REMOTE_PORT="${REMOTE_PORT:-8080}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-480}"
FPS="${FPS:-60}"

mkdir -p "${RUN_DIR}" "${LOG_DIR}"

pid_alive() {
    local pid_file="$1"
    [ -f "${pid_file}" ] || return 1
    local pid
    pid="$(cat "${pid_file}")"
    [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null
}

port_open() {
    # Inspect the listen table; connecting would consume ffmpeg's single client slot.
    ss -ltn 2>/dev/null | grep -q "127.0.0.1:${LOCAL_PORT} "
}

wait_for_port() {
    local i
    for i in $(seq 1 40); do
        if port_open; then return 0; fi
        sleep 0.25
    done
    return 1
}

wait_for_remote_listener() {
    # The local -L listener accepts connections even when the Pi side refuses,
    # so verify the MJPEG server itself inside the Pi.
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "for i in \$(seq 1 40); do ss -ltn 2>/dev/null | grep -q ':${REMOTE_PORT} ' && exit 0; sleep 0.25; done; exit 1" \
        >/dev/null 2>&1
}

start() {
    if pid_alive "${RUN_DIR}/tunnel.pid"; then
        echo "[!] Tunnel already running (pid $(cat "${RUN_DIR}/tunnel.pid"))."
        exit 1
    fi

    echo "[*] Opening SSH tunnel 127.0.0.1:${LOCAL_PORT} -> ${PI_HOST}:${REMOTE_PORT} ..."
    nohup ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -N \
        -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "${PI_HOST}" \
        >>"${LOG_DIR}/pi-tunnel.log" 2>&1 &
    echo $! >"${RUN_DIR}/tunnel.pid"

    if ! wait_for_port; then
        echo "[ERROR] SSH tunnel did not become ready; see ${LOG_DIR}/pi-tunnel.log" >&2
        stop
        exit 1
    fi
    echo "[+] Tunnel ready."

    if ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "ss -ltn 2>/dev/null | grep -q ':${REMOTE_PORT} '"; then
        echo "[ERROR] Port ${REMOTE_PORT} is already in use on the Pi; stop the old sender first." >&2
        stop
        exit 1
    fi

    echo "[*] Starting MJPEG sender on the Pi (${WIDTH}x${HEIGHT}@${FPS}) ..."
    : >"${LOG_DIR}/pi-stream.log"
    nohup ssh -o BatchMode=yes "${PI_HOST}" \
        "setsid bash -s -- ${REMOTE_PORT} ${WIDTH} ${HEIGHT} ${FPS}" \
        <"${REPO_DIR}/pi/facegate_stream.sh" \
        >>"${LOG_DIR}/pi-stream.log" 2>&1 &
    echo $! >"${RUN_DIR}/pi-stream.pid"

    if ! wait_for_remote_listener; then
        echo "[ERROR] Camera stream did not start on the Pi; see ${LOG_DIR}/pi-stream.log" >&2
        stop
        exit 1
    fi
    if ! wait_for_port; then
        echo "[ERROR] SSH tunnel is not reachable; see ${LOG_DIR}/pi-tunnel.log" >&2
        stop
        exit 1
    fi
    echo "[+] Camera stream ready: http://127.0.0.1:${LOCAL_PORT}/stream.mjpg"
}

stop() {
    local pid_file pid
    for pid_file in "${RUN_DIR}/pi-stream.pid" "${RUN_DIR}/tunnel.pid"; do
        if pid_alive "${pid_file}"; then
            pid="$(cat "${pid_file}")"
            kill "${pid}" 2>/dev/null || true
            echo "[*] Stopped local ssh (pid ${pid})."
        fi
        rm -f "${pid_file}"
    done

    # Stop the remote sender by process-group id (recorded in the log).
    local remote_pid=""
    if [ -f "${LOG_DIR}/pi-stream.log" ]; then
        remote_pid="$(sed -n 's/^FACE_GATE_STREAM_PID=\([0-9][0-9]*\).*/\1/p' "${LOG_DIR}/pi-stream.log" | tail -1)"
    fi
    if [ -n "${remote_pid}" ]; then
        ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
            "kill -TERM -- -${remote_pid} 2>/dev/null; sleep 1; kill -KILL -- -${remote_pid} 2>/dev/null; true" \
            >/dev/null 2>&1 || true
        echo "[*] Stopped remote sender group (pgid ${remote_pid})."
    fi

    # Narrow fallback: only processes whose argv[0] is our exec -a name.
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "pkill -f '^facegate-cam ' 2>/dev/null; pkill -f '^facegate-stream ' 2>/dev/null; true" \
        >/dev/null 2>&1 || true
}

status() {
    if pid_alive "${RUN_DIR}/tunnel.pid"; then
        echo "tunnel: running (pid $(cat "${RUN_DIR}/tunnel.pid"))"
    else
        echo "tunnel: stopped"
    fi
    if pid_alive "${RUN_DIR}/pi-stream.pid"; then
        echo "sender: running (pid $(cat "${RUN_DIR}/pi-stream.pid"))"
    else
        echo "sender: stopped"
    fi
    if port_open; then
        echo "stream: http://127.0.0.1:${LOCAL_PORT}/stream.mjpg (reachable)"
    else
        echo "stream: not reachable"
    fi
}

case "${1:-}" in
    start) start ;;
    stop) stop ;;
    status) status ;;
    *) echo "Usage: $0 {start|stop|status}" >&2; exit 2 ;;
esac
