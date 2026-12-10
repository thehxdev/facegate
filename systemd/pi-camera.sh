#!/usr/bin/env bash
# Start/stop the FaceGate Pi camera link (SSH tunnel + camera backend).
#
# Two motion backends:
#   MOTION_BACKEND=pir     (default) the HC-SR501 gate: GPIO17 rising edge starts
#                          libcamera-vid, inactivity stops it. Runs as a systemd
#                          service on the Pi (facegate-pir.service).
#   MOTION_BACKEND=stream  legacy always-on MJPEG sender (rollback path).
#
# Usage:
#   PI_HOST=pi@raspberrypi.local ./systemd/pi-camera.sh start
#   ./systemd/pi-camera.sh status
#   ./systemd/pi-camera.sh stop
#   ./systemd/pi-camera.sh deploy      # push files + unit only, no tunnel
#
# Environment: PI_HOST, LOCAL_PORT, REMOTE_PORT, WIDTH, HEIGHT, FPS, QUALITY,
#              MOTION_BACKEND.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${FACE_GATE_WORK_DIR:-$(cd "${REPO_DIR}/.." && pwd)}"
RUN_DIR="${WORK_DIR}/run"
LOG_DIR="${WORK_DIR}/logs"

PI_HOST="${PI_HOST:-pi@raspberrypi.local}"
LOCAL_PORT="${LOCAL_PORT:-8095}"
REMOTE_PORT="${REMOTE_PORT:-8095}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-480}"
FPS="${FPS:-30}"
QUALITY="${QUALITY:-72}"
MOTION_BACKEND="${MOTION_BACKEND:-pir}"
PIR_DIR="/home/pi/facegate"
PIR_SERVICE="facegate-pir.service"

mkdir -p "${RUN_DIR}" "${LOG_DIR}"

say() { printf '%s\n' "$*"; }
fail() { printf '[ERROR] %s\n' "$*" >&2; }

pid_alive() {
    local pid_file="$1"
    [ -f "${pid_file}" ] || return 1
    local pid
    pid="$(cat "${pid_file}")"
    [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null
}

port_open() {
    ss -ltn 2>/dev/null | grep -q "127.0.0.1:${LOCAL_PORT} "
}

wait_for_port() {
    local i
    for i in $(seq 1 40); do
        port_open && return 0
        sleep 0.25
    done
    return 1
}

remote_port_open() {
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "ss -ltn 2>/dev/null | grep -q ':${REMOTE_PORT} '" 2>/dev/null
}

clear_remote_port() {
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "pkill -f '^facegate-cam ' 2>/dev/null; pkill -f '^facegate-stream ' 2>/dev/null; pkill -f '^facegate-mjpeg ' 2>/dev/null; sudo -n systemctl stop ${PIR_SERVICE} 2>/dev/null; true" \
        >/dev/null 2>&1 || true
    local i
    for i in $(seq 1 20); do
        remote_port_open || return 0
        sleep 0.5
    done
    return 1
}

wait_for_remote_listener() {
    local i
    for i in $(seq 1 40); do
        if remote_port_open; then
            sleep 0.5
            return 0
        fi
        sleep 0.5
    done
    return 1
}

# -- backends ---------------------------------------------------------------

deploy_pir() {
    say "[*] Deploying PIR gate to ${PI_HOST}:${PIR_DIR} ..."
    ssh -o BatchMode=yes "${PI_HOST}" "mkdir -p ${PIR_DIR}"
    scp -q "${REPO_DIR}/pi/pir_gate.py" "${REPO_DIR}/server/src/facegate/pir.py" \
        "${REPO_DIR}/pi-config/facegate.json" "${REPO_DIR}/pi/idle.jpg" \
        "${PI_HOST}:${PIR_DIR}/"
    # pi-config/facegate.json lands as facegate.json; the gate reads config.json.
    ssh -o BatchMode=yes "${PI_HOST}" "cd ${PIR_DIR} && mv -f facegate.json config.json"
    scp -q "${REPO_DIR}/systemd/facegate-pir.service" "${PI_HOST}:/tmp/${PIR_SERVICE}"
    ssh -o BatchMode=yes "${PI_HOST}" \
        "sudo -n cp /tmp/${PIR_SERVICE} /etc/systemd/system/${PIR_SERVICE} && sudo -n systemctl daemon-reload && sudo -n systemctl enable ${PIR_SERVICE} >/dev/null"
    say "[+] Deployed and enabled ${PIR_SERVICE}"
}

pir_up() {
    deploy_pir
    # Restarting the unit re-enters the 60 s warm-up, so only start it when it
    # is not already running; config changes after a deploy need an explicit
    # restart (systemctl restart facegate-pir).
    local active
    active="$(ssh -o BatchMode=yes "${PI_HOST}" "systemctl is-active ${PIR_SERVICE} 2>/dev/null || true" 2>/dev/null || true)"
    if [ "${active}" = "active" ]; then
        say "[*] ${PIR_SERVICE} already running on the Pi; leaving it armed."
    else
        ssh -o BatchMode=yes "${PI_HOST}" "sudo -n systemctl start ${PIR_SERVICE}"
    fi
    if ! wait_for_remote_listener; then
        fail "PIR gate did not bind port ${REMOTE_PORT} on the Pi; check: sudo systemctl status ${PIR_SERVICE}"
        return 1
    fi
    say "[+] PIR gate listening on ${REMOTE_PORT} (camera starts on motion)"
}

pir_down() {
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "sudo -n systemctl stop ${PIR_SERVICE} 2>/dev/null; true" >/dev/null 2>&1 || true
    say "[*] Stopped ${PIR_SERVICE} on the Pi (unit stays enabled for next boot)."
}

legacy_up() {
    say "[*] Starting always-on MJPEG sender on the Pi (${WIDTH}x${HEIGHT}@${FPS}, q=${QUALITY}) ..."
    ssh -o BatchMode=yes "${PI_HOST}" "cat > /tmp/facegate_stream.sh" \
        <"${REPO_DIR}/pi/facegate_stream.sh"
    ssh -o BatchMode=yes "${PI_HOST}" "cat > /tmp/facegate_mjpeg.py" \
        <"${REPO_DIR}/pi/mjpeg_server.py"
    remote_pid=$(ssh -o BatchMode=yes "${PI_HOST}" \
        "setsid nohup bash /tmp/facegate_stream.sh ${REMOTE_PORT} ${WIDTH} ${HEIGHT} ${FPS} ${QUALITY} >>/tmp/facegate_stream.log 2>&1 </dev/null & echo \$!")
    echo "${remote_pid}" >"${RUN_DIR}/pi-stream.pid"
    if ! wait_for_remote_listener; then
        fail "Camera stream did not start on the Pi; see /tmp/facegate_stream.log"
        return 1
    fi
    say "[+] Always-on stream ready."
}

legacy_down() {
    local remote_pid=""
    if [ -f "${RUN_DIR}/pi-stream.pid" ]; then
        remote_pid="$(cat "${RUN_DIR}/pi-stream.pid" 2>/dev/null || true)"
        rm -f "${RUN_DIR}/pi-stream.pid"
    fi
    if [ -n "${remote_pid}" ]; then
        ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
            "kill -TERM -- -${remote_pid} 2>/dev/null; sleep 1; kill -KILL -- -${remote_pid} 2>/dev/null; true" \
            >/dev/null 2>&1 || true
        say "[*] Stopped remote sender group (pgid ${remote_pid})."
    fi
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "pkill -f '^facegate-cam ' 2>/dev/null; pkill -f '^facegate-stream ' 2>/dev/null; pkill -f '^facegate-mjpeg ' 2>/dev/null; true" \
        >/dev/null 2>&1 || true
}

# -- lifecycle --------------------------------------------------------------

start() {
    if pid_alive "${RUN_DIR}/tunnel.pid"; then
        say "[!] Tunnel already running (pid $(cat "${RUN_DIR}/tunnel.pid"))."
        exit 1
    fi

    say "[*] Opening SSH tunnel 127.0.0.1:${LOCAL_PORT} -> ${PI_HOST}:${REMOTE_PORT} ..."
    nohup setsid bash "${SCRIPT_DIR}/tunnel_loop.sh" \
        "${PI_HOST}" "${LOCAL_PORT}" "${REMOTE_PORT}" \
        >>"${LOG_DIR}/pi-tunnel.log" 2>&1 &
    echo $! >"${RUN_DIR}/tunnel.pid"

    if ! wait_for_port; then
        fail "SSH tunnel did not become ready; see ${LOG_DIR}/pi-tunnel.log"
        stop
        exit 1
    fi
    say "[+] Tunnel ready."

    if remote_port_open; then
        say "[!] Port ${REMOTE_PORT} is still bound on the Pi; clearing the old listener."
        if ! clear_remote_port; then
            fail "Port ${REMOTE_PORT} stayed in use on the Pi; stop the old sender manually."
            stop
            exit 1
        fi
    fi

    if [ "${MOTION_BACKEND}" = "pir" ]; then
        pir_up || { stop; exit 1; }
    else
        legacy_up || { stop; exit 1; }
    fi

    if ! wait_for_port; then
        fail "SSH tunnel is not reachable; see ${LOG_DIR}/pi-tunnel.log"
        stop
        exit 1
    fi
    say "[+] Camera link ready: http://127.0.0.1:${LOCAL_PORT}/stream.mjpg"
    say "    PIR state:      http://127.0.0.1:${LOCAL_PORT}/state.json"
}

stop() {
    if [ "${MOTION_BACKEND}" = "pir" ]; then
        pir_down
    else
        legacy_down
    fi

    if pid_alive "${RUN_DIR}/tunnel.pid"; then
        local pid
        pid="$(cat "${RUN_DIR}/tunnel.pid")"
        kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
        say "[*] Stopped local ssh tunnel (pid ${pid})."
    fi
    rm -f "${RUN_DIR}/tunnel.pid"
}

status() {
    if pid_alive "${RUN_DIR}/tunnel.pid"; then
        say "tunnel: running (pid $(cat "${RUN_DIR}/tunnel.pid"))"
    else
        say "tunnel: stopped"
    fi

    local svc
    svc="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "systemctl is-active ${PIR_SERVICE} 2>/dev/null || true" 2>/dev/null || true)"
    say "pir service: ${svc:-unknown}"

    if ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "curl -s --max-time 2 http://127.0.0.1:${REMOTE_PORT}/state.json" 2>/dev/null; then
        echo
    else
        say "state: unreachable on the Pi"
    fi
    if port_open; then
        say "stream: http://127.0.0.1:${LOCAL_PORT}/stream.mjpg (reachable)"
    else
        say "stream: not reachable"
    fi
}

case "${1:-}" in
    start) start ;;
    stop) stop ;;
    status) status ;;
    deploy) deploy_pir ;;
    *) echo "Usage: $0 {start|stop|status|deploy}" >&2; exit 2 ;;
esac
