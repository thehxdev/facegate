#!/usr/bin/env bash
# Bring up the FaceGate stack: Pi camera link + dashboard.
#
#   ./systemd/start_stack.sh                  # Pi over mDNS (default host below)
#   PI_HOST=pi@10.0.0.5 ./systemd/start_stack.sh
#
# GPU is used when CUDA is actually usable; otherwise it falls back to CPU and
# says so. The dashboard binds 127.0.0.1:8000 only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${FACE_GATE_WORK_DIR:-$(cd "${REPO_DIR}/.." && pwd)}"

PI_HOST="${PI_HOST:-pi@raspberrypi.local}"
DASH_PORT="${DASH_PORT:-8000}"
# Port 8080 is unusable on this Pi: bind() fails with EADDRINUSE even though no
# socket is visible in ss, and ffmpeg then never opens its listen socket.
STREAM_PORT="${STREAM_PORT:-8095}"
MODEL_NAME="${MODEL_NAME:-antelopev2_34g}"
DET_SIZE="${DET_SIZE:-480}"

export FACE_GATE_MODELS_ROOT="${FACE_GATE_MODELS_ROOT:-${WORK_DIR}/models/insightface}"
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "[*] GPU check"
if "${REPO_DIR}/.venv/bin/python" - <<'PY'
import ctypes, sys
cu = ctypes.CDLL("libcuda.so.1")
rc = cu.cuInit(0)
n = ctypes.c_int()
rc2 = cu.cuDeviceGetCount(ctypes.byref(n))
sys.exit(0 if rc == 0 and rc2 == 0 and n.value > 0 else 1)
PY
then
    DEVICE=gpu
    echo "[+] CUDA is reachable"
else
    DEVICE=cpu
    echo "[!] CUDA is NOT usable on this boot (see dmesg | grep Xid); using CPU"
fi

echo "[*] Camera link"
# Two things can break independently: the sender on the Pi and the ssh tunnel on
# the laptop. A stale ssh -L keeps the local port open after the remote sender
# dies, and the reverse (Pi alive, tunnel gone) leaves the Pi healthy but the
# dashboard with nothing to read. So check both, and require real headers.
pi_ok() {
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${PI_HOST}" \
        "ss -ltn 2>/dev/null | grep -q ':${STREAM_PORT} '" 2>/dev/null
}

local_ok() {
    "${REPO_DIR}/.venv/bin/python" - "${STREAM_PORT}" <<'PY' 2>/dev/null
import socket, sys
port = int(sys.argv[1])
try:
    s = socket.create_connection(("127.0.0.1", port), timeout=2)
    s.sendall(b"GET /stream.mjpg HTTP/1.0\r\n\r\n")
    head = s.recv(64)
    s.close()
    sys.exit(0 if head.startswith(b"HTTP/1.") and b" 200" in head else 1)
except OSError:
    sys.exit(1)
PY
}

link_ok() {
    pi_ok && local_ok
}

if ! link_ok; then
    # Clear a leftover tunnel/sender pair before starting, otherwise the port
    # is reported "already in use" on the Pi and the tunnel is never recreated.
    PI_HOST="${PI_HOST}" "${SCRIPT_DIR}/pi-camera.sh" stop >/dev/null 2>&1 || true
    sleep 3
    if ! LOCAL_PORT="${STREAM_PORT}" REMOTE_PORT="${STREAM_PORT}" PI_HOST="${PI_HOST}" \
            "${SCRIPT_DIR}/pi-camera.sh" start; then
        echo "[!] start failed; resetting the link and retrying"
        PI_HOST="${PI_HOST}" "${SCRIPT_DIR}/pi-camera.sh" stop || true
        sleep 5
        LOCAL_PORT="${STREAM_PORT}" REMOTE_PORT="${STREAM_PORT}" PI_HOST="${PI_HOST}" \
            "${SCRIPT_DIR}/pi-camera.sh" start
    fi
fi

echo "[*] Dashboard on http://127.0.0.1:${DASH_PORT} (device=${DEVICE}, stream=${STREAM_PORT})"
exec "${REPO_DIR}/.venv/bin/python" -m facegate dashboard \
    --camera "http://127.0.0.1:${STREAM_PORT}/stream.mjpg" \
    --db "${WORK_DIR}/state/facegate.db" \
    --model-name "${MODEL_NAME}" --det-size "${DET_SIZE}" --port "${DASH_PORT}" --device "${DEVICE}"
