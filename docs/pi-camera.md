# Raspberry Pi camera over the local network

FaceGate reads frames with OpenCV, so any source OpenCV can open is a valid
camera: `--camera 0`, a video file, or a network URL such as MJPEG/RTSP.

This document describes the tested setup: a Raspberry Pi streams its CSI
camera as MJPEG bound to loopback, and the laptop reaches it through an SSH
local port-forward. No port is exposed on the LAN and nothing is installed on
the Pi.

## Topology

```text
Pi camera (OV5647)
  -> libcamera-vid (MJPEG, 640x480@60)
  -> ffmpeg mpjpeg HTTP server on 127.0.0.1:8080   [Pi, loopback only]
  -> SSH tunnel (encrypted + key-authenticated)
  -> http://127.0.0.1:8080/stream.mjpg             [laptop]
  -> facegate register/recognize --camera <url>
```

## Requirements

- Pi: Raspberry Pi OS with `libcamera-vid` and `ffmpeg` (both preinstalled on
  Bullseye/Bookworm images), camera enabled, SSH key access from the laptop.
- Laptop: this repository's environment (`uv sync`) and SSH access to the Pi.

## Start / stop

```bash
# Start tunnel + sender (defaults: pi@raspberrypi.local, 640x480@50, port 8080)
PI_HOST=pi@raspberrypi.local ./scripts/pi-camera.sh start

# If the Pi is attached as a USB Ethernet gadget:
PI_HOST=pi@192.168.77.2 ./scripts/pi-camera.sh start

# Check state
./scripts/pi-camera.sh status

# Stop both ends
./scripts/pi-camera.sh stop
```

Environment overrides: `PI_HOST`, `LOCAL_PORT`, `REMOTE_PORT`, `WIDTH`,
`HEIGHT`, `FPS`. Logs: `../logs/pi-tunnel.log` and `../logs/pi-stream.log`
relative to the repository root.

## Use

```bash
FACE_GATE_MODELS_ROOT=/path/to/models uv run facegate recognize \
  --camera http://127.0.0.1:8080/stream.mjpg --headless --device cpu

FACE_GATE_MODELS_ROOT=/path/to/models uv run facegate register \
  --name "Name" --camera http://127.0.0.1:8080/stream.mjpg --headless --device cpu
```

`--reconnect` (default 5 for network URLs, 0 for local devices) and
`--reconnect-delay` (default 1.0 s) control recovery after a dropped stream.

## Communication contract

- Container: HTTP `multipart/x-mixed-replace; boundary=...` (MJPEG).
- Frames: baseline JPEG, BGR 8-bit when decoded by OpenCV, 640x480, ~60 fps.
- Endpoint: `GET /stream.mjpg`, exactly one client per sender instance
  (`ffmpeg -listen 1`); a supervisor loop restarts the sender after a client
  disconnects so the next connection succeeds within ~1-2 s.
- Start: `scripts/pi-camera.sh start`. Stop: `scripts/pi-camera.sh stop`.
- Drop behaviour: `VideoCaptureStream` detects a failed read and retries the
  URL up to `reconnect_attempts` times, waiting `reconnect_delay` seconds
  between attempts. On success the same generator continues yielding frames;
  on exhaustion the stream ends. `register` then raises a capture error and
  `recognize` returns the matches collected so far.
- Security: the HTTP server binds `127.0.0.1` on the Pi; transport is the SSH
  tunnel (key auth, encrypted). No credentials are placed in URLs or files.
- Bandwidth: ~4-5 Mbit/s at 640x480@60 JPEG quality ~80 (measured over Wi-Fi).

## Live dashboard

```bash
FACE_GATE_MODELS_ROOT=/path/to/models .venv/bin/python scripts/live_view.py \
  --camera http://127.0.0.1:8080/stream.mjpg \
  --db /path/to/facegate.db --model-name buffalo_l --det-size 480 --port 8000
```

Open `http://127.0.0.1:8000` for the live annotated feed, counters, an
enrollment box (name + Start) that collects 5 samples without dropping the
stream, and a managed identity list with inline rename/delete. The server binds
loopback only and keeps frames in memory.

## Frame rate

`FPS` (default 50) controls capture and encode rate. Measured on the Pi Zero 2 W
with the OV5647 over Wi-Fi and the SSH tunnel:

- MJPEG 640x480@50: 52-53 fps sustained, ~133% CPU (1.3 cores), 48-60 C
- MJPEG 640x480@60: 61-65 fps while healthy, 150-172% CPU; after repeated
  sender restarts the ISP can fail with `Failed to queue buffer for ISP Input`,
  so 60 is not a stable default on this unit
- H.264 640x480@60: 61 fps, 39% CPU
- H.264 1296x972@30: 29 fps, 27% CPU
- H.264 1920x1080@30: 29 fps, 22% CPU
- SSH tunnel throughput Pi -> laptop: ~1.4 MB/s (11 Mbit/s)

MJPEG at 50 fps is the default: it stays above the 50 fps target, survives
dashboard reconnects, and keeps `throttled=0x0` (48-60 C under sustained load).
The measured end-to-end rate through the dashboard is 52-53 fps at 640x480,
quality 80.

Bottlenecks, in order:

1. Pi MJPEG encoder: software JPEG encoding is the ceiling (~61-65 fps at
   640x480, 1.5 cores). The Pi's H.264 encoder is hardware-backed and much
   cheaper; if CPU or thermals matter, send H.264 and decode on the laptop
   (`ffmpeg -f h264 -i - -f mpjpeg -listen 1 http://127.0.0.1:8080/stream.mjpg`).
2. Dashboard re-encode: the browser needs JPEG, so each frame is re-encoded.
   The frame pump must notify its condition variable after publishing a JPEG;
   without that, clients wait for the 200 ms poll timeout and throughput drops.
3. Sensor mode: 1296x972 and 1080p top out at ~30-42 fps; 640x480 is the only
   mode that reaches 60 fps.

Going beyond ~65 fps would need a different transport (H.264 + hardware decode)
and a dashboard that stops re-encoding every frame.

## Notes

- The Pi Zero 2 W sustains 60 fps MJPEG at ~1.5 cores; inference runs on the
  laptop, so the Pi never sees embeddings or the database.
- `--mirror` / `--flip` apply after decoding, as with a local webcam.
