# FaceGate

A high-accuracy, multi-region facial recognition system in Python powered by scaled deep convolutional networks (InsightFace `buffalo_l` ResNet-50 ArcFace + SCRFD 10G) with SQLite persistence and dual CPU/GPU hardware acceleration.

## Project layout

| Directory | What lives there |
|---|---|
| [`server/`](server/) | laptop/server side: the `facegate` package (capture, engine, tracking, PIR state machine, CLI) and the dashboard |
| [`pi/`](pi/) | everything that runs on the Raspberry Pi: PIR gate daemon, hardware diagnostic, legacy MJPEG sender |
| [`pi-config/`](pi-config/) | configuration you apply on the Pi (`facegate.json`) + how to deploy and roll back |
| [`systemd/`](systemd/) | systemd units for both machines and the control scripts (`start_stack.sh`, `pi-camera.sh`, `tunnel_loop.sh`) |
| [`tools/`](tools/) | developer probes and setup helpers (not needed at runtime) |
| `tests/` | pytest suite (101 tests) |
| `models/` | ONNX weights (git-ignored) |

Each directory has its own README with the details.

## Architecture & Features

The system is organized into modular layers designed for high throughput, minimal heap overhead in hot loops, and strict false-positive suppression:

### 1. Dual Hardware Execution: GPU (CUDA/cuDNN) & CPU
- **GPU Acceleration**: Utilizes ONNX Runtime with `CUDAExecutionProvider` dynamically linked to preloaded NVIDIA cuDNN (`libcudnn.so`) and cuBLAS (`libcublas.so`).
  - **Inference Latency**: **~8.6 ms** per 5-crop batched forward pass on NVIDIA GeForce RTX 4070 Laptop GPU (>115 FPS).
- **CPU Execution**: Native `CPUExecutionProvider` fallback (~65 ms per pass).
- **Device Selection**: Switch between hardware via `--device {auto,cpu,gpu}` (default: `auto`).

### 2. High-Capacity Scaled Model Architecture
- **Detector**: `SCRFD 10GF` deep ResNet feature pyramid detector capable of detecting faces across large pose variations and scales with high localization accuracy.
- **Recognizer**: `ResNet-50 ArcFace` (`w600k_r50.onnx`, 174 MB) generating 512-dimensional hypersphere embeddings trained on massive face datasets (WebFace600K/Glint360k).
- **Fallback**: OpenCV `YuNet` + `SFace` (128-d) remains available via `--backend opencv`.

### 3. Multi-Crop & Multi-Region Scanning
To eliminate false positives caused by expression changes, partial occlusions, hairstyles, or asymmetric lighting, feature extraction executes multi-region scanning:
1. **Canonical Aligned Face (112x112)**: Standard landmark-normalized geometry.
2. **Horizontal Mirror Flip (112x112)**: Mitigates side-pose and directional illumination bias.
3. **Periocular / Upper Face (112x112)**: Focuses on eyes, brows, and nasal bridge—the most invariant biometric identifiers.
4. **Core / Central Face (112x112)**: Tight crop isolating internal facial geometry and removing peripheral hair/ear/background noise.
5. **Lower Facial Region (112x112)**: Secondary structure isolating mouth, philtrum, and jawline.

All 5 regions are processed in a single batched ONNX forward evaluation and fused into an L2-normalized 512-dimensional composite embedding:
$$\mathbf{e}_{\text{fused}} = \frac{\sum w_i \mathbf{\hat{e}}_i}{\|\sum w_i \mathbf{\hat{e}}_i\|}$$

### 4. False Positive Suppression
- SFace 128-d models with loose 0.363 thresholds often generate false matches in multi-identity databases.
- The upgraded ResNet-50 ArcFace model increases embedding capacity from 128-d to 512-d.
- Multi-region ensemble weighting suppresses peripheral distractions.
- Default cosine similarity threshold is calibrated to **0.45** (where inter-identity similarities are consistently < 0.25).

### 5. Per-Subject Tracking Warm-up (3 s)
- Detection never starts the instant someone appears. Each subject is first **tracked** for `--tracking-delay` seconds (default **3.0 s**), then detection switches on.
- Tracking uses cheap signals — YuNet at 320 px for faces already in view plus frame differencing for someone who just walked in — so no identity work happens during the warm-up.
- When the subject leaves for longer than the 1.5 s grace window the gate resets, so the **next** person goes through the same tracking phase again.
- The dashboard mirrors the gate exactly: `/status.json` exposes `phase` (`idle` / `tracking` / `detection`), `phase_label`, `detection_active`, and `tracking_remaining_s`, and the HUD shows `AWAITING SUBJECT` → `TRACKING · 2.4s` → `FACE DETECTION ACTIVE`.
- Logic lives in `facegate.tracking.DetectionGate` (+ `PresenceTracker`); pass `tracking_delay=0.0` to disable the warm-up (used by tests and enrollment flows).

### 6. PIR Motion Gate (HC-SR501)
- Motion is detected by hardware, not by pixels: an HC-SR501 PIR drives **BCM GPIO17** (physical pin 11) HIGH when it sees movement.
- The Pi runs `facegate-pir.service` (`pi/pir_gate.py`): while idle the camera is **off** — no libcamera-vid, no frame processing, no polling (idle cost measured at ~0 % CPU).
- Flow: `idle → GPIO17 rising edge → libcamera-vid starts → MJPEG to the dashboard → recognition → inactivity timeout → camera stops → idle`.
- `GET /state.json` on the stream port exposes `state` (`warming` / `idle` / `active`), `level`, `camera_running`, session counters and the live config; `GET /stream.mjpg` keeps the multipart contract and replays a placeholder (`pi/idle.jpg`) at 1 fps while armed, so the dashboard stays connected.
- A HIGH level counts as activity on its own (the sensor holds HIGH after motion), a stuck HIGH is capped by `recognition_timeout_seconds` and then requires a real LOW before re-arming, and repeated motion during an active session never restarts the camera (2 s cooldown on top).
- Configuration is file-based (`pi-config/facegate.json` → `motion_detection.pir`); nothing is hardcoded. Motion only *starts* recognition — it never authorizes anyone.
- Deploy/operate: `PI_HOST=pi@… ./systemd/pi-camera.sh start` (PIR backend, default). Rollback to the always-on stream: `MOTION_BACKEND=stream ./systemd/pi-camera.sh start`.

---

## Requirements & Setup

### Prerequisites
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) package manager
- Webcam accessible at `/dev/video*` (Linux) or index 0 (macOS/Windows)
- (Optional for GPU) NVIDIA GPU with proprietary drivers (Compute capability >= 7.0)

### Installation & Initialization

Run the initialization script to sync dependencies, verify CPU/GPU models, and run automated tests:

```bash
./tools/init.sh
```

Dependencies installed via `uv`:
- `insightface>=2.1`: ResNet-50 ArcFace and SCRFD 10G models
- `onnxruntime-gpu>=1.26,<1.27`: ONNX inference runtime supporting CUDA and CPU (pinned to the CUDA 12.4 line the 550 driver exposes)
- `nvidia-cudnn-cu12`, `nvidia-cublas-cu12`: Prebuilt CUDA/cuDNN shared runtime libraries
- `opencv-python>=5.0`: Computer vision utilities and video capture
- `numpy>=2.4`: Vectorized array and matrix arithmetic
- `pytest>=9.2` (dev): Comprehensive test suite

---

## CLI Usage

### 1. Enrollment Mode (`register`)

Captures video from the webcam, detects a single face, scans multiple regions, averages samples, and stores a 512-d record in SQLite:

```bash
# Enroll using GPU (CUDA):
uv run facegate register --name "Hossein" --device gpu

# Enroll using CPU:
uv run facegate register --name "Hossein" --device cpu

# Automatic device selection (default):
uv run facegate register --name "Hossein"

# Custom camera index or sample count
uv run facegate register --name "Hossein" --camera 0 --samples 5

# Mirror / flip video horizontally (fixes mirrored webcams):
uv run facegate register --name "Hossein" --mirror
# Or with explicit flip direction ('horizontal', 'vertical', 'both'):
uv run facegate register --name "Hossein" --flip horizontal

# Headless mode (no GUI preview)
uv run facegate register --name "Hossein" --headless
```

### 2. Recognition Mode (`recognize`)

Streams frames in real-time, extracts multi-crop embeddings, and performs vectorized matrix multiplication against database records:

```bash
# Real-time recognition on GPU:
uv run facegate recognize --device gpu

# Real-time recognition on CPU:
uv run facegate recognize --device cpu

# Single-match mode (exits upon first match):
uv run facegate recognize --device auto --once

# Adjust cosine similarity threshold (default: 0.45 for ArcFace):
uv run facegate recognize --threshold 0.50

# Run with legacy OpenCV SFace 128-d backend:
uv run facegate recognize --backend opencv

# Mirror / flip video stream horizontally:
uv run facegate recognize --mirror
```

> **Live Preview Controls**: During GUI preview in either `register` or `recognize`, press **`m`** or **`f`** to toggle mirror flip live, or **`q`** / **ESC** to exit.

Output format upon match:
```text
--------------------------------------------------
  [MATCH FOUND]
  Name:       Hossein
  ID:         f83d813d-0f2d-401f-be5b-70bafadca070
  Similarity: 0.7814 (threshold: 0.450)
  Enrolled:   2026-11-13T13:00:09+00:00
--------------------------------------------------
```

### 3. Database Management

```bash
# List all registered identities
uv run facegate list

# Delete an identity by ID
uv run facegate delete --id <UUID>
```

---

## Running Tests

Run the full automated test suite:

```bash
uv run pytest -v
```
