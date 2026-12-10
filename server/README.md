# Server side — inference, dashboard, shared library

Runs **on the laptop / server**, not on the Pi. Owns face detection,
recognition, the SQLite identity database and the web dashboard.

```
stream URL (Pi over the SSH tunnel)
        │
        ▼
  capture.py ──► service.py ──► engine.py ──► ONNX models (CUDA or CPU)
                    │                │
                    │             tracking.py  (per-subject 3 s warm-up)
                    ▼
              dashboard/live_view.py :8000 ──► browser
```

## Layout

```
server/
├── src/facegate/          # the installable package (uv build root is server/src)
│   ├── capture.py         # VideoCaptureStream: URL/file/device, reconnect, short network timeouts
│   ├── service.py         # recognize() loop: tracking gate → detection → matching → callbacks
│   ├── engine.py          # InsightFace wrapper (SCRFD det + ArcFace 512-d)
│   ├── tracking.py        # DetectionGate + PresenceTracker (idle → tracking 3 s → detection)
│   ├── pir.py             # PirConfig + MotionSession (shared with the Pi gate)
│   ├── database.py        # SQLite identities (embeddings, names)
│   ├── model_manager.py   # model download/verification
│   ├── cuda_utils.py      # provider resolution, "CUDA failure 999" handling
│   ├── cli.py             # `facegate register|recognize|list|delete`
│   └── __init__.py        # exports + main()
└── dashboard/
    ├── live_view.py       # HTTP server: live annotated MJPEG, /status.json, enroll/rename/delete
    └── live_view.html     # single-page HUD (AWAITING SUBJECT → TRACKING · 2.4s → FACE DETECTION ACTIVE)
```

## Run

```bash
uv sync                                   # env + CUDA 12.4 pinned wheels
uv run facegate register --name "Amir" --device gpu
uv run facegate recognize --device gpu
```

Dashboard (normally started by [`../systemd/start_stack.sh`](../systemd)):

```bash
FACE_GATE_MODELS_ROOT=$HOME/facegate/models/insightface \
.venv/bin/python server/dashboard/live_view.py \
  --camera http://127.0.0.1:8095/stream.mjpg \
  --db $HOME/facegate/state/facegate.db \
  --model-name buffalo_l --det-size 480 --port 8000 --device gpu
```

## Endpoints of the dashboard

| Path | Purpose |
|---|---|
| `/` | HUD page (MJPEG + counters + identity list) |
| `/status.json` | machine-readable state: `state`, `device`, `phase`, `phase_label`, `detection_active`, `tracking_remaining_s`, `faces`, `infer_ms`, `capture_fps`, `view_fps`, `identities` |
| `/identities` | JSON identity list |
| `/enroll` | POST `name=…` — capture 5 samples without dropping the stream |
| `/delete`, `/rename` | identity management |
| `/enroll/cancel` | abort a pending enrollment |

## Device selection

`--device auto|gpu|cpu`. `auto` asks `cuda_utils.resolve_execution_providers`.
On this machine the driver (550.x) exposes CUDA 12.4, so `pyproject.toml` pins
the `nvidia-*-cu12` wheels to 12.4 and `onnxruntime-gpu<1.27`; anything newer
fails with `CUDA failure 999` at `cudaSetDevice`. If CUDA is not usable the
dashboard logs the reason, falls back to CPU and says so — it never silently
pretends to use the GPU.

## Tests

```bash
FACE_GATE_MODELS_ROOT=$HOME/facegate/models/insightface .venv/bin/python -m pytest -q
```

101 tests: capture/stream reconnects, CLI, CUDA resolution, database, engine,
model manager, service loop, tracking gate, PIR state machine, dashboard
(`/status.json` phase transitions and HUD text), end-to-end.
