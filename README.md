# FaceGate

A PIR-triggered face-recognition gate. A Raspberry Pi Zero 2 W keeps its camera
off until an HC-SR501 motion sensor fires, then streams MJPEG over an SSH
tunnel. The laptop does the recognition (InsightFace SCRFD + ArcFace), stores
identities in SQLite and serves a live local dashboard.

Nothing listens on the LAN and no frames are stored: the Pi binds its stream to
`127.0.0.1`, the laptop reaches it through `ssh -L`, and the dashboard binds
`127.0.0.1:8000`.

## How the pieces fit

```
Pi Zero 2 W                                      Laptop
───────────                                      ──────
HC-SR501 ──GPIO17──► pi/pir_gate.py              facegate dashboard :8000
                         │ spawns                  │ reader thread
                         ▼                         ▼
                    libcamera-vid ──MJPEG──► ssh -L 8095 ──► VideoCaptureStream
                         │ 127.0.0.1:8095                        │
                         └── /state.json                         ▼
                                                          FacePipeline
                                                   (presence → 3 s warm-up →
                                                    detect → embed → match)
                                                               │
                                                       FaceEngine + SQLite
```

Both frontends use the same `FacePipeline`: the CLI (`facegate recognize`) adds
a preview window and console output; the dashboard adds HTTP, threading and the
HUD. There is no second copy of the recognition loop.

## Repository map

| Path | What lives there |
|---|---|
| `src/facegate/` | the installable package; all laptop-side logic |
| `src/facegate/cli.py` | `facegate` entry point: register, recognize, dashboard, list, delete, models |
| `src/facegate/dashboard.py` | HTTP server + reader/inference/display threads |
| `src/facegate/dashboard.html` | single-page HUD (shipped as package data) |
| `src/facegate/pipeline.py` | one frame → presence → warm-up gate → detect → embed → match |
| `src/facegate/service.py` | CLI enrollment and previewable recognition |
| `src/facegate/engine.py` | InsightFace/OpenCV backends, multi-crop embeddings, matching |
| `src/facegate/capture.py` | camera/file/URL capture with reconnect |
| `src/facegate/tracking.py` | `DetectionGate` (3 s warm-up) + `PresenceTracker` |
| `src/facegate/database.py` | SQLite identity store |
| `src/facegate/model_manager.py` | model catalog, download, install, delete |
| `src/facegate/cuda_utils.py` | CUDA library preload and execution-provider selection |
| `src/facegate/overlays.py` | drawing shared by the CLI preview and dashboard stream |
| `src/facegate/pir.py` | PIR/camera config + `MotionSession` (also copied to the Pi) |
| `pi/` | Pi-only daemons: PIR gate and hardware diagnostic |
| `pi-config/facegate.json` | the config deployed to `/home/pi/facegate/config.json` |
| `systemd/` | units, tunnel loop, deploy/start scripts |
| `tools/` | developer probes (not needed at runtime) |
| `tests/` | pytest suite |

## Quick start (laptop)

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/) and a camera or a
stream URL.

```bash
uv sync
uv run facegate models list                 # see what is installed
uv run facegate models install antelopev2_34g
uv run facegate register --name "Amir" --device gpu
uv run facegate recognize --device gpu
```

The default model is `antelopev2_34g` (SCRFD-34G detector + ResNet-100 ArcFace,
512-d). If it is missing, `FaceEngine` falls back to the best installed pack;
it never mutates the model directory during startup.

### Model packs

| Pack | Detector | Recognizer | Use |
|---|---|---|---|
| `antelopev2_34g` | SCRFD-34G | ResNet-100 ArcFace (512-d) | default / highest accuracy |
| `buffalo_34g` | SCRFD-34G | ResNet-50 ArcFace (512-d) | stronger detector, lighter recognizer |
| `antelopev2` | SCRFD-10G | ResNet-100 ArcFace (512-d) | strong recognizer |
| `buffalo_l` | SCRFD-10G | ResNet-50 ArcFace (512-d) | balanced |
| `opencv` | YuNet | SFace (128-d) | lightweight fallback (`--backend opencv`) |

```bash
uv run facegate models install all          # every pack
uv run facegate models install buffalo_l
uv run facegate models delete buffalo_l
```

Model locations: InsightFace packs live under `FACE_GATE_MODELS_ROOT`
(default `~/.insightface`, packs in `…/models/`). The optional OpenCV models
use `FACE_GATE_OPENCV_MODELS` or `~/.insightface/opencv`; an existing
`./models/` directory is still honored.

### CLI

```bash
# enroll with a different camera / sample count
uv run facegate register --name "Amir" --camera 1 --samples 7

# headless recognition, exit on the first match
uv run facegate recognize --headless --once --device gpu

# lower/raise the cosine threshold (default depends on the model)
uv run facegate recognize --threshold 0.50

# legacy OpenCV backend
uv run facegate recognize --backend opencv

# mirror a webcam, or choose the flip direction
uv run facegate register --name "Amir" --mirror
uv run facegate recognize --flip vertical

# disable the 3 s per-subject warm-up
uv run facegate recognize --tracking-delay 0

# identity management
uv run facegate list
uv run facegate delete --id <UUID>
```

During a preview window, press `m`/`f` to toggle mirroring and `q`/ESC to stop.

### Dashboard

```bash
uv run facegate dashboard \
  --camera http://127.0.0.1:8095/stream.mjpg \
  --db facegate.db --device auto --port 8000
```

The normal deployment starts it through `systemd/start_stack.sh`, which also
opens the tunnel and checks CUDA. Endpoints:

| Path | Purpose |
|---|---|
| `/` | HUD page (annotated MJPEG + counters + identity list) |
| `/status.json` | state, device, model, phase, detection counters, last match, enrollment progress |
| `/stream.mjpg` | annotated multipart MJPEG |
| `/identities` | JSON identity list |
| `POST /enroll` | `{"name": "...", "samples": 5}` — enroll without dropping the stream |
| `POST /enroll/cancel` | abort pending enrollment |
| `PATCH /identities/<id>` | rename (`{"name": "..."}`) |
| `DELETE /identities/<id>` | delete |

The HUD mirrors the gate phases exactly: `AWAITING SUBJECT` → `TRACKING · 2.4s`
→ `FACE DETECTION ACTIVE`.

## Recognition behavior

1. **Presence** — cheap YuNet at 320 px plus frame differencing. No identity
   work happens here.
2. **Warm-up** — each subject is tracked for `--tracking-delay` seconds
   (default 3.0). Brief dropouts up to 1.5 s keep the phase; longer absence
   resets the gate, so the next person gets a fresh warm-up.
3. **Detection + identity** — SCRFD detects faces, each face is aligned, five
   regions (full, mirrored, periocular, core, lower) are embedded in one
   batched forward pass and fused into one L2-normalized 512-d vector.
4. **Matching** — vectorized cosine similarity against compatible SQLite
   records. Default thresholds: 0.48 for `antelope*` packs, 0.45 for other
   InsightFace packs, 0.363 for OpenCV SFace.

The gate is the single source of truth for `idle` / `tracking` / `detection`;
the CLI preview and `/status.json` both read its snapshot.

## Pi gate

Wiring (BCM numbering): HC-SR501 `OUT → GPIO17` (physical pin 11), `VCC → 5V`
(pin 2), `GND → pin 6`. The Pi runs `pir_gate.py` on its system Python 3.9; the
only third-party import is `RPi.GPIO`, which ships with the image.

| Situation | Behaviour |
|---|---|
| boot / service start | `warming` for `warmup_seconds`; edges ignored, camera off |
| warm-up ends | `idle`; if the sensor is already HIGH, one session starts |
| rising edge while idle | `active`, `libcamera-vid` spawned, first frame in ~0.1–0.9 s |
| more edges while active | session continues, camera is not restarted |
| sensor stays HIGH | counts as activity (the sensor holds HIGH for seconds) |
| level LOW for `inactivity_timeout_seconds` | `idle`, camera terminated, port stays bound |
| HIGH beyond `recognition_timeout_seconds` | treated as a stuck sensor; a real LOW is required before re-arming |
| motion within `cooldown_seconds` of a stop | session arms, camera start is delayed |

Motion only *starts* capture. It never authenticates or authorizes anyone.

### Configuration (`pi-config/facegate.json`)

```json
{
  "motion_detection": {
    "pir": {
      "enabled": true,
      "gpio_pin": 17,
      "numbering_mode": "BCM",
      "active_high": true,
      "warmup_seconds": 60,
      "debounce_ms": 100,
      "cooldown_seconds": 2,
      "inactivity_timeout_seconds": 10,
      "recognition_timeout_seconds": 120,
      "camera_keep_warm": false
    }
  },
  "camera": { "width": 640, "height": 480, "fps": 30, "jpeg_quality": 72, "http_port": 8095 }
}
```

| Key | Meaning |
|---|---|
| `enabled` | master switch; `false` refuses to start (use `--always-on` to bypass the PIR) |
| `gpio_pin`, `numbering_mode`, `active_high` | wiring contract: BCM 17, motion = HIGH |
| `warmup_seconds` | ignore edges after boot; the HC-SR501 drifts for ~60 s |
| `debounce_ms` | edge debounce for chatter / RF noise |
| `cooldown_seconds` | minimum gap between a stop and the next camera start |
| `inactivity_timeout_seconds` | LOW for this long closes the session |
| `recognition_timeout_seconds` | max continuous HIGH before "stuck sensor" (must stay above the sensor's Tx hold, measured 89 s here) |
| `camera_keep_warm` | keep `libcamera-vid` running while idle (0 % idle CPU when false) |

The `camera` block supplies defaults for the daemon CLI flags; explicit flags
win. The unit passes `--port 8095` explicitly.

### Endpoints (Pi, loopback only)

```bash
curl -s http://127.0.0.1:8095/state.json     # state, level, camera, counters, config
curl -s http://127.0.0.1:8095/stream.mjpg    # MJPEG; placeholder at 1 fps while armed
curl -s http://127.0.0.1:8095/healthz        # "ok"
```

`state.json` reports `state` (`warming` / `idle` / `active`), `always_on`,
`level`, `camera_running`, `camera_frames`, sessions, motion events, forced
timeouts, camera starts, warm-up remaining, active time and the live config.
While idle the stream replays a placeholder (optional `idle.jpg` next to the
daemon, otherwise a generated black frame), so the dashboard stays connected.

### Deploy / operate

From the laptop:

```bash
./systemd/pi-camera.sh start      # deploy files + unit, open tunnel, PIR mode
./systemd/pi-camera.sh status
./systemd/pi-camera.sh stop
./systemd/pi-camera.sh deploy     # push files + unit only
```

`PI_HOST` overrides `pi@raspberrypi.local`; `FACE_GATE_WORK_DIR` overrides the
working directory used for `run/` and `logs/`.

On the Pi:

```bash
sudo systemctl status facegate-pir
sudo journalctl -u facegate-pir -f
python3 /home/pi/facegate/pir_diag.py --warmup 60 --duration 120
```

`pir_diag.py` configures the pin as input, refuses an output pin, waits for
stabilization, logs every edge, and prints edge counts, longest HIGH and CPU
cost. Measured on this unit: `HIGH ≈ 89 s, LOW ≈ 2–3 s`, i.e. the Tx
potentiometer is near maximum. For a gate, turn Tx to ~1/4 (2–3 s), Rx to mid,
and fit the `H` jumper so the output stays high while somebody stands in front.

### Always-on fallback

If the PIR is unavailable, run the same daemon without GPIO:

```bash
MOTION_BACKEND=stream ./systemd/pi-camera.sh start
```

This disables the systemd unit, starts `pir_gate.py --always-on` on the Pi, and
keeps `libcamera-vid` up. The MJPEG and `/state.json` contracts are identical;
`state.json` reports `always_on: true`, and the process logs to
`/tmp/facegate-gate.log`. Switch back with `./systemd/pi-camera.sh start`
(default `pir`).

### Transport notes

- MJPEG 640×480 @ 30 fps, JPEG q72 ⇒ ~4–6 Mbit/s active, ~150 kbit/s armed.
- Port **8095**: port 8080 cannot be bound on this Pi (`EADDRINUSE` with no
  visible socket).
- The gate keeps the listener open permanently; idle traffic is one placeholder
  frame per second.
- Wi-Fi power save is disabled on both ends (it caused multi-second stalls).
- Measured: 52–53 fps at 640×480@50 q80 cost ~1.3 cores; 30 fps q72 keeps
  thermal headroom (`throttled=0x0`, 44–62 °C) and the 2.4 GHz hotspot stable.

## systemd (laptop)

```bash
cp systemd/facegate-stack.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now facegate-stack
systemctl --user status facegate-stack
journalctl --user -u facegate-stack -f
```

`facegate-stack.service` expects the repo at `~/facegate/repo`; `start_stack.sh`
uses `~/facegate` for `state/`, `models/insightface/`, `run/` and `logs/`.
It checks CUDA, repairs the Pi link if needed, then execs:

```bash
PYTHONPATH=src .venv/bin/python -m facegate dashboard --camera … --db …
```

The Pi unit uses `Restart=always` with a 5-tries-in-120 s start limit: a
transient crash is retried, a permanent GPIO failure stops instead of looping.

Logs: `logs/stack.log` (unit stdout/stderr), `logs/pi-tunnel.log`; on the Pi,
journald for the gate and `/tmp/facegate-gate.log` in always-on mode.

## GPU notes

`--device auto` uses CUDA when `CUDAExecutionProvider` is available and
otherwise CPU; `--device gpu` fails loudly instead of silently falling back.
The 550 driver exposes CUDA 12.4, so `pyproject.toml` pins the `nvidia-*-cu12`
wheels to 12.4 and `onnxruntime-gpu<1.27`. Newer wheels fail with
`CUDA failure 999` at `cudaSetDevice`. `cuda_utils.preload_cuda_libraries()`
loads cuBLAS/cuDNN/cuRAND/cuFFT/NVRTC from the installed wheels, so no
system-wide CUDA install is needed.

## Development

```bash
uv run pytest -v          # 110 tests
./tools/init.sh           # sync, warm up CPU/GPU engine, run tests
```

| Tool | Purpose |
|---|---|
| `tools/init.sh` | sync, engine smoke test, full test suite |
| `tools/face_probe.py` | one-shot detection probe against a camera/image/stream |
| `tools/live_match_probe.py` | print similarities from a live source, no browser |
| `tools/pi_link_test.py` | measure the tunnel and exercise reconnect (link must be up) |

The code is plain modules with no framework: `pipeline.py` is the integration
point for a new frontend, `engine.py` for a new model backend, `database.py` for
a different store.

## Troubleshooting

- **`No module named facegate`** — run through `uv run` (the project is
  installed) or set `PYTHONPATH=src` when calling `.venv/bin/python` directly.
- **`models list` says not installed** — `uv run facegate models install <pack>`.
  `FaceEngine` falls back to the best installed pack but will not download one.
- **Dashboard shows `camera error`** — check `./systemd/pi-camera.sh status`;
  the tunnel log is `logs/pi-tunnel.log`, the Pi gate is journald.
- **Gate ignores motion for a minute after restart** — that is
  `warmup_seconds`; the HC-SR501 needs it.
- **`CUDA failure 999`** — a CUDA 12.5+ wheel slipped in; `uv sync` back to the
  pinned 12.4 line.
- **Port 8095 already bound on the Pi** — `./systemd/pi-camera.sh stop` stops
  both the unit and the always-on process before starting again.

Privacy: embeddings and names stay in the local SQLite file; frames live in
memory on both machines and are never written to disk.
