# Developer tools

Not needed at runtime; these are the scripts used while bringing the system up.

| File | What it does |
|---|---|
| `init.sh` | `uv sync` → warm up the engine on CPU/GPU → run the test suite |
| `download_heavy_models.sh` | fetch the InsightFace model bundles into `models/` |
| `face_probe.py` | one-shot detection/recognition probe against a camera or image |
| `live_match_probe.py` | prints matches continuously from a live source (no browser) |
| `pi_link_test.py` | measures the Pi↔laptop link (latency, fps, bitrate) through the tunnel |

```bash
./tools/init.sh
FACE_GATE_MODELS_ROOT=$HOME/facegate/models/insightface uv run python tools/face_probe.py --help
```

`pi_link_test.py` expects the link to be up first (`systemd/pi-camera.sh start`).
