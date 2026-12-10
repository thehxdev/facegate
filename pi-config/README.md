# Pi configuration (what you change on the device)

Files here are **not executed** — they are copied to the Pi by
[`../systemd/pi-camera.sh`](../systemd) (`deploy` action) whenever the link
starts. On the device they live in `/home/pi/facegate/`.

| Repo path | Device path |
|---|---|
| `facegate.json` | `/home/pi/facegate/config.json` |
| `../pi/pir_gate.py` | `/home/pi/facegate/pir_gate.py` |
| `../server/src/facegate/pir.py` | `/home/pi/facegate/pir.py` |
| `../pi/idle.jpg` | `/home/pi/facegate/idle.jpg` |
| `../systemd/facegate-pir.service` | `/etc/systemd/system/facegate-pir.service` |

## `facegate.json`

```json
{
  "motion_detection": {
    "backend": "pir",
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

| Key | Meaning | Why this value |
|---|---|---|
| `gpio_pin` | BCM number of the PIR output | wiring: OUT → physical pin 11 = BCM 17 |
| `numbering_mode` | `BCM` or `BOARD` | `BCM` matches the wiring table |
| `active_high` | motion = HIGH | HC-SR501 drives the line high |
| `warmup_seconds` | ignore edges after boot | the sensor drifts for ~60 s after power-up |
| `debounce_ms` | edge debounce | kills contact chatter / RF noise |
| `cooldown_seconds` | min gap between a stop and the next camera start | stops libcamera-vid churn |
| `inactivity_timeout_seconds` | LOW for this long ⇒ close the session | trade-off between latency and power |
| `recognition_timeout_seconds` | max continuous HIGH before "stuck sensor" | **must stay above the sensor's Tx hold** (measured 89 s here) |
| `camera_keep_warm` | keep `libcamera-vid` running while idle | `false` = 0 % idle CPU; `true` = instant frames but ~1.1 core burned |

`camera.*` is read by `pir_gate.py`'s CLI defaults only when flags are absent;
the unit passes `--port 8095` explicitly.

## Apply a change

```bash
# 1) edit facegate.json here, then push + restart (restart re-enters the 60 s warm-up)
./systemd/pi-camera.sh deploy
ssh pi@raspberrypi.local 'sudo systemctl restart facegate-pir'

# 2) verify
ssh pi@raspberrypi.local 'curl -s localhost:8095/state.json' | python3 -m json.tool
```

`pi-camera.sh start` only *starts* the unit when it is not already running, so a
normal laptop-side start does not throw the gate back into warm-up.

## Rollback

```bash
# back to the always-on sender, no PIR involved
MOTION_BACKEND=stream ./systemd/pi-camera.sh start

# or disable the gate on the device
ssh pi@raspberrypi.local 'sudo systemctl disable --now facegate-pir'
```

Nothing outside `/home/pi/facegate/` and `/etc/systemd/system/facegate-pir.service`
is modified on the Pi.
