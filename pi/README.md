# Raspberry Pi side — camera, PIR gate, transport

Everything in this directory runs **on the Raspberry Pi** (Pi Zero 2 W, Raspbian
11, system Python 3.9 — no virtualenv, no third-party packages beyond RPi.GPIO,
which ships with the image).

```
PIR (HC-SR501, BCM17) ──edge──► pir_gate.py ──spawns──► libcamera-vid
                                    │                      │
                                    │                   MJPEG frames
                                    ▼                      ▼
                                /state.json          /stream.mjpg :8095
                                    └────── SSH tunnel ──────► laptop
```

Nothing is exposed on the LAN: the HTTP server binds `127.0.0.1:8095` and the
laptop reaches it through `ssh -L`.

## Files

| File | Role |
|---|---|
| `pir_gate.py` | the daemon: GPIO edge → camera on demand, HTTP `/stream.mjpg` + `/state.json`, graceful shutdown |
| `pir_diag.py` | standalone hardware check (pin mode, warm-up, edge log with timestamps, CPU cost) |
| `mjpeg_server.py` | legacy always-on sender used by the `stream` fallback path |
| `facegate_stream.sh` | legacy supervisor: `libcamera-vid \| mjpeg_server.py` with restart loop |
| `idle.jpg` | 640×480 placeholder replayed at 1 fps while the gate is armed |

The PIR config lives in [`../pi-config/facegate.json`](../pi-config) and is
copied to `/home/pi/facegate/config.json` at deploy time. The systemd unit is
[`../systemd/facegate-pir.service`](../systemd).

## How the gate decides

| Situation | Behaviour |
|---|---|
| boot / service start | `warming` for `warmup_seconds` (60 s): GPIO is read, edges are ignored, camera stays off |
| warm-up ends | → `idle`; if the sensor is already HIGH, one session starts immediately |
| rising edge while idle | → `active`, `libcamera-vid` spawned, first frame in ~0.1–0.9 s |
| more edges while active | session continues, camera is **not** restarted |
| sensor stays HIGH | counts as activity (the HC-SR501 holds HIGH for seconds), no edge needed |
| level LOW for `inactivity_timeout_seconds` | → `idle`, camera terminated, port stays bound |
| HIGH for longer than `recognition_timeout_seconds` | treated as a stuck sensor: session closed, a real LOW edge is required before re-arming |
| motion < `cooldown_seconds` after a stop | session arms, camera start is delayed by the remaining cooldown |

Motion only *starts* capture. It never authenticates, authorises or unlocks
anything — that stays in the server pipeline.

## Endpoints

```bash
curl -s http://127.0.0.1:8095/state.json     # gate + camera state (also reachable through the tunnel)
curl -s http://127.0.0.1:8095/stream.mjpg    # multipart MJPEG, one placeholder frame/s while idle
curl -s http://127.0.0.1:8095/healthz        # "ok"
```

`/state.json` fields: `state` (`warming`/`idle`/`active`), `level`,
`camera_running`, `camera_frames`, `sessions`, `motion_events`,
`forced_timeouts`, `camera_starts`, `warmup_remaining`, `active_for`, `config`.

## Operate

From the laptop (deploys files + unit, then starts/stops the link):

```bash
./systemd/pi-camera.sh start                              # PIR backend (default)
./systemd/pi-camera.sh status
./systemd/pi-camera.sh deploy                             # push files + unit only
MOTION_BACKEND=stream ./systemd/pi-camera.sh start         # rollback: always-on stream
```

`PI_HOST` overrides the default `pi@raspberrypi.local` (mDNS); use it when the
Pi answers on a different name or address.

On the Pi itself:

```bash
sudo systemctl {status,restart,stop} facegate-pir
journalctl -u facegate-pir -f
python3 /home/pi/facegate/pir_diag.py --warmup 60 --duration 120   # hardware check
```

## Hardware diagnostic

`pir_diag.py` is stdlib + RPi.GPIO only. It configures the pin as input (and
refuses to run if it is somehow an output), waits for the sensor to stabilise,
then logs every edge with a timestamp and prints HIGH/LOW durations and its own
CPU cost.

Measured on this unit (2026-12-09) with somebody in the room:

```
GPIO17 mode = 1 (IN=1, OUT=0)
level at start: HIGH
warming up 60s ...
15:51:25.739 FALLING -> LOW
15:51:27.948 RISING  -> HIGH
15:52:56.329 FALLING -> LOW
15:52:58.545 RISING  -> HIGH
```

`HIGH ≈ 89 s, LOW ≈ 2–3 s` ⇒ the **Tx** potentiometer is at/near maximum. For a
gate, turn Tx to ~1/4 (2–3 s) and Rx to mid; jumper `H` (retriggering) keeps the
output high while somebody stands in front.

## Transport notes

- MJPEG 640×480, 30 fps, JPEG quality 72 ⇒ ~4–6 Mbit/s while active, ~150 kbit/s
  while armed (placeholder only).
- Port **8095** is used because 8080 cannot be bound on this Pi (`EADDRINUSE`
  with no visible socket).
- The sender is single-client; the gate keeps the listener open permanently so
  the laptop can reconnect at any time, and idle traffic is one placeholder
  frame per second.
- Wi-Fi power save is disabled on both ends (it caused multi-second stalls).
- Measured on this unit: 52–53 fps was reachable at 640×480@50 q80 but at
  ~1.3 cores; 30 fps q72 was chosen so the Pi keeps thermal headroom
  (`throttled=0x0`, 44–62 °C) and the 2.4 GHz hotspot stays stable.
