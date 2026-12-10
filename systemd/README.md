# systemd units and control scripts

Two machines, two units, three scripts.

| File | Runs on | Role |
|---|---|---|
| `facegate-pir.service` | **Pi** (system) | the PIR gate daemon (`/home/pi/facegate/pir_gate.py`), `Restart=always`, enabled at boot |
| `facegate-stack.service` | **laptop** (user) | starts `start_stack.sh`: GPU check → tunnel/link → dashboard |
| `start_stack.sh` | laptop | one-shot bring-up used by the unit; safe to run by hand |
| `pi-camera.sh` | laptop | deploy + start/stop/status of the Pi side (`pir` or `stream` backend) |
| `tunnel_loop.sh` | laptop | supervised `ssh -L 8095` reconnect loop (a bare `ssh -N` never returns after a Wi-Fi drop) |

## Laptop (dashboard + link)

```bash
cp systemd/facegate-stack.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now facegate-stack      # survives logout via loginctl enable-linger
systemctl --user status facegate-stack
journalctl --user -u facegate-stack -f            # or: tail -f ../logs/stack.log
```

`start_stack.sh` is idempotent: if the link is healthy it only starts the
dashboard; otherwise it resets the tunnel/sender and retries once.

## Pi (gate)

Installed by `pi-camera.sh deploy` (copies the unit, `daemon-reload`, `enable`):

```bash
./systemd/pi-camera.sh deploy
ssh pi@raspberrypi.local 'sudo systemctl restart facegate-pir'
ssh pi@raspberrypi.local 'sudo journalctl -u facegate-pir -f'
```

`Restart=always` with `StartLimitBurst=5 / StartLimitIntervalSec=120`: a
transient crash is retried, a permanent failure (e.g. GPIO17 already claimed by
another process) stops after five tries instead of looping forever.

## Day-to-day

```bash
./systemd/pi-camera.sh status   # tunnel + unit state + /state.json
./systemd/pi-camera.sh start    # deploy + bring up (idempotent)
./systemd/pi-camera.sh stop     # stop gate + tunnel
```

`PI_HOST` (default `pi@raspberrypi.local`) selects the Pi; the rest of the
environment overrides: `LOCAL_PORT`, `REMOTE_PORT`, `WIDTH`, `HEIGHT`, `FPS`,
`QUALITY`, `MOTION_BACKEND` (`pir` default, `stream` = legacy always-on sender).

Logs: `../logs/pi-tunnel.log`, `../logs/stack.log`, `../logs/dashboard.log`;
on the Pi `/tmp/facegate_stream.log` (legacy backend only) and journald for the gate.

## Rollback

```bash
# no PIR, always-on stream (same port, same dashboard)
MOTION_BACKEND=stream ./systemd/pi-camera.sh start

# remove the gate from boot
ssh pi@raspberrypi.local 'sudo systemctl disable --now facegate-pir'

# stop everything on the laptop
systemctl --user disable --now facegate-stack
```
