#!/usr/bin/env python3
"""Standalone HC-SR501 diagnostic for FaceGate.

Wires: OUT -> BCM GPIO17 (physical pin 11), VCC -> 5V (pin 2), GND -> pin 6.

What it does:
  * configures GPIO17 as a plain INPUT (never an output),
  * waits the PIR's stabilisation time (default 60 s, the HC-SR501 needs ~30-60 s
    after power-up while its comparator settles),
  * logs every rising/falling edge with a timestamp,
  * reports edge counts, HIGH duration, and the CPU cost of the whole run.

The CPU figure is measured from /proc/stat around the monitoring window, so it
also proves the event-driven read does not burn the core.

Exit codes: 0 ok, 1 no transitions seen (sensor may be dead or nobody moved),
2 GPIO setup failure.
"""

import argparse
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if not (HERE / "pir.py").exists():
    sys.path.insert(0, str(HERE.parent / "src" / "facegate"))

from pir import PirConfig  # noqa: E402

try:
    import RPi.GPIO as GPIO
except ImportError:  # pragma: no cover - only on the Pi
    print("ERROR: RPi.GPIO is not installed", file=sys.stderr)
    sys.exit(2)

PIN = 17


def cpu_jiffies():
    with open("/proc/stat") as fh:
        parts = re.split(r"\s+", fh.readline().strip().split(None, 1)[1])
    values = [int(p) for p in parts]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


def main() -> int:
    ap = argparse.ArgumentParser(description="HC-SR501 diagnostic")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--pin", type=int, default=None, help=f"BCM pin (default: config, {PIN})")
    ap.add_argument("--warmup", type=float, default=None, help="stabilisation seconds")
    ap.add_argument("--duration", type=float, default=90.0, help="monitor seconds")
    ap.add_argument("--debounce-ms", type=int, default=None)
    args = ap.parse_args()

    cfg = PirConfig.load(args.config)
    args.pin = args.pin if args.pin is not None else cfg.gpio_pin
    args.warmup = args.warmup if args.warmup is not None else cfg.warmup_seconds
    args.debounce_ms = args.debounce_ms if args.debounce_ms is not None else cfg.debounce_ms

    events = []

    def record(channel):
        level = GPIO.input(channel)
        now = time.time()
        events.append((now, level))
        print(
            f"{time.strftime('%H:%M:%S')}.{int(now * 1000) % 1000:03d} "
            f"{'RISING ' if level else 'FALLING'} -> {'HIGH' if level else 'LOW '}",
            flush=True,
        )

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    try:
        GPIO.setup(args.pin, GPIO.IN, pull_up_down=GPIO.PUD_OFF)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot configure GPIO{args.pin} as input: {exc}", file=sys.stderr)
        return 2

    # NOTE: in RPi.GPIO the constants are IN=1 and OUT=0 (the opposite of what
    # most people assume), so compare against GPIO.OUT instead of a literal.
    mode = GPIO.gpio_function(args.pin) if hasattr(GPIO, "gpio_function") else None
    print(f"GPIO{args.pin} mode = {mode} (IN={GPIO.IN}, OUT={GPIO.OUT})")
    if mode == GPIO.OUT:
        print("ERROR: pin is configured as OUTPUT; refusing to continue", file=sys.stderr)
        GPIO.cleanup(args.pin)
        return 2

    GPIO.add_event_detect(
        args.pin, GPIO.BOTH, callback=record, bouncetime=args.debounce_ms
    )

    print(f"level at start: {'HIGH' if GPIO.input(args.pin) else 'LOW'}")
    print(f"warming up {args.warmup:.0f}s (sensor stabilisation) ...", flush=True)
    time.sleep(args.warmup)

    print(f"level after warm-up: {'HIGH' if GPIO.input(args.pin) else 'LOW'}")
    total0, idle0 = cpu_jiffies()
    monitor_start = time.time()
    print(f"monitoring for {args.duration:.0f}s ...", flush=True)

    high_since = None
    longest_high = 0.0
    while time.time() - monitor_start < args.duration:
        level = GPIO.input(args.pin)
        if level and high_since is None:
            high_since = time.time()
        elif not level and high_since is not None:
            longest_high = max(longest_high, time.time() - high_since)
            high_since = None
        time.sleep(0.25)
    if high_since is not None:
        longest_high = max(longest_high, time.time() - high_since)

    total1, idle1 = cpu_jiffies()
    busy_pct = 100.0 * (1 - (idle1 - idle0) / max(1, total1 - total0))

    risings = sum(1 for _, lvl in events if lvl == 1)
    fallings = sum(1 for _, lvl in events if lvl == 0)
    print("\n=== summary ===")
    print(f"edges      : {len(events)} (rising={risings}, falling={fallings})")
    print(f"longest HIGH: {longest_high:.1f}s")
    print(f"process CPU during monitoring: {busy_pct:.1f}% (whole board)")
    print(f"final level: {'HIGH' if GPIO.input(args.pin) else 'LOW'}")

    GPIO.remove_event_detect(args.pin)
    GPIO.cleanup(args.pin)

    if not events:
        print("RESULT: no transitions observed (sensor dead, or nobody moved).")
        return 1
    if risings and fallings:
        print("RESULT: OK - the sensor toggles HIGH/LOW as expected.")
        return 0
    print("RESULT: only one edge type seen - check the jumpers / blocking time.")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        GPIO.cleanup()
        sys.exit(130)
