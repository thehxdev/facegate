#!/usr/bin/env python3
"""FaceGate PIR gate: hardware motion -> camera -> recognition.

Runs on the Raspberry Pi. The HC-SR501 drives BCM GPIO17; a rising edge means
somebody is in front of the gate, so the camera pipeline is started on demand
and stopped again once the area has been quiet for the configured timeout.
While idle nothing runs: no libcamera-vid, no frame processing, no polling.

``--always-on`` keeps the camera running and bypasses the PIR entirely. It is
the rollback path when the sensor is unavailable; the HTTP/MJPEG contract is
identical, so the laptop does not care which mode the Pi is in.

HTTP (loopback only, reached through the laptop's ssh tunnel):
  GET /stream.mjpg   MJPEG; while idle it replays a placeholder at 1 fps so the
                     dashboard keeps its connection and shows "armed".
  GET /state.json    session/camera state for the dashboard and for debugging
  GET /healthz       200 ok

The state machine and config live in ``pir.py`` (imported from this directory).
Everything is stdlib + RPi.GPIO, so it runs on the Pi's system python3.
"""

import argparse
import json
import queue
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Deployed layout: pir.py sits next to this file. Repo layout: it lives in the
# package under src/. Support both so the gate can be run from a checkout.
if not (HERE / "pir.py").exists():
    sys.path.insert(0, str(HERE.parent / "src" / "facegate"))

from pir import ACTIVE, CameraConfig, MotionSession, PirConfig  # noqa: E402

try:
    import RPi.GPIO as GPIO
except ImportError:  # pragma: no cover - only on the Pi
    GPIO = None

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Camera:
    """libcamera-vid MJPEG producer, started and stopped on demand."""

    def __init__(self, width: int, height: int, fps: int, quality: int) -> None:
        self.args = [
            "libcamera-vid", "-t", "0", "--inline", "--codec", "mjpeg",
            "--width", str(width), "--height", str(height),
            "--framerate", str(fps), "--quality", str(quality), "-o", "-",
        ]
        self.proc = None
        self.thread = None
        self.running = False
        self._stop = threading.Event()
        self.width, self.height = width, height

    def start(self, on_frame) -> bool:
        if self.running:
            return True
        try:
            self.proc = subprocess.Popen(
                self.args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, start_new_session=True,
            )
        except (OSError, FileNotFoundError) as exc:
            log(f"ERROR: cannot start libcamera-vid: {exc}")
            return False
        self.running = True
        self._stop.clear()
        self.thread = threading.Thread(
            target=self._read_loop, args=(on_frame,), daemon=True, name="camera"
        )
        self.thread.start()
        log(f"camera started (pid {self.proc.pid})")
        return True

    def _read_loop(self, on_frame) -> None:
        buf = b""
        stream = self.proc.stdout if self.proc is not None else None
        if stream is None:
            self.running = False
            return
        try:
            while not self._stop.is_set():
                chunk = stream.read(65536)
                if not chunk:
                    break
                buf += chunk
                while True:
                    s = buf.find(SOI)
                    if s < 0:
                        buf = buf[-1:]
                        break
                    e = buf.find(EOI, s + 2)
                    if e < 0:
                        buf = buf[s:]
                        break
                    on_frame(buf[s:e + 2])
                    buf = buf[e + 2:]
        finally:
            # Let the supervisor (always-on loop / next motion session) see
            # that the producer is gone instead of believing it still runs.
            self.running = False
            log("camera output ended")

    def stop(self) -> None:
        if not self.running and self.proc is None:
            return
        self._stop.set()
        proc, self.proc = self.proc, None
        self.running = False
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            except OSError:
                pass
            log("camera stopped")


class Hub:
    def __init__(self, placeholder: bytes) -> None:
        self.lock = threading.Lock()
        self.frame = None
        self.frame_at = 0.0
        self.frames = 0
        self.placeholder = placeholder

    def publish(self, frame: bytes) -> None:
        with self.lock:
            self.frame = frame
            self.frame_at = time.monotonic()
            self.frames += 1

    def is_fresh(self, max_age: float = 2.0) -> bool:
        with self.lock:
            return self.frame is not None and (time.monotonic() - self.frame_at) < max_age

    def current(self) -> bytes:
        with self.lock:
            if self.frame is not None and time.monotonic() - self.frame_at < 2.0:
                return self.frame
        return self.placeholder


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # silence per-request logging
        pass

    def _state(self) -> dict:
        srv = self.server
        snap = srv.session.snapshot()
        snap.update(
            {
                "camera_running": srv.camera.running,
                "camera_frames": srv.hub.frames,
                "fps_target": srv.fps,
                "uptime_s": round(time.monotonic() - srv.started_at, 1),
                "always_on": srv.always_on,
                "host": "raspberrypi",
            }
        )
        if srv.always_on:
            snap["state"] = ACTIVE
            snap["warmup_remaining"] = 0.0
        return snap

    def do_GET(self):
        if self.path in ("/state.json", "/state"):
            body = json.dumps(self._state()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return

        if self.path in ("/", "/stream.mjpg", "/stream.mjpeg"):
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-cache, no-store")
            self.end_headers()
            try:
                while not self.server.stop_event.is_set():
                    fresh = self.server.hub.is_fresh()
                    frame = self.server.hub.current()
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                    )
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    # Idle: replay the placeholder once a second, not at 30 fps,
                    # so an armed gate costs the link ~150 kbit/s instead of 4.
                    time.sleep(1.0 / max(1, self.server.fps) if fresh else 1.0)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self.send_response(404)
        self.end_headers()


class GateServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    session: MotionSession
    camera: Camera
    hub: Hub
    fps: int
    started_at: float
    stop_event: threading.Event
    always_on: bool


def build_placeholder(path: Path) -> bytes:
    if path.exists():
        return path.read_bytes()
    # Fallback: a 1x1 black JPEG so the stream stays syntactically valid even
    # if the artwork is missing.
    return bytes.fromhex(
        "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707070909"
        "080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c1c2837292c"
        "30313434341f27393d38323c2e333432ffc0000b080001000101011100ffc4001f00000105"
        "01010101010100000000000000000102030405060708090a0bffc400b51000020103030204"
        "03050504040000017d01020300041105122131410613516107227114328191a1082342b1c1"
        "1552d1f02433627282090a161718191a25262728292a3435363738393a434445464748494a5"
        "35455565758595a636465666768696a737475767778797a838485868788898a929394959697"
        "98999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8"
        "d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00fbfcffd9"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="FaceGate PIR gate")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--quality", type=int, default=None)
    ap.add_argument("--placeholder", default=str(HERE / "idle.jpg"))
    ap.add_argument(
        "--always-on",
        action="store_true",
        help="bypass the PIR and keep the camera running (fallback mode)",
    )
    ap.add_argument(
        "--simulate",
        action="store_true",
        help="drive the session with synthetic edges (no GPIO, for demos/tests)",
    )
    ap.add_argument("--sim-motion", type=float, default=5.0)
    ap.add_argument("--sim-quiet", type=float, default=15.0)
    args = ap.parse_args()

    cfg = PirConfig.load(args.config)
    camera_cfg = CameraConfig.load(args.config)
    # CLI wins; the config file is the default for everything not passed.
    args.port = args.port if args.port is not None else camera_cfg.http_port
    args.width = args.width if args.width is not None else camera_cfg.width
    args.height = args.height if args.height is not None else camera_cfg.height
    args.fps = args.fps if args.fps is not None else camera_cfg.fps
    args.quality = args.quality if args.quality is not None else camera_cfg.jpeg_quality
    if args.always_on and args.simulate:
        log("--always-on replaces --simulate; ignoring the simulation")
        args.simulate = False
    if not cfg.enabled and not args.always_on:
        log("PIR disabled in config; refusing to run (pass --always-on to bypass it)")
        return 3

    log(f"config: {cfg.to_dict()}")
    if args.always_on:
        log("ALWAYS-ON mode: PIR bypassed, camera stays up")
    hub = Hub(build_placeholder(Path(args.placeholder)))
    camera = Camera(args.width, args.height, args.fps, args.quality)
    session = MotionSession(cfg)
    stop_event = threading.Event()
    events: "queue.Queue[tuple[str, float]]" = queue.Queue()

    srv = GateServer(("127.0.0.1", args.port), Handler)
    srv.session = session
    srv.camera = camera
    srv.hub = hub
    srv.fps = args.fps
    srv.started_at = time.monotonic()
    srv.stop_event = stop_event
    srv.always_on = args.always_on

    def shutdown(signum, frame):
        log(f"signal {signum}: shutting down")
        stop_event.set()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    if not args.always_on:
        if args.simulate:
            log("SIMULATE mode: no GPIO")
            def fake_edges():
                while not stop_event.is_set():
                    time.sleep(args.sim_quiet)
                    session.update_level(True)
                    events.put(("rising", time.monotonic()))
                    time.sleep(args.sim_motion)
                    session.update_level(False)
                    events.put(("falling", time.monotonic()))
            threading.Thread(target=fake_edges, daemon=True, name="sim").start()
        else:
            if GPIO is None:
                log("ERROR: RPi.GPIO is not available; cannot read the PIR")
                return 2
            try:
                GPIO.setwarnings(False)
                GPIO.setmode(GPIO.BCM)
                GPIO.setup(cfg.gpio_pin, GPIO.IN, pull_up_down=GPIO.PUD_OFF)
                mode = GPIO.gpio_function(cfg.gpio_pin)
                if mode == GPIO.OUT:
                    log(f"ERROR: GPIO{cfg.gpio_pin} is configured as OUTPUT; aborting")
                    return 2
                session.update_level(bool(GPIO.input(cfg.gpio_pin)))

                def on_edge(channel):
                    level = bool(GPIO.input(channel))
                    # The callback is the only place the pin is read: no polling.
                    session.update_level(level)
                    events.put(("rising" if level else "falling", time.monotonic()))

                GPIO.add_event_detect(
                    cfg.gpio_pin, GPIO.BOTH, callback=on_edge, bouncetime=cfg.debounce_ms
                )
                log(
                    f"PIR ready on BCM{cfg.gpio_pin} (level="
                    f"{'HIGH' if session.level else 'LOW'}), warm-up "
                    f"{cfg.warmup_seconds:.0f}s"
                )
            except RuntimeError as exc:
                log(f"ERROR: GPIO init failed (in use?): {exc}")
                return 2
            except Exception as exc:  # noqa: BLE001
                log(f"ERROR: GPIO init failed: {exc}")
                return 2

    threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.5},
        daemon=True, name="http",
    ).start()
    log(f"HTTP on http://127.0.0.1:{args.port} (/stream.mjpg, /state.json)")

    def start_camera():
        if cfg.camera_keep_warm and camera.running:
            return
        if not camera.start(hub.publish):
            log("ERROR: camera failed to start; session continues without video")

    def stop_camera():
        camera.stop()

    if args.always_on:
        start_camera()

    try:
        while not stop_event.is_set():
            if args.always_on:
                if not camera.running:
                    stop_event.wait(5.0)
                    if stop_event.is_set():
                        break
                    log("camera is down; restarting (always-on)")
                    start_camera()
                stop_event.wait(0.5)
                continue

            try:
                kind, ts = events.get(timeout=0.5)
            except queue.Empty:
                kind = None
            if kind == "rising":
                started = session.motion_event()
                log(f"motion: session {session.state}, camera_start={started}")
                if started:
                    start_camera()
            elif kind == "falling":
                session.release_event()
                log("motion released")

            for action in session.tick():
                if action == "start_camera":
                    start_camera()
                elif action == "stop_camera":
                    stop_camera()
                else:
                    log(f"action: {action}")
    finally:
        log("shutting down: stopping camera and releasing GPIO")
        camera.stop()
        if GPIO is not None and not args.simulate and not args.always_on:
            try:
                GPIO.remove_event_detect(cfg.gpio_pin)
            except Exception:  # noqa: BLE001
                pass
            GPIO.cleanup()
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
