"""Local web dashboard: live Pi camera with detection/recognition overlays.

Runs on the laptop. Serves loopback only:

  /                HTML dashboard
  /stream.mjpg     annotated MJPEG stream
  /status.json     live counters and pipeline phase
  /identities      JSON identity list (PATCH/DELETE for rename/delete)
  /enroll          start in-stream enrollment

The frame loop lives in :mod:`facegate.pipeline`; this module is the HTTP and
threading shell around it. Frames stay in memory; nothing is written to disk.
"""

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from facegate.capture import VideoCaptureStream, parse_camera_source
from facegate.database import FaceDatabase
from facegate.engine import DEFAULT_MODEL_NAME, FaceEngine
from facegate.overlays import (
    IDLE_COLOR,
    MATCH_COLOR,
    TRACKING_COLOR,
    UNKNOWN_COLOR,
    draw_face_overlay,
    draw_status_banner,
    draw_tracking_boxes,
)
from facegate.pipeline import FacePipeline, PresenceSource
from facegate.tracking import (
    DEFAULT_TRACKING_DELAY,
    TRACKING_PHASE,
    DetectionGate,
)

PAGE_PATH = Path(__file__).with_name("dashboard.html")


class Hub:
    """Latest raw frame, latest annotated JPEG, annotations and status."""

    def __init__(self) -> None:
        self.lock = threading.Condition()
        self.frame = None
        self.seq = 0
        self.jpeg = None
        self.jpeg_seq = 0
        self.annotations = []
        self.tracking_boxes = []
        self.status = {"state": "starting"}
        self.enroll_job: dict | None = None
        self.stop = False
        self.capture_fps = 0.0
        self.view_fps = 0.0
        self.started_at = time.time()
        self.identities_dirty = False

    def publish_frame(self, frame: np.ndarray) -> None:
        with self.lock:
            self.frame = frame
            self.seq += 1
            self.lock.notify_all()

    def wait_frame(self, last_seq: int, timeout: float = 2.0):
        with self.lock:
            if self.seq == last_seq:
                self.lock.wait(timeout)
            return self.frame, self.seq

    def set_jpeg(self, data: bytes) -> None:
        with self.lock:
            self.jpeg = data
            self.jpeg_seq += 1
            self.lock.notify_all()


def reader(hub: Hub, camera, mirror: bool) -> None:
    fps_t = time.time()
    fps_n = 0
    while not hub.stop:
        try:
            with VideoCaptureStream(camera, reconnect_attempts=10, reconnect_delay=1.0) as stream:
                for frame in stream.stream_frames():
                    if hub.stop:
                        return
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    hub.publish_frame(frame)
                    fps_n += 1
                    now = time.time()
                    if now - fps_t >= 2.0:
                        with hub.lock:
                            hub.capture_fps = fps_n / (now - fps_t)
                        fps_t, fps_n = now, 0
        except Exception as exc:  # noqa: BLE001
            with hub.lock:
                hub.status = {**hub.status, "state": f"camera error: {exc}"}
            time.sleep(1.0)
        if not hub.stop:
            time.sleep(1.0)


def load_identities(db_path: str):
    db = FaceDatabase(db_path)
    try:
        return db.list_identities(), db
    except Exception:
        db.close()
        raise


def inference(
    hub: Hub,
    engine: FaceEngine,
    db_path: str,
    threshold: float,
    tracking_delay: float = DEFAULT_TRACKING_DELAY,
    gate: DetectionGate | None = None,
    tracker: PresenceSource | None = None,
) -> None:
    identities = []
    db = None
    mtime = None
    last_seq = -1
    matches_total = 0
    last_match = None
    faces_seen = 0
    last_phase = None

    pipeline = FacePipeline(
        engine=engine,
        candidates=identities,
        threshold=threshold,
        tracking_delay=tracking_delay,
        gate=gate,
        tracker=tracker,
    )

    while not hub.stop:
        frame, seq = hub.wait_frame(last_seq)
        if frame is None or seq == last_seq:
            continue
        last_seq = seq

        # Reload the identity set before processing so a rename/delete/enroll
        # takes effect on this frame, not the next one.
        try:
            with hub.lock:
                dirty = hub.identities_dirty
                hub.identities_dirty = False
            db_file = Path(db_path)
            stale = db_file.exists() and db_file.stat().st_mtime != mtime
            if db is None or dirty or stale:
                if db is not None:
                    db.close()
                identities, db = load_identities(db_path)
                mtime = db_file.stat().st_mtime if db_file.exists() else None
                pipeline.set_candidates(identities)
        except Exception:  # noqa: BLE001
            identities = []
            last_match = None
            pipeline.set_candidates([])

        result = pipeline.process(frame)

        if result.phase == TRACKING_PHASE and last_phase != TRACKING_PHASE:
            print(f"[*] Subject acquired — tracking {pipeline.delay_s:.1f}s before detection.")
        if result.detection_active and last_phase != "detection":
            print("[*] Face detection active.")
        last_phase = result.phase

        anns = []
        frame_matches = 0

        for index, face in enumerate(result.faces):
            faces_seen += 1
            emb = result.embeddings[index]

            with hub.lock:
                job = hub.enroll_job
            if job is not None and job["state"] == "collecting" and len(result.faces) == 1:
                now_sample = time.time()
                if now_sample - job.get("last_sample", 0.0) >= 0.6:
                    with hub.lock:
                        job["embeddings"].append(emb)
                        job["collected"] = len(job["embeddings"])
                        job["last_sample"] = now_sample
                        ready = job["collected"] >= job["needed"]
                    if ready and db is not None:
                        try:
                            record = db.save_identity_from_samples(
                                job["name"], job["embeddings"]
                            )
                        except Exception as exc:  # noqa: BLE001
                            with hub.lock:
                                job["state"] = "failed"
                                job["error"] = f"could not save identity: {exc}"
                        else:
                            identities = db.list_identities()
                            pipeline.set_candidates(identities)
                            with hub.lock:
                                job["state"] = "done"
                                job["identity_id"] = record.id

            match = result.matches[index]
            if match is not None:
                matches_total += 1
                frame_matches += 1
                last_match = {
                    "name": match.identity.name,
                    "score": round(match.score, 4),
                    "time": time.strftime("%H:%M:%S"),
                }
                label = f"{match.identity.name}  {match.score:.2f}"
                color = MATCH_COLOR
            else:
                label = "Unknown"
                color = UNKNOWN_COLOR
            anns.append((face, label, color))

        with hub.lock:
            hub.annotations = anns
            hub.tracking_boxes = (
                pipeline.tracking_boxes if result.phase == TRACKING_PHASE else []
            )
            job_view = None
            if hub.enroll_job is not None:
                job = hub.enroll_job
                if (
                    job.get("state") == "collecting"
                    and time.time() - job.get("started", 0.0) > 25
                    and job.get("collected", 0) < job.get("needed", 0)
                ):
                    job["state"] = "failed"
                    job["error"] = "No usable face detected — try again."
                job_view = {
                    k: job.get(k)
                    for k in ("name", "collected", "needed", "state", "identity_id", "error")
                    if job.get(k) is not None
                }
            hub.status = {
                "state": "live",
                "model": engine.model_name,
                "device": engine.active_device,
                "threshold": pipeline.threshold,
                "identities": len(identities),
                "faces": len(result.faces),
                **pipeline.snapshot(),
                "faces_total": faces_seen,
                "matches_total": matches_total,
                "frame_matches": frame_matches,
                "infer_ms": round(result.infer_ms, 1),
                "last_match": last_match,
                "enroll": job_view,
                "identity_names": [getattr(i, "name", "?") for i in identities][:24],
                "identity_list": [
                    {
                        "id": i.id,
                        "name": i.name,
                        "created": (i.created_at or "")[:10],
                        "samples": (i.meta or {}).get("samples_collected"),
                    }
                    for i in identities
                ][:50],
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "capture_fps": round(hub.capture_fps, 1),
                "view_fps": round(hub.view_fps, 1),
                "frames_total": hub.seq,
                "uptime_s": int(time.time() - hub.started_at),
            }


def display(hub: Hub, jpeg_quality: int) -> None:
    fps = 0.0
    last_t = time.time()
    frames = 0
    last_seq = -1
    while not hub.stop:
        with hub.lock:
            if hub.seq == last_seq:
                hub.lock.wait(0.5)
            if hub.seq == last_seq or hub.frame is None:
                continue
            last_seq = hub.seq
            frame = hub.frame.copy()
            anns = list(hub.annotations)
            boxes = list(hub.tracking_boxes)
            phase = hub.status.get("phase")
            tracking_remaining = hub.status.get("tracking_remaining_s", 0.0)

        for face, label, color in anns:
            draw_face_overlay(frame, face, label, color)

        draw_tracking_boxes(frame, boxes)

        if phase == TRACKING_PHASE:
            draw_status_banner(
                frame,
                f"Tracking | detection in {float(tracking_remaining):.1f}s",
                TRACKING_COLOR,
            )
        elif phase == "idle":
            draw_status_banner(frame, "Awaiting subject", IDLE_COLOR)

        frames += 1
        now = time.time()
        if now - last_t >= 2.0:
            fps = frames / (now - last_t)
            frames = 0
            last_t = now
            with hub.lock:
                hub.view_fps = fps

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            hub.set_jpeg(buf.tobytes())


class Handler(BaseHTTPRequestHandler):
    hub: Hub
    db_path: str

    def log_message(self, format, *args):  # noqa: A002,A003
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/enroll":
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                name = str(payload.get("name", "")).strip()
                samples = int(payload.get("samples", 5))
            except (ValueError, json.JSONDecodeError):
                self._json(400, {"error": "invalid request"})
                return
            if not name:
                self._json(400, {"error": "name is required"})
                return
            samples = max(1, min(20, samples))
            with self.hub.lock:
                active = self.hub.enroll_job is not None and self.hub.enroll_job.get("state") == "collecting"
                if active:
                    self._json(409, {"error": "enrollment already running"})
                    return
                self.hub.enroll_job = {
                    "name": name,
                    "needed": samples,
                    "collected": 0,
                    "embeddings": [],
                    "state": "collecting",
                    "started": time.time(),
                    "last_sample": 0.0,
                }
            self._json(200, {"ok": True, "name": name, "samples": samples})
        elif path == "/enroll/cancel":
            with self.hub.lock:
                self.hub.enroll_job = None
            self._json(200, {"ok": True})
        else:
            self.send_error(404)

    def do_PATCH(self):  # noqa: N802
        path = urlsplit(self.path).path
        match = re.fullmatch(r"/identities/([^/]+)", path)
        if not match:
            self.send_error(404)
            return
        identity_id = match.group(1)
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "invalid JSON body"})
            return
        name = str(payload.get("name", ""))
        with FaceDatabase(self.db_path) as db:
            try:
                changed = db.rename_identity(identity_id, name)
            except ValueError as exc:
                self._json(409, {"error": str(exc)})
                return
        if not changed:
            self._json(404, {"error": "identity not found"})
            return
        with self.hub.lock:
            self.hub.identities_dirty = True
        self._json(200, {"ok": True, "id": identity_id, "name": name.strip()})

    def do_DELETE(self):  # noqa: N802
        path = urlsplit(self.path).path
        match = re.fullmatch(r"/identities/([^/]+)", path)
        if not match:
            self.send_error(404)
            return
        identity_id = match.group(1)
        with FaceDatabase(self.db_path) as db:
            changed = db.delete_identity(identity_id)
        if not changed:
            self._json(404, {"error": "identity not found"})
            return
        with self.hub.lock:
            self.hub.identities_dirty = True
        self._json(200, {"ok": True, "id": identity_id})

    def do_GET(self):  # noqa: N802
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/status.json":
            with self.hub.lock:
                body = json.dumps(self.hub.status, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/identities":
            with FaceDatabase(self.db_path) as db:
                items = [
                    {
                        "id": i.id,
                        "name": i.name,
                        "created": (i.created_at or "")[:10],
                        "samples": (i.meta or {}).get("samples_collected"),
                    }
                    for i in db.list_identities()
                ]
            self._json(200, {"identities": items})
        elif path in ("/stream.mjpg", "/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    with self.hub.lock:
                        if self.hub.jpeg is None or self.hub.jpeg_seq == last:
                            self.hub.lock.wait(0.2)
                            continue
                        jpeg = self.hub.jpeg
                        last = self.hub.jpeg_seq
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
        else:
            self.send_error(404)


PAGE = PAGE_PATH.read_text(encoding="utf-8")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register dashboard options on ``parser`` (shared with the CLI)."""
    parser.add_argument(
        "--camera",
        type=parse_camera_source,
        default="http://127.0.0.1:8095/stream.mjpg",
        help="Camera index, path or MJPEG URL (default: the Pi tunnel on port 8095).",
    )
    parser.add_argument("--db", default="facegate.db", help="SQLite database path.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (loopback by default).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000).")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Inference hardware device (default: auto).",
    )
    parser.add_argument(
        "-m",
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"InsightFace model pack (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        default=480,
        help="Square detector input size in pixels (default: 480).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Cosine similarity threshold (default: the engine's calibrated value).",
    )
    parser.add_argument("--mirror", action="store_true", help="Mirror the camera horizontally.")
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=80,
        help="JPEG quality for the annotated stream (default: 80).",
    )
    parser.add_argument(
        "--tracking-delay",
        type=float,
        default=DEFAULT_TRACKING_DELAY,
        help="Seconds each subject is tracked before detection starts (default: 3.0, 0 disables).",
    )


def run(args: argparse.Namespace) -> int:
    """Start the dashboard with a parsed argument namespace."""
    engine = FaceEngine(
        device=args.device,
        model_name=args.model_name,
        det_size=(args.det_size, args.det_size),
    )
    threshold = args.threshold if args.threshold is not None else engine.default_threshold
    print(f"[*] model={engine.model_name} device={engine.active_device} threshold={threshold}")

    if not Path(args.db).exists():
        print(f"[!] DB {args.db} does not exist yet; dashboard will show Unknown faces.")

    hub = Hub()
    threads = [
        threading.Thread(target=reader, args=(hub, args.camera, args.mirror), daemon=True),
        threading.Thread(
            target=inference,
            args=(hub, engine, str(args.db), threshold, args.tracking_delay),
            daemon=True,
        ),
        threading.Thread(target=display, args=(hub, args.jpeg_quality), daemon=True),
    ]
    for thread in threads:
        thread.start()

    Handler.hub = hub
    Handler.db_path = str(args.db)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[+] Dashboard: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop = True
        server.server_close()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="FaceGate live dashboard")
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
