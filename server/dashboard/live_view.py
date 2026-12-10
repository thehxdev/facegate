#!/usr/bin/env python3
"""Local web dashboard: live Pi camera with face detection/recognition overlays.

Serves on 127.0.0.1 only:
  /            HTML dashboard
  /stream.mjpg annotated MJPEG stream
  /status.json live counters

Frames stay in memory; nothing is written to disk.
"""

import argparse
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from facegate.capture import VideoCaptureStream  # noqa: E402
from facegate.database import FaceDatabase  # noqa: E402
from facegate.engine import FaceEngine  # noqa: E402
from facegate.service import FaceGateService  # noqa: E402
from facegate.tracking import (  # noqa: E402
    DEFAULT_TRACKING_DELAY,
    TRACKING_PHASE,
    DetectionGate,
    PresenceTracker,
)


class Hub:
    """Latest raw frame, latest annotated JPEG, and stats."""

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

    def set_annotations(self, anns, status: dict) -> None:
        with self.lock:
            self.annotations = anns
            self.status = status

    def set_jpeg(self, data: bytes) -> None:
        with self.lock:
            self.jpeg = data
            self.jpeg_seq += 1
            self.lock.notify_all()


def reader(hub: Hub, camera: str, mirror: bool) -> None:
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
    tracker: PresenceTracker | None = None,
) -> None:
    identities = []
    db = None
    mtime = None
    last_seq = -1
    matches_total = 0
    last_match = None
    infer_ms = 0.0
    faces_seen = 0
    gate = gate if gate is not None else DetectionGate(tracking_delay)
    tracker = tracker if tracker is not None else PresenceTracker()
    last_phase = None

    while not hub.stop:
        frame, seq = hub.wait_frame(last_seq)
        if frame is None or seq == last_seq:
            continue
        last_seq = seq

        # Each subject gets the warm-up: presence is tracked cheaply, and face
        # detection only runs once the gate has tracked them for delay_s.
        present = tracker.detect(frame)
        gate.update(present)
        if gate.phase == TRACKING_PHASE and last_phase != TRACKING_PHASE:
            print(f"[*] Subject acquired — tracking {gate.delay_s:.1f}s before detection.")
        if gate.detection_active and last_phase != "detection":
            print("[*] Face detection active.")
        last_phase = gate.phase

        try:
            with hub.lock:
                dirty = hub.identities_dirty
                hub.identities_dirty = False
            if db is None or dirty or (Path(db_path).exists() and Path(db_path).stat().st_mtime != mtime):
                if db is not None:
                    db.close()
                identities, db = load_identities(db_path)
                mtime = Path(db_path).stat().st_mtime if Path(db_path).exists() else None
        except Exception as exc:  # noqa: BLE001
            identities = []
            last_match = None

        detecting = gate.detection_active
        t0 = time.time()
        faces = engine.detect_faces(frame) if detecting else []
        anns = []
        frame_matches = 0

        for face in faces:
            faces_seen += 1
            label = "Unknown"
            color = (90, 107, 255)
            emb = engine.extract_embedding(frame, face)

            with hub.lock:
                job = hub.enroll_job
            if job is not None and job["state"] == "collecting" and len(faces) == 1:
                now_sample = time.time()
                if now_sample - job.get("last_sample", 0.0) < 0.6:
                    pass
                else:
                    with hub.lock:
                        job["embeddings"].append(emb)
                        job["collected"] = len(job["embeddings"])
                        job["last_sample"] = now_sample
                        ready = job["collected"] >= job["needed"]
                    if ready and db is not None:
                        mean = np.mean(job["embeddings"], axis=0)
                        norm = np.linalg.norm(mean)
                        if norm > 1e-12:
                            mean = mean / norm
                        try:
                            record = db.save_identity(
                                name=job["name"],
                                embedding=mean,
                                meta={"samples_collected": job["collected"]},
                            )
                        except Exception as exc:  # noqa: BLE001
                            with hub.lock:
                                job["state"] = "failed"
                                job["error"] = f"could not save identity: {exc}"
                        else:
                            identities = db.list_identities()
                            with hub.lock:
                                job["state"] = "done"
                                job["identity_id"] = record.id

            result = engine.match(emb, identities, threshold=threshold)
            if result is not None:
                matches_total += 1
                frame_matches += 1
                last_match = {
                    "name": result.identity.name,
                    "score": round(result.score, 4),
                    "time": time.strftime("%H:%M:%S"),
                }
                label = f"{result.identity.name}  {result.score:.2f}"
                color = (79, 255, 212)
            anns.append((face, label, color))

        infer_ms = (time.time() - t0) * 1000.0 if detecting else 0.0

        with hub.lock:
            hub.annotations = anns
            hub.tracking_boxes = (
                list(getattr(tracker, "boxes", []))
                if gate.phase == TRACKING_PHASE
                else []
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
                "threshold": threshold,
                "identities": len(identities),
                "faces": len(faces),
                **gate.snapshot(),
                "faces_total": faces_seen,
                "matches_total": matches_total,
                "frame_matches": frame_matches,
                "infer_ms": round(infer_ms, 1),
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
            FaceGateService._draw_face_overlay(frame, face, label, color)

        for bx, by, bw, bh in boxes:
            cv2.rectangle(
                frame, (bx, by), (bx + bw, by + bh), (255, 180, 84), 2
            )

        if phase == TRACKING_PHASE:
            FaceGateService._draw_status_banner(
                frame,
                f"Tracking | detection in {float(tracking_remaining):.1f}s",
                (255, 180, 84),
            )
        elif phase == "idle":
            FaceGateService._draw_status_banner(
                frame, "Awaiting subject", (140, 140, 140)
            )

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


PAGE = (Path(__file__).resolve().parent / "live_view.html").read_text(encoding="utf-8")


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="http://127.0.0.1:8080/stream.mjpg")
    ap.add_argument("--db", default="facegate.db")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model-name", default="buffalo_l")
    ap.add_argument("--det-size", type=int, default=480)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument(
        "--tracking-delay",
        type=float,
        default=DEFAULT_TRACKING_DELAY,
        help="Seconds each subject is tracked before detection starts (default: 3.0, 0 disables).",
    )
    args = ap.parse_args()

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
        threading.Thread(target=inference, args=(hub, engine, args.db, threshold, args.tracking_delay), daemon=True),
        threading.Thread(target=display, args=(hub, args.jpeg_quality), daemon=True),
    ]
    for t in threads:
        t.start()

    Handler.hub = hub
    Handler.db_path = args.db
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


if __name__ == "__main__":
    raise SystemExit(main())
