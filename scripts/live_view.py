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
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from facegate.capture import VideoCaptureStream  # noqa: E402
from facegate.database import FaceDatabase  # noqa: E402
from facegate.engine import FaceEngine  # noqa: E402
from facegate.service import FaceGateService  # noqa: E402


class Hub:
    """Latest raw frame, latest annotated JPEG, and stats."""

    def __init__(self) -> None:
        self.lock = threading.Condition()
        self.frame = None
        self.seq = 0
        self.jpeg = None
        self.jpeg_seq = 0
        self.annotations = []
        self.status = {"state": "starting"}
        self.enroll_job: dict | None = None
        self.stop = False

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
    while not hub.stop:
        try:
            with VideoCaptureStream(camera, reconnect_attempts=10, reconnect_delay=1.0) as stream:
                for frame in stream.stream_frames():
                    if hub.stop:
                        return
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    hub.publish_frame(frame)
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


def inference(hub: Hub, engine: FaceEngine, db_path: str, threshold: float) -> None:
    identities = []
    db = None
    mtime = None
    last_seq = -1
    matches_total = 0
    last_match = None
    infer_ms = 0.0
    faces_seen = 0

    while not hub.stop:
        frame, seq = hub.wait_frame(last_seq)
        if frame is None or seq == last_seq:
            continue
        last_seq = seq

        try:
            if db is None or (Path(db_path).exists() and Path(db_path).stat().st_mtime != mtime):
                if db is not None:
                    db.close()
                identities, db = load_identities(db_path)
                mtime = Path(db_path).stat().st_mtime if Path(db_path).exists() else None
        except Exception as exc:  # noqa: BLE001
            identities = []
            last_match = None

        t0 = time.time()
        faces = engine.detect_faces(frame)
        anns = []
        frame_matches = 0

        for face in faces:
            faces_seen += 1
            label = "Unknown"
            color = (0, 0, 255)
            emb = engine.extract_embedding(frame, face)

            with hub.lock:
                job = hub.enroll_job
            if job is not None and job["state"] == "collecting" and len(faces) == 1:
                with hub.lock:
                    job["embeddings"].append(emb)
                    job["collected"] = len(job["embeddings"])
                    ready = job["collected"] >= job["needed"]
                if ready and db is not None:
                    mean = np.mean(job["embeddings"], axis=0)
                    norm = np.linalg.norm(mean)
                    if norm > 1e-12:
                        mean = mean / norm
                    record = db.save_identity(
                        name=job["name"],
                        embedding=mean,
                        meta={"samples_collected": job["collected"]},
                    )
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
                color = (0, 255, 0)
            anns.append((face, label, color))

        infer_ms = (time.time() - t0) * 1000.0

        with hub.lock:
            hub.annotations = anns
            job_view = None
            if hub.enroll_job is not None:
                job_view = {
                    k: hub.enroll_job.get(k)
                    for k in ("name", "collected", "needed", "state", "identity_id")
                    if hub.enroll_job.get(k) is not None
                }
            hub.status = {
                "state": "live",
                "model": engine.model_name,
                "device": engine.active_device,
                "threshold": threshold,
                "identities": len(identities),
                "faces": len(faces),
                "faces_total": faces_seen,
                "matches_total": matches_total,
                "frame_matches": frame_matches,
                "infer_ms": round(infer_ms, 1),
                "last_match": last_match,
                "enroll": job_view,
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
            status = dict(hub.status)

        for face, label, color in anns:
            FaceGateService._draw_face_overlay(frame, face, label, color)

        frames += 1
        now = time.time()
        if now - last_t >= 1.0:
            fps = frames / (now - last_t)
            frames = 0
            last_t = now
        banner = (
            f"{status.get('state','?')} | faces: {status.get('faces',0)} | "
            f"matches: {status.get('matches_total',0)} | infer: {status.get('infer_ms',0):.0f} ms | "
            f"view: {fps:.1f} fps"
        )
        FaceGateService._draw_status_banner(frame, banner, (240, 240, 240))

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            hub.set_jpeg(buf.tobytes())


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>FaceGate Live</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #0b0f14; color: #e6edf3; font: 15px/1.45 system-ui, sans-serif; }
  header { display: flex; align-items: center; gap: 14px; padding: 12px 18px; border-bottom: 1px solid #1f2937; }
  h1 { font-size: 16px; margin: 0; font-weight: 650; letter-spacing: .2px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: #ef4444; }
  .dot.live { background: #22c55e; box-shadow: 0 0 0 4px rgba(34,197,94,.15); }
  main { display: grid; grid-template-columns: minmax(0,1fr) 300px; gap: 16px; padding: 16px; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .video { background: #000; border: 1px solid #1f2937; border-radius: 10px; overflow: hidden; }
  .video img { display: block; width: 100%; height: auto; }
  .panel { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 14px; height: fit-content; }
  .panel h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .8px; color: #94a3b8; margin: 0 0 10px; }
  .row { display: flex; justify-content: space-between; gap: 10px; padding: 7px 0; border-bottom: 1px dashed #1f2937; }
  .row:last-child { border-bottom: 0; }
  .k { color: #94a3b8; }
  .v { font-variant-numeric: tabular-nums; }
  .match { margin-top: 12px; padding: 10px; border-radius: 8px; background: #052e16; border: 1px solid #14532d; }
  .match .name { font-size: 18px; font-weight: 700; color: #86efac; }
  .muted { color: #64748b; font-size: 12px; }
  .enroll { margin-top: 14px; padding-top: 12px; border-top: 1px solid #1f2937; }
  .enroll .row2 { display: flex; gap: 8px; }
  input { flex: 1; min-width: 0; background: #0b0f14; color: #e6edf3; border: 1px solid #334155; border-radius: 7px; padding: 8px 10px; font: inherit; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 7px; padding: 8px 12px; font: inherit; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
</style>
</head>
<body>
<header>
  <span class="dot" id="dot"></span>
  <h1>FaceGate — live Pi camera</h1>
  <span class="muted" id="clock"></span>
</header>
<main>
  <div class="video"><img id="feed" src="/stream.mjpg" alt="live feed"></div>
  <aside class="panel">
    <h2>Status</h2>
    <div class="row"><span class="k">State</span><span class="v" id="state">—</span></div>
    <div class="row"><span class="k">Model</span><span class="v" id="model">—</span></div>
    <div class="row"><span class="k">Device</span><span class="v" id="device">—</span></div>
    <div class="row"><span class="k">Identities</span><span class="v" id="identities">—</span></div>
    <div class="row"><span class="k">Faces now</span><span class="v" id="faces">—</span></div>
    <div class="row"><span class="k">Inference</span><span class="v" id="infer">—</span></div>
    <div class="row"><span class="k">Matches</span><span class="v" id="matches">—</span></div>
    <div class="row"><span class="k">Threshold</span><span class="v" id="threshold">—</span></div>
    <div class="match" id="matchbox" hidden>
      <div class="name" id="mname"></div>
      <div class="muted" id="mscore"></div>
    </div>
    <div class="enroll">
      <h2>Enroll this person</h2>
      <div class="row2">
        <input id="ename" placeholder="Name" maxlength="40">
        <button id="ebtn" onclick="startEnroll()">Start</button>
      </div>
      <div class="muted" id="eprog"></div>
    </div>
    <p class="muted">Bound to 127.0.0.1. Frames are processed in memory only.</p>
  </aside>
</main>
<script>
async function tick() {
  try {
    const r = await fetch('/status.json', {cache: 'no-store'});
    const s = await r.json();
    document.getElementById('state').textContent = s.state || '—';
    document.getElementById('model').textContent = s.model || '—';
    document.getElementById('device').textContent = s.device || '—';
    document.getElementById('identities').textContent = s.identities ?? '—';
    document.getElementById('faces').textContent = s.faces ?? '—';
    document.getElementById('infer').textContent = s.infer_ms ? s.infer_ms + ' ms' : '—';
    document.getElementById('matches').textContent = s.matches_total ?? '—';
    document.getElementById('threshold').textContent = s.threshold ?? '—';
    document.getElementById('dot').className = 'dot' + (s.state === 'live' ? ' live' : '');
    const box = document.getElementById('matchbox');
    if (s.last_match) {
      box.hidden = false;
      document.getElementById('mname').textContent = s.last_match.name;
      document.getElementById('mscore').textContent =
        'similarity ' + s.last_match.score + ' · ' + s.last_match.time;
    } else { box.hidden = true; }
    document.getElementById('clock').textContent = new Date().toLocaleTimeString();
    const e = s.enroll;
    const prog = document.getElementById('eprog');
    const btn = document.getElementById('ebtn');
    if (e && e.state === 'collecting') {
      prog.textContent = 'Collecting ' + e.collected + '/' + e.needed + ' — look straight at the camera';
      btn.disabled = true;
    } else if (e && e.state === 'done') {
      prog.textContent = 'Enrolled ' + e.name + ' · ' + String(e.identity_id).slice(0, 8) + '…';
      btn.disabled = false;
    } else if (!e) {
      if (prog.textContent.indexOf('Collecting') === 0) prog.textContent = '';
      btn.disabled = false;
    }
  } catch (e) {
    document.getElementById('dot').className = 'dot';
    document.getElementById('state').textContent = 'disconnected';
  }
}
async function startEnroll() {
  const name = document.getElementById('ename').value.trim();
  if (!name) { document.getElementById('ename').focus(); return; }
  const r = await fetch('/enroll', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name: name, samples: 5})
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) alert(j.error || 'enroll failed');
}
setInterval(tick, 700); tick();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    hub: Hub

    def log_message(self, format, *args):  # noqa: A002,A003
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        if self.path == "/enroll":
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
                }
            self._json(200, {"ok": True, "name": name, "samples": samples})
        elif self.path == "/enroll/cancel":
            with self.hub.lock:
                self.hub.enroll_job = None
            self._json(200, {"ok": True})
        else:
            self.send_error(404)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status.json":
            with self.hub.lock:
                body = json.dumps(self.hub.status).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path in ("/stream.mjpg", "/stream"):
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
        threading.Thread(target=inference, args=(hub, engine, args.db, threshold), daemon=True),
        threading.Thread(target=display, args=(hub, args.jpeg_quality), daemon=True),
    ]
    for t in threads:
        t.start()

    Handler.hub = hub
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
