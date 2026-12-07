#!/usr/bin/env python3
"""End-to-end link test for the FaceGate Pi camera path.

Requires an active link (scripts/pi-camera.sh start). The test:
  1. opens the MJPEG URL through VideoCaptureStream,
  2. checks frame shape/dtype and frame rate,
  3. stops the sender mid-stream (simulated connection loss),
  4. verifies the reader survives the gap and resumes after restart,
  5. closes cleanly.

It stores no images and no biometric data.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from facegate.capture import VideoCaptureStream  # noqa: E402


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=REPO_DIR, check=False, capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/stream.mjpg")
    ap.add_argument("--frames-before", type=int, default=10)
    ap.add_argument("--frames-after", type=int, default=10)
    ap.add_argument("--reconnect-attempts", type=int, default=30)
    ap.add_argument("--restart-wait", type=float, default=2.0)
    ap.add_argument("--result-file", default=None)
    args = ap.parse_args()

    result: dict = {"url": args.url, "ok": False, "stages": []}

    def stage(name: str, **data) -> None:
        entry = {"stage": name, **data}
        result["stages"].append(entry)
        print(json.dumps(entry), flush=True)

    stream = VideoCaptureStream(
        args.url,
        reconnect_attempts=args.reconnect_attempts,
        reconnect_delay=0.5,
    )
    try:
        frames = []
        t0 = time.time()
        for frame in stream.stream_frames(max_frames=args.frames_before):
            frames.append(frame)
        elapsed = time.time() - t0
        if not frames:
            stage("initial_capture", ok=False, error="no frames")
            return 1

        arr = frames[-1]

        # MJPEG clients receive buffered frames in a burst; drain and measure
        # the steady-state rate separately.
        live_fps = None
        cap = getattr(stream, "_cap", None)
        if cap is not None:
            for _ in range(10):
                cap.read()
            t1 = time.time()
            n = 0
            while time.time() - t1 < 2.0:
                ret, _ = cap.read()
                if ret:
                    n += 1
            live_fps = round(n / (time.time() - t1), 1)

        stage(
            "initial_capture",
            ok=True,
            frames=len(frames),
            shape=list(arr.shape),
            dtype=str(arr.dtype),
            mean_bgr=[round(float(v), 1) for v in arr.reshape(-1, 3).mean(axis=0)],
            seconds=round(elapsed, 2),
            burst_fps=round(len(frames) / elapsed, 1) if elapsed else None,
            live_fps=live_fps,
        )
        if arr.shape != (480, 640, 3) or arr.dtype != np.uint8:
            stage("format_check", ok=False, error="unexpected frame format")
            return 1
        stage("format_check", ok=True)

        stage("dropping_connection", ok=True)
        run(["bash", str(REPO_DIR / "scripts" / "pi-camera.sh"), "stop"])
        time.sleep(args.restart_wait)
        stage("restarting_sender", ok=True)
        run(["bash", str(REPO_DIR / "scripts" / "pi-camera.sh"), "start"])

        # The generator is already mid-flight; it will hit a read failure and
        # reconnect. Collect frames until we see the post-restart ones.
        seen = 0
        resumed = False
        deadline = time.time() + 90
        while seen < args.frames_after and time.time() < deadline:
            if getattr(stream, "_cap", None) is None:
                try:
                    stream._open()
                except RuntimeError:
                    time.sleep(0.5)
                    continue
            try:
                for frame in stream.stream_frames(max_frames=args.frames_after - seen):
                    if frame.shape != (480, 640, 3):
                        stage("resume", ok=False, error=f"bad shape {frame.shape}")
                        return 1
                    seen += 1
                    resumed = True
            except RuntimeError:
                time.sleep(0.5)
        stage("resume", ok=resumed and seen >= args.frames_after, frames=seen)
        result["ok"] = resumed and seen >= args.frames_after
    finally:
        stream.close()
        stage("clean_shutdown", ok=True)

    if args.result_file:
        Path(args.result_file).write_text(json.dumps(result, indent=2))
    print(json.dumps({"result": result["ok"]}, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
