#!/usr/bin/env python3
"""Detection probe: report faces seen on a stream without storing images."""

import argparse
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from facegate.capture import VideoCaptureStream  # noqa: E402
from facegate.engine import FaceEngine  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095/stream.mjpg")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min-confidence", type=float, default=0.8)
    args = ap.parse_args()

    engine = FaceEngine(device=args.device, min_confidence=args.min_confidence)
    print(f"model={engine.model_name} device={engine.active_device}", flush=True)

    best = 0.0
    total_frames = 0
    faces_seen = 0
    t_end = time.time() + args.seconds
    with VideoCaptureStream(args.url, reconnect_attempts=3, reconnect_delay=0.5) as stream:
        while time.time() < t_end:
            for frame in stream.stream_frames(max_frames=1):
                t0 = time.time()
                faces = engine.detect_faces(frame)
                dt = time.time() - t0
                total_frames += 1
                if faces:
                    faces_seen += 1
                    top = max(f.score for f in faces)
                    best = max(best, top)
                    box = max(faces, key=lambda f: f.score).bbox
                    print(
                        f"frame={total_frames} faces={len(faces)} top_score={top:.3f} "
                        f"bbox={box} infer={dt*1000:.0f}ms",
                        flush=True,
                    )
                else:
                    print(f"frame={total_frames} faces=0 infer={dt*1000:.0f}ms", flush=True)

    print(
        f"SUMMARY frames={total_frames} with_faces={faces_seen} best_score={best:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
