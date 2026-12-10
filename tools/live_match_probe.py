#!/usr/bin/env python3
"""Compare live frames against the enrolled DB without storing anything."""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from facegate.capture import VideoCaptureStream  # noqa: E402
from facegate.database import FaceDatabase  # noqa: E402
from facegate.engine import FaceEngine  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/stream.mjpg")
    ap.add_argument("--db", required=True)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    db = FaceDatabase(args.db)
    people = db.list_identities()
    print(f"identities={len(people)}", flush=True)
    if not people:
        return 1

    engine = FaceEngine(device=args.device)
    print(f"model={engine.model_name} device={engine.active_device}", flush=True)

    seen = 0
    with VideoCaptureStream(args.url, reconnect_attempts=3, reconnect_delay=0.5) as stream:
        for frame in stream.stream_frames(max_frames=args.frames):
            faces = engine.detect_faces(frame)
            if not faces:
                print("no face", flush=True)
                continue
            face = max(faces, key=lambda f: f.score)
            emb = engine.extract_embedding(frame, face)
            for person in people:
                if person.embedding.size != emb.size:
                    continue
                sim = float(np.dot(emb, person.embedding) / (
                    np.linalg.norm(emb) * np.linalg.norm(person.embedding) + 1e-12
                ))
                print(
                    f"face_score={face.score:.3f} bbox={face.bbox} "
                    f"similarity[{person.name}]={sim:.4f}",
                    flush=True,
                )
            seen += 1
            if seen >= 5:
                break

    db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
