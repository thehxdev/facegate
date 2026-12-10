"""CLI-facing orchestration: enrollment and a previewable recognition loop.

The recognition loop itself lives in :mod:`facegate.pipeline`; this module only
adds console output, the optional OpenCV preview window and persistence.
"""

import sys
import time
from typing import Callable, Optional

import cv2

from facegate.capture import BaseCaptureStream
from facegate.database import FaceDatabase, IdentityRecord
from facegate.engine import FaceEngine, MatchResult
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


class FaceGateService:
    """Coordinates video capture, face detection, embedding extraction, and persistence."""

    def __init__(self, db: FaceDatabase, engine: FaceEngine) -> None:
        self.db = db
        self.engine = engine

    def register(
        self,
        name: str,
        stream: BaseCaptureStream,
        samples_needed: int = 5,
        show_preview: bool = True,
        window_name: str = "FaceGate - Enrollment",
    ) -> IdentityRecord:
        """Enroll a new identity by capturing high-confidence face embeddings."""
        if not name or not name.strip():
            raise ValueError("Identity name cannot be empty.")

        collected_embeddings = []
        last_feedback_time = 0.0

        print(f"[*] Starting enrollment for '{name.strip()}'...")
        print(f"[*] Active device: {getattr(self.engine, 'active_device', 'CPU')}")
        print(f"[*] Look at the camera. Collecting {samples_needed} face sample(s)...")
        if show_preview:
            print("[*] Preview controls: 'm' / 'f' to toggle mirror flip, 'q' / ESC to cancel.")

        preview_active = False
        try:
            for frame in stream.stream_frames():
                faces = self.engine.detect_faces(frame)
                display_frame = frame.copy() if show_preview else None

                if len(faces) == 0:
                    status_text = "No face detected - look at camera"
                    status_color = (0, 165, 255)  # Orange
                elif len(faces) > 1:
                    status_text = f"Multiple faces detected ({len(faces)}) - please be alone in frame"
                    status_color = (0, 0, 255)  # Red
                else:
                    face = faces[0]
                    if face.score >= self.engine.min_confidence:
                        collected_embeddings.append(
                            self.engine.extract_embedding(frame, face)
                        )
                        status_text = f"Collecting sample {len(collected_embeddings)}/{samples_needed}"
                        status_color = (0, 255, 0)  # Green
                        if display_frame is not None:
                            draw_face_overlay(display_frame, face, status_text, status_color)
                    else:
                        status_text = f"Low confidence ({face.score:.2f}) - adjust lighting/position"
                        status_color = (0, 165, 255)

                current_time = time.time()
                if current_time - last_feedback_time >= 0.8:
                    print(f"  -> {status_text}")
                    last_feedback_time = current_time

                if show_preview and display_frame is not None:
                    draw_status_banner(display_frame, status_text, status_color)
                    cv2.imshow(window_name, display_frame)
                    preview_active = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        print("\n[!] Enrollment cancelled by user.")
                        raise KeyboardInterrupt("Enrollment cancelled by user.")
                    elif key in (ord("m"), ord("M"), ord("f"), ord("F")):
                        if hasattr(stream, "toggle_horizontal_flip"):
                            stream.toggle_horizontal_flip()
                            state = "ON" if getattr(stream, "flip_mode", None) == 1 else "OFF"
                            print(f"[*] Mirror flip toggled: {state}")

                if len(collected_embeddings) >= samples_needed:
                    break

            if len(collected_embeddings) < samples_needed:
                raise RuntimeError(
                    f"Capture ended before reaching {samples_needed} samples "
                    f"(only gathered {len(collected_embeddings)})."
                )

            record = self.db.save_identity_from_samples(name, collected_embeddings)

            print("\n==================================================")
            print("  [SUCCESS] Identity enrolled successfully!")
            print(f"  Name:       {record.name}")
            print(f"  ID:         {record.id}")
            print(f"  Database:   {self.db.db_path}")
            print(f"  Timestamp:  {record.created_at}")
            print("==================================================\n")
            return record

        finally:
            if preview_active:
                cv2.destroyWindow(window_name)

    def recognize(
        self,
        stream: BaseCaptureStream,
        threshold: Optional[float] = None,
        show_preview: bool = True,
        once: bool = False,
        on_match_callback: Optional[Callable[[MatchResult], None]] = None,
        max_frames: Optional[int] = None,
        window_name: str = "FaceGate - Recognition",
        tracking_delay: float = DEFAULT_TRACKING_DELAY,
        tracking_gate: Optional[DetectionGate] = None,
        presence_tracker: Optional[PresenceSource] = None,
    ) -> int:
        """Stream frames and perform real-time facial recognition against the database."""
        candidates = self.db.list_identities()
        if not candidates:
            print(
                f"[!] No enrolled identities found in database '{self.db.db_path}'.\n"
                f"    Please register a face first: uv run facegate register --name '<NAME>'",
                file=sys.stderr,
            )
            return 0

        engine_dim = getattr(self.engine, "embedding_dim", 512)
        compatible = [c for c in candidates if c.embedding.size == engine_dim]
        if not compatible:
            stored_dims = sorted({c.embedding.size for c in candidates})
            print(
                f"[!] Warning: Database contains {len(candidates)} identities with {stored_dims}-d "
                f"embeddings, but current engine expects {engine_dim}-d embeddings.\n"
                f"    If using legacy 128-d records, run with '--backend opencv'.\n"
                f"    To utilize the upgraded high-accuracy ArcFace model with multi-crop "
                f"scanning, re-enroll identities: uv run facegate register --name '<NAME>'",
                file=sys.stderr,
            )
            return 0

        effective_threshold = (
            threshold if threshold is not None else self.engine.DEFAULT_COSINE_THRESHOLD
        )
        pipeline = FacePipeline(
            engine=self.engine,
            candidates=compatible,
            threshold=effective_threshold,
            tracking_delay=tracking_delay,
            gate=tracking_gate,
            tracker=presence_tracker,
        )

        print("[*] Starting facial recognition...")
        print(f"[*] Active device: {getattr(self.engine, 'active_device', 'CPU')}")
        print(f"[*] Known database identities: {len(compatible)}")
        print(f"[*] Match threshold (cosine similarity): {effective_threshold:.3f}")
        print(
            f"[*] Per-subject warm-up: each subject is tracked for "
            f"{pipeline.delay_s:.1f}s before detection starts."
        )
        if show_preview:
            print("[*] Controls: 'm' / 'f' to toggle mirror flip, 'q' / ESC to exit.\n")
        else:
            print("[*] Running in headless mode.\n")

        match_count = 0
        preview_active = False
        last_logged_matches: dict[str, float] = {}  # Throttle console spam for identical matches

        try:
            for frame in stream.stream_frames(max_frames=max_frames):
                result = pipeline.process(frame)
                display_frame = frame.copy() if show_preview else None
                frame_had_match = False

                for annotation in result.annotations:
                    match = annotation.match
                    if match is not None:
                        match_count += 1
                        frame_had_match = True
                        identity = match.identity
                        score = match.score

                        now = time.time()
                        last_time = last_logged_matches.get(identity.id, 0.0)
                        if now - last_time >= 1.0 or once:
                            last_logged_matches[identity.id] = now
                            print("--------------------------------------------------")
                            print("  [MATCH FOUND]")
                            print(f"  Name:       {identity.name}")
                            print(f"  ID:         {identity.id}")
                            print(f"  Similarity: {score:.4f} (threshold: {effective_threshold:.3f})")
                            print(f"  Enrolled:   {identity.created_at}")
                            print("--------------------------------------------------")

                        if on_match_callback is not None:
                            on_match_callback(match)

                    if display_frame is not None:
                        draw_face_overlay(
                            display_frame,
                            annotation.face,
                            annotation.label if match is not None else "Unknown",
                            MATCH_COLOR if match is not None else UNKNOWN_COLOR,
                        )

                if show_preview and display_frame is not None:
                    if result.detection_active:
                        status_text = (
                            f"Active | Faces: {len(result.faces)} | Matches: {match_count}"
                        )
                        status_color = (255, 255, 255)
                    elif result.phase == TRACKING_PHASE:
                        status_text = (
                            f"Tracking | detection in {pipeline.remaining():.1f}s"
                        )
                        status_color = TRACKING_COLOR
                        draw_tracking_boxes(display_frame, pipeline.tracking_boxes, status_color)
                    else:
                        status_text = "Awaiting subject"
                        status_color = IDLE_COLOR
                    draw_status_banner(display_frame, status_text, status_color)
                    cv2.imshow(window_name, display_frame)
                    preview_active = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        print("\n[*] Recognition stopped by user.")
                        break
                    elif key in (ord("m"), ord("M"), ord("f"), ord("F")):
                        if hasattr(stream, "toggle_horizontal_flip"):
                            stream.toggle_horizontal_flip()
                            state = "ON" if getattr(stream, "flip_mode", None) == 1 else "OFF"
                            print(f"[*] Mirror flip toggled: {state}")

                if once and frame_had_match:
                    print("[*] Single-match mode completed.")
                    break

            return match_count

        finally:
            if preview_active:
                cv2.destroyWindow(window_name)
