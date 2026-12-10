import sys
import time
from typing import Callable, Optional

import cv2
import numpy as np

from facegate.capture import BaseCaptureStream
from facegate.database import FaceDatabase, IdentityRecord
from facegate.engine import DetectedFace, FaceEngine, MatchResult
from facegate.tracking import (
    DEFAULT_TRACKING_DELAY,
    TRACKING_PHASE,
    DetectionGate,
    PresenceTracker,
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

        collected_embeddings: list[np.ndarray] = []
        last_feedback_time = 0.0

        print(f"[*] Starting enrollment for '{name.strip()}'...")
        device_name = getattr(self.engine, "active_device", "CPU")
        print(f"[*] Active device: {device_name}")
        print(f"[*] Look at the camera. Collecting {samples_needed} face sample(s)...")
        if show_preview:
            print("[*] Preview controls: 'm' / 'f' to toggle mirror flip, 'q' / ESC to cancel.")

        preview_active = False
        try:
            for frame in stream.stream_frames():
                faces = self.engine.detect_faces(frame)
                display_frame = frame.copy() if show_preview else None

                # Single-face validation for enrollment clarity
                if len(faces) == 0:
                    status_text = "No face detected - look at camera"
                    status_color = (0, 165, 255)  # Orange
                elif len(faces) > 1:
                    status_text = f"Multiple faces detected ({len(faces)}) - please be alone in frame"
                    status_color = (0, 0, 255)  # Red
                else:
                    face = faces[0]
                    if face.score >= self.engine.min_confidence:
                        emb = self.engine.extract_embedding(frame, face)
                        collected_embeddings.append(emb)

                        status_text = f"Collecting sample {len(collected_embeddings)}/{samples_needed}"
                        status_color = (0, 255, 0)  # Green

                        # Draw bounding box and landmarks on preview
                        if display_frame is not None:
                            self._draw_face_overlay(display_frame, face, status_text, status_color)
                    else:
                        status_text = f"Low confidence ({face.score:.2f}) - adjust lighting/position"
                        status_color = (0, 165, 255)

                current_time = time.time()
                if current_time - last_feedback_time >= 0.8:
                    print(f"  -> {status_text}")
                    last_feedback_time = current_time

                if show_preview and display_frame is not None:
                    self._draw_status_banner(display_frame, status_text, status_color)
                    cv2.imshow(window_name, display_frame)
                    preview_active = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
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

            # Average and re-normalize samples for stable embedding representation
            mean_embedding = np.mean(collected_embeddings, axis=0)
            mean_embedding_norm = np.linalg.norm(mean_embedding)
            if mean_embedding_norm > 1e-12:
                mean_embedding = mean_embedding / mean_embedding_norm

            record = self.db.save_identity(
                name=name,
                embedding=mean_embedding,
                meta={"samples_collected": samples_needed},
            )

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
        presence_tracker: Optional[PresenceTracker] = None,
    ) -> int:
        """Stream frames and perform real-time facial recognition against database."""
        candidates = self.db.list_identities()
        if not candidates:
            print(
                f"[!] No enrolled identities found in database '{self.db.db_path}'.\n"
                f"    Please register a face first: uv run facegate register --name '<NAME>'",
                file=sys.stderr,
            )
            return 0

        engine_dim = getattr(self.engine, "embedding_dim", 512)
        compat_candidates = [c for c in candidates if c.embedding.size == engine_dim]
        if not compat_candidates:
            stored_dims = list({c.embedding.size for c in candidates})
            print(
                f"[!] Warning: Database contains {len(candidates)} identities with {stored_dims}-d "
                f"embeddings, but current engine expects {engine_dim}-d embeddings.\n"
                f"    If using legacy 128-d records, run with '--backend opencv'.\n"
                f"    To utilize the upgraded high-accuracy ResNet-50 ArcFace model with multi-crop "
                f"scanning, re-enroll identities: uv run facegate register --name '<NAME>'",
                file=sys.stderr,
            )
            return 0

        candidates = compat_candidates

        effective_threshold = (
            threshold if threshold is not None else self.engine.DEFAULT_COSINE_THRESHOLD
        )
        gate = tracking_gate if tracking_gate is not None else DetectionGate(tracking_delay)
        tracker = presence_tracker if presence_tracker is not None else PresenceTracker()
        print(f"[*] Starting facial recognition...")
        device_name = getattr(self.engine, "active_device", "CPU")
        print(f"[*] Active device: {device_name}")
        print(f"[*] Known database identities: {len(candidates)}")
        print(f"[*] Match threshold (cosine similarity): {effective_threshold:.3f}")
        print(
            f"[*] Per-subject warm-up: each subject is tracked for "
            f"{gate.delay_s:.1f}s before detection starts."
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
                present = tracker.detect(frame)
                gate.update(present)
                display_frame = frame.copy() if show_preview else None
                faces = self.engine.detect_faces(frame) if gate.detection_active else []

                frame_had_match = False
                for face in faces:
                    emb = self.engine.extract_embedding(frame, face)
                    match_result = self.engine.match(
                        emb, candidates, threshold=effective_threshold
                    )

                    if match_result is not None:
                        match_count += 1
                        frame_had_match = True
                        identity = match_result.identity
                        score = match_result.score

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
                            on_match_callback(match_result)

                        if display_frame is not None:
                            label = f"{identity.name} ({score:.2f})"
                            self._draw_face_overlay(display_frame, face, label, (0, 255, 0))
                    else:
                        if display_frame is not None:
                            self._draw_face_overlay(display_frame, face, "Unknown", (0, 0, 255))

                if show_preview and display_frame is not None:
                    if gate.detection_active:
                        status_text = (
                            f"Active | Faces: {len(faces)} | Matches: {match_count}"
                        )
                        status_color = (255, 255, 255)
                    elif gate.phase == TRACKING_PHASE:
                        status_text = f"Tracking | detection in {gate.remaining():.1f}s"
                        status_color = (255, 180, 84)  # Amber
                        for bx, by, bw, bh in getattr(tracker, "boxes", []):
                            cv2.rectangle(
                                display_frame,
                                (bx, by),
                                (bx + bw, by + bh),
                                status_color,
                                2,
                            )
                    else:
                        status_text = "Awaiting subject"
                        status_color = (140, 140, 140)
                    self._draw_status_banner(display_frame, status_text, status_color)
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

    @staticmethod
    def _draw_face_overlay(
        image: np.ndarray,
        face: DetectedFace,
        label: str,
        color: tuple[int, int, int],
    ) -> None:
        """Draw bounding box, landmarks, and label on the image."""
        x, y, w, h = face.bbox
        # Clamp to frame boundaries
        h_img, w_img = image.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_img, x + w), min(h_img, y + h)

        # Thin box plus corner brackets: readable over any scene, HUD-like.
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        seg = max(10, min(w, h) // 6)
        for px, py, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(image, (px, py), (px + dx * seg, py), color, 2, cv2.LINE_AA)
            cv2.line(image, (px, py), (px, py + dy * seg), color, 2, cv2.LINE_AA)

        # Landmarks
        for point in face.landmarks:
            px, py = int(point[0]), int(point[1])
            if 0 <= px < w_img and 0 <= py < h_img:
                cv2.circle(image, (px, py), 1, color, -1, cv2.LINE_AA)

        # Label pill
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (txt_w, txt_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pad_x, pad_y = 7, 5
        lx1 = x1
        ly2 = y1 - 6
        ly1 = ly2 - txt_h - pad_y * 2
        if ly1 < 0:
            ly1 = y1 + 6
            ly2 = ly1 + txt_h + pad_y * 2
        lx2 = min(w_img - 1, lx1 + txt_w + pad_x * 2)
        cv2.rectangle(image, (lx1, ly1), (lx2, ly2), color, -1, cv2.LINE_AA)
        cv2.putText(
            image,
            label,
            (lx1 + pad_x, ly2 - pad_y - 1),
            font,
            font_scale,
            (10, 12, 5),
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_status_banner(
        image: np.ndarray,
        text: str,
        color: tuple[int, int, int],
    ) -> None:
        """Draw top banner with status message."""
        cv2.rectangle(image, (0, 0), (image.shape[1], 28), (30, 30, 30), -1)
        cv2.putText(
            image,
            text,
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            1,
            cv2.LINE_AA,
        )
