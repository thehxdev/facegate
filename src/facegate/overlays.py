"""Drawing helpers shared by the CLI preview window and the dashboard stream.

They live outside :mod:`facegate.service` because both frontends annotate the
same frames and neither should reach into the other's private methods.
"""

import cv2
import numpy as np

from facegate.engine import DetectedFace

# Palette used for annotated frames. BGR, because OpenCV.
MATCH_COLOR = (79, 255, 212)
UNKNOWN_COLOR = (90, 107, 255)
TRACKING_COLOR = (255, 180, 84)
IDLE_COLOR = (140, 140, 140)
ACTIVE_COLOR = (255, 255, 255)


def draw_face_overlay(
    image: np.ndarray,
    face: DetectedFace,
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a bounding box, landmarks and a label pill on ``image`` in place."""
    x, y, w, h = face.bbox
    h_img, w_img = image.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)

    # Thin box plus corner brackets: readable over any scene, HUD-like.
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    seg = max(10, min(w, h) // 6)
    for px, py, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(image, (px, py), (px + dx * seg, py), color, 2, cv2.LINE_AA)
        cv2.line(image, (px, py), (px, py + dy * seg), color, 2, cv2.LINE_AA)

    for point in face.landmarks:
        px, py = int(point[0]), int(point[1])
        if 0 <= px < w_img and 0 <= py < h_img:
            cv2.circle(image, (px, py), 1, color, -1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    (txt_w, txt_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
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


def draw_status_banner(image: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    """Draw the top status banner on ``image`` in place."""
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


def draw_tracking_boxes(image: np.ndarray, boxes, color: tuple[int, int, int] = TRACKING_COLOR) -> None:
    """Draw the cheap presence boxes shown during the tracking warm-up."""
    for bx, by, bw, bh in boxes:
        cv2.rectangle(image, (bx, by), (bx + bw, by + bh), color, 2)
