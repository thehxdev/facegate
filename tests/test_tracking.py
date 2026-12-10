import time

import numpy as np
import pytest

from facegate.tracking import (
    DEFAULT_TRACKING_DELAY,
    DETECTION_PHASE,
    IDLE_PHASE,
    PHASE_LABELS,
    TRACKING_PHASE,
    DetectionGate,
    PresenceTracker,
)


class FakeClock:
    """Manually advanced monotonic clock."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_default_tracking_delay_is_three_seconds():
    assert DEFAULT_TRACKING_DELAY == pytest.approx(3.0)


def test_gate_begins_idle():
    gate = DetectionGate(clock=FakeClock())

    assert gate.phase == IDLE_PHASE
    assert gate.phase_label == "AWAITING SUBJECT"
    assert gate.detection_active is False
    assert gate.started is False


def test_subject_starts_the_warmup():
    clock = FakeClock()
    gate = DetectionGate(clock=clock)

    assert gate.update(True) == TRACKING_PHASE
    assert gate.phase_label == "TRACKING"
    assert gate.remaining() == pytest.approx(3.0)
    assert gate.detection_active is False


def test_detection_opens_after_three_seconds_of_presence():
    clock = FakeClock()
    gate = DetectionGate(clock=clock)
    gate.update(True)

    clock.advance(2.99)
    gate.update(True)
    assert gate.phase == TRACKING_PHASE
    assert gate.detection_active is False

    clock.advance(0.02)  # t = 3.01
    gate.update(True)
    assert gate.phase == DETECTION_PHASE
    assert gate.phase_label == "FACE DETECTION ACTIVE"
    assert gate.remaining() == pytest.approx(0.0)


def test_absence_shorter_than_grace_keeps_the_phase():
    clock = FakeClock()
    gate = DetectionGate(clock=clock)
    gate.update(True)
    clock.advance(1.0)
    gate.update(True)

    clock.advance(0.5)
    gate.update(False)  # brief head turn
    clock.advance(0.5)
    gate.update(False)  # 1.0 s gap, grace is 1.5 s
    assert gate.phase == TRACKING_PHASE
    assert gate.elapsed() == pytest.approx(2.0)


def test_subject_leaving_resets_the_gate():
    clock = FakeClock()
    gate = DetectionGate(clock=clock)
    gate.update(True)
    clock.advance(3.5)
    gate.update(True)
    assert gate.detection_active is True

    clock.advance(1.6)  # longer than the grace window
    gate.update(False)
    assert gate.phase == IDLE_PHASE
    assert gate.phase_label == "AWAITING SUBJECT"
    assert gate.detection_active is False


def test_next_subject_goes_through_tracking_again():
    clock = FakeClock()
    gate = DetectionGate(clock=clock)
    gate.update(True)
    clock.advance(3.5)
    gate.update(True)
    assert gate.detection_active is True

    clock.advance(2.0)
    gate.update(False)  # subject left
    assert gate.phase == IDLE_PHASE

    gate.update(True)  # someone new walks in
    assert gate.phase == TRACKING_PHASE
    assert gate.remaining() == pytest.approx(3.0)
    assert gate.detection_active is False


def test_zero_delay_enables_detection_on_the_first_sighting():
    clock = FakeClock()
    gate = DetectionGate(delay_s=0.0, clock=clock)

    assert gate.update(True) == DETECTION_PHASE
    assert gate.detection_active is True


def test_negative_delay_is_clamped_to_zero():
    gate = DetectionGate(delay_s=-5.0, clock=FakeClock())
    gate.update(True)
    gate.update(True)

    assert gate.delay_s == 0.0
    assert gate.detection_active is True


def test_reset_clears_state():
    clock = FakeClock()
    gate = DetectionGate(clock=clock)
    gate.update(True)
    clock.advance(2.0)
    gate.reset()

    assert gate.phase == IDLE_PHASE
    assert gate.started is False
    assert gate.elapsed() == 0.0


def test_snapshot_carries_the_fields_the_dashboard_reads():
    clock = FakeClock()
    gate = DetectionGate(clock=clock)
    gate.update(True)
    clock.advance(1.25)

    snap = gate.snapshot()
    assert snap["phase"] == TRACKING_PHASE
    assert snap["phase_label"] == PHASE_LABELS[TRACKING_PHASE]
    assert snap["detection_active"] is False
    assert snap["tracking_delay_s"] == pytest.approx(3.0)
    assert snap["tracking_elapsed_s"] == pytest.approx(1.25)
    assert snap["tracking_remaining_s"] == pytest.approx(1.75)

    clock.advance(2.0)
    gate.update(True)
    snap = gate.snapshot()
    assert snap["phase"] == DETECTION_PHASE
    assert snap["detection_active"] is True
    assert snap["tracking_remaining_s"] == pytest.approx(0.0)


def test_snapshot_is_json_serializable():
    import json

    gate = DetectionGate(clock=FakeClock())
    gate.update(True)
    json.dumps(gate.snapshot())


def test_default_clock_is_monotonic():
    gate = DetectionGate(delay_s=0.0)
    before = time.monotonic()
    gate.update(True)
    assert time.monotonic() >= before
    assert gate.elapsed() >= 0.0


# -- presence tracker ---------------------------------------------------


def _blank():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_presence_tracker_reports_still_scene_absent():
    tracker = PresenceTracker()
    frame = _blank()

    assert tracker.detect(frame) is False
    assert tracker.detect(frame) is False  # no motion between identical frames


def test_presence_tracker_reports_motion_present():
    tracker = PresenceTracker()
    assert tracker.detect(_blank()) is False

    moved = _blank()
    moved[100:300, 200:400] = 200
    assert tracker.detect(moved) is True


def test_presence_tracker_exposes_no_boxes_without_a_face():
    tracker = PresenceTracker()
    tracker.detect(_blank())
    tracker.detect(_blank())

    assert tracker.boxes == []
