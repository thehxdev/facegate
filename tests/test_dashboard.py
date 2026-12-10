"""Dashboard-side tests for the idle -> tracking -> detection cycle."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from facegate.database import FaceDatabase

REPO_DIR = Path(__file__).resolve().parent.parent
LIVE_VIEW_PATH = REPO_DIR / "server" / "dashboard" / "live_view.py"


@pytest.fixture(scope="module")
def live_view():
    spec = importlib.util.spec_from_file_location("facegate_live_view", LIVE_VIEW_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StepClock:
    """Monotonic clock the scripted hub advances once per frame."""

    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        return self.now


class ScriptedHub:
    """Minimal Hub that feeds a fixed frame list and records published status."""

    _OWN = {"hub", "_frames", "_clock", "_index", "statuses"}

    def __init__(self, hub_cls, frames, clock: StepClock) -> None:
        object.__setattr__(self, "hub", hub_cls())
        object.__setattr__(self, "_frames", list(frames))
        object.__setattr__(self, "_clock", clock)
        object.__setattr__(self, "_index", 0)
        object.__setattr__(self, "statuses", [])

    def __getattr__(self, item):
        return getattr(self.hub, item)

    def __setattr__(self, key, value):
        if key in self._OWN:
            object.__setattr__(self, key, value)
        else:
            setattr(self.hub, key, value)

    def wait_frame(self, last_seq, timeout=2.0):
        if self._index > 0:
            self.statuses.append(dict(self.hub.status))
        if self._index >= len(self._frames):
            self.hub.stop = True
            return None, last_seq
        frame = self._frames[self._index]
        self._index += 1
        if self._index > 1:
            self._clock.now += self._clock.step
        self.hub.seq = self._index
        return frame, self._index


class ScriptedPresence:
    """Presence tracker stand-in: one scripted signal per frame."""

    def __init__(self, script=None, default: bool = True) -> None:
        self.script = list(script or [])
        self.default = default
        self.boxes = []

    def detect(self, frame) -> bool:
        return self.script.pop(0) if self.script else self.default


def _engine(detect_times=None):
    engine = MagicMock()
    engine.model_name = "buffalo_l"
    engine.active_device = "CPU"
    if detect_times is None:
        engine.detect_faces.return_value = []
    else:

        def detect(frame):
            detect_times.append(frame)
            return []

        engine.detect_faces.side_effect = detect
    return engine


def test_dashboard_reports_idle_then_tracking_then_detection(live_view, monkeypatch, tmp_path):
    clock = StepClock(step=0.5)
    monkeypatch.setattr("facegate.tracking.time.monotonic", clock)

    calls = []
    engine = _engine(calls)
    db_path = str(tmp_path / "dash.db")
    FaceDatabase(db_path).close()

    # Nobody for the first 2 frames, then a subject stays for 12 frames.
    presence = ScriptedPresence([False, False] + [True] * 12)
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(14)]
    hub = ScriptedHub(live_view.Hub, frames, clock)

    live_view.inference(hub, engine, db_path, 0.45, tracking_delay=3.0, tracker=presence)

    phases = [s.get("phase") for s in hub.statuses if "phase" in s]
    assert phases[0] == "idle", f"first published phase should be idle: {phases}"
    assert "tracking" in phases, f"dashboard never reported tracking: {phases}"
    assert phases[-1] == "detection"

    idle_states = [s for s in hub.statuses if s.get("phase") == "idle"]
    assert all(s["phase_label"] == "AWAITING SUBJECT" for s in idle_states)
    assert all(s["detection_active"] is False for s in idle_states)

    tracking_states = [s for s in hub.statuses if s.get("phase") == "tracking"]
    assert all(s["detection_active"] is False for s in tracking_states)
    assert all(s["phase_label"] == "TRACKING" for s in tracking_states)
    assert all(s["tracking_remaining_s"] > 0 for s in tracking_states)

    final = hub.statuses[-1]
    assert final["detection_active"] is True
    assert final["phase_label"] == "FACE DETECTION ACTIVE"
    assert final["tracking_remaining_s"] == 0.0
    assert final["state"] == "live"

    # Two absent frames, then presence from t=1.0, so the warm-up completes at
    # t=4.0 and detection runs on the remaining six frames.
    assert calls, "engine detection never ran after the handover"
    assert len(calls) == 6

    json.dumps(final)  # the HUD consumes this over /status.json


def test_dashboard_returns_to_idle_when_the_subject_leaves(live_view, monkeypatch, tmp_path):
    clock = StepClock(step=0.5)
    monkeypatch.setattr("facegate.tracking.time.monotonic", clock)

    engine = _engine()
    db_path = str(tmp_path / "dash_leave.db")
    FaceDatabase(db_path).close()

    # Present long enough to detect, then gone for well over the grace window.
    presence = ScriptedPresence([True] * 10 + [False] * 8)
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(18)]
    hub = ScriptedHub(live_view.Hub, frames, clock)

    live_view.inference(hub, engine, db_path, 0.45, tracking_delay=3.0, tracker=presence)

    phases = [s.get("phase") for s in hub.statuses if "phase" in s]
    assert phases[-1] == "idle", f"dashboard stayed live after the subject left: {phases}"
    assert "detection" in phases
    assert hub.statuses[-1]["detection_active"] is False
    assert hub.statuses[-1]["phase_label"] == "AWAITING SUBJECT"


def test_dashboard_honours_zero_tracking_delay(live_view, monkeypatch, tmp_path):
    clock = StepClock(step=0.5)
    monkeypatch.setattr("facegate.tracking.time.monotonic", clock)

    engine = _engine()
    db_path = str(tmp_path / "dash0.db")
    FaceDatabase(db_path).close()

    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(3)]
    hub = ScriptedHub(live_view.Hub, frames, clock)

    live_view.inference(
        hub, engine, db_path, 0.45, tracking_delay=0.0, tracker=ScriptedPresence()
    )

    assert all(s.get("detection_active") is True for s in hub.statuses)
    assert engine.detect_faces.call_count == 3


def test_dashboard_html_exposes_the_three_phases(live_view):
    page = live_view.PAGE

    assert 'id="phaseTag"' in page
    assert "s.phase" in page
    assert "s.tracking_remaining_s" in page
    assert "AWAITING SUBJECT" in page
    assert "TRACKING ·" in page
    assert "FACE DETECTION ACTIVE" in page
