import json

import pytest

from facegate.pir import (
    ACTIVE,
    IDLE,
    WARMING,
    CameraConfig,
    MotionSession,
    PirConfig,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_session(clock=None, **cfg):
    clock = clock or FakeClock()
    params = {"warmup_seconds": 0.0, **cfg}
    return MotionSession(PirConfig(**params), clock=clock), clock


# -- configuration ------------------------------------------------------


def test_config_defaults_when_file_is_missing(tmp_path):
    cfg = PirConfig.load(tmp_path / "nope.json")

    assert cfg.enabled is True
    assert cfg.gpio_pin == 17
    assert cfg.numbering_mode == "BCM"
    assert cfg.active_high is True
    assert cfg.warmup_seconds == 60
    assert cfg.inactivity_timeout_seconds == 10


def test_config_reads_the_motion_detection_block(tmp_path):
    path = tmp_path / "facegate.json"
    path.write_text(
        json.dumps(
            {
                "motion_detection": {
                    "backend": "pir",
                    "pir": {
                        "enabled": "true",
                        "gpio_pin": 17,
                        "inactivity_timeout_seconds": 7,
                        "recognition_timeout_seconds": 20,
                        "unknown_key": "ignored",
                    },
                }
            }
        )
    )

    cfg = PirConfig.load(path)

    assert cfg.enabled is True
    assert cfg.inactivity_timeout_seconds == 7
    assert cfg.recognition_timeout_seconds == 20
    assert cfg.gpio_pin == 17


def test_config_tolerates_a_missing_pir_block(tmp_path):
    path = tmp_path / "facegate.json"
    path.write_text(json.dumps({"camera": {"width": 640}}))

    assert PirConfig.load(path).gpio_pin == 17


# -- state machine ------------------------------------------------------


def test_warmup_ignores_motion():
    session, clock = make_session(warmup_seconds=60)

    assert session.state == WARMING
    assert session.motion_event() is False
    clock.advance(59)
    session.tick()
    assert session.state == WARMING
    clock.advance(2)
    assert session.tick() == ["warmup_done"]
    assert session.state == IDLE


def test_motion_starts_the_camera():
    session, clock = make_session()

    assert session.state == IDLE
    assert session.motion_event() is True
    assert session.state == ACTIVE
    assert session.stats.camera_starts == 1


def test_repeated_motion_does_not_restart_the_camera():
    session, clock = make_session()

    session.motion_event()
    for _ in range(5):
        clock.advance(1)
        session.update_level(True)
        assert session.motion_event() is False
        session.release_event()

    assert session.state == ACTIVE
    assert session.stats.camera_starts == 1
    assert session.stats.motion_events == 6


def test_inactivity_stops_the_camera():
    session, clock = make_session(inactivity_timeout_seconds=10)

    session.motion_event()
    clock.advance(5)
    session.release_event()  # inactivity counts from the last activity
    clock.advance(9.9)
    assert session.tick() == []
    clock.advance(0.2)
    assert session.tick() == ["stop_camera"]
    assert session.state == IDLE


def test_motion_during_the_session_extends_it():
    session, clock = make_session(inactivity_timeout_seconds=10)

    session.motion_event()
    for _ in range(3):
        clock.advance(8)
        session.motion_event()  # somebody still moving
    clock.advance(9)
    assert session.tick() == []
    assert session.state == ACTIVE


def test_stuck_high_forces_a_timeout_and_requires_a_release():
    session, clock = make_session(
        inactivity_timeout_seconds=10, recognition_timeout_seconds=30
    )

    session.motion_event()
    session.update_level(True)
    for _ in range(3):
        clock.advance(8)
        session.update_level(True)
        session.tick()  # keeps the session alive through activity below?
        session.motion_event()

    clock.advance(7)
    session.update_level(True)
    actions = session.tick()

    assert "session_forced_timeout" in actions
    assert "stop_camera" in actions
    assert session.state == IDLE
    assert session.stats.forced_timeouts == 1

    # A stuck sensor must not re-arm on its own HIGH level.
    assert session.motion_event() is False
    session.release_event()
    session.update_level(False)
    # A real LOW edge re-arms, but the cooldown still protects the camera.
    clock.advance(3)
    assert session.motion_event() is True


def test_a_held_high_level_keeps_the_session_alive():
    """HC-SR501 holds HIGH for seconds after motion: no new edges arrive."""
    session, clock = make_session(
        inactivity_timeout_seconds=10, recognition_timeout_seconds=300
    )

    session.motion_event()
    session.update_level(True)
    for _ in range(9):  # 90 s of continuous HIGH, as the sensor does by default
        clock.advance(10)
        assert session.tick() == []
    assert session.state == ACTIVE
    assert session.stats.camera_starts == 1

    # When the sensor finally drops, the inactivity timer starts counting.
    session.release_event()
    clock.advance(10.5)
    assert session.tick() == ["stop_camera"]


def test_cooldown_delays_the_next_camera_start():
    session, clock = make_session(inactivity_timeout_seconds=5, cooldown_seconds=2)

    session.motion_event()
    clock.advance(6)
    assert session.tick() == ["stop_camera"]

    clock.advance(0.5)
    assert session.motion_event() is False  # armed, but too soon to start
    assert session.state == ACTIVE
    clock.advance(1.0)
    assert session.tick() == []
    clock.advance(0.6)
    assert session.tick() == ["start_camera"]
    assert session.stats.camera_starts == 2


def test_snapshot_reports_what_the_dashboard_needs():
    session, clock = make_session(warmup_seconds=5)
    clock.advance(6)
    session.tick()

    snap = session.snapshot()

    assert snap["state"] == IDLE
    assert snap["config"]["gpio_pin"] == 17
    assert "warmup_remaining" in snap
    json.dumps(snap)


# -- camera config ------------------------------------------------------


def test_camera_config_defaults_when_file_is_missing(tmp_path):
    cfg = CameraConfig.load(tmp_path / "nope.json")

    assert cfg.width == 640
    assert cfg.height == 480
    assert cfg.fps == 30
    assert cfg.http_port == 8095


def test_camera_config_reads_the_camera_block(tmp_path):
    path = tmp_path / "facegate.json"
    path.write_text(
        json.dumps({"camera": {"width": 1280, "fps": 15, "http_port": 9000}})
    )

    cfg = CameraConfig.load(path)

    assert cfg.width == 1280
    assert cfg.fps == 15
    assert cfg.http_port == 9000
    assert cfg.jpeg_quality == 72  # unspecified keys keep their defaults
