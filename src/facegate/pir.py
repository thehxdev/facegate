"""PIR-driven motion gating for FaceGate.

The HC-SR501 is a hardware motion detector: it drives a digital line HIGH when
it sees movement, so the software never has to look at pixels to decide whether
somebody is there. This module holds the parts that can be reasoned about
without the hardware:

* :class:`PirConfig`    - the ``motion_detection.pir`` block of the config.
* :class:`CameraConfig` - the ``camera`` block (libcamera-vid + HTTP defaults).
* :class:`MotionSession` - the idle -> active -> idle state machine driven by
  edges and time, returning the actions the caller must perform (start/stop the
  camera). It has no GPIO, no threads and an injectable clock, so it is fully
  testable off the Pi.

The Pi-side glue (GPIO edges, libcamera-vid, HTTP) lives in ``pi/pir_gate.py``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

WARMING = "warming"
IDLE = "idle"
ACTIVE = "active"

DEFAULT_CONFIG_PATH = Path("config.json")


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class PirConfig:
    """PIR settings, loaded from the project config file."""

    enabled: bool = True
    gpio_pin: int = 17
    numbering_mode: str = "BCM"
    active_high: bool = True
    warmup_seconds: float = 60.0
    debounce_ms: int = 100
    cooldown_seconds: float = 2.0
    inactivity_timeout_seconds: float = 10.0
    recognition_timeout_seconds: float = 30.0
    camera_keep_warm: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "PirConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in (data or {}).items() if k in known}
        if "enabled" in clean:
            clean["enabled"] = _as_bool(clean["enabled"])
        if "active_high" in clean:
            clean["active_high"] = _as_bool(clean["active_high"])
        if "camera_keep_warm" in clean:
            clean["camera_keep_warm"] = _as_bool(clean["camera_keep_warm"])
        return cls(**clean)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "PirConfig":
        """Read ``motion_detection.pir`` from the JSON project config.

        Missing file or missing block falls back to the documented defaults, so
        a broken config degrades to the sane behaviour instead of crashing.
        """
        target = Path(path) if path else DEFAULT_CONFIG_PATH
        if not target.exists():
            return cls()
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        block = (raw.get("motion_detection") or {}).get("pir") or {}
        return cls.from_dict(block)

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "gpio_pin": self.gpio_pin,
            "numbering_mode": self.numbering_mode,
            "active_high": self.active_high,
            "warmup_seconds": self.warmup_seconds,
            "debounce_ms": self.debounce_ms,
            "cooldown_seconds": self.cooldown_seconds,
            "inactivity_timeout_seconds": self.inactivity_timeout_seconds,
            "recognition_timeout_seconds": self.recognition_timeout_seconds,
            "camera_keep_warm": self.camera_keep_warm,
        }


@dataclass
class CameraConfig:
    """``camera`` block of the project config: libcamera-vid and HTTP defaults."""

    width: int = 640
    height: int = 480
    fps: int = 30
    jpeg_quality: int = 72
    http_port: int = 8095

    @classmethod
    def from_dict(cls, data: dict) -> "CameraConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in (data or {}).items() if k in known}
        return cls(**clean)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "CameraConfig":
        """Read ``camera`` from the JSON config; defaults if the file/block is missing."""
        target = Path(path) if path else DEFAULT_CONFIG_PATH
        if not target.exists():
            return cls()
        try:
            with open(target, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError):
            return cls()
        return cls.from_dict(raw.get("camera") or {})

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "jpeg_quality": self.jpeg_quality,
            "http_port": self.http_port,
        }


@dataclass
class SessionStats:
    motion_events: int = 0
    sessions: int = 0
    forced_timeouts: int = 0
    camera_starts: int = 0
    last_motion_at: Optional[float] = None


class MotionSession:
    """Turn PIR edges into camera start/stop decisions.

    The caller feeds edges (``motion_event`` / ``release_event``), the sampled
    level, and calls :meth:`tick` regularly; it performs whatever
    :meth:`tick` returns ("start_camera" / "stop_camera").

    Timing rules:
      * ``warmup_seconds`` - the HC-SR501 drifts for ~a minute after power-up, so
        edges are ignored and the camera stays off.
      * ``inactivity_timeout_seconds`` - no edge for this long ends the session.
      * ``recognition_timeout_seconds`` - a hard cap on one uninterrupted HIGH:
        if the sensor stays HIGH that long it is treated as stuck, the session
        ends and a LOW edge is required before re-arming.
      * ``cooldown_seconds`` - never restart the camera sooner than this after a
        stop, so a noisy sensor cannot hammer libcamera-vid.
    """

    def __init__(self, cfg: PirConfig, clock: Optional[Callable[[], float]] = None) -> None:
        self.cfg = cfg
        self._clock = clock or time.monotonic
        self.stats = SessionStats()

        self.state = WARMING if cfg.warmup_seconds > 0 else IDLE
        self._started_at = self._clock()
        self._warmup_until = self._started_at + max(0.0, cfg.warmup_seconds)
        self._last_activity = self._started_at
        self._high_since: Optional[float] = None
        self._last_stop: Optional[float] = None
        self._start_at: Optional[float] = None
        self._last_start: Optional[float] = None
        self._require_release = False
        self.level = False

    # -- helpers -------------------------------------------------------
    @property
    def remaining_warmup(self) -> float:
        return max(0.0, self._warmup_until - self._clock())

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "level": self.level,
            "motion_events": self.stats.motion_events,
            "sessions": self.stats.sessions,
            "forced_timeouts": self.stats.forced_timeouts,
            "camera_starts": self.stats.camera_starts,
            "warmup_remaining": round(self.remaining_warmup, 1),
            "active_for": round(self._clock() - self._last_start, 1)
            if self._last_start is not None
            else 0.0,
            "config": self.cfg.to_dict(),
        }

    # -- inputs --------------------------------------------------------
    def update_level(self, level: bool) -> None:
        """Track the sampled line level (used for the stuck-HIGH guard)."""
        if level and self._high_since is None:
            self._high_since = self._clock()
        elif not level:
            self._high_since = None
        self.level = level

    def motion_event(self) -> bool:
        """Rising edge. Returns True when the camera should start right now."""
        now = self._clock()
        if self.state == WARMING or self._require_release:
            return False

        self.stats.motion_events += 1
        self.stats.last_motion_at = now
        self._last_activity = now

        if self.state == ACTIVE:
            return False  # sustained or repeated motion keeps the session

        self.state = ACTIVE
        start_at = now
        if (
            self._last_stop is not None
            and now - self._last_stop < self.cfg.cooldown_seconds
        ):
            # Do not bounce the camera after a stop; the session arms now and
            # the start is delayed by the remaining cooldown.
            start_at = self._last_stop + self.cfg.cooldown_seconds
        self._start_at = start_at
        self.stats.sessions += 1

        if start_at <= now:
            self._start_at = None
            self._last_start = now
            self.stats.camera_starts += 1
            return True
        return False

    def release_event(self) -> None:
        """Falling edge: the PIR's own hold time expired."""
        now = self._clock()
        self._last_activity = now
        self._high_since = None
        self.level = False
        if self._require_release:
            self._require_release = False

    # -- time ----------------------------------------------------------
    def tick(self) -> list[str]:
        """Advance time; returns "start_camera" / "stop_camera" actions."""
        now = self._clock()
        actions: list[str] = []

        if self.state == WARMING:
            if now >= self._warmup_until:
                self.state = IDLE
                actions.append("warmup_done")
                # A rising edge that happened during the warm-up is lost, so if
                # the sensor is already HIGH when we arm, start a session now.
                if self.level and self.motion_event():
                    actions.append("start_camera")
            return actions

        if self.state == ACTIVE:
            if self._start_at is not None and now >= self._start_at:
                self._start_at = None
                self._last_start = now
                self.stats.camera_starts += 1
                actions.append("start_camera")

            # The HC-SR501 holds its output HIGH while it sees movement, so a
            # person standing in front produces one edge and minutes of HIGH.
            # A HIGH level therefore counts as activity on its own.
            if self.level:
                self._last_activity = now

            if now - self._last_activity >= self.cfg.inactivity_timeout_seconds:
                self.state = IDLE
                self._last_stop = now
                actions.append("stop_camera")
                return actions

            if (
                self._high_since is not None
                and now - self._high_since >= self.cfg.recognition_timeout_seconds
            ):
                # Stuck HIGH: end the session and wait for a real LOW.
                self.state = IDLE
                self._require_release = True
                self._last_stop = now
                self.stats.forced_timeouts += 1
                actions.append("stop_camera")
                actions.append("session_forced_timeout")

        return actions
