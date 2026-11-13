"""FaceGate: Real-time facial recognition and identity persistence system."""

from facegate.capture import BaseCaptureStream, MockCaptureStream, VideoCaptureStream
from facegate.cli import main
from facegate.database import FaceDatabase, IdentityRecord
from facegate.engine import DetectedFace, FaceEngine, MatchResult, MultiCropFeatures
from facegate.service import FaceGateService

__all__ = [
    "FaceDatabase",
    "IdentityRecord",
    "FaceEngine",
    "DetectedFace",
    "MatchResult",
    "MultiCropFeatures",
    "BaseCaptureStream",
    "VideoCaptureStream",
    "MockCaptureStream",
    "FaceGateService",
    "main",
]
