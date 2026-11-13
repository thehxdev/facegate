"""FaceGate: Real-time facial recognition and identity persistence system."""

from facegate.capture import BaseCaptureStream, MockCaptureStream, VideoCaptureStream
from facegate.cli import main
from facegate.cuda_utils import get_active_device_name, preload_cuda_libraries, resolve_execution_providers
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
    "resolve_execution_providers",
    "get_active_device_name",
    "preload_cuda_libraries",
    "main",
]
