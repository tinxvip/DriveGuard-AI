"""Internal frame observations and public-safe behavior summaries."""
from dataclasses import dataclass
from enum import Enum
import math
from typing import Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.generic]
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class FrameInput:
    sequence: int
    captured_monotonic: float
    pixels_bgr: NDArray[np.uint8]

    def validate(self) -> None:
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("Frame sequence must be a nonnegative integer")
        if not math.isfinite(self.captured_monotonic) or self.captured_monotonic < 0:
            raise ValueError("Expected finite nonnegative monotonic capture time")
        frame = self.pixels_bgr
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
            raise ValueError("Expected a nonempty BGR uint8 H×W×3 frame")


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class PhoneDetection:
    box: BoundingBox
    score: float
    class_id: int


@dataclass(frozen=True, slots=True)
class FaceLandmarks:
    points_px: Array
    transformation: Array | None


@dataclass(frozen=True, slots=True)
class HandLandmarks:
    points_px: Array
    handedness: str | None
    handedness_score: float | None


class Validity(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    FAILED = "failed"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class DetectorMetadata:
    sequence: int
    captured_monotonic: float
    timestamp_ms: int | None = None


@dataclass(frozen=True, slots=True)
class Observation(Generic[T]):
    metadata: DetectorMetadata
    validity: Validity
    value: T | None = None
    reason: str | None = None

    def validity_at(self, now: float, ttl: float) -> Validity:
        if self.validity is not Validity.VALID:
            return self.validity
        captured = self.metadata.captured_monotonic
        if not math.isfinite(now) or not math.isfinite(captured) or now < captured:
            return Validity.INVALID
        return Validity.VALID if now <= captured + ttl else Validity.STALE


class Behavior(str, Enum):
    PHONE_USAGE = "B01"
    PHONE_CALL = "B02"
    LOOKING_AWAY = "B03"
    DROWSINESS = "B04"


class Signal(str, Enum):
    YES = "YES"
    NO = "NO"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class EAR:
    left: float | None = None
    right: float | None = None


@dataclass(frozen=True, slots=True)
class HeadPose:
    yaw: float
    pitch: float
    roll: float


@dataclass(frozen=True, slots=True)
class BehaviorMetrics:
    ear: EAR | None = None
    pose: HeadPose | None = None
    phone_confidence: float | None = None
    result_age_ms: float | None = None


@dataclass(frozen=True, slots=True)
class BehaviorResult:
    behavior: Behavior
    signal: Signal
    reason: str
    metrics: BehaviorMetrics | None = None
    evaluated_monotonic: float | None = None
    evidence: tuple["Evidence", ...] = ()


@dataclass(frozen=True, slots=True)
class Evidence:
    detector: str
    validity: Validity | None
    age_ms: float | None


@dataclass(frozen=True, slots=True)
class FrameResult:
    sequence: int | None
    evaluated_monotonic: float
    behaviors: tuple[BehaviorResult, ...]
    captured_monotonic: float | None = None
