"""Synchronous AI processing for a single caller and one source session."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from math import isfinite
from time import monotonic
from typing import Protocol, Self

from .behaviors import PhoneMetrics, ear_candidates, eye_closure, looking_away, phone_rules
from .calibration import HeadCalibration
from .config import AIConfig
from .detectors.face_detector import FaceDetector
from .detectors.hand_detector import HandDetector
from .detectors.phone_detector import PhoneDetector
from .face_geometry import FaceGeometry, angles, measure
from .freshness import evidence_for, fresh_value
from .types import (
    Behavior, BehaviorResult, DetectorMetadata, FaceLandmarks, FrameInput, FrameResult, HandLandmarks,
    HeadPose, Observation, PhoneDetection, Signal, T, Validity,
)


class Detector(Protocol[T]):
    def detect(self, frame: FrameInput) -> Observation[T]: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Detectors:
    phone: Detector[tuple[PhoneDetection, ...]]
    face: Detector[tuple[FaceLandmarks, ...]]
    hand: Detector[tuple[HandLandmarks, ...]]


@dataclass(frozen=True, slots=True)
class DebugResult:
    public: FrameResult
    phones: tuple[PhoneDetection, ...] | None = None
    faces: tuple[FaceLandmarks, ...] | None = None
    hands: tuple[HandLandmarks, ...] | None = None
    face_geometry: FaceGeometry | None = None
    raw_pose: HeadPose | None = None
    relative_pose: HeadPose | None = None
    calibrated: bool = False
    phone_metrics: PhoneMetrics = PhoneMetrics()
    ran: tuple[str, ...] = ()
    trial_phone_rules: tuple[BehaviorResult, BehaviorResult] | None = None
    legacy_phone_rules: tuple[BehaviorResult, BehaviorResult] | None = None
    public_phone_rule_set: str = "task_006_4"


class AIPipeline:
    """One caller. Reset or interrupt on source changes and before reusing sequence IDs."""

    def __init__(self, config: AIConfig = AIConfig(), *, clock: Callable[[], float] = monotonic,
                 factory: Callable[[ExitStack], Detectors] | None = None,
                 compare_phone_rules: bool = False, legacy_phone_rules: bool = False) -> None:
        self.config = config
        self.compare_phone_rules = compare_phone_rules
        self.legacy_phone_rules = legacy_phone_rules
        self.public_phone_rule_set = "legacy_a" if legacy_phone_rules else "task_006_4"
        self.clock = clock
        self.factory = factory or self._native_detectors
        self.calibration = HeadCalibration()
        self._resources = ExitStack()
        self._detectors: Detectors | None = None
        self.closed = False
        self.reset()

    def _native_detectors(self, stack: ExitStack) -> Detectors:
        phone = stack.enter_context(PhoneDetector(self.config))
        face = stack.enter_context(FaceDetector(self.config))
        hand = stack.enter_context(HandDetector(self.config))
        return Detectors(phone, face, hand)

    def initialize(self) -> Self:
        if self.closed:
            raise RuntimeError("pipeline_closed")
        if self._detectors is None:
            with ExitStack() as staged:
                self._detectors = self.factory(staged)
                self._resources = staged.pop_all()
        return self

    def _clear_observations(self) -> None:
        self.processed = 0
        self.phones: Observation[tuple[PhoneDetection, ...]] | None = None
        self.faces: Observation[tuple[FaceLandmarks, ...]] | None = None
        self.hands: Observation[tuple[HandLandmarks, ...]] | None = None
        self.face_geometry: FaceGeometry | None = None
        self.candidates: tuple[PhoneDetection, ...] | None = None
        self.phone_source_face: FaceGeometry | None = None
        self.last_debug: DebugResult | None = None

    def reset(self) -> None:
        # A source reset also releases VIDEO tracking state from the old session.
        self._detectors = None
        self.last_sequence = -1
        self.last_capture = -1.0
        self.resolution: tuple[int, int] | None = None
        self.calibration.reset()
        self._clear_observations()
        self._resources.close()

    def _now(self) -> float:
        now = self.clock()
        if not isfinite(now) or now < 0:
            raise ValueError("invalid_monotonic_clock")
        return now

    def _unknown(self, reason: str, now: float) -> FrameResult:
        public = FrameResult(None, now, tuple(
            BehaviorResult(behavior, Signal.UNKNOWN, reason, evaluated_monotonic=now)
            for behavior in Behavior
        ))
        self.last_debug = DebugResult(public, calibrated=self.calibration.calibrated,
                                      public_phone_rule_set=self.public_phone_rule_set)
        return public

    def interrupt(self) -> FrameResult:
        self.reset()
        return self._unknown("source_interrupted", self._now())

    @staticmethod
    def _detect(detector: Detector[T], frame: FrameInput) -> Observation[T]:
        source = DetectorMetadata(frame.sequence, frame.captured_monotonic)
        try:
            result = detector.detect(frame)
            if (result.metadata.sequence != source.sequence
                    or result.metadata.captured_monotonic != source.captured_monotonic):
                return Observation(source, Validity.INVALID, reason="detector_source_mismatch")
            return result
        except Exception as error:
            return Observation(source, Validity.FAILED, reason=str(error))

    def process(self, frame: FrameInput) -> FrameResult:
        if self.closed:
            raise RuntimeError("pipeline_closed")
        now = self._now()
        try:
            frame.validate()
        except (TypeError, ValueError):
            self._clear_observations()
            return self._unknown("invalid_frame", now)
        if (frame.sequence <= self.last_sequence or frame.captured_monotonic < self.last_capture
                or frame.captured_monotonic > now):
            self._clear_observations()
            return self._unknown("invalid_frame_order_or_clock", now)
        height, width = frame.pixels_bgr.shape[:2]
        resolution = (width, height)
        if self.resolution is not None and resolution != self.resolution:
            self.reset()
        self.resolution = resolution
        self.initialize()
        self.last_sequence, self.last_capture = frame.sequence, frame.captured_monotonic
        detectors = self._detectors
        assert detectors is not None
        cfg = self.config
        ran = []
        if self.processed % cfg.yolo_stride == 0:
            self.phones = self._detect(detectors.phone, frame)
            ran.append("phone")
        self.faces = self._detect(detectors.face, frame)
        ran.append("face")
        face = self.faces.value if self.faces.validity is Validity.VALID else None
        self.face_geometry = measure(face[0], width, height) if face else None
        if "phone" in ran:
            phones = self.phones.value if self.phones and self.phones.validity is Validity.VALID else None
            self.candidates = ear_candidates(phones, self.face_geometry, cfg)
            if not self.legacy_phone_rules or self.compare_phone_rules:
                self.phone_source_face = self.face_geometry
        if self.processed % cfg.hand_stride == 0:
            self.hands = self._detect(detectors.hand, frame)
            ran.append("hand")
        self.processed += 1
        now = self._now()
        phone_ev = evidence_for("phone", self.phones, now, cfg.phone_ttl)
        face_ev = evidence_for("face", self.faces, now, cfg.face_ttl)
        hand_ev = evidence_for("hand", self.hands, now, cfg.hand_ttl)
        phones = fresh_value(self.phones, phone_ev)
        faces = fresh_value(self.faces, face_ev)
        hands = fresh_value(self.hands, hand_ev)
        geometry = self.face_geometry if faces else None
        rotation = geometry.rotation if geometry else None
        relative = self.calibration.relative(rotation)
        usage, call, metrics = phone_rules(
            phones, geometry, hands, self.candidates, cfg, resolution,
            trial_rules=not self.legacy_phone_rules, source_face=self.phone_source_face,
        )
        rules = (usage, call, looking_away(relative, self.calibration.calibrated, cfg), eye_closure(geometry, cfg))
        evidence = ((phone_ev, face_ev, hand_ev), (phone_ev, face_ev), (face_ev,), (face_ev,))
        public = FrameResult(frame.sequence, now, tuple(
            replace(rule, evaluated_monotonic=now, evidence=signals)
            for rule, signals in zip(rules, evidence)
        ), frame.captured_monotonic)
        trial = legacy = None
        if self.compare_phone_rules:
            other_usage, other_call, _ = phone_rules(
                phones, geometry, hands, self.candidates, cfg, resolution,
                trial_rules=self.legacy_phone_rules, source_face=self.phone_source_face,
            )
            other = (replace(other_usage, evaluated_monotonic=now, evidence=evidence[0]),
                     replace(other_call, evaluated_monotonic=now, evidence=evidence[1]))
            active = (public.behaviors[0], public.behaviors[1])
            legacy, trial = (active, other) if self.legacy_phone_rules else (other, active)
        raw = angles(rotation) if rotation is not None else None
        self.last_debug = DebugResult(public, phones, faces, hands, geometry, raw, relative,
                                      self.calibration.calibrated, metrics, tuple(ran), trial, legacy,
                                      self.public_phone_rule_set)
        return public

    def calibrate(self) -> bool:
        if self.faces is None or self.face_geometry is None:
            return False
        return self.calibration.calibrate(
            Observation(self.faces.metadata, self.faces.validity, self.face_geometry.rotation),
            self._now(), self.config.face_ttl,
        )

    def reset_calibration(self) -> None:
        self.calibration.reset()

    def close(self) -> None:
        self.closed = True
        self.reset()

    def __enter__(self) -> Self:
        return self.initialize()

    def __exit__(self, *_: object) -> None:
        self.close()
