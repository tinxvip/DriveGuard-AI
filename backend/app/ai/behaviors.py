"""Frame-level M02 rules without temporal state."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .config import AIConfig
from .face_geometry import FaceGeometry
from .phone_geometry import distances_to_box, grip_for_phone, valid_box
from .types import Behavior, BehaviorMetrics, BehaviorResult, HandLandmarks, HeadPose, PhoneDetection, Signal


@dataclass(frozen=True, slots=True)
class PhoneMetrics:
    hand_distance: float | None = None
    palm_distance: float | None = None
    ear_distance: float | None = None


def ear_distance(phones: tuple[PhoneDetection, ...], face: FaceGeometry | None) -> float | None:
    if (not phones or face is None or face.ears is None or face.width is None
            or not isfinite(face.width) or face.width <= 0 or not np.isfinite(face.ears).all()
            or not face.ears.size or any(not valid_box(phone.box) for phone in phones)):
        return None
    return min(float(distances_to_box(face.ears, phone.box).min()) for phone in phones) / face.width


def ear_candidates(phones: tuple[PhoneDetection, ...] | None, face: FaceGeometry | None,
                   config: AIConfig) -> tuple[PhoneDetection, ...] | None:
    if phones is None or face is None or face.ears is None or face.width is None:
        return None
    return tuple(phone for phone in phones
                 if (distance := ear_distance((phone,), face)) is not None
                 and distance < config.ear_region_radius)


def phone_rules(
    phones: tuple[PhoneDetection, ...] | None, face: FaceGeometry | None,
    hands: tuple[HandLandmarks, ...] | None, candidates: tuple[PhoneDetection, ...] | None,
    config: AIConfig, resolution: tuple[int, int],
) -> tuple[BehaviorResult, BehaviorResult, PhoneMetrics]:
    def results(usage: Signal, call: Signal, usage_reason: str, call_reason: str,
                metrics: PhoneMetrics = PhoneMetrics()) -> tuple[BehaviorResult, BehaviorResult, PhoneMetrics]:
        strongest = max((p.score for p in phones or () if isfinite(p.score)), default=None)
        detail = BehaviorMetrics(phone_confidence=strongest)
        return (BehaviorResult(Behavior.PHONE_USAGE, usage, usage_reason, detail),
                BehaviorResult(Behavior.PHONE_CALL, call, call_reason, detail), metrics)

    def unknown(reason: str) -> tuple[BehaviorResult, BehaviorResult, PhoneMetrics]:
        return results(Signal.UNKNOWN, Signal.UNKNOWN, reason, reason)

    if phones is None:
        return unknown("phone_unavailable")
    if face is None or face.ears is None or face.width is None:
        return unknown("face_scale_unavailable")
    if not phones:
        return results(Signal.NO, Signal.NO, "phone_empty", "phone_empty")
    distance = ear_distance(phones, face)
    if distance is None:
        return unknown("invalid_phone_geometry")
    evidence = []
    for hand in hands or ():
        points = hand.points_px
        if points.shape != (21, 2):
            continue
        inside = np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1) & (points < resolution).all(axis=1)
        if not inside.all():
            points = np.where(inside[:, None], points, np.nan)
        evidence.extend(grip_for_phone(phone, points, face.width) for phone in phones)
    metrics = PhoneMetrics(
        min((item.hand_distance for item in evidence if item.hand_distance is not None), default=None),
        min((item.palm_distance for item in evidence if item.palm_distance is not None), default=None),
        distance,
    )
    if distance >= config.ear_region_radius:
        call, call_reason = Signal.NO, "phone_away_from_ears"
    elif candidates is None:
        return results(Signal.UNKNOWN, Signal.UNKNOWN, "source_ear_unavailable", "source_ear_unavailable", metrics)
    else:
        candidate_distance = ear_distance(candidates, face)
        if candidate_distance is not None and candidate_distance < config.ear_region_radius:
            return results(Signal.NO, Signal.YES, "b02_priority", "phone_near_ear_both_frames", metrics)
        call, call_reason = Signal.NO, "phone_not_near_source_ear"
    if any(item.supported is True for item in evidence):
        usage, usage_reason = Signal.YES, "opposing_fingers"
    elif not evidence or any(item.supported is None for item in evidence):
        usage, usage_reason = Signal.UNKNOWN, "grip_unavailable"
    else:
        usage, usage_reason = Signal.NO, "no_opposing_contact"
    return results(usage, call, usage_reason, call_reason, metrics)


def looking_away(pose: HeadPose | None, calibrated: bool, config: AIConfig) -> BehaviorResult:
    if pose is None or not all(map(isfinite, (pose.yaw, pose.pitch, pose.roll))):
        return BehaviorResult(Behavior.LOOKING_AWAY, Signal.UNKNOWN,
                              "pose_unavailable" if calibrated else "calibration_required")
    away = abs(pose.yaw) > config.yaw_threshold or abs(pose.pitch) > config.pitch_threshold
    return BehaviorResult(Behavior.LOOKING_AWAY, Signal.YES if away else Signal.NO,
                          "pose_over_threshold" if away else "pose_within_threshold",
                          BehaviorMetrics(pose=pose))


def eye_closure(face: FaceGeometry | None, config: AIConfig) -> BehaviorResult:
    ear = face.ear if face is not None else None
    if ear is None or ear.left is None or ear.right is None or not all(map(isfinite, (ear.left, ear.right))):
        return BehaviorResult(Behavior.DROWSINESS, Signal.UNKNOWN, "ear_unavailable")
    closed = (ear.left + ear.right) / 2 < config.ear_threshold
    return BehaviorResult(Behavior.DROWSINESS, Signal.YES if closed else Signal.NO,
                          "ear_below_threshold" if closed else "ear_at_or_above_threshold",
                          BehaviorMetrics(ear=ear))
