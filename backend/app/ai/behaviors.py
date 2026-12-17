"""Frame-level M02 rules without temporal state."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .config import AIConfig
from .face_geometry import FaceGeometry
from .phone_geometry import box_values, distances_to_box, grip_for_phone, trial_grip_for_phone, valid_box, visible_hand_points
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


def lateral_ear_sides(phone: PhoneDetection, face: FaceGeometry, radius: float) -> set[int]:
    """Ear indices in the same face-landmark order on source and evaluation frames."""
    if (face.ears is None or face.width is None or face.ears.shape != (2, 2)
            or ear_distance((phone,), face) is None):
        return set()
    ears = face.ears
    center = ears.mean(axis=0)
    horizontal = (ears[1] - ears[0]) / face.width
    vertical = np.array([-horizontal[1], horizontal[0]])
    x1, y1, x2, y2 = box_values(phone.box)
    corners = np.array([[x1, y1], [x1, y2], [x2, y1], [x2, y2]])
    lateral = float((corners.mean(axis=0) - center) @ horizontal)
    heights = (corners - center) @ vertical
    band = face.width * radius / 2
    if heights.min() >= band or heights.max() <= -band:
        return set()
    distances = distances_to_box(ears, phone.box) / face.width
    return {side for side, sign in enumerate((-1, 1))
            if distances[side] < radius and sign * lateral > face.width / 4}


def phone_rules(
    phones: tuple[PhoneDetection, ...] | None, face: FaceGeometry | None,
    hands: tuple[HandLandmarks, ...] | None, candidates: tuple[PhoneDetection, ...] | None,
    config: AIConfig, resolution: tuple[int, int],
    *, trial_rules: bool = False, source_face: FaceGeometry | None = None,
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
    grip = trial_grip_for_phone if trial_rules else grip_for_phone
    evidence = []
    for hand in hands or ():
        points = hand.points_px
        if points.shape != (21, 2):
            continue
        points = visible_hand_points(points, resolution)
        evidence.extend(grip(phone, points, face.width) for phone in phones)
    metrics = PhoneMetrics(
        min((item.hand_distance for item in evidence if item.hand_distance is not None), default=None),
        min((item.palm_distance for item in evidence if item.palm_distance is not None), default=None),
        distance,
    )
    if distance >= config.ear_region_radius:
        call, call_reason = Signal.NO, "phone_away_from_ears"
    elif candidates is None:
        return results(Signal.UNKNOWN, Signal.UNKNOWN, "source_ear_unavailable", "source_ear_unavailable", metrics)
    elif trial_rules:
        if source_face is None:
            return results(Signal.UNKNOWN, Signal.UNKNOWN, "source_ear_unavailable", "source_ear_unavailable", metrics)
        current_sides = [(phone, lateral_ear_sides(phone, face, config.ear_region_radius)) for phone in phones]
        if any(sides & lateral_ear_sides(phone, source_face, config.ear_region_radius)
               for phone, sides in current_sides if sides and phone in candidates):
            return results(Signal.NO, Signal.YES, "b02_priority", "phone_same_lateral_ear_both_frames", metrics)
        call = Signal.NO
        call_reason = ("phone_lateral_ear_source_mismatch" if any(sides for _, sides in current_sides)
                       else "phone_outside_lateral_ear_zone")
    else:
        candidate_distance = ear_distance(candidates, face)
        if candidate_distance is not None and candidate_distance < config.ear_region_radius:
            return results(Signal.NO, Signal.YES, "b02_priority", "phone_near_ear_both_frames", metrics)
        call, call_reason = Signal.NO, "phone_not_near_source_ear"
    if any(item.supported is True for item in evidence):
        usage = Signal.YES
        usage_reason = ("opposing_fingers" if any(item.reason == "opposing_fingers" for item in evidence)
                        else "two_finger_chain_contacts")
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
