"""Frame-space evidence for a hand holding a detected phone."""
from dataclasses import dataclass

import numpy as np

from math import isfinite

from .types import Array, BoundingBox, PhoneDetection


@dataclass(frozen=True)
class Grip:
    supported: bool | None
    hand_distance: float | None
    palm_distance: float | None


def box_values(box: BoundingBox) -> tuple[float, float, float, float]:
    return box.x1, box.y1, box.x2, box.y2


def valid_box(box: BoundingBox) -> bool:
    return all(map(isfinite, box_values(box))) and box.x2 > box.x1 and box.y2 > box.y1


def distances_to_box(points: Array, box: BoundingBox) -> Array:
    box = box_values(box)
    delta = np.maximum(np.maximum(np.asarray(box[:2]) - points, points - box[2:]), 0)
    return np.linalg.norm(delta, axis=1)


def grip_for_phone(phone: PhoneDetection, hand: Array, face_width: float) -> Grip:
    if hand.shape != (21, 2) or not valid_box(phone.box) or not isfinite(face_width) or face_width <= 0:
        return Grip(None, None, None)
    valid = np.isfinite(hand).all(axis=1)
    points = hand[valid]
    if not len(points):
        return Grip(None, None, None)
    distance = float(distances_to_box(points, phone.box).min() / face_width)
    palm = hand[[0, 5, 9, 13, 17]]
    palm = palm[np.isfinite(palm).all(axis=1)]
    palm_distance = (float(distances_to_box(palm.mean(axis=0, keepdims=True), phone.box)[0] / face_width)
                     if len(palm) >= 3 else None)
    thumb = hand[[3, 4]]
    fingers = hand[[7, 8, 11, 12, 15, 16, 19, 20]]
    thumb = thumb[np.isfinite(thumb).all(axis=1)]
    fingers = fingers[np.isfinite(fingers).all(axis=1)]
    if not len(thumb) or not len(fingers):
        return Grip(None, distance, palm_distance)
    low, high = np.asarray(box_values(phone.box)).reshape(2, 2)
    span = high - low
    overlaps = np.all(np.minimum(points.max(axis=0), high) > np.maximum(points.min(axis=0), low))
    if not overlaps:
        return Grip(False, distance, palm_distance)
    # Opposing distal points must touch the same phone's box or a small edge margin.
    margin = min(float(span.min()) * 0.2, face_width * 0.04)
    thumb = thumb[distances_to_box(thumb, phone.box) <= margin]
    fingers = fingers[distances_to_box(fingers, phone.box) <= margin]
    center = (low + high) / 2
    thumb_side = (thumb - center) / span
    finger_side = (fingers - center) / span
    opposed = (
        ((thumb_side[:, None] <= -0.12) & (finger_side[None, :] >= 0.12))
        | ((thumb_side[:, None] >= 0.12) & (finger_side[None, :] <= -0.12))
    )
    if span.max() >= 1.25 * span.min():
        opposed = opposed[..., int(span.argmin())]
    return Grip(bool(opposed.any()), distance, palm_distance)
