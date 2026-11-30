"""Experimental B01 geometry, evaluated only by the M03 A/B harness."""
from math import isfinite

import numpy as np

from .phone_geometry import Grip, box_values, distances_to_box, valid_box
from .types import Array, PhoneDetection

PALM_REACH = 1.0  # One wrist-to-middle-MCP length.
CONTACT_INSET = .12  # Reuse A's per-axis center offset as B's per-edge inset.
FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def enters_inner_region(start: Array, end: Array, low: Array, high: Array) -> bool:
    """A distal segment must enter the open interior from outside it."""
    if ((start > low) & (start < high)).all():
        return False
    first, last = 0., 1.
    for p, delta, lo, hi in zip(start, end - start, low, high):
        if delta == 0:
            if not lo < p < hi:
                return False
        else:
            a, b = sorted(((lo - p) / delta, (hi - p) / delta))
            first, last = max(first, a), min(last, b)
    return bool(first < last)


def candidate_grip(phone: PhoneDetection, hand: Array, face_width: float) -> Grip:
    if hand.shape != (21, 2) or not valid_box(phone.box) or not isfinite(face_width) or face_width <= 0:
        return Grip(None, None, None, "invalid_geometry")
    visible = np.isfinite(hand).all(axis=1)
    points = hand[visible]
    if not len(points):
        return Grip(None, None, None, "no_valid_hand_points")
    low, high = np.asarray(box_values(phone.box)).reshape(2, 2)
    span = high - low
    intersects = bool(np.all(np.minimum(points.max(axis=0), high) > np.maximum(points.min(axis=0), low)))
    distance = float(distances_to_box(points, phone.box).min() / face_width)
    palm_indices = np.array([0, 5, 9, 13, 17])
    palm = hand[palm_indices[visible[palm_indices]]]
    if len(palm) < 3 or not (visible[0] and visible[9]):
        return Grip(None, distance, None, "palm_scale_unavailable", intersects)
    palm_length = float(np.linalg.norm(hand[0] - hand[9]))
    if not isfinite(palm_length) or palm_length <= 0:
        return Grip(None, distance, None, "palm_scale_unavailable", intersects)
    palm_ratio = float(distances_to_box(palm.mean(axis=0, keepdims=True), phone.box)[0] / palm_length)

    def result(supported: bool | None, reason: str) -> Grip:
        return Grip(supported, distance, palm_ratio, reason, intersects)

    if not intersects:
        # An incomplete hand region can understate the observed extent.
        return result(False, "regions_disjoint") if visible.all() else result(None, "hand_extent_incomplete")
    if palm_ratio > PALM_REACH:
        return result(False, "palm_outside_reach")

    thumb = hand[[i for i in (3, 4) if visible[i]]]
    fingers = hand[[i for chain in FINGERS for i in chain[2:] if visible[i]]]
    margin = min(float(span.min()) * .2, face_width * .04)
    thumb = thumb[distances_to_box(thumb, phone.box) <= margin]
    fingers = fingers[distances_to_box(fingers, phone.box) <= margin]
    center = (low + high) / 2
    t_side = (thumb - center) / span
    f_side = (fingers - center) / span
    opposed = (
        ((t_side[:, None] <= -CONTACT_INSET) & (f_side[None, :] >= CONTACT_INSET)) |
        ((t_side[:, None] >= CONTACT_INSET) & (f_side[None, :] <= -CONTACT_INSET))
    )
    thumb_inside = ((thumb > low) & (thumb < high)).all(axis=1)
    finger_inside = ((fingers > low) & (fingers < high)).all(axis=1)
    if (opposed.any(axis=2) & (thumb_inside[:, None] | finger_inside[None, :])).any():
        return result(True, "opposing_contact_inside")

    inner_low, inner_high = low + CONTACT_INSET * span, high - CONTACT_INSET * span
    contacts = 0
    incomplete = False
    for _, pip, dip, tip in FINGERS:
        segments = ((pip, dip), (dip, tip))
        observed = [(a, b) for a, b in segments if visible[a] and visible[b]]
        if any(enters_inner_region(hand[a], hand[b], inner_low, inner_high) for a, b in observed):
            contacts += 1
        elif len(observed) < len(segments):
            incomplete = True
    if contacts >= 2:
        return result(True, "two_fingers_enter_inner_region")
    if incomplete or not (visible[[3, 4]].all() and visible[[i for c in FINGERS for i in c[2:]]].all()):
        return result(None, "contact_landmarks_incomplete")
    return result(False, "insufficient_grip_contact")
