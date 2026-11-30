"""Pixel-space eye measurements and MediaPipe face rotation."""
from dataclasses import dataclass

import cv2
import numpy as np

from .types import Array, EAR, FaceLandmarks, HeadPose

LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)


def valid(points: Array, w: int, h: int) -> bool:
    return bool(np.isfinite(points).all() and (points >= 0).all() and (points < [w, h]).all())


def eye_ratio(points: Array, indices: tuple[int, ...], w: int, h: int) -> float | None:
    eye = points[list(indices)]
    if not valid(eye, w, h):
        return None
    a, b, c, d, e, f = eye
    span = np.linalg.norm(a - d)
    if not np.isfinite(span) or span < 2:
        return None
    return float((np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * span))


def rotation_only(matrix: Array) -> Array | None:
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    axes = matrix[:3, :3]
    if axes.shape != (3, 3) or not np.isfinite(axes).all() or np.linalg.det(axes) <= 0:
        return None
    u, _, vt = np.linalg.svd(axes)
    return u @ vt


def angles(rotation: Array, baseline: Array | None = None) -> HeadPose:
    # MediaPipe camera axes: +X right, +Y up, +Z toward the camera.
    # With +Z facing forward, positive rotation about X lowers that axis.
    relative = rotation if baseline is None else baseline.T @ rotation
    (pitch, yaw, roll), *_ = cv2.RQDecomp3x3(relative)
    return HeadPose(float(yaw), float(pitch), float(roll))



@dataclass(frozen=True, slots=True)
class FaceGeometry:
    ears: Array | None
    width: float | None
    ear: EAR
    rotation: Array | None


def measure(face: FaceLandmarks, width: int, height: int) -> FaceGeometry:
    points = face.points_px
    if points.ndim != 2 or points.shape[1] != 2 or len(points) <= 454:
        return FaceGeometry(None, None, EAR(), None)
    sides = points[[234, 454]]
    span = float(np.linalg.norm(sides[0] - sides[1]))
    sides_valid = valid(sides, width, height) and span >= 8
    rotation = rotation_only(face.transformation) if sides_valid and face.transformation is not None else None
    return FaceGeometry(sides if sides_valid else None, span if sides_valid else None,
                        EAR(eye_ratio(points, LEFT_EYE, width, height),
                            eye_ratio(points, RIGHT_EYE, width, height)), rotation)
