"""MediaPipe Tasks and frame-space face geometry."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from yolo_onnx import Array

LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
HAND_EDGES = tuple(sorted(mp.solutions.hands.HAND_CONNECTIONS))


@dataclass(frozen=True)
class Face:
    points: Array
    ears: Array | None
    width: float | None
    left_ear: float | None
    right_ear: float | None
    rotation: Array | None


def image(frame: Array) -> mp.Image:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def pixels(landmarks: list, width: int, height: int) -> Array:
    return np.asarray([(point.x * width, point.y * height) for point in landmarks], dtype=float)


def valid(points: Array, w: int, h: int) -> bool:
    return bool(np.isfinite(points).all() and (points >= 0).all() and (points < [w, h]).all())


def eye_ratio(points: Array, indices: tuple[int, ...], w: int, h: int) -> float | None:
    eye = points[list(indices)]
    if not valid(eye, w, h):
        return None
    a, b, c, d, e, f = eye
    span = np.linalg.norm(a - d)
    if span < 2:
        return None
    return float((np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * span))


def rotation_only(matrix: Array) -> Array | None:
    axes = matrix[:3, :3]
    if axes.shape != (3, 3) or not np.isfinite(axes).all() or np.linalg.det(axes) <= 0:
        return None
    u, _, vt = np.linalg.svd(axes)
    return u @ vt


def angles(rotation: Array, baseline: Array | None = None) -> tuple[float, float, float]:
    # MediaPipe camera axes: +X right, +Y up, +Z toward the camera.
    # With +Z facing forward, positive rotation about X lowers that axis.
    relative = rotation if baseline is None else baseline.T @ rotation
    (pitch, yaw, roll), *_ = cv2.RQDecomp3x3(relative)
    return float(yaw), float(pitch), float(roll)


class Faces:
    def __init__(self, path: Path, video: bool) -> None:
        vision = mp.tasks.vision
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        self.video = video
        self.task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mode, num_faces=1, output_facial_transformation_matrixes=True,
        ))

    def detect(self, frame: Array, timestamp_ms: int) -> Face | None:
        rgb = image(frame)
        result = self.task.detect_for_video(rgb, timestamp_ms) if self.video else self.task.detect(rgb)
        if not result.face_landmarks or len(result.face_landmarks[0]) <= 454:
            return None
        h, w = frame.shape[:2]
        points = pixels(result.face_landmarks[0], w, h)
        sides = points[[234, 454]]
        width = float(np.linalg.norm(sides[0] - sides[1]))
        sides_valid = valid(sides, w, h) and width >= 8
        rotation = rotation_only(result.facial_transformation_matrixes[0]) if (
            sides_valid and result.facial_transformation_matrixes
        ) else None
        return Face(points, sides if sides_valid else None, width if sides_valid else None,
                    eye_ratio(points, LEFT_EYE, w, h), eye_ratio(points, RIGHT_EYE, w, h), rotation)

    def close(self) -> None:
        self.task.close()


class Hands:
    def __init__(self, path: Path, video: bool) -> None:
        vision = mp.tasks.vision
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        self.video = video
        self.task = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mode, num_hands=2,
        ))

    def detect(self, frame: Array, timestamp_ms: int) -> list[Array]:
        rgb = image(frame)
        result = self.task.detect_for_video(rgb, timestamp_ms) if self.video else self.task.detect(rgb)
        h, w = frame.shape[:2]
        hands = [pixels(hand, w, h) for hand in result.hand_landmarks]
        partial_hands = []
        for hand in hands:
            if hand.shape != (21, 2):
                continue
            visible = np.isfinite(hand).all(axis=1) & (hand >= 0).all(axis=1) & (hand < [w, h]).all(axis=1)
            if visible.any():
                hand[~visible] = np.nan
                partial_hands.append(hand)
        return partial_hands

    def close(self) -> None:
        self.task.close()
