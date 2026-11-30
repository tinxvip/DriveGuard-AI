"""Shared MediaPipe image preparation and lifecycle."""
from abc import ABC, abstractmethod
from typing import Any, Generic, Protocol, Self, TypeVar

import cv2
import numpy as np

from ..types import Array, DetectorMetadata, FrameInput, Observation, Validity

T = TypeVar("T")


class Point(Protocol):
    x: float
    y: float


def points_in_pixels(landmarks: list[Point], width: int, height: int) -> Array:
    return np.asarray([(point.x * width, point.y * height) for point in landmarks], dtype=float)


class Landmarker(ABC, Generic[T]):
    def __init__(self, task: Any, *, video: bool) -> None:
        self.task = task
        self.video = video
        self.last_timestamp_ms = -1

    @abstractmethod
    def extract(self, result: Any, width: int, height: int) -> T:
        raise NotImplementedError

    def detect(self, frame: FrameInput) -> Observation[T]:
        meta = DetectorMetadata(frame.sequence, frame.captured_monotonic)
        try:
            frame.validate()
        except ValueError as error:
            return Observation(meta, Validity.INVALID, reason=str(error))
        if self.task is None:
            return Observation(meta, Validity.FAILED, reason="Landmarker closed")
        try:
            import mediapipe as mp

            rgb = cv2.cvtColor(frame.pixels_bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            if self.video:
                timestamp = max(self.last_timestamp_ms + 1, int(frame.captured_monotonic * 1000))
                self.last_timestamp_ms = timestamp
                meta = DetectorMetadata(frame.sequence, frame.captured_monotonic, timestamp)
                result = self.task.detect_for_video(image, timestamp)
            else:
                result = self.task.detect(image)
            height, width = frame.pixels_bgr.shape[:2]
            return Observation(meta, Validity.VALID, self.extract(result, width, height))
        except Exception as error:
            return Observation(meta, Validity.FAILED, reason=str(error))

    def close(self) -> None:
        task, self.task = self.task, None
        if task is not None:
            task.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
