"""Face landmarks and MediaPipe's original face transform."""
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AIConfig
from ..types import FaceLandmarks
from ._landmarker import Landmarker, points_in_pixels


class FaceDetector(Landmarker[tuple[FaceLandmarks, ...]]):
    def __init__(
        self, config: AIConfig = AIConfig(), *, video: bool = True, task_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        path = config.model_path("face")
        if task_factory is None:
            import mediapipe as mp

            vision = mp.tasks.vision
            mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
            task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=mode, num_faces=1, output_facial_transformation_matrixes=True,
            ))
        else:
            task = task_factory(path)
        super().__init__(task, video=video)

    def extract(self, result: Any, width: int, height: int) -> tuple[FaceLandmarks, ...]:
        if not result.face_landmarks or len(result.face_landmarks[0]) <= 454:
            return ()
        matrices = result.facial_transformation_matrixes
        matrix = np.asarray(matrices[0]).copy() if len(matrices) else None
        return (FaceLandmarks(points_in_pixels(result.face_landmarks[0], width, height), matrix),)
