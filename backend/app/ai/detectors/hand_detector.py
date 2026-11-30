"""Hand landmarks and handedness, with M02 partial-point handling."""
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AIConfig
from ..types import HandLandmarks
from ._landmarker import Landmarker, points_in_pixels


class HandDetector(Landmarker[tuple[HandLandmarks, ...]]):
    def __init__(
        self, config: AIConfig = AIConfig(), *, video: bool = True, task_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        path = config.model_path("hand")
        if task_factory is None:
            import mediapipe as mp

            vision = mp.tasks.vision
            mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
            task = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=mode, num_hands=2,
            ))
        else:
            task = task_factory(path)
        super().__init__(task, video=video)

    def extract(self, result: Any, width: int, height: int) -> tuple[HandLandmarks, ...]:
        hands = []
        for index, landmarks in enumerate(result.hand_landmarks):
            hand = points_in_pixels(landmarks, width, height)
            if hand.shape != (21, 2):
                continue
            visible = np.isfinite(hand).all(axis=1) & (hand >= 0).all(axis=1) & (hand < [width, height]).all(axis=1)
            if visible.any():
                hand[~visible] = np.nan
                categories = result.handedness[index] if index < len(result.handedness) else ()
                category = categories[0] if categories else None
                hands.append(HandLandmarks(hand, category.category_name if category else None,
                                           float(category.score) if category else None))
        return tuple(hands)
