"""Explicit, session-scoped head calibration."""
from math import isfinite

import numpy as np

from .face_geometry import angles
from .types import Array, HeadPose, Observation, Validity


class HeadCalibration:
    def __init__(self) -> None:
        self._baseline: Array | None = None

    @property
    def calibrated(self) -> bool:
        return self._baseline is not None

    def calibrate(self, observation: Observation[Array] | None, now: float, ttl: float) -> bool:
        if observation is None or observation.validity_at(now, ttl) is not Validity.VALID:
            return False
        rotation = observation.value
        if rotation is None or rotation.shape != (3, 3):
            return False
        if (not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
            return False
        self._baseline = rotation.copy()
        return True

    def relative(self, rotation: Array | None) -> HeadPose | None:
        if rotation is None or self._baseline is None:
            return None
        pose = angles(rotation, self._baseline)
        return pose if all(map(isfinite, (pose.yaw, pose.pitch, pose.roll))) else None

    def reset(self) -> None:
        self._baseline = None
