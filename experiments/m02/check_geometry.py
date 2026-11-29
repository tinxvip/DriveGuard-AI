"""Deterministic checks of geometry and signal branches, with no camera."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from math import radians

import cv2
import numpy as np

from landmarks import Face, angles, eye_ratio, rotation_only
from pipeline import Observation, Pipeline, panel_layout, panel_rows, signals
from yolo_onnx import Detection, Letterbox, PhoneDetector, decode


def rotation(x: float, y: float, z: float) -> np.ndarray:
    return cv2.Rodrigues(np.radians([x, y, z]))[0]


def main() -> None:
    baseline = rotation(8, -5, 4)
    for axis, degrees, expected in (
        ((1, 0, 0), 30, (0, 30, 0)), ((1, 0, 0), -30, (0, -30, 0)),
        ((0, 1, 0), 32, (32, 0, 0)), ((0, 1, 0), -32, (-32, 0, 0)),
        ((0, 0, 1), 15, (0, 0, 15)),
    ):
        offset = cv2.Rodrigues(np.asarray(axis) * radians(degrees))[0]
        pose = angles(baseline @ offset, baseline)
        np.testing.assert_allclose(pose, expected, atol=1e-5)
        assert signals(None, None, None, pose).looking_away == (axis[2] == 0)
    assert signals(None, None, None, None).looking_away is None
    assert signals(None, None, None, angles(baseline, baseline)).looking_away is False
    assert signals(None, None, None, angles(baseline @ rotation(12, 0, 0), baseline)).looking_away is False
    assert rotation_only(np.zeros((4, 4))) is None
    eye = np.array([[10, 10], [12, 8], [18, 8], [20, 10], [18, 12], [12, 12]])
    np.testing.assert_allclose(eye_ratio(eye, tuple(range(6)), 100, 100), 0.4)
    face = Face(eye, np.array([[10, 10], [110, 10]]), 100, 0.32, 0.28, baseline)
    assert signals([], face, None, None).eye_closed is False
    assert signals([], replace(face, left_ear=0.03, right_ear=0.02), None, None).eye_closed is True
    assert signals([], replace(face, left_ear=None), None, None).eye_closed is None
    check_phone(face)
    print("PASS signed pose, EAR, calibrated thresholds, grip, release, freshness and panel bounds")


def check_phone(face: Face) -> None:
    phone = Detection((55, 62, 73, 83), 0.8, 67)
    hand = np.tile([64.0, 95.0], (21, 1))
    hand[[3, 4]] = (55, 68)
    hand[[7, 8]] = (72, 70)
    usage = signals([phone], face, [hand], None)
    assert usage.phone_usage is True and usage.phone_call is False
    assert usage.palm_distance is not None
    partial_grip = np.full_like(hand, np.nan)
    partial_grip[[3, 4, 7, 8]] = hand[[3, 4, 7, 8]]
    assert signals([phone], face, [partial_grip], None).phone_usage is True
    assert signals([phone], face, None, None).phone_usage is None
    incomplete = hand.copy()
    incomplete[[7, 8, 11, 12, 15, 16, 19, 20]] = np.nan
    assert signals([phone], face, [incomplete], None).phone_usage is None
    assert signals([phone], face, [hand + 90], None).phone_usage is False
    resting = hand.copy()
    resting[[7, 8]] = (56, 72)
    resting_state = signals([phone], face, [resting], None)
    assert resting_state.hand_distance == 0 and resting_state.phone_usage is False
    tall_phone = replace(phone, box=(55, 52, 73, 100))
    along_edge = resting.copy()
    along_edge[[3, 4]] = (55, 55)
    along_edge[[7, 8]] = (56, 97)
    assert signals([tall_phone], face, [along_edge], None).phone_usage is False
    assert signals([], face, [face.ears], None).phone_call is False
    near_ear = replace(phone, box=(10, 10, 20, 20))
    for ear_phone in (near_ear, replace(phone, box=(101, 10, 111, 20))):
        for partial in (None, [incomplete]):
            call = signals([ear_phone], face, partial, None)
            assert call.phone_call is True and call.phone_usage is False
    assert signals([near_ear], face, None, None, ear_at_detection=False).phone_call is False
    assert signals([near_ear], face, None, None, ear_at_detection=None).phone_call is None
    scaled = signals([replace(phone, box=tuple(x * 2 for x in phone.box))],
                     replace(face, ears=face.ears * 2, width=200), [hand * 2], None)
    assert scaled.phone_usage is True
    assert scaled.ear_distance == usage.ear_distance and scaled.hand_distance == usage.hand_distance

    raw = np.zeros((1, 84, 3), dtype=np.float32)
    raw[0, :4, :] = np.asarray([[10, 10, 10], [10, 10, 10], [4, 0, 4], [4, 4, 4]])
    raw[0, 4 + 67, :] = (0.5, 0.8, 0.9)
    raw[0, 4 + 1, 0] = 0.9
    detections = decode(raw, Letterbox(100, 100, 1, 0, 0), 80, 67)
    assert len(detections) == 1 and detections[0].class_id == 67
    assert detections[0].score > 0.85

    with ExitStack() as resources:
        pipeline = Pipeline(resources, Path("."), (), 3, 2, video=False)
        detector = Mock(spec=PhoneDetector)
        detector.detect.side_effect = ([near_ear], [])
        pipeline.phone = detector
        pipeline.faces = Observation(1.0, face)
        pipeline.baseline = face.rotation
        pipeline.process(np.zeros((10, 10, 3), dtype=np.uint8), 1.0)
        assert pipeline.evaluate(1.01).state.phone_call is True
        pipeline.faces = Observation(1.4, face)
        expired = pipeline.evaluate(1.4)
        assert expired.phones is None and expired.state.phone_call is None
        for timestamp in (1.41, 1.42, 1.43):
            pipeline.process(np.zeros((10, 10, 3), dtype=np.uint8), timestamp)
        negative = pipeline.evaluate(1.44)
        assert negative.phones == [] and negative.state.phone_call is False
        assert negative.state.phone_usage is False
        # A bbox that missed the ear in its own frame cannot acquire it on an intervening frame.
        pipeline.phone = Mock(spec=PhoneDetector)
        pipeline.phone.detect.return_value = [near_ear]
        pipeline.processed = 0
        pipeline.faces = Observation(2.0, replace(face, ears=face.ears + [0, 100]))
        pipeline.process(np.zeros((10, 10, 3), dtype=np.uint8), 2.0)
        pipeline.faces = Observation(2.1, face)
        assert pipeline.evaluate(2.1).state.phone_call is False
        for result in (expired, negative):
            rows = panel_rows(result, "Preview 13.1 | yolo 4.4  face 13.1  hand 13.1", True)
            assert any(row.startswith("Calibrated") and "Pitch 0.00" in row for row in rows)
            assert any(row.startswith("Thresholds:") and "|Pitch| > 20" in row for row in rows)
            for width, height in ((640, 480), (1280, 720)):
                split = round(width * 0.48)
                layout = panel_layout(rows, split, height)
                assert layout is not None
                lines, scale, step = layout
                assert scale >= 0.4 and len(lines) * step + 8 < height
                for row in lines:
                    (text_width, _), _ = cv2.getTextSize(row, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
                    assert text_width + 20 <= split


if __name__ == "__main__":
    main()
