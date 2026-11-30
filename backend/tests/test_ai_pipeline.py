"""Deterministic tests of AI Core logic without assets or a camera."""
from contextlib import ExitStack
from dataclasses import asdict, astuple
import json
from math import nextafter, inf
import unittest

import cv2
import numpy as np

from backend.app.ai.behaviors import ear_candidates, eye_closure, looking_away, phone_rules
from backend.app.ai.calibration import HeadCalibration
from backend.app.ai.config import AIConfig
from backend.app.ai.face_geometry import LEFT_EYE, RIGHT_EYE, angles, measure, rotation_only
from backend.app.ai.freshness import evidence_for
from backend.app.ai.phone_geometry import grip_for_phone
from backend.app.ai.pipeline import AIPipeline, Detectors
from backend.app.ai.types import (
    BoundingBox, DetectorMetadata, FaceLandmarks, FrameInput, HandLandmarks, HeadPose, Observation,
    PhoneDetection, Signal, Validity,
)

CONFIG = AIConfig()
RESOLUTION = (320, 240)
PIXELS = np.zeros((240, 320, 3), np.uint8)
PHONE = PhoneDetection(BoundingBox(130, 140, 160, 190), .9, 67)
EAR_PHONE = PhoneDetection(BoundingBox(60, 70, 84, 108), .8, 67)


def rot(x=0, y=0, z=0):
    return cv2.Rodrigues(np.radians([x, y, z]))[0]


def face(rotation=None, eye_gap=4):
    points = np.tile([120., 90.], (478, 1))
    points[[234, 454]] = [(70, 90), (220, 90)]
    eye = np.array([[105, 80], [108, 80-eye_gap], [122, 80-eye_gap],
                    [125, 80], [122, 80+eye_gap], [108, 80+eye_gap]])
    points[list(LEFT_EYE)] = eye
    points[list(RIGHT_EYE)] = eye + [40, 0]
    matrix = np.eye(4)
    if rotation is not None:
        matrix[:3, :3] = rotation
    return FaceLandmarks(points, matrix)


def grip_hand():
    points = np.tile([146., 204.], (21, 1))
    points[[3, 4]] = (130, 157)
    points[[7, 8]] = (160, 163)
    return HandLandmarks(points, None, None)


class GeometryTest(unittest.TestCase):
    def test_grip_and_bad_evidence(self):
        hand = grip_hand().points_px
        self.assertTrue(grip_for_phone(PHONE, hand, 150).supported)
        self.assertFalse(grip_for_phone(PHONE, hand + 90, 150).supported)
        self.assertIsNone(grip_for_phone(PHONE, hand, 0).supported)
        self.assertIsNone(grip_for_phone(PhoneDetection(BoundingBox(1, 2, 0, 9), .9, 67), hand, 150).supported)
        resting = hand.copy()
        resting[[7, 8]] = (131, 183)
        self.assertFalse(grip_for_phone(PHONE, resting, 150).supported)
        malformed = hand.copy()
        malformed[[3, 4]] = np.inf
        self.assertIsNone(grip_for_phone(PHONE, malformed, 150).supported)
        clipped = hand.copy()
        clipped[[3, 4]] = [-1, 0]
        usage, _, _ = phone_rules((PHONE,), measure(face(), *RESOLUTION),
                                  (HandLandmarks(clipped, None, None),), (), CONFIG, RESOLUTION)
        self.assertEqual(usage.signal, Signal.UNKNOWN)

    def test_phone_presence_call_and_priority(self):
        geo = measure(face(), *RESOLUTION)
        cases = (
            ((PHONE,), (grip_hand(),), (), (Signal.YES, Signal.NO)),
            ((PHONE,), None, (), (Signal.UNKNOWN, Signal.NO)),
            ((), (grip_hand(),), (), (Signal.NO, Signal.NO)),
            (None, (), None, (Signal.UNKNOWN, Signal.UNKNOWN)),
            ((EAR_PHONE,), (), (EAR_PHONE,), (Signal.NO, Signal.YES)),
            ((EAR_PHONE,), (), None, (Signal.UNKNOWN, Signal.UNKNOWN)),
            ((EAR_PHONE, PHONE), (grip_hand(),), (PHONE,), (Signal.YES, Signal.NO)),
            ((EAR_PHONE, PHONE), (grip_hand(),), (EAR_PHONE,), (Signal.NO, Signal.YES)),
        )
        for phones, hands, candidates, expected in cases:
            with self.subTest(expected=expected):
                usage, call, _ = phone_rules(phones, geo, hands, candidates, CONFIG, RESOLUTION)
                self.assertEqual((usage.signal, call.signal), expected)
        self.assertEqual(ear_candidates((EAR_PHONE, PHONE), geo, CONFIG), (EAR_PHONE,))

    def test_ear_boundaries_and_missing_points(self):
        for gap, signal in ((0, Signal.YES), (2, Signal.NO), (4, Signal.NO)):
            self.assertEqual(eye_closure(measure(face(eye_gap=gap), *RESOLUTION), CONFIG).signal, signal)
        sample = face()
        sample.points_px[LEFT_EYE[3]] = sample.points_px[LEFT_EYE[0]]
        sample.points_px[RIGHT_EYE[1]] = np.nan
        geo = measure(sample, *RESOLUTION)
        self.assertIsNone(geo.ear.left)
        self.assertIsNone(geo.ear.right)
        self.assertEqual(eye_closure(geo, CONFIG).signal, Signal.UNKNOWN)

    def test_pose_and_calibration(self):
        calibration = HeadCalibration()
        self.assertFalse(calibration.calibrated)
        baseline = rot(x=7)
        stamp = DetectorMetadata(1, 2.)
        self.assertFalse(calibration.calibrate(Observation(stamp, Validity.VALID, baseline), 3., .25))
        self.assertTrue(calibration.calibrate(Observation(stamp, Validity.VALID, baseline), 2.25, .25))
        self.assertFalse(calibration.calibrate(Observation(stamp, Validity.VALID, np.zeros((3, 3))), 2.1, .25))
        for rotation, expected in ((rot(), Signal.NO), (rot(y=32), Signal.YES), (rot(y=-32), Signal.YES),
                                  (rot(x=15), Signal.NO), (rot(x=30), Signal.YES),
                                  (rot(x=-23), Signal.YES), (rot(x=30, y=12, z=5), Signal.YES)):
            measured = calibration.relative(baseline @ rotation)
            np.testing.assert_allclose([measured.yaw, measured.pitch, measured.roll],
                                       astuple(angles(rotation)),
                                       atol=1e-6)
            self.assertEqual(looking_away(measured, True, CONFIG).signal, expected)
        self.assertIsNone(rotation_only(np.zeros((4, 4))))
        self.assertIsNone(measure(FaceLandmarks(np.zeros((2, 2)), None), *RESOLUTION).rotation)
        self.assertEqual(looking_away(HeadPose(25, -20, 140), True, CONFIG).signal, Signal.NO)
        self.assertEqual(looking_away(HeadPose(0, nextafter(20, inf), 0), True, CONFIG).signal, Signal.YES)
        calibration.reset()
        self.assertIsNone(calibration.relative(baseline))


class Fake:
    def __init__(self, value):
        self.value = value
        self.state = Validity.VALID
        self.calls = []
        self.closed = 0
        self.mismatch = False

    def detect(self, frame):
        self.calls.append(frame.sequence)
        metadata = DetectorMetadata(frame.sequence + self.mismatch, frame.captured_monotonic)
        return Observation(metadata, self.state, self.value if self.state is Validity.VALID else None)

    def close(self):
        self.closed += 1


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.phone, self.face, self.hand = Fake((PHONE,)), Fake((face(),)), Fake((grip_hand(),))
        def factory(stack: ExitStack):
            for item in (self.phone, self.face, self.hand):
                stack.callback(item.close)
            return Detectors(self.phone, self.face, self.hand)
        self.core = AIPipeline(clock=lambda: self.now, factory=factory)
        self.addCleanup(self.core.close)

    def run_frame(self, sequence, time, source=PIXELS):
        self.now = time
        return self.core.process(FrameInput(sequence, time, source))

    def test_cadence_expiry_empty_and_failure(self):
        self.assertEqual(self.run_frame(1, 10).behaviors[0].signal, Signal.YES)
        self.assertEqual(self.run_frame(9, 10 + .35).behaviors[0].signal, Signal.YES)
        self.assertEqual(self.run_frame(10, nextafter(10 + .35, inf)).behaviors[0].signal, Signal.UNKNOWN)
        self.phone.value = ()
        self.assertEqual(self.run_frame(11, 11).behaviors[0].signal, Signal.NO)
        self.run_frame(12, 11.1)
        self.run_frame(13, 11.2)
        self.phone.state = Validity.FAILED
        result = self.run_frame(14, 11.3)
        self.assertEqual(result.behaviors[0].signal, Signal.UNKNOWN)
        self.assertEqual(result.behaviors[0].evidence[0].validity, Validity.FAILED)
        self.assertEqual(result.behaviors[3].signal, Signal.NO)
        self.assertEqual(self.phone.calls, [1, 11, 14])
        self.assertEqual(self.face.calls, [1, 9, 10, 11, 12, 13, 14])
        self.assertEqual(self.face.calls, self.hand.calls)

    def test_calibration_reset_public_and_invalid_input(self):
        first = self.run_frame(1, 10)
        self.assertEqual(first.behaviors[2].signal, Signal.UNKNOWN)
        self.assertTrue(self.core.calibrate())
        self.face.value = (face(rot(x=30)),)
        active = self.run_frame(2, 10.1)
        self.assertEqual(active.behaviors[2].signal, Signal.YES)
        payload = json.dumps(asdict(active), allow_nan=False)
        for internal_name in ("points_px", "pixels_bgr", "transformation"):
            self.assertNotIn(internal_name, payload)
        self.now = 10.4
        self.assertFalse(self.core.calibrate())
        invalid = self.core.process(FrameInput(3, 11, PIXELS))
        self.assertTrue(all(item.signal is Signal.UNKNOWN for item in invalid.behaviors))
        self.assertTrue(all(item.signal is Signal.UNKNOWN for item in
                            self.run_frame(3, 10.5, np.zeros((1, 1))).behaviors))
        self.assertEqual(self.core.interrupt().behaviors[0].reason, "source_interrupted")
        self.assertEqual(self.phone.closed, 1)
        self.assertEqual(self.run_frame(1, 12).behaviors[2].signal, Signal.UNKNOWN)
        self.assertEqual(self.phone.calls, [1, 1])
        self.core.close()
        self.core.close()
        self.assertEqual(self.phone.closed, 2)

    def test_source_mismatch_and_same_phone_constraint(self):
        self.phone.value = (EAR_PHONE, PHONE)
        self.face.value = (face(),)
        self.assertEqual(self.run_frame(1, 10).behaviors[1].signal, Signal.YES)
        self.face.value[0].points_px[[234, 454]] = [(147, 153), (255, 153)]
        self.assertEqual(self.run_frame(2, 10.1).behaviors[1].signal, Signal.NO)
        self.face.mismatch = True
        self.assertEqual(self.run_frame(3, 10.2).behaviors[3].evidence[0].validity, Validity.INVALID)

    def test_resolution_reset_and_replayed_frames(self):
        self.run_frame(1, 10)
        self.assertTrue(self.core.calibrate())
        changed = self.run_frame(2, 10.1, np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(changed.behaviors[2].reason, "calibration_required")
        self.assertEqual(self.phone.closed, 1)
        self.assertEqual(self.phone.calls, [1, 2])
        out_of_order = self.run_frame(2, 10.2)
        self.assertEqual(out_of_order.behaviors[0].reason, "invalid_frame_order_or_clock")
        backwards = self.run_frame(3, 10.05, np.zeros((480, 640, 3), np.uint8))
        self.assertTrue(all(item.signal is Signal.UNKNOWN for item in backwards.behaviors))

    def test_evidence_clock_and_ttl(self):
        observation = Observation(DetectorMetadata(1, 10), Validity.VALID, ())
        self.assertEqual(evidence_for("face", observation, 10.25, .25).validity, Validity.VALID)
        self.assertEqual(evidence_for("face", observation, 9, .25).validity, Validity.INVALID)
        self.assertIsNone(evidence_for("face", observation, 9, .25).age_ms)
