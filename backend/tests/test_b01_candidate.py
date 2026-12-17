"""Regression for experimental geometry and labeled, observation-only comparison."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from backend.app.ai.phone_geometry import grip_for_phone
from backend.app.ai.phone_geometry_candidate import candidate_grip, enters_inner_region
from backend.app.ai.pipeline import AIPipeline, Detectors
from backend.app.ai.types import BoundingBox, FrameInput, HandLandmarks, Signal, Validity
from experiments.m03.b01_diagnostics import B01Comparison, evaluate_candidate
from test_ai_pipeline import EAR_PHONE, PHONE, PIXELS, RESOLUTION, Fake, face


def phone_at(x1, y1, x2, y2):
    return replace(PHONE, box=BoundingBox(x1, y1, x2, y2))


def crossing_hand():
    points = np.tile([110., 150.], (21, 1))
    points[0] = [80, 150]
    points[9] = [120, 150]
    points[[6, 10]] = [(125, 148), (125, 154)]
    points[[7, 11]] = [(145, 148), (145, 154)]
    points[[8, 12]] = [(150, 148), (150, 154)]
    return points


class CandidateGeometryTest(unittest.TestCase):
    def test_aspect_boundary_in_both_orientations(self):
        hand = np.tile([156., 153.], (21, 1))
        hand[0] = (156, 170)
        hand[[3, 4]] = (150, 120)
        hand[[7, 8]] = (150, 182)
        for width in (79, 80, 81):
            with self.subTest(width=width):
                phone = phone_at(110, 100, 110 + width, 200)
                self.assertEqual(grip_for_phone(phone, hand, 130).supported, width > 80)
                self.assertTrue(candidate_grip(phone, hand, 130).supported)
                self.assertTrue(candidate_grip(phone_at(100, 110, 200, 110 + width), hand[:, ::-1], 130).supported)

    def test_inner_boundary_touch_and_crossing(self):
        low, high = np.array([10., 10.]), np.array([20., 20.])
        for y, expected in ((9.99, False), (10., False), (10.01, True),
                            (19.99, True), (20., False), (20.01, False)):
            with self.subTest(y=y):
                self.assertEqual(enters_inner_region(np.array([5., y]), np.array([25., y]), low, high), expected)
        self.assertFalse(enters_inner_region(np.array([5., 15.]), np.array([10., 15.]), low, high))
        self.assertFalse(enters_inner_region(np.array([5., 15.]), np.array([15., 5.]), low, high))
        self.assertTrue(enters_inner_region(np.array([5., 15.]), np.array([10.01, 15.]), low, high))

    def test_palm_reach_boundary_is_inclusive(self):
        hand = crossing_hand()
        palm = hand[[0, 5, 9, 13, 17]].mean(axis=0)
        length = np.linalg.norm(hand[0] - hand[9])
        for delta, expected_reason in ((-.01, "two_fingers_enter_inner_region"),
                                       (0., "two_fingers_enter_inner_region"), (.01, "palm_outside_reach")):
            with self.subTest(delta=delta):
                phone = phone_at(float(palm[0] + length + delta), 140, 152, 164)
                self.assertEqual(candidate_grip(phone, hand, 130).reason, expected_reason)

    def test_opposition_offset_contact_margin_and_region_intersection(self):
        phone = phone_at(100, 100, 150, 150)
        hand = np.tile([125., 125.], (21, 1))
        hand[0] = (125, 135)
        hand[[3, 4]] = (119, 125)
        for x, expected in ((130.99, False), (131., True), (131.01, True)):
            hand[[7, 8]] = (x, 125)
            self.assertEqual(candidate_grip(phone, hand, 125).supported, expected)
        hand[[7, 8]] = (131, 125)
        for x, expected in ((94.99, False), (95., True), (95.01, True)):
            hand[[3, 4]] = (x, 125)
            self.assertEqual(candidate_grip(phone, hand, 125).supported, expected)
        hand = np.tile([95., 125.], (21, 1))
        hand[0] = (95, 135)
        for x, intersects in ((99.99, False), (100., False), (100.01, True)):
            hand[8] = (x, 125)
            grip = candidate_grip(phone, hand, 125)
            self.assertEqual((grip.intersects, grip.supported), (intersects, False))

    def test_two_distinct_fingers_occlusion_and_negative_cases(self):
        phone = phone_at(130, 140, 160, 170)
        hand = crossing_hand()
        self.assertFalse(grip_for_phone(phone, hand, 130).supported)
        self.assertEqual(candidate_grip(phone, hand, 130).reason, "two_fingers_enter_inner_region")
        hand[[3, 4, 8]] = np.nan
        self.assertTrue(candidate_grip(phone, hand, 130).supported)
        hand[[10, 11, 12]] = np.nan
        self.assertIsNone(candidate_grip(phone, hand, 130).supported)
        hand[9] = np.nan
        self.assertEqual(candidate_grip(phone, hand, 130).reason, "palm_scale_unavailable")

        hand = crossing_hand()
        hand[[10, 11, 12]] = (110, 154)
        hand[7] = (165, 148)
        hand[8] = (125, 148)  # Two crossing segments from a single finger.
        self.assertFalse(candidate_grip(phone, hand, 130).supported)
        hand[[7, 8, 11, 12]] = [(132, 148), (132, 148), (132, 154), (132, 154)]
        edge = candidate_grip(phone, hand, 130)
        self.assertEqual((edge.intersects, edge.hand_distance, edge.supported), (True, 0., False))
        self.assertEqual(candidate_grip(phone, hand - [40, 0], 130).reason, "regions_disjoint")
        self.assertIsNone(candidate_grip(phone, np.full((21, 2), np.nan), 130).supported)


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.phone = Fake((phone_at(130, 140, 160, 170),))
        self.face = Fake((face(),))
        self.hand = Fake((HandLandmarks(crossing_hand(), None, None),))
        self.core = AIPipeline(clock=lambda: self.now, legacy_phone_rules=True,
                               factory=lambda _: Detectors(self.phone, self.face, self.hand))
        self.addCleanup(self.core.close)

    def frame(self, sequence, now):
        self.now = now
        return self.core.process(FrameInput(sequence, now, PIXELS))

    def candidate(self):
        result = self.core.last_debug
        assert result is not None
        return evaluate_candidate(result, result.public.behaviors[0], RESOLUTION)[:2]

    def test_gates_share_b02_priority_freshness_and_empty(self):
        self.assertEqual(self.frame(1, 10.).behaviors[0].signal, Signal.NO)
        self.assertEqual(self.candidate(), (Signal.YES, "two_fingers_enter_inner_region"))
        self.frame(2, 10.36)
        self.assertEqual(self.candidate(), (Signal.UNKNOWN, "phone_unavailable"))
        self.frame(3, 10.4)
        self.phone.state = Validity.FAILED
        self.frame(4, 10.5)
        self.assertEqual(self.candidate(), (Signal.UNKNOWN, "phone_unavailable"))
        self.phone.state, self.phone.value = Validity.VALID, ()
        for seq in (5, 6, 7):
            self.frame(seq, 10 + seq / 10)
        self.assertEqual(self.candidate(), (Signal.NO, "phone_empty"))
        self.phone.value = (EAR_PHONE, phone_at(130, 140, 160, 170))
        for seq in (8, 9, 10):
            result = self.frame(seq, 10 + seq / 10)
        self.assertEqual(result.behaviors[1].signal, Signal.YES)
        self.assertEqual(self.candidate(), (Signal.NO, "b02_priority"))
        self.phone.value = (phone_at(130, 140, 160, 170),)
        self.hand.value = (HandLandmarks(np.full((21, 2), np.nan), None, None),)
        for seq in (11, 12, 13):
            self.frame(seq, 10 + seq / 10)
        self.assertEqual(self.candidate(), (Signal.UNKNOWN, "no_valid_hand_points"))

    def test_trial_timing_disagreements_and_public_output_isolation(self):
        comparison = B01Comparison(.25, 9.)
        output = io.StringIO()
        with redirect_stdout(output):
            comparison.ready()
            self.frame(1, 9.5)
            with patch("experiments.m03.b01_diagnostics.candidate_grip", side_effect=AssertionError):
                comparison.observe(self.core.last_debug, RESOLUTION)
            comparison.toggle(10.)
            self.frame(2, 9.9)
            comparison.observe(self.core.last_debug, RESOLUTION)
            self.frame(3, 10.05)
            comparison.observe(self.core.last_debug, RESOLUTION)
            for seq, now in ((4, 10.1), (5, 10.2), (6, 10.3)):
                public = self.frame(seq, now)
                snapshot = repr(public)
                comparison.observe(self.core.last_debug, RESOLUTION)
                self.assertEqual(repr(public), snapshot)
                self.assertIs(self.core.last_debug.public, public)
            comparison.toggle(20.)
            self.frame(7, 20.1)
            comparison.observe(self.core.last_debug, RESOLUTION)
            comparison.toggle(22.)
            comparison.finish(32., "quit")
        entries = [json.loads(line) for line in output.getvalue().splitlines()]
        summaries = [item["b01_ab_summary"] for item in entries if "b01_ab_summary" in item]
        first, second = summaries
        self.assertEqual((first["trial_id"], first["label"], first["expected"]),
                         (1, "phone_upright", "YES"))
        self.assertEqual((first["duration_seconds"], first["evaluated_frames"], first["a_no_b_yes"]),
                         (10., 3, 3))
        self.assertEqual(first["b"]["longest_yes_seconds"], .2)
        self.assertGreater(first["candidate_overhead_ms"]["mean"], 0.)
        self.assertEqual(second["evaluated_frames"], 0)
        self.assertEqual(self.phone.calls, [1, 4, 7])
        self.assertEqual(self.face.calls, list(range(1, 8)))
        self.assertEqual(self.hand.calls, self.face.calls)
