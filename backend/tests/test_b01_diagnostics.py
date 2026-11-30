"""Deterministic regression for diagnostic-only B01 changes."""
from dataclasses import replace
import unittest

import numpy as np

from backend.app.ai.phone_geometry import grip_for_phone
from backend.app.ai.types import BoundingBox, PhoneDetection, Signal
from experiments.m03.b01_diagnostics import SignalStats


class B01DiagnosticsTest(unittest.TestCase):
    def test_bbox_aspect_dispatch_explains_flip_with_same_landmarks(self):
        hand = np.tile([156., 153.], (21, 1))
        hand[[3, 4]] = (150, 120)
        hand[[7, 8]] = (150, 182)
        phone = PhoneDetection(BoundingBox(110, 100, 191, 200), .9, 67)
        near_square = grip_for_phone(phone, hand, 130)
        elongated = grip_for_phone(replace(phone, box=BoundingBox(110, 100, 189, 200)), hand, 130)
        self.assertTrue(near_square.supported)
        self.assertFalse(elongated.supported)
        self.assertEqual(elongated.reason, "opposition_on_long_axis_only")
        self.assertEqual((near_square.intersects, elongated.intersects), (True, True))
        self.assertEqual((near_square.hand_distance, elongated.hand_distance), (0., 0.))
        hand[[3, 4]] = np.nan
        occluded = grip_for_phone(phone, hand, 130)
        self.assertIsNone(occluded.supported)
        self.assertEqual(occluded.reason, "thumb_missing")
        self.assertTrue(occluded.intersects)

    def test_summary_breaks_yes_on_unknown_and_source_gap(self):
        stats = SignalStats(.25)
        for signal, time in (
            (Signal.YES, 1.), (Signal.YES, 1.125), (Signal.UNKNOWN, 1.25),
            (Signal.YES, 1.375), (Signal.YES, 1.5), (Signal.YES, 2.),
            (Signal.YES, 2.125), (Signal.YES, 2.25), (Signal.NO, 2.375),
        ):
            stats.observe(signal, time)
        self.assertEqual(stats.summary(), {"samples": {"YES": 7, "NO": 1, "UNKNOWN": 1},
                                          "transitions": 3, "longest_yes_seconds": .25})
