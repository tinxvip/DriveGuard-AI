"""Regression coverage for the opt-in TASK 006.4 phone rules."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import unittest
from unittest.mock import patch

import numpy as np

from backend.app.ai.behaviors import ear_candidates, lateral_ear_sides, phone_rules
from backend.app.ai.face_geometry import measure
from backend.app.ai.phone_geometry import grip_for_phone, trial_grip_for_phone
from backend.app.ai.pipeline import AIPipeline, Detectors
from backend.app.ai.types import BoundingBox, FrameInput, HandLandmarks, Signal
from experiments.m03.b01_diagnostics import B01Diagnostics
from test_ai_pipeline import CONFIG, EAR_PHONE, PIXELS, RESOLUTION, Fake, face, grip_hand


class PhoneRuleTrialTest(unittest.TestCase):
    def test_finger_chain_contacts_and_occlusion(self):
        hand = np.full((21, 2), np.nan)
        phone = replace(EAR_PHONE, box=BoundingBox(120, 130, 160, 180))
        hand[[6, 7, 8]] = [(119, 142), (129, 142), (140, 142)]
        hand[[10, 11]] = [(119, 152), (130, 152)]
        self.assertIsNone(grip_for_phone(phone, hand, 150).supported)
        self.assertEqual(trial_grip_for_phone(phone, hand, 150).reason, "two_finger_chain_contacts")
        horizontal = replace(phone, box=BoundingBox(130, 120, 180, 160))
        self.assertTrue(trial_grip_for_phone(horizontal, hand[:, ::-1], 150).supported)
        hand[11] = (120, 152)  # Touching an edge still intersects via the first finger.
        self.assertIsNot(trial_grip_for_phone(phone, hand, 150).supported, True)
        hand[11] = np.nan
        self.assertEqual(trial_grip_for_phone(phone, hand, 150).reason, "finger_chains_unavailable")

    def test_ear_regions_and_baseline_grip_fallthrough(self):
        geometry = measure(face(), *RESOLUTION)
        midface = replace(EAR_PHONE, box=BoundingBox(102, 70, 175, 108))
        low = replace(EAR_PHONE, box=BoundingBox(60, 121, 84, 140))
        right = replace(EAR_PHONE, box=BoundingBox(207, 70, 230, 108))
        def rules(phone, grip=()):
            phones = (phone,)
            baseline = ear_candidates(phones, geometry, CONFIG)
            return phone_rules(phones, geometry, grip, baseline, CONFIG, RESOLUTION,
                               trial_rules=True, source_face=geometry)
        for phone, ear in ((EAR_PHONE, 0), (right, 1)):
            self.assertEqual(lateral_ear_sides(phone, geometry, CONFIG.ear_region_radius), {ear})
            usage, call, _ = rules(phone)
            self.assertEqual((usage.reason, call.signal, call.reason),
                             ("b02_priority", Signal.YES, "phone_same_lateral_ear_both_frames"))
        for phone in (midface, low):
            self.assertEqual(rules(phone)[1].reason, "phone_outside_lateral_ear_zone")
        hand = np.full((21, 2), np.nan)
        hand[[6, 7, 10, 11]] = [(101, 82), (120, 82), (101, 92), (120, 92)]
        usage, call, _ = rules(midface, (HandLandmarks(hand, None, None),))
        self.assertEqual((usage.signal, call.signal), (Signal.YES, Signal.NO))

    def test_same_phone_and_same_side(self):
        geo = measure(face(), *RESOLUTION)
        source = replace(geo, ears=geo.ears[::-1])
        result = phone_rules((EAR_PHONE,), geo, (), (EAR_PHONE,), CONFIG, RESOLUTION,
                             trial_rules=True, source_face=source)
        self.assertEqual(result[1].reason, "phone_lateral_ear_source_mismatch")
        right = replace(EAR_PHONE, box=BoundingBox(207, 70, 230, 108))
        result = phone_rules((EAR_PHONE, right), geo, (), (right,), CONFIG, RESOLUTION,
                             trial_rules=True, source_face=replace(geo, ears=geo.ears + [12, 0]))
        self.assertEqual(result[1].signal, Signal.YES)
        result = phone_rules((EAR_PHONE, right), geo, (), (replace(right, score=.1),), CONFIG, RESOLUTION,
                             trial_rules=True, source_face=geo)
        self.assertEqual(result[1].signal, Signal.NO)

    def test_paired_pipeline_preserves_public_and_freshness(self):
        phone = replace(EAR_PHONE, box=BoundingBox(102, 70, 175, 108))
        now = 10.
        def build(compare):
            detectors = Detectors(Fake((phone,)), Fake((face(),)), Fake((grip_hand(),)))
            pipeline = AIPipeline(clock=lambda: now, factory=lambda _: detectors, compare_phone_rules=compare)
            self.addCleanup(pipeline.close)
            return pipeline, detectors
        baseline, base_det = build(False)
        shadow, shadow_det = build(True)
        diagnostic = B01Diagnostics(.25, 'phone')
        log = StringIO()
        with redirect_stdout(log):
            diagnostic.toggle(9.)
        for seq, now, expected in ((1, 10., Signal.NO), (2, 10.1, Signal.NO),
                                   (3, 10.36, Signal.UNKNOWN), (4, 11., Signal.NO)):
            if seq == 4:
                base_det.phone.value = shadow_det.phone.value = ()
            frame = FrameInput(seq, now, PIXELS)
            self.assertEqual(baseline.process(frame), shadow.process(frame))
            self.assertIsNone(baseline.last_debug.trial_phone_rules)
            self.assertIsNone(baseline.last_debug.legacy_phone_rules)
            self.assertEqual(shadow.last_debug.trial_phone_rules, shadow.last_debug.public.behaviors[:2])
            if seq == 1:
                self.assertEqual(shadow.last_debug.legacy_phone_rules[1].reason, "phone_near_ear_both_frames")
            _, call = shadow.last_debug.trial_phone_rules
            self.assertIs(call.signal, expected)
            with redirect_stdout(log):
                diagnostic.observe(shadow.last_debug, RESOLUTION, shadow.phones, shadow.candidates)
            if seq == 4:
                self.assertEqual(call.reason, "phone_empty")
        with redirect_stdout(log):
            diagnostic.finish(12., 'manual_end')
        summary = json.loads(log.getvalue().splitlines()[-1])['b01_summary']
        self.assertEqual(summary["phone_rule_sets"], {
            "public": "task_006_4", "b01_and_b02": "legacy_a", "trial_rules": "task_006_4",
        })
        self.assertEqual(summary['b02']['samples'], {'YES': 2, 'NO': 1, 'UNKNOWN': 1})
        self.assertEqual(summary['trial_rules']['b02']['samples'], {'YES': 0, 'NO': 3, 'UNKNOWN': 1})
        self.assertEqual(summary['trial_rules']['b02']['reasons']['phone_empty'], 1)
        self.assertEqual(summary['trial_rules']['b02']['reasons']['phone_unavailable'], 1)
        self.assertEqual(base_det.phone.calls, shadow_det.phone.calls)
        self.assertEqual(shadow_det.phone.calls, [1, 4])
        shadow.interrupt()
        self.assertIsNone(shadow.phone_source_face)


    def test_default_publishes_promoted_grip_without_running_legacy(self):
        phone = replace(EAR_PHONE, box=BoundingBox(102, 70, 175, 108))
        points = np.full((21, 2), np.nan)
        points[[6, 7, 10, 11]] = [(101, 82), (120, 82), (101, 92), (120, 92)]
        detectors = Detectors(Fake((phone,)), Fake((face(),)), Fake((HandLandmarks(points, None, None),)))
        with (AIPipeline(clock=lambda: 10., factory=lambda _: detectors) as core,
              patch("backend.app.ai.pipeline.phone_rules", wraps=phone_rules) as evaluate):
            result = core.process(FrameInput(1, 10., PIXELS))
            self.assertEqual([rule.signal for rule in result.behaviors[:2]], [Signal.YES, Signal.NO])
            self.assertEqual(result.behaviors[0].reason, "two_finger_chain_contacts")
            self.assertEqual(result.behaviors[1].reason, "phone_outside_lateral_ear_zone")
            evaluate.assert_called_once()
            self.assertIsNone(core.last_debug.trial_phone_rules)
            self.assertIsNone(core.last_debug.legacy_phone_rules)
