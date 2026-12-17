"""Deterministic regression for diagnostic-only B01 changes."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
import unittest

import numpy as np

from backend.app.ai.phone_geometry import grip_for_phone
from backend.app.ai.pipeline import AIPipeline, Detectors
from backend.app.ai.types import BoundingBox, FrameInput, PhoneDetection, Signal, Validity
from experiments.m03.b01_diagnostics import B01Diagnostics, SignalStats
from test_ai_pipeline import EAR_PHONE, PIXELS, RESOLUTION, Fake, face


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

    def test_final_diagnostic_traces_sources_without_changing_pipeline(self):
        now = 9.0
        diagnostic = B01Diagnostics(.25, "a")
        log = io.StringIO()
        observed = Detectors(Fake((EAR_PHONE,)), Fake((face(),)), Fake(()))
        control = Detectors(Fake((EAR_PHONE,)), Fake((face(),)), Fake(()))
        with (AIPipeline(clock=lambda: now, factory=lambda _: observed, legacy_phone_rules=True) as instrumented,
              AIPipeline(clock=lambda: now, factory=lambda _: control, legacy_phone_rules=True) as reference,
              redirect_stdout(log)):

            def process(sequence, stamp):
                nonlocal now
                now = stamp
                frame = FrameInput(sequence, now, PIXELS)
                public = instrumented.process(frame)
                snapshot = asdict(public)
                diagnostic.observe(instrumented.last_debug, RESOLUTION,
                                   instrumented.phones, instrumented.candidates)
                self.assertEqual(asdict(public), snapshot)
                self.assertEqual(public, reference.process(frame))

            diagnostic.ready()
            process(1, 9.)
            diagnostic.toggle(10.)
            process(2, 10.)
            process(3, 10.1)
            process(4, 10.2)
            process(8, 10.3)
            process(9, 10.56)
            observed.phone.value = control.phone.value = ()
            for seq, time in ((10, 10.6), (11, 10.7), (12, 10.8)):
                process(seq, time)
            observed.phone.state = control.phone.state = Validity.FAILED
            for seq, time in ((13, 10.9), (14, 11.), (15, 11.1)):
                process(seq, time)
            observed.phone.state = control.phone.state = Validity.VALID
            observed.phone.mismatch = control.phone.mismatch = True
            process(16, 11.2)
            instrumented.interrupt()
            diagnostic.observe(instrumented.last_debug, RESOLUTION,
                               instrumented.phones, instrumented.candidates)
            diagnostic.finish(11.3, "source_interrupted")
            diagnostic.finish(11.4, "session_closed")
            self.assertEqual(observed.phone.calls, control.phone.calls)
            self.assertEqual(observed.phone.calls, [1, 4, 10, 13, 16])

        events = [json.loads(line) for line in log.getvalue().splitlines()]
        samples = [item["b01_sample"] for item in events if "b01_sample" in item]
        self.assertEqual([item["sequence"] for item in samples], [4, 8, 9, 10, 11, 12, 13, 14, 15, 16])
        self.assertEqual([(item["yolo"]["mode"], item["yolo"]["source_sequence"]) for item in samples[:3]],
                         [("fresh_inference", 4), ("cached", 4), ("cached", 4)])
        self.assertEqual(samples[1]["yolo"]["source_captured_monotonic"], 10.2)
        self.assertEqual(samples[1]["yolo"]["validity"], "valid")
        self.assertAlmostEqual(samples[1]["yolo"]["age_ms"], 100.)
        self.assertEqual(samples[1]["b02"], {"signal": "YES", "reason": "phone_near_ear_both_frames"})
        self.assertEqual(samples[1]["b01"], {"signal": "NO", "reason": "b02_priority"})
        self.assertTrue(samples[1]["b02_priority"])
        self.assertEqual(samples[1]["yolo"]["source_filtered_boxes"], [{
            "xyxy": [60, 70, 84, 108], "confidence": .8,
            "eligible_near_ear_at_source": True, "current_ear_distance_face_widths": 0.,
        }])
        self.assertEqual(samples[2]["yolo"]["state"], "stale")
        self.assertIsNone(samples[2]["phone_count"])
        self.assertIsNone(samples[2]["yolo"]["source_filtered_boxes"][0]["current_ear_distance_face_widths"])
        summaries = [item["b01_summary"] for item in events if "b01_summary" in item]
        summary, = summaries
        self.assertEqual(summary["expected_behavior"], "B02")
        self.assertEqual(summary["expected"], "NO")
        for key, expected in {
            "evaluated_observations": 10, "unique_yolo_sources": 4, "fresh_yolo_inferences": 4,
            "cached_observations": 6, "empty_phone_observations": 3, "unique_empty_yolo_sources": 1,
            "b02_priority_count": 2, "unique_b02_priority_yolo_sources": 1, "source_interruptions": 1,
        }.items():
            self.assertEqual(summary[key], expected, key)
        self.assertEqual(summary["phone_states"], {
            "valid_with_bbox": 2, "valid_empty": 3, "stale": 1, "failed": 3, "invalid": 1, "unavailable": 0,
        })
        self.assertEqual(summary["b02"]["samples"], {"YES": 2, "NO": 3, "UNKNOWN": 5})
        self.assertEqual(summary["b02"]["longest_yes_seconds"], .1)
        self.assertEqual(summary["b02"]["yes_losses"], 1)
        self.assertNotIn("pixels_bgr", log.getvalue())

    def test_final_diagnostic_stops_and_restarts_without_counting_preparation(self):
        diagnostic = B01Diagnostics(.25, "b")
        log = io.StringIO()
        with redirect_stdout(log):
            diagnostic.ready()
            diagnostic.toggle(10.)
            diagnostic.toggle(20.)
            diagnostic.toggle(30.)
            diagnostic.finish(40., "quit")
        events = [json.loads(line) for line in log.getvalue().splitlines()]
        summaries = [item["b01_summary"] for item in events if "b01_summary" in item]
        self.assertEqual([(s["trial"], s["expected_behavior"], s["expected"], s["ended_by"],
                           s["evaluated_observations"]) for s in summaries],
                         [(1, "B01", "YES", "manual_end", 0), (2, "B01", "YES", "quit", 0)])

    def test_resume_overlay_filters_repeated_r_and_logs_quit_while_ready(self):
        diagnostic = B01Diagnostics(.25, "phone", start_trial=5)
        stream = io.StringIO()
        with redirect_stdout(stream):
            diagnostic.ready()
            self.assertIn("TC05/12", diagnostic.overlay(1.)[0])
            self.assertIn("READY", diagnostic.overlay(1.)[1])
            for stamp in (1., 1.5, 1.6, 1.7):
                diagnostic.press_r(stamp)
            self.assertIn("WAITING FOR YOLO", diagnostic.overlay(2.)[1])
            diagnostic.press_r(3.)
            self.assertIn("TC06/12", diagnostic.overlay(3.)[0])
            diagnostic.close(4., "quit")
            diagnostic.close(5., "session_closed")
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([e["b01_start"]["trial"] for e in events if "b01_start" in e], [5])
        end, = [e["b01_session_end"] for e in events if "b01_session_end" in e]
        self.assertEqual((end["planned_trials"], end["completed_trials"], end["ended_by"]), (8, 0, "quit"))
        self.assertEqual((end["last_trial"], end["state"]), (6, "READY"))

    def test_single_trial_records_original_id_and_session_scope(self):
        diagnostic = B01Diagnostics(.25, "phone", only_trial=5)
        detectors = Detectors(Fake((EAR_PHONE,)), Fake((face(),)), Fake(()))
        stream = io.StringIO()
        with AIPipeline(clock=lambda: 10., factory=lambda _: detectors) as core, redirect_stdout(stream):
            diagnostic.ready()
            diagnostic.press_r(9.)
            core.process(FrameInput(1, 10., PIXELS))
            diagnostic.observe(core.last_debug, RESOLUTION, core.phones, core.candidates)
            self.assertIn("RECORDING 0.5 s", diagnostic.overlay(10.5)[1])
            diagnostic.press_r(11.)
            diagnostic.close(12., "quit")
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        summary, = [e["b01_summary"] for e in events if "b01_summary" in e]
        end = events[-1]["b01_session_end"]
        self.assertEqual((summary["trial"], summary["completed"]), (5, True))
        self.assertEqual(end["completed_trial_ids"], [5])
        self.assertEqual(end["planned_trial_ids"], [5])
        self.assertFalse(end["all_group_trials_completed"])
        for invalid in (0, 13):
            with self.assertRaises(ValueError):
                B01Diagnostics(.25, "phone", only_trial=invalid)
