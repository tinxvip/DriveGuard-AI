"""Exercise initialization, interruption and recovery with deterministic adapters."""
from contextlib import ExitStack
from dataclasses import asdict
import json
import unittest

import numpy as np

from backend.app.ai.pipeline import AIPipeline, Detectors
from backend.app.ai.types import DetectorMetadata, FrameInput, Observation, Signal, Validity


class Adapter:
    def __init__(self):
        self.closed = 0
        self.calls = 0
        self.raise_inference = False

    def close(self):
        self.closed += 1

    def detect(self, frame):
        self.calls += 1
        if self.raise_inference:
            raise RuntimeError("adapter fault")
        return Observation(DetectorMetadata(frame.sequence, frame.captured_monotonic), Validity.VALID, ())


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        self.generations = []
        self.now = 8.0

    def factory(self, stack: ExitStack):
        adapters = tuple(Adapter() for _ in range(3))
        self.generations.append(adapters)
        for adapter in adapters:
            stack.callback(adapter.close)
        return Detectors(*adapters)

    def frame(self, sequence=1):
        return FrameInput(sequence, self.now, np.zeros((480, 640, 3), np.uint8))

    def test_repeated_lifecycles_and_closed_contract(self):
        for _ in range(5):
            core = AIPipeline(factory=self.factory, clock=lambda: self.now)
            with core:
                self.assertIs(core.initialize(), core)
                core.process(self.frame())
            core.close()
            with self.assertRaisesRegex(RuntimeError, "pipeline_closed"):
                core.initialize()
            with self.assertRaisesRegex(RuntimeError, "pipeline_closed"):
                core.process(self.frame())
        self.assertEqual(len(self.generations), 5)
        self.assertTrue(all(adapter.closed == adapter.calls == 1
                            for generation in self.generations for adapter in generation))

    def test_partial_initialization_releases_and_can_retry(self):
        first = Adapter()
        def faulty(stack):
            stack.callback(first.close)
            raise RuntimeError("face initialization fault")

        core = AIPipeline(factory=faulty, clock=lambda: self.now)
        with self.assertRaisesRegex(RuntimeError, "face initialization fault"):
            core.initialize()
        self.assertEqual(first.closed, 1)
        core.factory = self.factory
        with core:
            core.process(self.frame())
        self.assertEqual(first.closed, 1)

    def test_inference_exception_and_interrupt_drop_session(self):
        with AIPipeline(factory=self.factory, clock=lambda: self.now) as core:
            core.process(self.frame())
            old = self.generations[-1]
            old[0].raise_inference = True
            for sequence in (2, 3, 4):
                self.now += .01
                result = core.process(self.frame(sequence))
            self.assertEqual(result.behaviors[0].evidence[0].validity, Validity.FAILED)
            self.assertEqual(result.behaviors[3].evidence[0].validity, Validity.VALID)
            interrupted = core.interrupt()
            self.assertTrue(all(item.signal is Signal.UNKNOWN for item in interrupted.behaviors))
            self.assertTrue(all(item.reason == "source_interrupted" for item in interrupted.behaviors))
            payload = json.dumps(asdict(interrupted), allow_nan=False)
            self.assertNotIn("pixels_bgr", payload)
            self.assertNotIn("points_px", payload)
            self.assertTrue(all(adapter.closed == 1 for adapter in old))
            core.process(self.frame())
            new = self.generations[-1]
            self.assertIsNot(old, new)
            self.assertTrue(all(adapter.calls == 1 for adapter in new))
        self.assertTrue(all(adapter.closed == 1 for adapter in new))
