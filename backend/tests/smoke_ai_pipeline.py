"""Compare whole new AI Core to M02 using public fixtures and the same VIDEO clock."""
from contextlib import ExitStack
from dataclasses import astuple
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from backend.app.ai.config import AIConfig, ROOT
from backend.app.ai.pipeline import AIPipeline
from backend.app.ai.types import FrameInput, Signal

sys.path.insert(0, str(ROOT / "experiments/m02"))
from landmarks import angles as poc_angles
from pipeline import DETECTORS, Pipeline as Reference
from poc import load_fixture


def equal(actual, expected, atol=1e-5):
    if expected is None:
        assert actual is None, (actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=True)


def main():
    config = AIConfig()
    config.verify_assets()
    directory = ROOT / ".m02/fixtures"
    images = {name: load_fixture(directory / filename) for name, filename in (
        ("portrait", "portrait.jpg"), ("phone", "phone-positive.jpg"), ("hand", "thumb_up.jpg"),
    )}
    images["blank"] = np.zeros_like(images["portrait"])
    clock = [0.0]
    seen = {"phone": 0, "face": 0, "hand": 0, "b02_priority": 0, "empty_phone": 0, "all_unknown": 0}
    with ExitStack() as stack:
        core = stack.enter_context(AIPipeline(config, clock=lambda: clock[0]))
        reference = Reference(stack, ROOT / "model_weights", DETECTORS, config.yolo_stride,
                              config.ort_threads, video=True, hand_stride=config.hand_stride,
                              size=config.input_size, confidence=config.confidence)
        names = ["portrait"] * 3 + ["phone"] * 6 + ["hand"] * 3 + ["blank"] * 3
        for index, key in enumerate(names):
            stamp = 10 + index * .04
            clock[0] = stamp + .015
            image = images[key]
            reference.process(image, stamp)
            public = core.process(FrameInput(index, stamp, image))
            actual = core.last_debug
            expected = reference.evaluate(clock[0])
            assert actual is not None
            state = expected.state
            expected_signals = tuple(Signal.UNKNOWN if value is None else Signal.YES if value else Signal.NO
                                     for value in (state.phone_usage, state.phone_call,
                                                   state.looking_away, state.eye_closed))
            assert tuple(item.signal for item in public.behaviors) == expected_signals, (key, index, public, state)
            if expected.phones is not None:
                assert actual.phones is not None and len(actual.phones) == len(expected.phones)
                seen["phone"] += len(actual.phones)
                seen["empty_phone"] += not actual.phones
                for phone, ref in zip(actual.phones, expected.phones):
                    assert phone.class_id == ref.class_id
                    equal(astuple(phone.box), ref.box, 1e-3)
                    equal(phone.score, ref.score)
            if expected.face is not None:
                assert actual.faces and actual.face_geometry
                seen["face"] += 1
                equal(actual.faces[0].points_px, expected.face.points, 1e-3)
                equal(actual.face_geometry.ear.left, expected.face.left_ear)
                equal(actual.face_geometry.ear.right, expected.face.right_ear)
                equal(astuple(actual.raw_pose) if actual.raw_pose else None,
                      poc_angles(expected.face.rotation) if expected.face.rotation is not None else None)
            if expected.hands is not None:
                assert actual.hands is not None and len(actual.hands) == len(expected.hands)
                seen["hand"] += len(actual.hands)
                for hand, ref in zip(actual.hands, expected.hands):
                    equal(hand.points_px, ref, 1e-3)
            equal(astuple(actual.relative_pose) if actual.relative_pose else None, expected.pose)
            equal(actual.phone_metrics.hand_distance, state.hand_distance)
            equal(actual.phone_metrics.ear_distance, state.ear_distance)
            equal(actual.phone_metrics.palm_distance, state.palm_distance)
            seen["b02_priority"] += expected_signals[:2] == (Signal.NO, Signal.YES)
            seen["all_unknown"] += all(value is Signal.UNKNOWN for value in expected_signals)
            if index == 0:
                assert core.calibrate() and reference.calibrate(clock[0])
    assert all(seen.values()), seen
    print(json.dumps({"frames": len(names), "signals_compared": 4 * len(names), "coverage": seen}), flush=True)


if __name__ == "__main__":
    main()
