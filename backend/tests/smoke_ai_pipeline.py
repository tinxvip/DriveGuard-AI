"""Check official invariants or legacy M02 parity on public VIDEO fixtures."""
import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-phone-rules", action="store_true", help="require all 60 signals to match M02")
    legacy = parser.parse_args().legacy_phone_rules
    config = AIConfig()
    config.verify_assets()
    directory = ROOT / ".m02/fixtures"
    images = {name: load_fixture(directory / filename) for name, filename in (
        ("portrait", "portrait.jpg"), ("phone", "phone-positive.jpg"), ("hand", "thumb_up.jpg"),
    )}
    images["blank"] = np.zeros_like(images["portrait"])
    clock = [0.0]
    seen = {"phone": 0, "face": 0, "hand": 0, "b02_priority": 0, "empty_phone": 0, "all_unknown": 0}
    promoted_reasons = {}
    with ExitStack() as stack:
        options = {"legacy_phone_rules": True} if legacy else {}
        core = stack.enter_context(AIPipeline(config, clock=lambda: clock[0], **options))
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
            signals = tuple(item.signal for item in public.behaviors)
            usage, call, *_ = public.behaviors
            assert actual.public_phone_rule_set == ("legacy_a" if legacy else "task_006_4")
            assert actual.trial_phone_rules is None and actual.legacy_phone_rules is None
            assert actual.ran == (("phone", "face", "hand") if index % config.yolo_stride == 0 else ("face", "hand"))
            if legacy:
                assert signals == expected_signals, (key, index, public, state)
            else:
                assert signals[2:] == expected_signals[2:], (key, index, public, state)
                if expected_signals[:2] == (Signal.UNKNOWN, Signal.UNKNOWN) and actual.phones is None:
                    assert signals[:2] == expected_signals[:2]
                if call.signal is Signal.YES:
                    assert usage.signal is Signal.NO and usage.reason == "b02_priority"
                    assert call.reason == "phone_same_lateral_ear_both_frames"
                if call.reason in {"phone_same_lateral_ear_both_frames", "phone_outside_lateral_ear_zone",
                                   "phone_lateral_ear_source_mismatch"}:
                    promoted_reasons[call.reason] = promoted_reasons.get(call.reason, 0) + 1
            if expected.phones is not None:
                assert actual.phones is not None and len(actual.phones) == len(expected.phones)
                seen["phone"] += len(actual.phones)
                seen["empty_phone"] += not actual.phones
                if not legacy and not actual.phones and actual.face_geometry and actual.face_geometry.ears is not None:
                    assert signals[:2] == (Signal.NO, Signal.NO)
                    assert usage.reason == call.reason == "phone_empty"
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
    if legacy:
        summary = {"frames": len(names), "signals_compared": 4 * len(names),
                   "phone_rule_set": "legacy_a", "coverage": seen}
    else:
        assert promoted_reasons, "Public fixtures did not exercise the TASK 006.4 B02 gate"
        summary = {"frames": len(names), "b03_b04_signals_compared": 2 * len(names),
                   "phone_rule_set": "task_006_4", "promoted_b02_reasons": promoted_reasons,
                   "reference_coverage": seen}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
