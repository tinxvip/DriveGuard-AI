"""Real-model parity with the unchanged M02 POC on public fixtures."""
from contextlib import ExitStack
from dataclasses import astuple
from importlib import metadata
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort

from backend.app.ai.config import AIConfig, ROOT
from backend.app.ai.detectors.face_detector import FaceDetector
from backend.app.ai.detectors.hand_detector import HandDetector
from backend.app.ai.detectors.phone_detector import PhoneDetector
from backend.app.ai.types import FrameInput, Validity

sys.path.insert(0, str(ROOT / "experiments/m02"))
from landmarks import Faces, Hands, rotation_only  # noqa: E402
from yolo_onnx import PhoneDetector as POCPhone  # noqa: E402


def timed(function, *args):
    start = perf_counter()
    result = function(*args)
    return result, (perf_counter() - start) * 1000


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Missing or unreadable public fixture: {path}")
    return image


def main() -> None:
    assert platform.python_version() == "3.11.18" and platform.machine() == "x86_64"
    assert metadata.packages_distributions()["cv2"] == ["opencv-contrib-python"]
    assert "CPUExecutionProvider" in ort.get_available_providers()
    assert callable(mp.tasks.vision.FaceLandmarker.create_from_options)
    assert callable(mp.tasks.vision.HandLandmarker.create_from_options)
    print(json.dumps({"python": sys.executable, "prefix": sys.prefix, "arch": platform.machine(),
                      "assets": AIConfig().verify_assets()}), flush=True)
    cv2.setNumThreads(1)
    config = AIConfig()
    fixtures = ROOT / ".m02/fixtures"
    frames = {
        "phone": load_image(fixtures / "phone-positive.jpg"),
        "face": load_image(fixtures / "portrait.jpg"),
        "hand": load_image(fixtures / "thumb_up.jpg"),
    }
    faces_seen = hands_seen = phones_seen = 0
    with ExitStack() as resources:
        phone, phone_load = timed(PhoneDetector, config)
        resources.enter_context(phone)
        face, face_load = timed(FaceDetector, config)
        resources.enter_context(face)
        hand, hand_load = timed(HandDetector, config)
        resources.enter_context(hand)

        old_phone = POCPhone(config.model_path("phone"), config.ort_threads, config.input_size, config.confidence)
        old_face = Faces(config.model_path("face"), video=True)
        resources.callback(old_face.close)
        old_hand = Hands(config.model_path("hand"), video=True)
        resources.callback(old_hand.close)
        adapters = {"phone": phone, "face": face, "hand": hand}
        current = {name: [] for name in adapters}
        baseline = {name: [] for name in adapters}
        max_deltas = {name: 0.0 for name in ("bbox_px", "confidence", "face_px", "face_rotation", "hand_px")}

        def compare(name, observed, expected, atol):
            np.testing.assert_allclose(observed, expected, atol=atol, rtol=0, equal_nan=True)
            difference = np.abs(np.asarray(observed) - np.asarray(expected))
            finite = difference[np.isfinite(difference)]
            if len(finite):
                max_deltas[name] = max(max_deltas[name], float(finite.max()))

        for index in range(13):
            timestamp_ms = 1000 + 40 * index
            for name, adapter in adapters.items():
                pixels = frames[name]
                frame = FrameInput(index, timestamp_ms / 1000, pixels)
                observed, elapsed = timed(adapter.detect, frame)
                assert observed.validity is Validity.VALID, (name, observed)
                assert observed.metadata.sequence == index
                stamp = observed.metadata.timestamp_ms
                assert stamp is None if name == "phone" else stamp == timestamp_ms, (name, stamp)
                if name == "phone":
                    expected, old_elapsed = timed(old_phone.detect, pixels)
                    assert len(observed.value) == len(expected)
                    phones_seen += len(expected)
                    for new_item, old_item in zip(observed.value, expected):
                        assert new_item.class_id == old_item.class_id == 67
                        compare("bbox_px", astuple(new_item.box), old_item.box, 1e-3)
                        compare("confidence", [new_item.score], [old_item.score], 1e-5)
                elif name == "face":
                    expected, old_elapsed = timed(old_face.detect, pixels, timestamp_ms)
                    assert bool(observed.value) == (expected is not None)
                    if expected is not None:
                        faces_seen += 1
                        (new_face,) = observed.value
                        compare("face_px", new_face.points_px, expected.points, 1e-3)
                        if expected.rotation is not None:
                            compare("face_rotation", rotation_only(new_face.transformation), expected.rotation, 1e-5)
                else:
                    expected, old_elapsed = timed(old_hand.detect, pixels, timestamp_ms)
                    assert len(observed.value) == len(expected)
                    hands_seen += len(expected)
                    for new_item, old_item in zip(observed.value, expected):
                        compare("hand_px", new_item.points_px, old_item, 1e-3)
                if index:
                    current[name].append(elapsed)
                    baseline[name].append(old_elapsed)
    assert min(phones_seen, faces_seen, hands_seen) > 0
    for adapter in adapters.values():
        assert adapter.detect(frame).validity is Validity.FAILED
    print(json.dumps({
        "observations": {"phone": phones_seen, "face": faces_seen, "hand": hands_seen},
        "max_deltas": max_deltas,
        "load_ms": {"phone": phone_load, "face": face_load, "hand": hand_load},
        "adapter_ms_p50_p95": {name: list(map(float, np.percentile(values, [50, 95]))) for name, values in current.items()},
        "poc_ms_p50_p95": {name: list(map(float, np.percentile(values, [50, 95]))) for name, values in baseline.items()},
        "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "samples_per_detector": 12,
    }), flush=True)


if __name__ == "__main__":
    main()
