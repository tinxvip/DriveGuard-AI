"""Tests for contracts and adapters without a camera or loaded model."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from backend.app.ai.config import AIConfig, ROOT
from backend.app.ai.detectors.face_detector import FaceDetector
from backend.app.ai.detectors.hand_detector import HandDetector
from backend.app.ai.detectors.phone_detector import PhoneDetector, decode, preprocess
from backend.app.ai.types import Behavior, BehaviorResult, DetectorMetadata, FrameInput, Observation, Signal, Validity


FRAME = FrameInput(7, 1.5, np.zeros((240, 320, 3), dtype=np.uint8))


class ConfigContractsTest(unittest.TestCase):
    def test_defaults_and_paths(self):
        config = AIConfig()
        self.assertEqual((config.input_size, config.phone_class, config.confidence, config.nms_iou), (480, 67, .25, .45))
        self.assertEqual((config.ort_threads, config.yolo_stride, config.hand_stride), (2, 3, 1))
        self.assertEqual((config.ear_threshold, config.yaw_threshold, config.pitch_threshold), (.2, 25, 20))
        self.assertEqual((config.phone_ttl, config.face_ttl, config.hand_ttl), (.35, .25, .25))
        with patch("pathlib.Path.is_file", return_value=True):
            self.assertEqual(config.model_path("phone"), ROOT / config.phone_model)

    def test_invalid_config(self):
        for kwargs in ({"input_size": 640}, {"confidence": 1}, {"nms_iou": 0},
                       {"phone_ttl": float("nan")}, {"hand_stride": 0}, {"ort_threads": 1.5},
                       {"phone_class": 1}, {"phone_model": Path("x.pt")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AIConfig(**kwargs)

    def test_missing_model_and_bad_hash(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "phone.onnx"
            config = AIConfig(phone_model=model)
            with self.assertRaises(FileNotFoundError):
                config.model_path("phone")
            model.write_bytes(b"not the approved model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                config.verify_assets()

    def test_frame_variants_and_public_fields(self):
        FRAME.validate()
        for frame in (replace(FRAME, pixels_bgr=np.zeros((2, 2))), replace(FRAME, sequence=-1),
                      replace(FRAME, captured_monotonic=float("inf"))):
            with self.assertRaises(ValueError):
                frame.validate()
        result = asdict(BehaviorResult(Behavior.PHONE_USAGE, Signal.UNKNOWN, "missing hand"))
        self.assertEqual(result, {"behavior": "B01", "signal": "UNKNOWN", "reason": "missing hand", "metrics": None,
                                  "evaluated_monotonic": None, "evidence": ()})
        valid_empty = Observation(DetectorMetadata(1, 2.0), Validity.VALID, ())
        self.assertEqual(valid_empty.value, ())
        self.assertEqual(valid_empty.validity_at(2.25, .25), Validity.VALID)
        self.assertEqual(valid_empty.validity_at(2.251, .25), Validity.STALE)
        failed = Observation(valid_empty.metadata, Validity.FAILED)
        self.assertIsNone(failed.value)
        self.assertEqual(failed.validity_at(3, .25), Validity.FAILED)


class DetectorTest(unittest.TestCase):
    def make_models(self, directory: str) -> AIConfig:
        root = Path(directory)
        config = AIConfig(phone_model=root / "phone.onnx", face_model=root / "face.task", hand_model=root / "hand.task")
        for path in (config.phone_model, config.face_model, config.hand_model):
            path.touch()
        return config

    def fake_session(self):
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="images", shape=[1, 3, 480, 480], type="tensor(float)")]
        session.get_outputs.return_value = [SimpleNamespace(name="output0", shape=[1, 84, 4725], type="tensor(float)")]
        names = dict(enumerate(map(str, range(80))))
        names[67] = "cell phone"
        session.get_modelmeta.return_value = SimpleNamespace(custom_metadata_map={"task": "detect", "names": str(names)})
        session.get_providers.return_value = ["CPUExecutionProvider"]
        session.run.return_value = [np.zeros((1, 84, 4725), dtype=np.float32)]
        return session

    def test_inverse_letterbox_and_class(self):
        _, mapping = preprocess(FRAME.pixels_bgr, 480)
        raw = np.zeros((1, 84, 3), dtype=np.float32)
        raw[0, :4] = np.array([[150, 150, 152], [135, 135, 135], [150, 150, 150], [90, 90, 90]])
        raw[0, 4 + 67] = (.95, .9, .8)
        raw[0, 4 + 5, 0] = .99
        (detection,) = decode(raw, mapping, 80, 67)
        self.assertEqual(detection.class_id, 67)
        self.assertEqual((detection.box.x1, detection.box.y1, detection.box.x2, detection.box.y2), (50, 20, 150, 80))

    def test_phone_empty_failed_invalid_and_close(self):
        with TemporaryDirectory() as directory:
            config = self.make_models(directory)
            session = self.fake_session()
            with PhoneDetector(config, session_factory=lambda _: session) as detector:
                result = detector.detect(FRAME)
                self.assertEqual((result.validity, result.value, result.metadata.sequence), (Validity.VALID, (), 7))
                invalid = replace(FRAME, pixels_bgr=FRAME.pixels_bgr.astype(float))
                self.assertEqual(detector.detect(invalid).validity, Validity.INVALID)
                session.run.side_effect = RuntimeError("failed")
                self.assertEqual(detector.detect(FRAME).validity, Validity.FAILED)
            detector.close()
            session.close.assert_called_once()
            self.assertEqual(detector.detect(FRAME).validity, Validity.FAILED)

    def test_bad_model_metadata_releases_session(self):
        with TemporaryDirectory() as directory:
            session = self.fake_session()
            session.get_outputs.return_value[0].shape = [1, 84, 2100]
            with self.assertRaises(ValueError):
                PhoneDetector(self.make_models(directory), session_factory=lambda _: session)
            session.close.assert_called_once()

    def test_tasks_clock_empty_failure_and_close(self):
        with TemporaryDirectory() as directory:
            config = self.make_models(directory)
            for detector_type in (FaceDetector, HandDetector):
                task = Mock()
                task.detect_for_video.return_value = SimpleNamespace(face_landmarks=[], hand_landmarks=[])
                with detector_type(config, task_factory=lambda _: task) as detector:
                    first = detector.detect(FRAME)
                    second = detector.detect(replace(FRAME, sequence=8, captured_monotonic=1.5001))
                    self.assertEqual(first.value, ())
                    self.assertEqual((first.metadata.timestamp_ms, second.metadata.timestamp_ms), (1500, 1501))
                    self.assertEqual(second.metadata.captured_monotonic, 1.5001)
                    self.assertEqual(detector.detect(replace(FRAME, sequence=-1)).validity, Validity.INVALID)
                    task.detect_for_video.side_effect = RuntimeError("failed")
                    self.assertEqual(detector.detect(FRAME).validity, Validity.FAILED)
                detector.close()
                task.close.assert_called_once()
                self.assertEqual(detector.detect(FRAME).validity, Validity.FAILED)

    def test_face_pixels_and_transform(self):
        with TemporaryDirectory() as directory:
            task = Mock()
            matrix = np.eye(4)
            task.detect.return_value = SimpleNamespace(
                face_landmarks=[[SimpleNamespace(x=.25, y=.5)] * 478],
                facial_transformation_matrixes=[matrix],
            )
            with FaceDetector(self.make_models(directory), video=False, task_factory=lambda _: task) as detector:
                (face,) = detector.detect(FRAME).value
                self.assertEqual(face.points_px.shape, (478, 2))
                np.testing.assert_array_equal(face.points_px[0], [80, 120])
                np.testing.assert_array_equal(face.transformation, matrix)
                self.assertIsNot(face.transformation, matrix)

    def test_hand_pixel_conversion_partial_and_handedness(self):
        with TemporaryDirectory() as directory:
            task = Mock()
            points = [SimpleNamespace(x=.25, y=.5)] * 20 + [SimpleNamespace(x=1.2, y=.2)]
            task.detect.return_value = SimpleNamespace(
                hand_landmarks=[points], handedness=[[SimpleNamespace(category_name="Right", score=.9)]],
            )
            with HandDetector(self.make_models(directory), video=False, task_factory=lambda _: task) as detector:
                (hand,) = detector.detect(FRAME).value
                np.testing.assert_array_equal(hand.points_px[0], [80, 120])
                self.assertTrue(np.isnan(hand.points_px[-1]).all())
                self.assertEqual((hand.handedness, hand.handedness_score), ("Right", .9))
