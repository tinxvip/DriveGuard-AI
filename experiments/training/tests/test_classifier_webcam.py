import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING))
import classifier_webcam as webcam


def prediction(label):
    scores = {key: .8 if key == label else .1 for key in webcam.LABELS}
    return webcam.Prediction(label, scores, 1., 2., 3.)


class ClassifierWebcamTest(unittest.TestCase):
    def test_preprocess_exact_notebook_parity(self):
        notebook = json.loads((TRAINING / "notebooks/mini_pilot_training.ipynb").read_text())
        fn = next(node for cell in notebook["cells"] if cell["cell_type"] == "code"
                  for node in ast.parse("".join(cell["source"])).body
                  if isinstance(node, ast.FunctionDef) and node.name == "letterbox")
        env = dict(SIZE=224, PAD=(114, 114, 114), Image=Image)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "notebook", "exec"), env)
        rng = np.random.default_rng(6031)
        for height, width in ((480, 640), (640, 480), (333, 640), (640, 333), (224, 224)):
            frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            expected = np.asarray(env["letterbox"](Image.fromarray(frame[:, :, ::-1])))
            expected = expected.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255)
            actual = webcam.preprocess(frame)
            self.assertTrue(actual.flags.c_contiguous)
            np.testing.assert_array_equal(actual, expected)

    def test_invalid_frames(self):
        for frame in (None, np.zeros((0, 200, 3), np.uint8),
                      np.zeros((2, 2), np.uint8), np.zeros((2, 2, 4), np.uint8),
                      np.zeros((2, 2, 3), np.float32)):
            with self.subTest(frame_type=type(frame)), self.assertRaisesRegex(ValueError, "BGR"):
                webcam.preprocess(frame)

    def test_metadata_mapping_preserves_ids(self):
        self.assertEqual(webcam.ordered_classes({"2": webcam.NO_PHONE, "0": webcam.TALKING,
                                                "1": webcam.USING}),
                         (webcam.TALKING, webcam.USING, webcam.NO_PHONE))
        with self.assertRaises(ValueError):
            webcam.ordered_classes({"2": webcam.USING, "0": webcam.TALKING, "1": webcam.USING})

    def test_probability_contract_does_not_reapply_softmax(self):
        raw = np.array([[.01, .98, .01]], dtype=np.float32)
        np.testing.assert_array_equal(webcam.probabilities(raw), raw[0])
        for values in ([.1, .9], [1., 1., 1.], [-.1, .9, .2], [np.nan, .1, .9], [np.inf, 0., 0.]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                webcam.probabilities(np.array([values], dtype=np.float32))
        with self.assertRaises(ValueError):
            webcam.probabilities(raw.astype(np.float64))

    def test_diagnostic_counts_exclude_preparation_and_break_on_gap(self):
        trial = webcam.Trial(2, webcam.USING, 10.)
        for moment, label in ((9.9, webcam.TALKING), (10., webcam.USING), (10.1, webcam.USING),
                              (10.6, webcam.USING), (10.7, webcam.TALKING), (10.8, webcam.USING)):
            trial.observe(prediction(label), moment, (640, 480))
        result = trial.summary(11., "manual_end")
        self.assertEqual((result["duration_seconds"], result["evaluated_frames"]), (1., 5))
        self.assertEqual(result["prediction_counts"], {webcam.NO_PHONE: 0, webcam.USING: 4, webcam.TALKING: 1})
        self.assertEqual(result["prediction_transitions"], 2)
        self.assertAlmostEqual(result["longest_continuous_correct_seconds"], .1)
        self.assertAlmostEqual(result["mean_probability"][webcam.USING], .66)
        self.assertEqual(result["inference_ms"], {"p50": 2., "p95": 2.})
        self.assertIsNone(webcam.Trial(10, None, 10.).summary(11., "quit")["longest_continuous_correct_seconds"])

    def test_preview_quit_and_failure_release_camera(self):
        frame = SimpleNamespace(sequence=1, captured=webcam.monotonic(), pixels=np.zeros((6, 8, 3), np.uint8))
        classifier = Mock()
        classifier.predict.return_value = prediction(webcam.NO_PHONE)
        for error in (None, RuntimeError("read failed")):
            camera = Mock()
            if error:
                camera.next.side_effect = error
            else:
                camera.next.return_value = frame
            owner = Mock()
            owner.__enter__ = Mock(return_value=camera)
            owner.__exit__ = Mock(return_value=False)
            stream = io.StringIO()
            with (patch.object(webcam, "open_camera", return_value=owner),
                  patch.object(webcam, "display"), patch.object(webcam.cv2, "namedWindow"),
                  patch.object(webcam.cv2, "waitKeyEx", return_value=ord("q")),
                  patch.object(webcam.cv2, "destroyAllWindows") as cleanup, redirect_stdout(stream)):
                if error:
                    with self.assertRaisesRegex(RuntimeError, "read failed"):
                        webcam.run_preview(classifier, 0, True, 0.)
                else:
                    webcam.run_preview(classifier, 0, True, 0.)
                    summary = json.loads(stream.getvalue().splitlines()[-1])["classifier_summary"]
                    self.assertEqual(summary["resolutions_wh"], [[8, 6]])
                    self.assertEqual(summary["ended_by"], "quit")
            owner.__exit__.assert_called_once()
            cleanup.assert_called_once()
