"""Key dispatch and layout checks without a window or webcam."""
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from backend.app.ai.pipeline import AIPipeline
from experiments.m03.debug_harness import Camera, controls, preview


class HarnessTest(unittest.TestCase):
    def test_calibration_toggle_and_quit_dispatch(self):
        core = Mock()
        core.calibrate.return_value = True
        with patch("builtins.print") as log:
            self.assertEqual(controls(ord("c"), core, False), (False, False))
        core.calibrate.assert_called_once()
        log.assert_called_once_with("Calibration:", "OK", flush=True)
        self.assertEqual(controls(ord("d"), core, False), (True, False))
        self.assertEqual(controls(ord("d"), core, True), (False, False))
        self.assertEqual(controls(ord("q"), core, True), (True, True))

    def test_panel_can_render_at_both_capture_sizes(self):
        core = AIPipeline(clock=lambda: 10.)
        core.interrupt()
        debug = core.last_debug
        assert debug is not None
        for height, width in ((480, 640), (720, 1280)):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            rendered = preview(frame, debug, True, "Preview 15 FPS|phone 5 face 15 hand 15", 12.0)
            self.assertEqual(rendered.shape, frame.shape)
            self.assertGreater(rendered[:, :round(width * .47)].max(), 200)

    def test_camera_open_failure_retries_without_resolution_request(self):
        camera = Camera(0)
        with patch.object(camera, "capture_once", side_effect=[RuntimeError("no frame"), None]) as capture:
            with patch.object(camera.stop, "wait", return_value=False):
                camera.capture()
        self.assertEqual(capture.call_args_list, [
            call(configure_resolution=True), call(configure_resolution=False),
        ])
        self.assertEqual(camera.startup_errors, ["attempt 1: no frame"])
        self.assertIsNone(camera.failure)
