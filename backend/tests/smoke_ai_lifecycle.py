"""Exercise actual model reset, timing, and cleanup on public fixtures."""
from dataclasses import asdict
import json
import resource

import cv2
import numpy as np

from backend.app.ai.config import AIConfig, ROOT
from backend.app.ai.pipeline import AIPipeline
from backend.app.ai.types import FrameInput, Signal, Validity


def main() -> None:
    config = AIConfig()
    config.verify_assets()
    fixture = ROOT / ".m02/fixtures/portrait.jpg"
    image = cv2.imread(str(fixture))
    if image is None:
        raise FileNotFoundError(fixture)
    clock = [10.1]
    core = AIPipeline(config, clock=lambda: clock[0])
    verified = []
    with core:
        for width, height in ((640, 480), (1280, 720), (640, 480)):
            gain = min(width / image.shape[1], height / image.shape[0])
            resized = cv2.resize(image, (round(image.shape[1] * gain), round(image.shape[0] * gain)))
            pixels = np.full((height, width, 3), 114, dtype=np.uint8)
            left, top = (width - resized.shape[1]) // 2, (height - resized.shape[0]) // 2
            pixels[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
            timestamps = []
            for index, capture in enumerate((10.0, 10.0001), 1):
                result = core.process(FrameInput(index, capture, pixels))
                json.dumps(asdict(result), allow_nan=False)
                face, hand = core.faces, core.hands
                assert face is not None and face.validity is Validity.VALID and face.value, (width, height, index, face)
                assert hand is not None and hand.validity is Validity.VALID
                stamps = (face.metadata.timestamp_ms, hand.metadata.timestamp_ms)
                assert stamps == (9999 + index,) * 2, stamps
                timestamps.append(stamps)
            assert core.calibrate()
            core.reset_calibration()
            assert not core.calibration.calibrated
            assert core.calibrate()
            result = core.interrupt()
            assert not core.calibration.calibrated and core.phones is None and core.faces is None and core.hands is None
            assert all(item.signal is Signal.UNKNOWN for item in result.behaviors)
            verified.append({"resolution": [width, height], "video_timestamps_ms": timestamps})
    core.close()
    try:
        core.process(FrameInput(1, 10., pixels))
    except RuntimeError as error:
        assert str(error) == "pipeline_closed"
    else:
        raise AssertionError("Closed core unexpectedly accepted a frame")
    print(json.dumps({"cycles": verified, "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))


if __name__ == "__main__":
    main()
