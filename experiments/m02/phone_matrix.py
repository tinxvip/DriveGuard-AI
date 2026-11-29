"""Compare detector settings on public fixtures, reporting image-level matches."""
import json
from time import perf_counter

import cv2
import numpy as np

from prepare import FIXTURES, WEIGHTS
from yolo_onnx import PhoneDetector, decode, preprocess


def main() -> None:
    cv2.setNumThreads(1)
    cases = {}
    for name in ("phone-positive", "phone", "bus", "portrait", "thumb_up"):
        frame = cv2.imread(str(FIXTURES / f"{name}.jpg"))
        if frame is None:
            raise ValueError(f"Missing fixture: {name}")
        cases[name] = frame
    original = cases["phone-positive"]
    h, w = original.shape[:2]
    for angle in (-35, 35, 65):
        rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.8)
        cases[f"phone-rot{angle:+}"] = cv2.warpAffine(original, rotation, (w, h), borderValue=(114,) * 3)
    covered = original.copy()
    # Cover part of the phone in COCO 1296, whose baseline bbox starts near (295,140).
    cv2.rectangle(covered, (295, 140), (340, 294), (114,) * 3, -1)
    cases["phone-partial-mask"] = covered
    for size in (320, 480, 640):
        model = "yolo11n.onnx" if size == 320 else f"yolo11n-{size}.onnx"
        detector = PhoneDetector(WEIGHTS / model, 2, size)
        for frame in cases.values():
            detector.detect(frame)
        for confidence in (0.15, 0.25, 0.35):
            elapsed = []
            hits = {name: 0 for name in cases}
            for _ in range(5):
                for name, frame in cases.items():
                    start = perf_counter()
                    tensor, mapping = preprocess(frame, size)
                    detections = decode(detector.raw(tensor), mapping, len(detector.names),
                                        detector.phone_id, confidence)
                    elapsed.append((perf_counter() - start) * 1000)
                    hits[name] = len(detections)
            p50, p95 = np.percentile(elapsed, (50, 95))
            print(json.dumps({"size": size, "confidence": confidence, "detections": hits,
                              "ms_p50": round(p50, 2), "ms_p95": round(p95, 2)}), flush=True)


if __name__ == "__main__":
    main()
