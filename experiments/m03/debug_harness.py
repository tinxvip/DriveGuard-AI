"""Local preview of the new AI Core with the approved M02 camera owner."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import monotonic

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/m02"))
from camera import Camera
from backend.app.ai.pipeline import AIPipeline, DebugResult
from backend.app.ai.types import FrameInput, HeadPose


def pose_text(pose: HeadPose | None) -> str:
    return "n/a" if pose is None else f"Y {pose.yaw:.2f} P {pose.pitch:.2f} R {pose.roll:.2f}"


def preview(frame: np.ndarray, result: DebugResult, debug: bool, rate: str, latency: float) -> np.ndarray:
    height, width = frame.shape[:2]
    if debug:
        for phone in result.phones or ():
            b = phone.box
            p1, p2 = (round(b.x1), round(b.y1)), (round(b.x2), round(b.y2))
            cv2.rectangle(frame, p1, p2, (0, 220, 255), 2)
            cv2.putText(frame, f"phone {phone.score:.2f}", (p1[0], max(15, p1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
        for item in (*(result.faces or ()), *(result.hands or ())):
            for x, y in item.points_px[np.isfinite(item.points_px).all(axis=1)]:
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (round(x), round(y)), 1, (40, 230, 110), -1)
    panel = [
        f"Camera {width}x{height} | {latency:.1f} ms",
        *rate.split("|"),
        "C calibrate  D debug  Q quit",
    ]
    for behavior in result.public.behaviors:
        panel.append(f"{behavior.behavior.value}: {behavior.signal.value}")
        if debug:
            panel.append(behavior.reason.replace("_", " "))
    if debug:
        panel.extend(("Calibrated" if result.calibrated else "Calibration required",
                      "Raw " + pose_text(result.raw_pose), "Rel " + pose_text(result.relative_pose)))
        face = result.face_geometry
        left = f"{face.ear.left:.3f}" if face and face.ear.left is not None else "n/a"
        right = f"{face.ear.right:.3f}" if face and face.ear.right is not None else "n/a"
        panel.append(f"EAR L {left} R {right}")
        for item in result.public.behaviors[0].evidence:
            state = item.validity.value if item.validity else "missing"
            age = "n/a" if item.age_ms is None else f"{item.age_ms:.0f} ms"
            panel.append(f"{item.detector}: {state} {age}")
    split = round(width * .47)
    small = cv2.resize(frame, (width - split, round(height * (width - split) / width)), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(frame, 22)
    top = (height - small.shape[0]) // 2
    canvas[top:top + small.shape[0], split:] = small
    font = cv2.FONT_HERSHEY_SIMPLEX
    widest = max(cv2.getTextSize(line, font, 1, 1)[0][0] for line in panel)
    scale = min(.62, (split - 16) / widest, (height - 16) / (32 * len(panel)))
    step = (height - 14) // len(panel)
    for index, line in enumerate(panel, 1):
        cv2.putText(canvas, line, (8, index * step), font, scale, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=0, help="0 runs until Q")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0:
        parser.error("seconds must be finite and nonnegative")
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        core = stack.enter_context(AIPipeline())
        camera = stack.enter_context(Camera(args.camera))
        cv2.namedWindow("DriveGuard M03", cv2.WINDOW_NORMAL)
        stack.callback(cv2.destroyAllWindows)
        sequence = 0
        started = None
        times: list[float] = []
        counts: Counter[str] = Counter()
        preview_count = 0
        debug = args.debug
        while True:
            try:
                frame = camera.next(sequence)
            except RuntimeError as error:
                invalid = core.interrupt()
                cv2.imshow("DriveGuard M03", preview(np.zeros((480, 640, 3), np.uint8),
                           core.last_debug, debug, "Source unavailable", 0))
                cv2.waitKey(1)
                print(json.dumps({"error": str(error), "signals": [item.signal for item in invalid.behaviors]}),
                      file=sys.stderr)
                return 1
            if started is None:
                started = monotonic()
                height, width = frame.pixels.shape[:2]
                cv2.resizeWindow("DriveGuard M03", width, height)
                print(f"Camera {width}x{height}, {camera.active_backend}, {camera.resolution_mode}", flush=True)
            sequence = frame.sequence
            core.process(FrameInput(sequence, frame.captured, frame.pixels))
            debug_result = core.last_debug
            assert debug_result is not None
            elapsed = max(monotonic() - started, .001)
            latency = (debug_result.public.evaluated_monotonic - frame.captured) * 1000
            preview_count += 1
            counts.update(debug_result.ran)
            if args.seconds:
                times.append(latency)
            rate = f"Preview {preview_count / elapsed:.1f} FPS|" + " ".join(
                f"{name} {counts[name] / elapsed:.1f}" for name in ("phone", "face", "hand"))
            cv2.imshow("DriveGuard M03", preview(frame.pixels.copy() if debug else frame.pixels,
                       debug_result, debug, rate, latency))
            key = cv2.waitKey(1) & 0xff
            if key == ord("c"):
                print("Calibration:", "OK" if core.calibrate() else "UNKNOWN", flush=True)
            if key == ord("d"):
                debug = not debug
            if key in (ord("q"), 27) or (args.seconds and elapsed >= args.seconds):
                break
        if times:
            elapsed = monotonic() - started
            print(json.dumps({"resolution": [width, height], "seconds": elapsed,
                              "preview_fps": preview_count / elapsed,
                              "inference_fps": {name: count / elapsed for name, count in counts.items()},
                              "processing_p95_ms": float(np.percentile(times, 95))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
