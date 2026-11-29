"""Run integrated webcam preview, public-fixture checks, or benchmark."""
import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict
from itertools import cycle
import json
from pathlib import Path
import sys
from time import monotonic

import cv2
import numpy as np

from camera import BACKENDS, Camera, Frame
from landmarks import angles
from pipeline import DETECTORS, YOLO_CONFIDENCE, YOLO_SIZE, Pipeline, signals
from prepare import FIXTURES, WEIGHTS


def percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": round(float(p50) * 1000, 3), "p95": round(float(p95) * 1000, 3)}


class RunMetrics:
    def __init__(self) -> None:
        self.processing: list[float] = []
        self.detectors = {name: [] for name in DETECTORS}
        self.freshness = {name: [] for name in DETECTORS}
        self.capture_count = 0
        self.preview_count = 0
        self.last_sequence: int | None = None

    def record(self, frame: Frame, done: float, pipeline: Pipeline, timings: dict[str, float], preview: bool) -> None:
        self.processing.append(done - frame.captured)
        previous = frame.sequence - 1 if self.last_sequence is None else self.last_sequence
        self.capture_count += frame.sequence - previous
        self.last_sequence = frame.sequence
        self.preview_count += int(preview)
        for name, elapsed in timings.items():
            self.detectors[name].append(elapsed)
        for name, observation in zip(DETECTORS, (pipeline.phones, pipeline.faces, pipeline.hands)):
            if observation is not None:
                self.freshness[name].append(done - observation.captured)

    def summary(self, elapsed: float, webcam: bool) -> dict:
        processed = len(self.processing)
        return {
            "seconds": round(elapsed, 3),
            "processed": processed,
            "camera_fps": round(self.capture_count / elapsed, 2) if webcam else None,
            "preview_fps": round(self.preview_count / elapsed, 2) if self.preview_count else None,
            "pipeline_fps": round(processed / elapsed, 2),
            "detectors": {
                name: {
                    "frames": len(values), "fps": round(len(values) / elapsed, 2) if values else None,
                    "latency_ms": percentiles(values), "result_age_ms": percentiles(self.freshness[name]),
                } for name, values in self.detectors.items()
            },
            "processing_ms": percentiles(self.processing),
            "capture_drop_rate": round(1 - processed / self.capture_count, 4) if webcam and self.capture_count else None,
        }


def load_fixture(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Fixture could not be read: {path}")
    height, width = image.shape[:2]
    gain = min(640 / width, 480 / height)
    resized = cv2.resize(image, (round(width * gain), round(height * gain)))
    dy, dx = 480 - resized.shape[0], 640 - resized.shape[1]
    return cv2.copyMakeBorder(resized, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def check_fixtures(threads: int) -> None:
    with ExitStack() as resources:
        pipeline = Pipeline(resources, WEIGHTS, DETECTORS, 1, threads, video=False)
        expected = {"portrait.jpg": "face", "thumb_up.jpg": "hand", "phone-positive.jpg": "yolo"}
        for name, detector in expected.items():
            frame = load_fixture(FIXTURES / name)
            pipeline.process(frame, monotonic())
            pipeline.render(frame.copy(), pipeline.evaluate(monotonic()), "Fixture", debug=True)
            assert pipeline.phones is not None and pipeline.faces is not None and pipeline.hands is not None
            phones, face, hands = pipeline.phones.value, pipeline.faces.value, pipeline.hands.value
            pose = angles(face.rotation) if face is not None and face.rotation is not None else None
            if detector == "face":
                assert face and face.left_ear is not None and face.right_ear is not None and pose
                assert pipeline.calibrate(pipeline.faces.captured)
                assert np.allclose(angles(face.rotation, pipeline.baseline), (0, 0, 0), atol=1e-4)
            if detector == "hand":
                assert hands and all(hand.shape == (21, 2) for hand in hands)
            if detector == "yolo":
                assert phones
            print(json.dumps({
                "fixture": name, "phones": len(phones), "hands": len(hands),
                "face_landmarks": len(face.points) if face else 0,
                "ear": [face.left_ear, face.right_ear] if face else None, "pose_deg": pose,
                "signals": asdict(signals(phones, face, hands, pose)),
            }), flush=True)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        stamp = monotonic()
        pipeline.process(blank, stamp)
        phones, face, hands = pipeline.observations(stamp + 1)
        assert all(value is None for value in (phones, face, hands))
        state = signals(phones, face, hands, None)
        assert (state.phone_usage, state.phone_call, state.looking_away, state.eye_closed) == (None,) * 4
        assert pipeline.faces.value is None
        assert pipeline.hands.value == []
        print("PASS no face/hand on blank frame and all stale observations become UNKNOWN", flush=True)

    with ExitStack() as resources:
        pipeline = Pipeline(resources, WEIGHTS, DETECTORS, 3, threads, video=True)
        frame = load_fixture(FIXTURES / "phone-positive.jpg")
        start = monotonic()
        for index in range(3):
            stamp = start + index * 0.033
            pipeline.process(frame, stamp)
        assert pipeline.calibrate(stamp)
        result = pipeline.evaluate(stamp)
        assert result.phones and result.face and result.hands and result.pose is not None
        assert result.state.phone_call is True and result.state.phone_usage is False
        print("PASS VIDEO mode on three public fixture frames, calibration and B02 precedence", flush=True)


def run(args: argparse.Namespace) -> None:
    enabled = DETECTORS if args.mode == "all" else (args.mode,)
    yolo_stride = args.yolo_stride if args.mode == "all" else 1
    hand_stride = args.hand_stride if args.mode == "all" else 1
    webcam = not args.offline
    with ExitStack() as resources:
        pipeline = Pipeline(
            resources, WEIGHTS, enabled, yolo_stride, args.threads, video=webcam, hand_stride=hand_stride,
            size=args.yolo_size, confidence=args.confidence,
        )
        if webcam:
            camera = resources.enter_context(Camera(args.camera, args.backend))
            first = camera.next(0)
            resolution = first.pixels.shape[1::-1]
            print(f"Webcam requested 640x480, received {resolution[0]}x{resolution[1]} ({camera.active_backend}, {camera.resolution_mode})", flush=True)
        else:
            fixtures = ["phone-positive.jpg", "portrait.jpg", "thumb_up.jpg", "bus.jpg"]
            images = cycle(load_fixture(FIXTURES / path) for path in fixtures)
            resolution = (640, 480)
        if not args.headless:
            cv2.namedWindow("DriveGuard M02")
            resources.callback(cv2.destroyAllWindows)
        print(json.dumps({
            "mode": args.mode, "source": "webcam" if webcam else "public fixture loop, IMAGE mode",
            "resolution": resolution, "threads": args.threads, "opencv_threads": cv2.getNumThreads(),
            "yolo_stride": yolo_stride, "hand_stride": hand_stride,
            "warmup": args.warmup, "duration": args.seconds,
            "headless": args.headless, "debug": args.debug,
            "yolo_size": args.yolo_size, "confidence": args.confidence,
        }), flush=True)
        window = deque(maxlen=45)
        detector_events = {name: deque(maxlen=45) for name in DETECTORS}
        metrics = RunMetrics()
        start = monotonic()
        measure_start = start + args.warmup
        sequence = 0
        debug = args.debug
        while True:
            if webcam:
                frame = camera.next(sequence)
            else:
                frame = Frame(sequence + 1, monotonic(), next(images))
            sequence = frame.sequence
            timings = pipeline.process(frame.pixels, frame.captured)
            result = pipeline.evaluate(monotonic())
            done = monotonic()
            window.append(done)
            for name in timings:
                detector_events[name].append(done)

            def rolling(samples: deque) -> float:
                return (len(samples) - 1) / (done - samples[0]) if len(samples) > 1 else 0.0

            if not args.headless:
                label = f"Preview {rolling(window):.1f} | " + "  ".join(
                    f"{name} {rolling(events):.1f}" for name, events in detector_events.items()
                )
                visual = frame.pixels.copy()
                pipeline.render(visual, result, label, debug)
                cv2.imshow("DriveGuard M02", visual)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("d"):
                    debug = not debug
                if key == ord("c"):
                    print("Calibration:", "OK" if pipeline.calibrate(monotonic()) else "UNKNOWN", flush=True)
                if cv2.getWindowProperty("DriveGuard M02", cv2.WND_PROP_VISIBLE) == 0:
                    break
            end = monotonic()
            if args.seconds and frame.captured >= measure_start:
                metrics.record(frame, done, pipeline, timings, not args.headless)
            if args.seconds and end - measure_start >= args.seconds:
                break
        if args.seconds and metrics.processing:
            print(json.dumps(metrics.summary(end - measure_start, webcam)), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", *DETECTORS), default="all")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=BACKENDS, default="avfoundation")
    parser.add_argument("--yolo-size", type=int, choices=(320, 480, 640), default=YOLO_SIZE)
    parser.add_argument("--confidence", type=float, default=YOLO_CONFIDENCE)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--yolo-stride", type=int, default=3)
    parser.add_argument("--hand-stride", type=int, default=1)
    parser.add_argument("--warmup", type=float, default=15)
    parser.add_argument("--seconds", type=float, default=0, help="0 runs preview until quit")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--offline", action="store_true", help="benchmark public fixtures")
    parser.add_argument("--verify-fixtures", action="store_true")
    parser.add_argument("--probe-camera", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.yolo_stride, args.hand_stride) < 1 or min(args.warmup, args.seconds) < 0:
        parser.error("threads and stride must be positive; durations must be nonnegative")
    if args.offline and not (args.headless and args.seconds > 0):
        parser.error("offline benchmark requires --headless and finite --seconds")
    if not 0 < args.confidence < 1:
        parser.error("confidence must be between 0 and 1")
    cv2.setNumThreads(1)
    try:
        if args.verify_fixtures:
            check_fixtures(args.threads)
        elif args.probe_camera:
            for attempt in range(1, 3):
                with Camera(args.camera, args.backend) as camera:
                    frame = camera.next(0)
                    print(f"Camera attempt {attempt} read {frame.pixels.shape[1]}x{frame.pixels.shape[0]}")
        else:
            run(args)
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
