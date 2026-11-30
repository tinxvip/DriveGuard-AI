"""Local preview of the new AI Core with the approved M02 camera owner."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import resource
import sys
from time import monotonic, perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/m02"))
from camera import Camera
from backend.app.ai.pipeline import AIPipeline, DebugResult
from backend.app.ai.types import FrameInput, HeadPose
from experiments.m03.b01_diagnostics import B01Comparison, B01Diagnostics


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


class MeasuredPipeline(AIPipeline):
    """Time adapter calls during a benchmark without changing their results."""

    def __init__(self) -> None:
        super().__init__()
        self.detector_ms: list[float] = []

    def _detect(self, detector, frame):
        start = perf_counter()
        result = super()._detect(detector, frame)
        self.detector_ms.append((perf_counter() - start) * 1000)
        return result


def controls(key: int, core: AIPipeline, debug: bool) -> tuple[bool, bool]:
    if key == ord("c"):
        print("Calibration:", "OK" if core.calibrate() else "UNKNOWN", flush=True)
    return (not debug if key == ord("d") else debug), key in (ord("q"), 27)


def percentiles(samples: list[float]) -> dict[str, float] | None:
    return {name: float(np.percentile(samples, q)) for name, q in (("p50", 50), ("p95", 95))} if samples else None


def cpu_seconds(usage: resource.struct_rusage) -> float:
    return usage.ru_utime + usage.ru_stime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=0, help="0 runs until Q")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--warmup", type=float, default=0, help="exclude initial seconds from timed measurements")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--diagnose-b01", action="store_true", help="emit local B01 diagnostics; R starts a new trial")
    modes.add_argument("--compare-b01", action="store_true", help="compare B01 for six labeled trials; R starts/ends a trial")
    args = parser.parse_args()
    if any(not np.isfinite(value) or value < 0 for value in (args.seconds, args.warmup)):
        parser.error("durations must be finite and nonnegative")
    if args.compare_b01 and (args.seconds or args.warmup):
        parser.error("--compare-b01 uses manual trial durations")
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        core = stack.enter_context(MeasuredPipeline() if args.seconds else AIPipeline())
        max_gap = min(core.config.phone_ttl, core.config.face_ttl, core.config.hand_ttl)
        diagnostics = B01Diagnostics(max_gap) if args.diagnose_b01 else None
        if diagnostics is not None:
            stack.callback(diagnostics.finish)
        camera_start = monotonic()
        camera = stack.enter_context(Camera(args.camera))
        cv2.namedWindow("DriveGuard M03", cv2.WINDOW_NORMAL)
        stack.callback(cv2.destroyAllWindows)
        comparison = B01Comparison(max_gap, monotonic()) if args.compare_b01 else None
        if comparison is not None:
            comparison.ready()
            stack.callback(lambda: comparison.finish(monotonic(), "session_closed"))
        sequence = 0
        started = None
        times: list[float] = []
        counts: Counter[str] = Counter()
        preview_count = 0
        measured_start = None
        measured_cpu = None
        measured_counts: Counter[str] = Counter()
        measured_previous = None
        windows = {name: [] for name in ("phone", "face", "hand")}
        ages = {name: [] for name in windows}
        skipped = 0
        resolutions = set()
        completed = False
        debug = args.debug
        while True:
            try:
                frame = camera.next(sequence)
            except RuntimeError as error:
                invalid = core.interrupt()
                if diagnostics is not None and core.last_debug is not None:
                    diagnostics.observe(core.last_debug, (640, 480))
                if comparison is not None and core.last_debug is not None:
                    comparison.observe(core.last_debug, (640, 480))
                    comparison.finish(monotonic(), "source_interrupted")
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
                print(json.dumps({"camera_probe": {"resolution": [width, height], "backend": camera.active_backend,
                    "resolution_mode": camera.resolution_mode, "startup_errors": camera.startup_errors,
                    "first_frame_ms": (frame.captured - camera_start) * 1000}}), flush=True)
            previous_sequence = sequence
            sequence = frame.sequence
            frame_started = monotonic()
            if args.seconds and measured_start is None and frame_started - started >= args.warmup:
                measured_start = frame_started
                measured_cpu = cpu_seconds(resource.getrusage(resource.RUSAGE_SELF))
            if isinstance(core, MeasuredPipeline):
                core.detector_ms.clear()
            core.process(FrameInput(sequence, frame.captured, frame.pixels))
            debug_result = core.last_debug
            assert debug_result is not None
            if diagnostics is not None:
                diagnostics.observe(debug_result, tuple(frame.pixels.shape[1::-1]))
            if comparison is not None:
                comparison.observe(debug_result, tuple(frame.pixels.shape[1::-1]))
            elapsed = max(monotonic() - started, .001)
            latency = (debug_result.public.evaluated_monotonic - frame.captured) * 1000
            preview_count += 1
            counts.update(debug_result.ran)
            rate = f"Preview {preview_count / elapsed:.1f} FPS|" + " ".join(
                f"{name} {counts[name] / elapsed:.1f}" for name in ("phone", "face", "hand"))
            cv2.imshow("DriveGuard M03", preview(frame.pixels.copy() if debug else frame.pixels,
                       debug_result, debug, rate, latency))
            key = cv2.waitKey(1) & 0xff
            if diagnostics is not None and key == ord("r"):
                diagnostics.next_trial()
            if comparison is not None and key == ord("r"):
                comparison.toggle(monotonic())
            debug, quit_requested = controls(key, core, debug)
            if comparison is not None and quit_requested:
                comparison.finish(monotonic(), "quit")
            ended = monotonic()
            if measured_start is not None:
                times.append(latency)
                measured_counts.update(debug_result.ran)
                resolutions.add(tuple(frame.pixels.shape[1::-1]))
                if measured_previous is not None:
                    skipped += sequence - previous_sequence - 1
                measured_previous = sequence
                for name, value in zip(debug_result.ran, core.detector_ms):
                    windows[name].append(value)
                for item in debug_result.public.behaviors[0].evidence:
                    if item.age_ms is not None:
                        ages[item.detector].append(item.age_ms)
                completed = ended - measured_start >= args.seconds
            if quit_requested or completed:
                break
        if args.seconds:
            if not times or measured_start is None or measured_cpu is None:
                return 2
            elapsed = ended - measured_start
            usage = resource.getrusage(resource.RUSAGE_SELF)
            print(json.dumps({"resolution": sorted(resolutions), "seconds": elapsed,
                              "warmup_seconds": measured_start - started,
                              "debug_requested": args.debug, "completed": completed,
                              "camera_capture_fps_estimate": (len(times) + skipped) / elapsed,
                              "processing_fps": len(times) / elapsed, "preview_fps": len(times) / elapsed,
                              "inference_fps": {name: measured_counts[name] / elapsed for name in windows},
                              "processing_ms": percentiles(times),
                              "inference_ms": {name: percentiles(samples) for name, samples in windows.items()},
                              "observation_age_ms": {name: percentiles(samples) for name, samples in ages.items()},
                              "skipped_frames": skipped,
                              "process_cpu_percent_one_core": 100 * (cpu_seconds(usage) - measured_cpu) / elapsed,
                              "peak_rss_bytes_macos": usage.ru_maxrss}), flush=True)
            if not completed:
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
