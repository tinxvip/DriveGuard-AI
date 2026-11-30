"""Standalone ONNX CPU preview. Diagnostic output contains numbers and labels only."""
import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray
import onnxruntime as ort
from PIL import Image

SIZE = 224
INPUT_SHAPE = [1, 3, SIZE, SIZE]
THREADS = (2, 1)
NO_PHONE = "no_phone_activity"
USING = "using_phone"
TALKING = "talking_on_phone"
LABELS = {NO_PHONE, USING, TALKING}
TRIALS = (NO_PHONE, USING, USING, USING, USING, TALKING, TALKING, NO_PHONE, NO_PHONE, None)
MAX_GAP_SECONDS = .25
WINDOW = "DriveGuard standalone classifier"


def preprocess(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Expected a nonempty BGR uint8 H×W×3 frame")
    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    width, height = rgb.size
    scale = SIZE / max(width, height)
    shape = max(1, round(width * scale)), max(1, round(height * scale))
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    canvas.paste(rgb.resize(shape, Image.Resampling.BILINEAR),
                 ((SIZE - shape[0]) // 2, (SIZE - shape[1]) // 2))
    return np.ascontiguousarray(np.asarray(canvas).transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)


def ordered_classes(mapping: dict) -> tuple[str, ...]:
    names = {str(key): value for key, value in mapping.items()}
    if set(names) != {"0", "1", "2"} or set(names.values()) != LABELS:
        raise ValueError("Unexpected classifier class mapping")
    return tuple(names[str(index)] for index in range(3))


def probabilities(output: NDArray[np.float32]) -> NDArray[np.float32]:
    if (output.shape != (1, 3) or output.dtype != np.float32 or not np.isfinite(output).all()
            or (output < 0).any() or (output > 1).any() or abs(float(output.sum()) - 1.) > 1e-6):
        raise ValueError("Invalid FP32 probability output")
    return output[0]


@dataclass(frozen=True)
class Prediction:
    label: str
    scores: dict[str, float]
    preprocess_ms: float
    inference_ms: float
    total_ms: float


class Classifier:
    def __init__(self, artifacts: Path) -> None:
        metadata = json.loads((artifacts / "model_metadata.json").read_text())
        contract = {
            "input_shape": INPUT_SHAPE, "color_format": "RGB", "layout": "NCHW",
            "resize": "Pillow bilinear, aspect-preserving; round resized dimensions",
            "padding": "centered; extra pixel bottom/right; fill RGB 114,114,114",
            "normalization": "float32, divide uint8 by 255, no mean/std",
            "onnx_output": "one row of softmax probabilities in class ID order",
        }
        if any(metadata.get(key) != value for key, value in contract.items()):
            raise ValueError("Artifact preprocessing or probability contract differs")
        self.labels = ordered_classes(metadata["classes"])
        if self.labels != ordered_classes(json.loads((artifacts / "class_mapping.json").read_text())):
            raise ValueError("Class mapping differs from artifact metadata")
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = THREADS
        self.session = ort.InferenceSession(str(artifacts / "best.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        source, = self.session.get_inputs()
        output, = self.session.get_outputs()
        graph = self.session.get_modelmeta().custom_metadata_map
        if (source.name != metadata["onnx_input"] or source.shape != INPUT_SHAPE
                or source.type != "tensor(float)" or output.shape != [1, 3]
                or output.type != "tensor(float)" or graph.get("task") != "classify"
                or self.labels != ordered_classes(ast.literal_eval(graph["names"]))):
            raise ValueError("ONNX signature or class mapping differs from artifact metadata")
        self.input_name, self.output_name = source.name, output.name

    def predict(self, frame: NDArray[np.uint8]) -> Prediction:
        start = perf_counter()
        tensor = preprocess(frame)
        prepared = perf_counter()
        output, = self.session.run([self.output_name], {self.input_name: tensor})
        inferred = perf_counter()
        scores = probabilities(output)
        label = self.labels[int(np.argmax(scores))]
        values = dict(zip(self.labels, map(float, scores)))
        return Prediction(label, values, 1000 * (prepared - start), 1000 * (inferred - prepared),
                          1000 * (perf_counter() - start))


def latency(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


@dataclass
class Measurements:
    preprocess: list[float] = field(default_factory=list)
    inference: list[float] = field(default_factory=list)
    total: list[float] = field(default_factory=list)
    resolutions: set[tuple[int, int]] = field(default_factory=set)

    def observe(self, result: Prediction, resolution: tuple[int, int]) -> None:
        self.preprocess.append(result.preprocess_ms)
        self.inference.append(result.inference_ms)
        self.total.append(result.total_ms)
        self.resolutions.add(resolution)

    def summary(self, duration: float) -> dict:
        return {"duration_seconds": duration, "evaluated_frames": len(self.total),
                "processing_fps": len(self.total) / duration if duration > 0 else None,
                "preprocess_ms": latency(self.preprocess), "inference_ms": latency(self.inference),
                "total_ai_ms": latency(self.total), "resolutions_wh": sorted(self.resolutions)}


@dataclass
class Trial:
    index: int
    expected: str | None
    started: float
    timing: Measurements = field(default_factory=Measurements)
    counts: Counter = field(default_factory=Counter)
    totals: Counter = field(default_factory=Counter)
    transitions: int = 0
    longest: float = 0.
    previous: str | None = None
    last_capture: float | None = None
    correct_start: float | None = None

    def observe(self, result: Prediction, captured: float, resolution: tuple[int, int]) -> None:
        if captured < self.started:
            return
        self.timing.observe(result, resolution)
        self.counts[result.label] += 1
        self.totals.update(result.scores)
        if self.previous is not None and result.label != self.previous:
            self.transitions += 1
        if result.label == self.expected:
            contiguous = self.last_capture is not None and 0 <= captured - self.last_capture <= MAX_GAP_SECONDS
            if self.correct_start is None or not contiguous:
                self.correct_start = captured
            self.longest = max(self.longest, captured - self.correct_start)
        else:
            self.correct_start = None
        self.previous, self.last_capture = result.label, captured

    def summary(self, now: float, ended_by: str) -> dict:
        samples = len(self.timing.total)
        return {"trial": f"TC{self.index:02}", "expected": self.expected, "ended_by": ended_by,
                **self.timing.summary(now - self.started),
                "prediction_counts": {key: self.counts[key] for key in sorted(LABELS)},
                "mean_probability": {key: self.totals[key] / samples if samples else None
                                     for key in sorted(LABELS)},
                "prediction_transitions": self.transitions,
                "longest_continuous_correct_seconds": self.longest if self.expected else None}


def emit(event: str, payload: dict) -> None:
    print(json.dumps({event: payload}, allow_nan=False), flush=True)


def open_camera(index: int):
    # The M02 Camera owns capture and retries initial open/read. It does not use MediaPipe.
    directory = Path(__file__).resolve().parents[1] / "m02"
    sys.path.insert(0, str(directory))
    try:
        from camera import Camera
    finally:
        sys.path.remove(str(directory))
    return Camera(index)


def display(frame: NDArray[np.uint8], result: Prediction, status: str,
            capture_fps: float | None, process_fps: float | None, preview_fps: float | None) -> None:
    def fps(value: float | None) -> str:
        return f"{value:.1f}" if value is not None else "--"

    lines = [
        f"Raw: {result.label}  {result.scores[result.label]:.1%}",
        "  ".join(f"{label}: {score:.1%}" for label, score in result.scores.items()),
        f"Camera est. {fps(capture_fps)} | processing {fps(process_fps)} | preview {fps(preview_fps)} FPS",
        f"Preprocess {result.preprocess_ms:.2f} | ONNX {result.inference_ms:.2f} | AI total {result.total_ms:.2f} ms",
        status,
    ]
    pixels = frame.copy()
    if pixels.shape[1] < 640:
        pixels = cv2.resize(pixels, (640, round(pixels.shape[0] * 640 / pixels.shape[1])))
    header = np.zeros((24 * len(lines) + 8, pixels.shape[1], 3), dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(header, line, (8, 20 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, .39, (245,) * 3, 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, np.vstack((header, pixels)))


def run_preview(classifier: Classifier, camera_index: int, diagnostic: bool, warmup: float) -> None:
    measurements = Measurements()
    trial = None
    trial_index = 0
    sequence = preview_count = 0
    first_capture = benchmark_start = None
    capture_origin = None
    last_capture_fps = preview_fps = None
    ended_by = "interrupted"
    finished = None
    emit("classifier_setup", {"ort_version": ort.__version__, "provider": "CPUExecutionProvider",
                              "ort_intra_threads": THREADS[0], "ort_inter_threads": THREADS[1],
                              "warmup_seconds": warmup})
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        with open_camera(camera_index) as camera:
            while True:
                frame = camera.next(sequence)
                sequence = frame.sequence
                if first_capture is None:
                    first_capture = frame.captured
                if benchmark_start is None and frame.captured - first_capture >= warmup:
                    benchmark_start = monotonic()
                    capture_origin = (sequence, frame.captured)
                result = classifier.predict(frame.pixels)
                resolution = frame.pixels.shape[1::-1]
                process_fps = None
                if benchmark_start is not None:
                    measurements.observe(result, resolution)
                    span = monotonic() - benchmark_start
                    process_fps = len(measurements.total) / span if span > 0 else None
                    assert capture_origin is not None
                    span = frame.captured - capture_origin[1]
                    if span > 0:
                        last_capture_fps = (sequence - capture_origin[0]) / span
                if trial is not None:
                    trial.observe(result, frame.captured, resolution)
                status = "Q quit"
                if benchmark_start is None:
                    status = "Warm-up | Q quit"
                elif diagnostic and trial_index < len(TRIALS):
                    expected = TRIALS[trial_index] or "transition / unscored"
                    action = "R end" if trial else "R start"
                    status = f"TC{trial_index + 1:02} {expected} | {action} | Q quit"
                display(frame.pixels, result, status, last_capture_fps, process_fps, preview_fps)
                key = cv2.waitKeyEx(1)
                now = monotonic()
                if benchmark_start is not None:
                    preview_count += 1
                    span = now - benchmark_start
                    preview_fps = preview_count / span if span > 0 else None
                if key in (ord("q"), ord("Q"), 27):
                    ended_by = "quit"
                    finished = now
                    break
                if (key in (ord("r"), ord("R")) and benchmark_start is not None
                        and diagnostic and trial_index < len(TRIALS)):
                    if trial is None:
                        trial = Trial(trial_index + 1, TRIALS[trial_index], now)
                        emit("trial_start", {"trial": f"TC{trial.index:02}", "expected": trial.expected})
                    else:
                        emit("trial_summary", trial.summary(now, "manual_end"))
                        trial = None
                        trial_index += 1
    finally:
        now = finished if finished is not None else monotonic()
        if trial is not None:
            emit("trial_summary", trial.summary(now, ended_by))
        if benchmark_start is not None:
            duration = now - benchmark_start
            emit("classifier_summary", {**measurements.summary(duration), "ended_by": ended_by,
                                         "preview_fps": preview_count / duration if duration > 0 else None,
                                         "camera_fps_estimate": last_capture_fps})
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("training_runs/mini-pilot-v1"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--warmup", type=float, default=3.)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.warmup) or args.warmup < 0:
        parser.error("--warmup must be finite and nonnegative")
    cv2.setNumThreads(1)
    try:
        run_preview(Classifier(args.artifacts), args.camera, args.diagnostic, args.warmup)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"Classifier preview: {error}\n")


if __name__ == "__main__":
    main()
