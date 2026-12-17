"""Local webcam preview for the M04 warning engine and offline audio."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
import sys
from threading import Lock
from time import monotonic, process_time

import cv2
import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/m02"))

from camera import Camera
from backend.app.ai.config import AIConfig
from backend.app.ai.pipeline import AIPipeline
from backend.app.warnings.audio import (
    AudioSnapshot, AudioStatus, AudioWorker, Player, play_warning_wav, temporary_warning_wav,
)
from backend.app.warnings.engine import CONTINUITY_SECONDS, ResetObservation, TemporalEngine
from backend.app.warnings.monitoring import CapturedFrame, MonitoringUpdate, WarningMonitor
from backend.app.warnings.types import EngineResult, EventKind

WINDOW = "DriveGuard M04"
DEFAULT_YOLO_STRIDE = 2


def _frame_details(update: MonitoringUpdate, core: AIPipeline) -> dict | None:
    if update.frame is None or update.last_raw is None:
        return None
    raw = update.last_raw
    debug = core.last_debug
    ran = debug.ran if debug is not None and debug.public is raw else ()
    evidence = {entry.detector: entry for item in raw.behaviors for entry in item.evidence}
    detectors = {}
    for name, observation in (("phone", core.phones), ("face", core.faces), ("hand", core.hands)):
        entry = evidence.get(name)
        source = observation.metadata if observation is not None and entry is not None else None
        detectors[name] = {
            "source_sequence": source.sequence if source is not None else None,
            "source_captured_monotonic": source.captured_monotonic if source is not None else None,
            "source_kind": ("inference" if name in ran else "cached") if source is not None else None,
            "validity": entry.validity if entry is not None else None,
            "age_ms_at_evaluation": entry.age_ms if entry is not None else None,
        }
    return {"frame_sequence": update.frame.sequence, "captured_monotonic": update.frame.captured,
            "evaluated_monotonic": raw.evaluated_monotonic,
            "raw": {item.behavior.value: {"signal": item.signal, "reason": item.reason} for item in raw.behaviors},
            "detectors": detectors}


class _Diagnostics:
    def __init__(self, trial: str, resets: list[ResetObservation]) -> None:
        self.trial = trial
        self.resets = resets
        self.previous: dict | None = None
        self.audio_statuses: set[AudioStatus] = set()
        self.longest_yes: dict[str, float] = {}
        self.reset_reasons: dict[str, Counter[str]] = defaultdict(Counter)
        self.raw_results: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        self.alert_counts: Counter[str] = Counter()

    def log(self, kind: str, **fields: object) -> None:
        print(json.dumps({"diagnostic": kind, "trial": self.trial, **fields}), flush=True)

    def report(self, result: EngineResult, current: dict | None, audio: AudioSnapshot) -> None:
        states = {item.behavior: item for item in result.snapshots}
        for behavior, state in states.items():
            code = behavior.value
            self.longest_yes[code] = max(self.longest_yes.get(code, 0.), state.yes_duration_seconds)
        for reset in self.resets:
            state = states[reset.behavior]
            self.reset_reasons[reset.behavior.value][reset.reason] += 1
            self.longest_yes[reset.behavior.value] = max(
                self.longest_yes[reset.behavior.value], reset.yes_duration_seconds)
            self.log("streak_reset", **asdict(reset), state_after=state.state,
                     yes_started_after=state.yes_started_monotonic,
                     previous_frame=self.previous, current_frame=current)
        self.resets.clear()
        if result.rejected_reason:
            self.log("rejected_frame", operation="accept", reason=result.rejected_reason, current_frame=current)
        elif current is not None:
            self.previous = current
            for code, raw in current["raw"].items():
                self.raw_results[code][raw["signal"], raw["reason"]] += 1
        for intent in result.alerts:
            self.alert_counts[intent.behavior.value] += 1
            self.log("alert_intent", **asdict(intent))
        statuses = set()
        for status in (audio.active, audio.latest):
            if status is not None and status not in statuses:
                if status not in self.audio_statuses:
                    self.log("audio_status", **asdict(status))
                statuses.add(status)
        self.audio_statuses = statuses

    def summarize(self) -> None:
        raw_counts = {
            code: [{"signal": signal, "reason": reason, "frames": count}
                   for (signal, reason), count in sorted(counts.items())]
            for code, counts in self.raw_results.items()
        }
        self.log("session_summary", longest_continuous_yes_seconds=self.longest_yes,
                 reset_reasons=self.reset_reasons, raw_result_counts=raw_counts, alert_intents=self.alert_counts)


class _Benchmark:
    def __init__(self, seconds: float, warmup: float, *, no_render: bool, audio: bool,
                 yolo_stride: int = DEFAULT_YOLO_STRIDE) -> None:
        self.seconds = seconds
        self.warmup = warmup
        self.no_render = no_render
        self.audio = audio
        self.yolo_stride = yolo_stride
        self.started: float | None = None
        self._cpu_started: float | None = None
        self.samples: dict[str, list[float]] = defaultdict(list)
        self.resolutions: set[tuple[int, int]] = set()
        self.observed_resolutions: set[tuple[int, int]] = set()
        self.processing_frames = 0
        self.preview_frames = 0
        self.intents = 0
        self.yolo_inferences = 0
        self._last_yolo_capture: float | None = None
        self._launches: list[float] = []
        self._launch_lock = Lock()

    def begin(self, now: float) -> None:
        self.started = now
        self._cpu_started = process_time()

    def record_launch(self, launched: float) -> None:
        with self._launch_lock:
            self._launches.append(launched)

    def record(self, update: MonitoringUpdate, timings: dict[str, float],
               size: tuple[int, int], *, yolo_ran: bool = False) -> None:
        for name, elapsed in timings.items():
            self.samples[name].append(elapsed)
        if update.frame is not None:
            self.processing_frames += 1
            self.preview_frames += int(not self.no_render)
            self.resolutions.add(size)
            if update.processing_ms is not None:
                self.samples["capture_to_engine"].append(update.processing_ms)
            if yolo_ran:
                captured = update.frame.captured
                self.yolo_inferences += 1
                if self._last_yolo_capture is not None:
                    self.samples["yolo_refresh_interval"].append((captured - self._last_yolo_capture) * 1000)
                self._last_yolo_capture = captured
                if update.processing_ms is not None:
                    self.samples["yolo_capture_to_engine"].append(update.processing_ms)
        elif update.source in ("recovering", "reset"):
            self._last_yolo_capture = None
        self.intents += len(update.temporal.alerts)

    def summary(self, ended: float, *, complete: bool) -> dict:
        elapsed = ended - self.started if self.started is not None else 0.0
        cpu_seconds = process_time() - self._cpu_started if self._cpu_started is not None else None
        stats = {}
        stages = ("camera_poll", "frame_age", "ai_pipeline", "temporal_accept", "temporal_tick",
                  "temporal_interrupt", "audio_dispatch", "preview_render", "imshow", "wait_key",
                  "capture_to_engine", "yolo_refresh_interval", "yolo_capture_to_engine")
        for name in stages:
            values = self.samples[name]
            if values:
                p50, p95 = (float(value) for value in np.percentile(values, (50, 95)))
                stats[name] = {"samples": len(values), "p50": p50, "p95": p95}
            else:
                stats[name] = None
        with self._launch_lock:
            started = self.started
            launches = sum(started <= launched <= ended for launched in self._launches) if started is not None else 0
        mode = "no_render_mute" if self.no_render else ("preview_audio" if self.audio else "preview_mute")
        return {"completed": complete, "mode": mode, "resolution": sorted(self.resolutions),
                "observed_resolutions": sorted(self.observed_resolutions),
                "warmup_seconds": self.warmup, "measurement_seconds": elapsed,
                "process_cpu_seconds": cpu_seconds,
                "process_cpu_pct_one_core": 100 * cpu_seconds / elapsed if cpu_seconds is not None and elapsed else None,
                "processing_frames": self.processing_frames,
                "processing_fps": self.processing_frames / elapsed if elapsed else 0.0,
                "preview_frames": None if self.no_render else self.preview_frames,
                "preview_fps": None if self.no_render else (self.preview_frames / elapsed if elapsed else 0.0),
                "alert_intents": self.intents, "player_launches": launches,
                "yolo_stride": self.yolo_stride, "yolo_inferences": self.yolo_inferences,
                "yolo_inference_fps": self.yolo_inferences / elapsed if elapsed else 0.0,
                "capture_to_engine_ms": stats["capture_to_engine"], "stage_ms": stats}


def _short_id(value: str | None) -> str:
    return value.rsplit(":", 1)[-1] if value else "-"


def panel_lines(update: MonitoringUpdate, audio: AudioSnapshot, size: tuple[int, int],
                fps: float, calibration: str, *, allow_audio_toggle: bool = True) -> list[str]:
    raw = update.last_raw
    signals = {item.behavior: item.signal.value for item in raw.behaviors} if raw else {}
    if raw is None:
        raw_label = "Raw: no frame yet"
    elif raw.sequence is None:
        raw_label = "Raw: last input invalid"
    elif update.frame is None:
        raw_label = f"Raw: last frame #{raw.sequence}"
    else:
        raw_label = f"Raw: frame #{raw.sequence}"
    width, height = size
    latency = "-" if update.processing_ms is None else f"{update.processing_ms:.1f} ms"
    lines = [
        f"{width}x{height} | Source: {update.source}",
        f"Preview {fps:.1f} FPS | Processing {latency}",
        raw_label,
        "Behavior | raw | temporal | YES time | event",
    ]
    for item in update.temporal.snapshots:
        lines.append(f"{item.behavior.value}  {signals.get(item.behavior, '-')}  {item.state.value}"
                     f"  {item.yes_duration_seconds:.2f}s  #{_short_id(item.event_id)}")
    if update.temporal.rejected_reason:
        lines.append(f"Frame rejected: {update.temporal.rejected_reason}")
    if update.message:
        lines.append(update.message[:48])
    audio_mode = "on" if audio.enabled else "muted"
    lines.append(f"Audio {audio_mode} | queued {audio.queued}")
    if audio.active:
        lines.append(f"Active #{_short_id(audio.active.intent.intent_id)}: {audio.active.state.value}")
    if audio.latest:
        item = audio.latest
        lines.append(f"Intent #{_short_id(item.intent.intent_id)} / event #{_short_id(item.intent.event_id)}"
                     f" {item.intent.behavior.value}: {item.state.value}")
        if item.launch_latency_ms is not None:
            lines.append(f"Player launch {item.launch_latency_ms:.1f} ms")
        if item.reason:
            lines.append(item.reason[:48])
    controls_text = "C calibrate | M mute/unmute | Q quit" if allow_audio_toggle else "C calibrate | Q quit"
    lines.extend((f"Calibration: {calibration}", controls_text))
    return lines


def render(update: MonitoringUpdate, audio: AudioSnapshot, size: tuple[int, int],
           fps: float, calibration: str, image: CapturedFrame | None = None, *,
           allow_audio_toggle: bool = True) -> NDArray[np.uint8]:
    width, height = size
    panel_width = round(width * 0.48)
    canvas = np.full((height, width, 3), 22, dtype=np.uint8)
    if image is None:
        image = update.frame
    if image is not None:
        image_width = width - panel_width
        image_height = max(1, round(height * image_width / width))
        top = (height - image_height) // 2
        canvas[top:top + image_height, panel_width:] = cv2.resize(
            image.pixels, (image_width, image_height), interpolation=cv2.INTER_AREA)
    lines = panel_lines(update, audio, size, fps, calibration, allow_audio_toggle=allow_audio_toggle)
    font = cv2.FONT_HERSHEY_SIMPLEX
    widest = max(cv2.getTextSize(line, font, 1, 1)[0][0] for line in lines)
    scale = min(0.62, (panel_width - 16) / widest, (height - 16) / (28 * len(lines)))
    step = (height - 10) // len(lines)
    for row, line in enumerate(lines, 1):
        cv2.putText(canvas, line, (8, row * step), font, scale, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def _report_events(result: EngineResult) -> None:
    for event in result.events:
        if event.kind in (EventKind.START, EventKind.END):
            print(json.dumps({"event": event.kind.value, "id": event.event_id,
                              "behavior": event.behavior.value, "reason": event.reason,
                              "timestamp_monotonic": event.timestamp_monotonic}), flush=True)


def controls(key: int, core: AIPipeline, audio: AudioWorker, calibration: str, *,
             allow_audio_toggle: bool = True) -> tuple[bool, str]:
    if key in (ord("c"), ord("C")):
        calibration = "OK" if core.calibrate() else "UNKNOWN"
    if allow_audio_toggle and key in (ord("m"), ord("M")):
        audio.set_enabled(not audio.snapshot().enabled)
    return key in (ord("q"), ord("Q"), 27), calibration


def _window_open() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def _run(monitor: WarningMonitor, core: AIPipeline, audio: AudioWorker,
         benchmark: _Benchmark | None, diagnostic: _Diagnostics | None, *,
         required_resolution: tuple[int, int] | None = None) -> int:
    no_render = benchmark is not None and benchmark.no_render
    size = (640, 480)
    resolution = None
    calibration = "required"
    first_frame_at = None
    last_image = None
    frame_count = 0
    complete = False
    failed = False
    resolution_error = None
    while True:
        loop_started = monotonic()
        if (benchmark is not None and benchmark.started is None and first_frame_at is not None
                and loop_started >= first_frame_at + benchmark.warmup):
            benchmark.begin(loop_started)
        measuring = benchmark is not None and benchmark.started is not None
        update = monitor.step()
        if benchmark is None:
            _report_events(update.temporal)
        if diagnostic is not None:
            diagnostic.report(update.temporal, _frame_details(update, core), audio.snapshot())
        if update.message:
            print(json.dumps({"source": update.source, "reason": update.message}), flush=True)
        if update.source == "failed":
            failed = True
            ended = monotonic()
            break
        if update.source in ("recovering", "reset"):
            calibration = "required"
        now = monotonic()
        if update.frame:
            last_image = update.frame
            height, width = update.frame.pixels.shape[:2]
            size = (width, height)
            if benchmark is not None:
                benchmark.observed_resolutions.add(size)
            expected = required_resolution or (resolution if benchmark is not None else None)
            if expected is not None and size != expected:
                resolution_error = {"expected": expected, "actual": size}
                ended = now
                break
            if size != resolution:
                if not no_render:
                    cv2.resizeWindow(WINDOW, width, height)
                resolution = size
                print(json.dumps({"resolution": size}), flush=True)
            if first_frame_at is None:
                first_frame_at = now
            frame_count += 1
        elif update.source == "reset" and (benchmark is not None or required_resolution is not None):
            # The monitor discards the boundary frame, so the new size is not known here.
            resolution_error = {"expected": required_resolution or resolution, "actual": None,
                                "reason": update.message}
            ended = now
            break
        elif (update.source != "waiting" or last_image is None
              or now > last_image.captured + CONTINUITY_SECONDS):
            last_image = None
        quit_requested = False
        timings = monitor.timings_ms if measuring else None
        if not no_render:
            fps = (frame_count - 1) / max(0.001, now - first_frame_at) if first_frame_at is not None else 0.0
            audio_state = audio.snapshot()
            render_started = monotonic()
            image = render(update, audio_state, size, fps, calibration, last_image,
                           allow_audio_toggle=benchmark is None)
            render_ended = monotonic()
            cv2.imshow(WINDOW, image)
            show_ended = monotonic()
            key = cv2.waitKey(1) & 0xff
            key_ended = monotonic()
            if timings is not None:
                timings["preview_render"] = (render_ended - render_started) * 1000
                timings["imshow"] = (show_ended - render_ended) * 1000
                timings["wait_key"] = (key_ended - show_ended) * 1000
            quit_requested, calibration = controls(key, core, audio, calibration, allow_audio_toggle=benchmark is None)
            quit_requested = quit_requested or not _window_open()
        if benchmark is not None and timings is not None:
            debug = core.last_debug
            yolo_ran = debug is not None and debug.public is update.last_raw and "phone" in debug.ran
            benchmark.record(update, timings, size, yolo_ran=yolo_ran)
        ended = monotonic()
        complete = benchmark is not None and benchmark.started is not None and ended >= benchmark.started + benchmark.seconds
        if quit_requested or complete:
            break
    if benchmark is not None:
        summary = benchmark.summary(ended, complete=complete)
        summary.update(required_resolution=required_resolution, resolution_error=resolution_error)
        print(json.dumps(summary), flush=True)
    elif resolution_error is not None:
        print(json.dumps({"resolution_error": resolution_error}), file=sys.stderr, flush=True)
    if failed:
        return 1
    if resolution_error is not None or (benchmark is not None and not complete):
        return 2
    return 0


def _parse_resolution(value: str) -> tuple[int, int]:
    try:
        width, height = map(int, value.lower().split("x"))
        if width > 0 and height > 0:
            return width, height
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, for example 640x480")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--audio", action="store_true", help="enable offline sound at startup")
    parser.add_argument("--seconds", type=float, default=0, help="timed benchmark, 0 runs until Q")
    parser.add_argument("--warmup", type=float, default=0, help="seconds to exclude from benchmark")
    parser.add_argument("--diagnostic", action="store_true", help="log temporal resets, intents and audio status")
    parser.add_argument("--trial", default=None, help="label for the current diagnostic run")
    parser.add_argument("--no-render", action="store_true", help="timed muted benchmark without preview")
    parser.add_argument("--yolo-stride", type=int, choices=(2, 3), default=DEFAULT_YOLO_STRIDE,
                        help=f"processed frames per YOLO inference (default: {DEFAULT_YOLO_STRIDE})")
    parser.add_argument("--require-resolution", type=_parse_resolution, metavar="WIDTHxHEIGHT",
                        help="reject the run if the actual capture size differs")
    args = parser.parse_args()
    if any(not isfinite(value) or value < 0 for value in (args.seconds, args.warmup)):
        parser.error("durations must be finite and nonnegative")
    if args.diagnostic and args.seconds:
        parser.error("--diagnostic is for untimed trial runs")
    if args.trial is not None and not args.diagnostic:
        parser.error("--trial requires --diagnostic")
    if args.no_render and (not args.seconds or args.audio):
        parser.error("--no-render requires --seconds and muted audio")
    benchmark = (_Benchmark(args.seconds, args.warmup, no_render=args.no_render, audio=args.audio,
                            yolo_stride=args.yolo_stride)
                 if args.seconds else None)
    cv2.setNumThreads(1)
    config = AIConfig(yolo_stride=args.yolo_stride)
    try:
        with ExitStack() as stack:
            core = stack.enter_context(AIPipeline(config, clock=monotonic))
            wav_error = None
            try:
                sound = stack.enter_context(temporary_warning_wav())
            except OSError as error:
                sound, wav_error = None, str(error)
                print(json.dumps({"audio_setup_failed": wav_error}), file=sys.stderr, flush=True)

            def launch() -> Player:
                if sound is None:
                    raise OSError(wav_error)
                player = play_warning_wav(sound)
                if benchmark is not None:
                    benchmark.record_launch(monotonic())
                return player

            audio = stack.enter_context(AudioWorker(enabled=args.audio, clock=monotonic, launch=launch))
            engine = TemporalEngine(ai_config=config, clock=monotonic)
            diagnostic = (_Diagnostics(args.trial or "unlabeled", stack.enter_context(engine.observe_resets()))
                          if args.diagnostic else None)
            if diagnostic is not None:
                diagnostic.log("session_start", yolo_stride=config.yolo_stride, phone_ttl=config.phone_ttl,
                               face_ttl=config.face_ttl, hand_ttl=config.hand_ttl, continuity=CONTINUITY_SECONDS)
            if not args.no_render:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                stack.callback(cv2.destroyAllWindows)
            monitor = stack.enter_context(WarningMonitor(core, engine, audio, lambda: Camera(args.camera),
                                                        clock=monotonic, measure=benchmark is not None))
            try:
                return _run(monitor, core, audio, benchmark, diagnostic,
                            required_resolution=args.require_resolution)
            finally:
                result = monitor.close()
                if result is not None and benchmark is None:
                    _report_events(result)
                    if diagnostic is not None:
                        diagnostic.report(result, None, audio.snapshot())
                        diagnostic.summarize()
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, cv2.error, OSError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
