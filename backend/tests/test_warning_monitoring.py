"""Warning preview integration without opening real devices."""
from collections import deque
from dataclasses import dataclass
import json
from math import inf, nextafter
import unittest
from unittest.mock import Mock, patch

import numpy as np

from backend.app.ai.config import AIConfig
from backend.app.ai.pipeline import AIPipeline, DebugResult, Detectors
from backend.app.ai.types import (
    Behavior, BehaviorResult, DetectorMetadata, Evidence, FrameInput, FrameResult, Observation, Signal, Validity,
)
from backend.app.warnings import EventKind, TemporalEngine, WarningState
from backend.app.warnings.audio import AudioSnapshot, AudioState, AudioWorker
from backend.app.warnings.monitoring import CAMERA_POLL_SECONDS, MonitoringUpdate, WarningMonitor
from backend.tests.test_ai_pipeline import EAR_PHONE, PHONE, Fake, face, grip_hand
from experiments.m04 import warning_preview
from experiments.m04.warning_preview import Camera, controls, panel_lines, render


@dataclass
class FakeClock:
    now: float = 10.0

    def __call__(self):
        return self.now


@dataclass
class Frame:
    sequence: int
    captured: float
    pixels: np.ndarray


class FakeCamera:
    def __init__(self, history, *, cannot_join=False):
        self.history = history
        self.cannot_join = cannot_join
        self.frames = deque()
        self.polls = []

    def __enter__(self):
        self.history.append(("open", self))
        return self

    def __exit__(self, *_):
        self.history.append(("close", self))
        if self.cannot_join:
            raise RuntimeError("camera worker did not join")

    def poll(self, sequence, *, timeout):
        self.polls.append((sequence, timeout))
        result = self.frames.popleft() if self.frames else None
        if isinstance(result, Exception):
            raise result
        return result


class FakeCore:
    def __init__(self, clock):
        self.clock = clock
        self.yes = set()
        self.outputs = []
        self.interruptions = 0
        self.last_debug = None

    def process(self, frame):
        evidence = tuple(Evidence(name, Validity.VALID, 0.0) for name in ("phone", "face", "hand"))
        result = FrameResult(frame.sequence, self.clock(), tuple(
            BehaviorResult(behavior, Signal.YES if behavior in self.yes else Signal.NO, "fixture",
                           evaluated_monotonic=self.clock(), evidence=evidence)
            for behavior in Behavior
        ), frame.captured_monotonic)
        self.outputs.append(result)
        return result

    def interrupt(self):
        self.interruptions += 1
        return FrameResult(None, self.clock(), tuple(
            BehaviorResult(behavior, Signal.UNKNOWN, "source_interrupted", evaluated_monotonic=self.clock())
            for behavior in Behavior
        ))


class PhoneSchedulingTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.pixels = np.zeros((240, 320, 3), dtype=np.uint8)

    def make_core(self, stride, detected_phone=PHONE, *, yolo_seconds=0.):
        phone = Fake((detected_phone,))
        detect = phone.detect

        def timed_detect(frame):
            self.clock.now += yolo_seconds
            return detect(frame)

        phone.detect = timed_detect
        detectors = Detectors(phone, Fake((face(),)), Fake((grip_hand(),)))
        core = AIPipeline(AIConfig(yolo_stride=stride), clock=self.clock, factory=lambda _: detectors)
        return core, phone

    def feed(self, core, engine, sequence, captured, *, frame_age=0.):
        self.clock.now = captured + frame_age
        raw = core.process(FrameInput(sequence, captured, self.pixels))
        return raw, engine.accept(raw)

    def test_m04_preview_defaults_to_stride_two_and_preserves_m03_default(self):
        for flag, expected in (([], 2), (["--yolo-stride", "2"], 2), (["--yolo-stride", "3"], 3)):
            with (self.subTest(flag=flag), patch("sys.argv", ["warning_preview.py", *flag]),
                  patch.object(warning_preview.cv2, "setNumThreads"), patch("builtins.print"),
                  patch.object(warning_preview, "AIPipeline", side_effect=RuntimeError("mock startup")) as factory):
                self.assertEqual(1, warning_preview.main())
                self.assertEqual(AIConfig(yolo_stride=expected), factory.call_args.args[0])
        self.assertEqual(3, AIConfig().yolo_stride)

    def test_stride_two_confirms_b01_b02_at_representative_refresh_latency(self):
        for behavior, detected_phone in ((Behavior.PHONE_USAGE, PHONE), (Behavior.PHONE_CALL, EAR_PHONE)):
            for stride in (2, 3):
                with self.subTest(behavior=behavior, stride=stride):
                    core, phone = self.make_core(stride, detected_phone, yolo_seconds=.051988)
                    engine = TemporalEngine(clock=self.clock, ai_config=core.config)
                    with core, engine.observe_resets() as resets:
                        starts, alerts = [], []
                        for index in range(72):
                            captured = 10. + index * (.266574 / 3)
                            sequence = index * 3 + 1
                            raw, result = self.feed(core, engine, sequence, captured, frame_age=.074767)
                            item = next(item for item in raw.behaviors if item.behavior is behavior)
                            self.assertIs(item.signal, Signal.YES)
                            starts.extend(event for event in result.events
                                          if event.kind is EventKind.START and event.behavior is behavior)
                            alerts.extend(intent for intent in result.alerts if intent.behavior is behavior)
                    self.assertEqual(list(range(1, 72 * 3, stride * 3)), phone.calls)
                    stale = [item for item in resets if item.behavior is behavior and item.reason == "stale_evidence"]
                    if stride == 2:
                        self.assertEqual(1, len(starts))
                        self.assertTrue(alerts)
                        self.assertEqual(starts[0].event_id, alerts[0].event_id)
                        self.assertFalse(stale)
                    else:
                        self.assertEqual(23, len(stale))
                        self.assertFalse(starts or alerts)

    def test_stride_two_refresh_preserves_exact_phone_deadline(self):
        deadline = 10. + AIConfig().phone_ttl
        for at in (nextafter(deadline, -inf), deadline, nextafter(deadline, inf)):
            with self.subTest(at=at):
                core, _ = self.make_core(2)
                engine = TemporalEngine(clock=self.clock, ai_config=core.config)
                with core, engine.observe_resets() as resets:
                    self.feed(core, engine, 1, 10.)
                    self.feed(core, engine, 2, 10.125)
                    _, result = self.feed(core, engine, 3, at)
                self.assertEqual(10. if at <= deadline else at, result.snapshots[0].yes_started_monotonic)
                self.assertFalse(result.alerts)
                self.assertEqual([] if at <= deadline else ["stale_evidence"],
                                 [item.reason for item in resets if item.behavior is Behavior.PHONE_USAGE])

    def test_stride_two_stall_ends_confirmed_event_and_resume_starts_a_new_streak(self):
        core, _ = self.make_core(2)
        engine = TemporalEngine(clock=self.clock, ai_config=core.config)
        with core:
            for index in range(17):
                _, confirmed = self.feed(core, engine, index + 1, 10. + index / 8)
            intent = confirmed.alerts[0]
            self.clock.now = 12.5
            expired = engine.tick()
            self.assertEqual((EventKind.END, intent.event_id),
                             (expired.events[0].kind, expired.events[0].event_id))
            self.assertEqual(WarningState.UNKNOWN, expired.snapshots[0].state)
            self.assertFalse(expired.alerts)
            stale_raw, stale = self.feed(core, engine, 18, 12.625)
            self.assertIs(stale_raw.behaviors[0].signal, Signal.UNKNOWN)
            self.assertEqual(WarningState.UNKNOWN, stale.snapshots[0].state)
            _, resumed = self.feed(core, engine, 19, 12.75)
            self.assertEqual(12.75, resumed.snapshots[0].yes_started_monotonic)
            self.assertEqual(WarningState.SUSPECTED, resumed.snapshots[0].state)
            self.assertFalse(resumed.alerts)

    def test_stride_two_keeps_valid_empty_and_failed_detection_separate(self):
        for validity, expected_signal, expected_state in (
            (Validity.VALID, Signal.NO, WarningState.NORMAL),
            (Validity.FAILED, Signal.UNKNOWN, WarningState.UNKNOWN),
        ):
            with self.subTest(validity=validity):
                core, phone = self.make_core(2)
                engine = TemporalEngine(clock=self.clock, ai_config=core.config)
                with core, engine.observe_resets() as resets:
                    self.feed(core, engine, 1, 10.)
                    self.feed(core, engine, 2, 10.125)
                    phone.value, phone.state = (), validity
                    raw, result = self.feed(core, engine, 3, 10.25)
                self.assertIs(raw.behaviors[0].signal, expected_signal)
                self.assertIs(result.snapshots[0].state, expected_state)
                reset = next(item for item in resets if item.behavior is Behavior.PHONE_USAGE)
                self.assertEqual(raw.behaviors[0].reason, reset.reason)
                self.assertFalse(reset.expired or result.alerts)

    def test_diagnostic_summary_keeps_longest_yes_and_failure_reasons_separate(self):
        core, phone = self.make_core(2)
        engine = TemporalEngine(clock=self.clock, ai_config=core.config)
        with core, engine.observe_resets() as resets, patch("builtins.print") as output:
            diagnostic = warning_preview._Diagnostics("b01", resets)
            for sequence, at in enumerate((10., 10.125, 10.5, 10.625, 10.75), 1):
                if sequence == 5:
                    phone.value = ()
                raw, result = self.feed(core, engine, sequence, at)
                update = MonitoringUpdate(result, raw, "live", Frame(sequence, at, self.pixels))
                diagnostic.report(result, warning_preview._frame_details(update, core),
                                  AudioSnapshot(False, 0, None, None))
            diagnostic.summarize()
        summary = json.loads(output.call_args.args[0])
        self.assertEqual(.125, summary["longest_continuous_yes_seconds"]["B01"])
        self.assertEqual({"stale_evidence": 1, "phone_empty": 1}, summary["reset_reasons"]["B01"])
        self.assertIn({"signal": "NO", "reason": "phone_empty", "frames": 1},
                      summary["raw_result_counts"]["B01"])
        self.assertEqual({}, summary["alert_intents"])


class MonitoringTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.core = FakeCore(self.clock)
        self.engine = TemporalEngine(clock=self.clock)
        self.audio = Mock()
        self.history = []
        self.camera, self.replacement = [FakeCamera(self.history) for _ in range(2)]
        self.factory = Mock(side_effect=[self.camera, self.replacement])
        self.monitor = self.enterContext(WarningMonitor(
            self.core, self.engine, self.audio, self.factory, clock=self.clock))
        self.pixels = np.zeros((480, 640, 3), dtype=np.uint8)

    def frame(self, sequence, at, *, camera=None, captured=None, pixels=None):
        self.clock.now = at
        device = self.camera if camera is None else camera
        device.frames.append(Frame(sequence, at if captured is None else captured,
                                   self.pixels if pixels is None else pixels))
        return self.monitor.step()

    def start_event(self, behavior=Behavior.DROWSINESS, threshold=1.5):
        self.core.yes = {behavior}
        for count in range(round(threshold * 8) + 1):
            update = self.frame(count + 1, 10 + count / 8)
        return update

    def test_frames_reach_engine_in_order_as_original_objects(self):
        with patch.object(self.engine, "accept", wraps=self.engine.accept) as accept:
            original = self.frame(1, 10)
            duplicate = self.frame(1, 10.125)
            newest = self.frame(4, 10.25)
        self.assertEqual([1, 4], [result.sequence for result in self.core.outputs])
        for traced, result in zip(accept.call_args_list, self.core.outputs, strict=True):
            self.assertIs(result, traced.args[0])
        self.assertIs(original.last_raw, duplicate.last_raw)
        self.assertIs(newest.last_raw, self.core.outputs[-1])
        self.assertEqual([(0, .025), (1, .025), (1, .025)], self.camera.polls)

    def test_four_confirmation_thresholds_through_monitor(self):
        for behavior, threshold in zip(Behavior, (2., 2., 3., 1.5), strict=True):
            with self.subTest(behavior=behavior):
                clock = FakeClock()
                core = FakeCore(clock)
                core.yes.add(behavior)
                engine = TemporalEngine(clock=clock)
                device = FakeCamera([])
                audio = Mock()
                with WarningMonitor(core, engine, audio, lambda: device, clock=clock) as monitor:
                    for number in range(int(threshold * 8)):
                        clock.now = 10.0 + number / 8
                        device.frames.append(Frame(number + 1, clock.now, self.pixels))
                        update = monitor.step()
                        self.assertFalse(update.temporal.alerts)
                    clock.now = 10.0 + threshold
                    device.frames.append(Frame(number + 2, clock.now, self.pixels))
                    update = monitor.step()
                    self.assertEqual([EventKind.START], [event.kind for event in update.temporal.events])
                    self.assertEqual([behavior], [intent.behavior for intent in update.temporal.alerts])
                    self.assertIs(update.temporal, audio.apply.call_args.args[0])

    def test_per_behavior_cooldown_and_tick_does_not_deliver_alert(self):
        self.core.yes = {Behavior.LOOKING_AWAY, Behavior.DROWSINESS}
        self.assertFalse(self.monitor.step().temporal.alerts)
        issued = {behavior: [] for behavior in self.core.yes}
        for count in range(65):
            update = self.frame(count + 1, 10 + count / 8)
            for item in update.temporal.alerts:
                issued[item.behavior].append(item.issued_monotonic)
        self.assertEqual([13., 18.], issued[Behavior.LOOKING_AWAY])
        self.assertEqual([11.5, 16.5], issued[Behavior.DROWSINESS])

    def test_silent_capture_expires_event_separately_from_last_raw(self):
        previous = self.start_event()
        self.clock.now = 11.75
        at_deadline = self.monitor.step()
        self.assertFalse(at_deadline.temporal.events)
        self.clock.now += 0.001
        gap = self.monitor.step()
        self.assertIs(gap.last_raw, previous.last_raw)
        self.assertEqual("waiting", gap.source)
        self.assertEqual(11.75, gap.temporal.events[0].ended_monotonic)
        self.assertIs(gap.temporal.events[0].kind, EventKind.END)
        self.assertEqual(WarningState.UNKNOWN, gap.temporal.snapshots[-1].state)
        self.assertFalse(gap.temporal.alerts)
        self.assertIs(gap.temporal, self.audio.apply.call_args.args[0])
        snapshot = AudioSnapshot(False, 0, None, None)
        lines = panel_lines(gap, snapshot, (640, 480), 15, "OK")
        self.assertIn("Raw: last frame #13", lines)
        self.assertIn("B04  YES  UNKNOWN  0.00s  #-", lines)
        self.assertEqual((480, 640, 3), render(gap, snapshot, (640, 480), 15, "OK").shape)

    def test_camera_error_closes_event_then_reopens_one_owner_and_keeps_cooldown(self):
        start = self.start_event()
        first_id = start.temporal.events[0].event_id
        self.clock.now += .125
        self.camera.frames.append(RuntimeError("camera disconnected"))
        lost = self.monitor.step()
        self.assertEqual("recovering", lost.source)
        self.assertEqual(1, self.core.interruptions)
        self.assertEqual([("open", self.camera), ("close", self.camera), ("open", self.replacement)], self.history)
        self.assertEqual(first_id, lost.temporal.events[0].event_id)
        self.assertEqual("source_interrupted", lost.temporal.events[0].reason)
        stale = self.frame(1, 11.75, camera=self.replacement, captured=11.625)
        self.assertEqual("waiting", stale.source)
        for number in range(13):
            restarted = self.frame(number + 2, 11.875 + number / 8, camera=self.replacement)
        self.assertEqual(EventKind.START, restarted.temporal.events[0].kind)
        self.assertNotEqual(first_id, restarted.temporal.events[0].event_id)
        self.assertFalse(restarted.temporal.alerts)
        self.clock.now += .125
        end = self.monitor.close()
        self.assertEqual("session_ended", end.events[0].reason)
        self.assertIs(end, self.audio.apply.call_args.args[0])
        self.assertEqual(("close", self.replacement), self.history[-1])
        self.assertIsNone(self.monitor.close())

    def test_sustained_silence_uses_one_recovery_attempt(self):
        self.clock.now = 21.999
        self.assertEqual("waiting", self.monitor.step().source)
        self.clock.now = 22.0
        self.assertEqual("recovering", self.monitor.step().source)
        self.clock.now = 34.0
        self.assertEqual("failed", self.monitor.step().source)
        self.assertEqual(2, self.factory.call_count)
        self.assertEqual(("close", self.replacement), self.history[-1])

    def test_no_new_owner_if_old_camera_does_not_join(self):
        self.camera.cannot_join = True
        self.camera.frames.append(RuntimeError("camera disconnected"))
        with self.assertRaisesRegex(RuntimeError, "did not join"):
            self.monitor.step()
        self.factory.assert_called_once()
        self.assertNotIn(("open", self.replacement), self.history)

    def test_resolution_change_closes_event_and_discards_boundary_frame(self):
        self.start_event()
        resized = np.zeros((720, 1280, 3), dtype=np.uint8)
        reset = self.frame(14, 11.625, pixels=resized)
        self.assertEqual("reset", reset.source)
        self.assertEqual("source_interrupted", reset.temporal.events[0].reason)
        self.assertEqual("resolution_changed", reset.message)
        self.assertEqual(13, len(self.core.outputs))
        next_update = self.frame(15, 11.75, pixels=resized)
        self.assertEqual(WarningState.SUSPECTED, next_update.temporal.snapshots[-1].state)
        self.factory.assert_called_once()

    def test_failed_audio_leaves_real_engine_event_open_until_evidence_changes(self):
        self.monitor.close()
        launch = Mock(side_effect=OSError("fake player unavailable"))
        engine = TemporalEngine(clock=self.clock)
        self.core.yes = {Behavior.DROWSINESS}
        with AudioWorker(enabled=True, launch=launch, clock=self.clock) as audio:
            with WarningMonitor(self.core, engine, audio, lambda: self.replacement,
                                clock=self.clock) as monitor:
                monitor.step()
                launch.assert_not_called()
                for index in range(13):
                    self.clock.now = 10 + index / 8
                    self.replacement.frames.append(Frame(index + 1, self.clock.now, self.pixels))
                    confirmed = monitor.step()
                event_id = confirmed.temporal.events[0].event_id
                with audio._wake:
                    self.assertTrue(audio._wake.wait_for(
                        lambda: audio.snapshot().latest.state is AudioState.FAILED, timeout=2))

                self.clock.now = 11.625
                self.replacement.frames.append(Frame(14, self.clock.now, self.pixels))
                ongoing = monitor.step()
                self.assertEqual([(EventKind.UPDATE, event_id)],
                                 [(event.kind, event.event_id) for event in ongoing.temporal.events])
                self.assertEqual(WarningState.CONFIRMED, ongoing.temporal.snapshots[-1].state)
                self.assertFalse(ongoing.temporal.alerts)
                self.clock.now = 11.876
                ended = monitor.step()
                self.assertEqual([(EventKind.END, event_id)],
                                 [(event.kind, event.event_id) for event in ended.temporal.events])
                self.assertFalse(ended.temporal.alerts)
                launch.assert_called_once()
        self.assertEqual(("close", self.replacement), self.history[-1])
        self.assertFalse(audio._worker.is_alive())

    def test_monitor_measures_poll_frame_age_ai_engine_and_dispatch_separately(self):
        self.monitor.close()
        process = self.core.process
        poll = self.replacement.poll

        def poll_after_wait(*args, **kwargs):
            self.clock.now += .03125
            return poll(*args, **kwargs)

        def process_after_inference(frame):
            self.clock.now += .0625
            return process(frame)

        with (patch.object(self.replacement, "poll", side_effect=poll_after_wait),
              patch.object(self.core, "process", side_effect=process_after_inference),
              WarningMonitor(self.core, TemporalEngine(clock=self.clock), self.audio, lambda: self.replacement,
                             clock=self.clock, measure=True) as monitor):
            self.replacement.frames.append(Frame(1, 10., self.pixels))
            update = monitor.step()
            self.assertEqual(93.75, update.processing_ms)
            self.assertEqual({"camera_poll": 31.25, "frame_age": 31.25, "ai_pipeline": 62.5,
                              "temporal_accept": 0., "audio_dispatch": 0.}, monitor.timings_ms)
            monitor.step()
            self.assertEqual({"camera_poll": 31.25, "temporal_tick": 0., "audio_dispatch": 0.},
                             monitor.timings_ms)

    def test_diagnostic_uses_actual_yolo_source_and_separates_rejected_frame(self):
        self.core.yes = {Behavior.PHONE_USAGE}
        self.core.faces = self.core.hands = None
        self.core.phones = Observation(DetectorMetadata(1, 10.), Validity.VALID, ())
        muted = AudioSnapshot(False, 0, None, None)
        with self.engine.observe_resets() as resets, patch("builtins.print") as output:
            diagnostics = warning_preview._Diagnostics("B01", resets)
            for seq, at, captured, ran in ((1, 10., 10., ("phone",)), (2, 10.125, 10.125, ()), (3, 10.25, 10., ())):
                update = self.frame(seq, at, captured=captured)
                self.core.last_debug = DebugResult(update.last_raw, ran=ran)
                details = warning_preview._frame_details(update, self.core)
                diagnostics.report(update.temporal, details, muted)
                expected_source_kind = "inference" if ran else "cached"
                self.assertEqual((1, expected_source_kind), (details["detectors"]["phone"]["source_sequence"],
                                                              details["detectors"]["phone"]["source_kind"]))
            self.assertEqual(2, diagnostics.previous["frame_sequence"])
            self.clock.now = 10.5
            waiting = self.monitor.step()
            diagnostics.report(waiting.temporal, None, muted)
        rejected, reset = [json.loads(call.args[0]) for call in output.call_args_list]
        self.assertEqual(("rejected_frame", "out_of_order_capture"), (rejected["diagnostic"], rejected["reason"]))
        self.assertEqual(3, rejected["current_frame"]["frame_sequence"])
        self.assertEqual(("streak_reset", "tick", "stale_evidence"), (reset["diagnostic"], reset["operation"], reset["reason"]))
        self.assertIsNone(reset["current_frame"])
        self.assertEqual({"signal": "YES", "reason": "fixture"}, reset["previous_frame"]["raw"]["B01"])

    def test_no_render_benchmark_runs_with_camera_only_and_summary_output(self):
        self.monitor.close()
        self.core.yes = {Behavior.DROWSINESS}
        benchmark = warning_preview._Benchmark(.25, 0., no_render=True, audio=False)
        with WarningMonitor(self.core, TemporalEngine(clock=self.clock), self.audio, lambda: self.replacement,
                            clock=self.clock, measure=True) as monitor:
            stop_times = iter((10.125, 10.25, 10.375))
            step = monitor.step

            def advance_frame():
                self.clock.now = next(stop_times)
                if self.clock.now < 10.375:
                    self.replacement.frames.append(Frame(len(self.replacement.polls) + 1, self.clock.now, self.pixels))
                return step()

            with (patch.object(monitor, "step", side_effect=advance_frame),
                  patch.object(warning_preview, "monotonic", self.clock),
                  patch.object(warning_preview, "cv2") as gui, patch("builtins.print") as output):
                self.assertEqual(0, warning_preview._run(monitor, self.core, self.audio, benchmark, None))
            self.assertEqual([], gui.mock_calls)
        summary = json.loads(output.call_args.args[0])
        self.assertEqual("no_render_mute", summary["mode"])
        self.assertEqual(4., summary["processing_fps"])
        self.assertIsNone(summary["preview_fps"])
        self.assertIsNone(summary["stage_ms"]["preview_render"])
        self.assertEqual(1, summary["stage_ms"]["temporal_tick"]["samples"])
        self.assertEqual(2, output.call_count)

    def test_preview_benchmark_counts_frames_launches_and_gui_stages(self):
        update = self.frame(1, 10.)
        benchmark = warning_preview._Benchmark(1., 0., no_render=False, audio=True)
        benchmark.started = 10.
        for timestamp in (9., 10.25, 11.25):
            benchmark.record_launch(timestamp)
        for milliseconds in (2., 4.):
            benchmark.record(update, {"preview_render": milliseconds, "imshow": 1., "wait_key": 2.}, (640, 480))
        summary = benchmark.summary(11., complete=True)
        self.assertEqual("preview_audio", summary["mode"])
        self.assertEqual(2., summary["preview_fps"])
        self.assertEqual(1, summary["player_launches"])
        self.assertEqual({"samples": 2, "p50": 3., "p95": 3.9}, summary["stage_ms"]["preview_render"])

    def test_benchmark_uses_actual_yolo_calls_capture_spacing_and_process_cpu(self):
        self.audio.snapshot.return_value = AudioSnapshot(False, 0, None, None)
        benchmark = warning_preview._Benchmark(.375, 0., no_render=True, audio=False, yolo_stride=2)
        monitor = Mock(timings_ms={})
        frames = iter(((10.125, ("phone",)), (10.25, ("phone",)), (10.375, ("face",)), (10.5, ("phone",))))

        def advance():
            now, ran = next(frames)
            update = self.frame(monitor.step.call_count, now, captured=now - .0625)
            self.core.last_debug = DebugResult(update.last_raw, ran=ran)
            return update

        monitor.step.side_effect = advance
        with (patch.object(warning_preview, "monotonic", self.clock),
              patch.object(warning_preview, "process_time", side_effect=(1., 1.25)),
              patch("builtins.print") as output):
            self.assertEqual(0, warning_preview._run(monitor, self.core, self.audio, benchmark, None,
                                                    required_resolution=(640, 480)))
        summary = json.loads(output.call_args.args[0])
        self.assertTrue(summary["completed"])
        self.assertEqual([[640, 480]], summary["observed_resolutions"])
        self.assertEqual((2, 2), (summary["yolo_stride"], summary["yolo_inferences"]))
        self.assertAlmostEqual(2 / .375, summary["yolo_inference_fps"])
        self.assertAlmostEqual(100 * .25 / .375, summary["process_cpu_pct_one_core"])
        self.assertEqual({"samples": 1, "p50": 250., "p95": 250.}, summary["stage_ms"]["yolo_refresh_interval"])
        self.assertEqual({"samples": 2, "p50": 62.5, "p95": 62.5}, summary["stage_ms"]["yolo_capture_to_engine"])

    def test_benchmark_rejects_wrong_actual_resolution_before_measurement(self):
        update = self.frame(1, 10.)
        monitor = Mock(timings_ms={}, **{"step.return_value": update})
        benchmark = warning_preview._Benchmark(1., 0., no_render=True, audio=False)
        with patch.object(warning_preview, "cv2") as gui, patch("builtins.print") as output:
            self.assertEqual(2, warning_preview._run(monitor, self.core, self.audio, benchmark, None,
                                                    required_resolution=(1280, 720)))
        self.assertEqual([], gui.mock_calls)
        monitor.step.assert_called_once()
        summary = json.loads(output.call_args.args[0])
        self.assertFalse(summary["completed"])
        self.assertEqual(0, summary["processing_frames"])
        self.assertEqual([[640, 480]], summary["observed_resolutions"])
        self.assertEqual({"expected": [1280, 720], "actual": [640, 480]}, summary["resolution_error"])

    def test_benchmark_quit_before_measurement_end_is_incomplete(self):
        update = self.frame(1, 10.)
        monitor = Mock(timings_ms={}, **{"step.return_value": update})
        self.audio.snapshot.return_value = AudioSnapshot(False, 0, None, None)
        benchmark = warning_preview._Benchmark(60., 0., no_render=False, audio=False)
        with (patch.object(warning_preview, "cv2") as gui, patch.object(warning_preview, "render"),
              patch("builtins.print") as output):
            gui.waitKey.return_value = ord("q")
            self.assertEqual(2, warning_preview._run(monitor, self.core, self.audio, benchmark, None,
                                                    required_resolution=(640, 480)))
        summary = json.loads(output.call_args.args[0])
        self.assertFalse(summary["completed"])
        self.assertLess(summary["measurement_seconds"], 60)
        self.assertIsNone(summary["resolution_error"])

    def test_timed_preview_measures_gui_without_logging_events_or_toggling_audio(self):
        update = self.start_event()
        monitor = Mock(timings_ms={"camera_poll": 0.0})
        self.audio.snapshot.return_value = AudioSnapshot(True, 0, None, None)
        benchmark = warning_preview._Benchmark(.25, 0., no_render=False, audio=True)

        def delayed(value, duration):
            def call(*_args, **_kwargs):
                self.clock.now += duration
                return value
            return call

        monitor.step.side_effect = delayed(update, .25)
        with (patch.object(warning_preview, "monotonic", self.clock),
              patch.object(warning_preview, "cv2") as gui,
              patch.object(warning_preview, "_window_open", return_value=True),
              patch.object(warning_preview, "render", side_effect=delayed(self.pixels, .125)),
              patch.object(warning_preview, "_report_events") as event_log,
              patch("builtins.print") as output):
            gui.imshow.side_effect = delayed(None, .0625)
            gui.waitKey.side_effect = delayed(ord("m"), .03125)
            self.assertEqual(0, warning_preview._run(monitor, self.core, self.audio, benchmark, None))
        event_log.assert_not_called()
        self.audio.set_enabled.assert_not_called()
        summary = json.loads(output.call_args.args[0])
        self.assertEqual(1, summary["alert_intents"])
        self.assertEqual((125., 62.5, 31.25), tuple(
            summary["stage_ms"][stage]["p95"] for stage in ("preview_render", "imshow", "wait_key")))


class CameraContractTest(unittest.TestCase):
    def test_poll_and_next_preserve_wait_timeout_difference(self):
        camera = Camera(0)
        with patch.object(camera.condition, "wait_for", return_value=False) as wait:
            self.assertIsNone(camera.poll(0, timeout=CAMERA_POLL_SECONDS))
            self.assertEqual(.025, wait.call_args.kwargs["timeout"])
            with self.assertRaisesRegex(RuntimeError, "Timed out waiting"):
                camera.next(0)
            self.assertEqual(12, wait.call_args.kwargs["timeout"])

    def test_poll_and_next_return_newer_frame_and_prioritize_capture_failure(self):
        camera = Camera(0)
        camera.latest = latest = Frame(3, 10., np.zeros((2, 2, 3), dtype=np.uint8))
        self.assertIs(latest, camera.poll(2, timeout=0))
        self.assertIsNone(camera.poll(3, timeout=0))
        self.assertIs(latest, camera.next(2))
        camera.failure = RuntimeError("camera stopped")
        with self.assertRaisesRegex(RuntimeError, "camera stopped"):
            camera.poll(0, timeout=0)
        with self.assertRaisesRegex(RuntimeError, "camera stopped"):
            camera.next(0)

    def test_preview_controls(self):
        core, audio = Mock(), Mock()
        audio.snapshot.return_value = AudioSnapshot(False, 0, None, None)
        core.calibrate.return_value = True
        self.assertEqual((False, "OK"), controls(ord("C"), core, audio, "required"))
        self.assertEqual((False, "OK"), controls(ord("m"), core, audio, "OK"))
        audio.set_enabled.assert_called_once_with(True)
        self.assertEqual((True, "OK"), controls(ord("Q"), core, audio, "OK"))
