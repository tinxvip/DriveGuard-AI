"""Single-owner monitoring service with asynchronous completed-event history."""
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import Enum
from functools import partial
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic

from experiments.m02.camera import Camera

from ..ai.config import AIConfig
from ..ai.pipeline import AIPipeline, Detectors
from ..ai.types import Behavior, BehaviorResult, FrameResult
from ..database.events import CompletedEvent, EventHistory
from ..database.writer import EventWriter, PersistenceStatus
from ..warnings.audio import AudioSnapshot, AudioWorker, Player, play_warning_wav, temporary_warning_wav
from ..warnings.engine import CONTINUITY_SECONDS, TemporalEngine
from ..warnings.monitoring import CameraSource, CapturedFrame, WarningMonitor
from ..warnings.types import BehaviorSnapshot, EngineResult, EventKind, EventTransition, WarningState

_MONITORING_OWNER = Lock()
_UNKNOWN_BEHAVIORS = tuple(BehaviorSnapshot(behavior, WarningState.UNKNOWN, "awaiting_observation",
                                            None, None, 0., None) for behavior in Behavior)


class MonitoringPhase(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class MonitoringStatus:
    phase: MonitoringPhase
    behaviors: tuple[BehaviorSnapshot, ...]
    audio: AudioSnapshot
    persistence: PersistenceStatus
    source: str | None = None
    error: str | None = None
    calibrated: bool = False
    elapsed_seconds: float = 0.
    confirmed_events: int = 0
    completed_events: int = 0
    alert_intents: int = 0
    raw_behaviors: tuple[BehaviorResult, ...] = ()
    raw_frame_sequence: int | None = None


@dataclass(frozen=True, slots=True)
class _SessionClock:
    utc_at_start: datetime
    monotonic_at_start: float

    def _utc(self, stamp: float) -> str:
        value = self.utc_at_start + timedelta(seconds=stamp - self.monotonic_at_start)
        return value.isoformat(timespec="microseconds").replace("+00:00", "Z")

    def completed(self, item: EventTransition) -> CompletedEvent:
        ended = item.ended_monotonic
        if (ended is None or not isfinite(ended) or not isfinite(item.started_monotonic)
                or ended < item.started_monotonic):
            raise ValueError("Invalid completed event timestamps")
        return CompletedEvent(item.event_id, item.behavior.value, self._utc(item.started_monotonic),
                              self._utc(ended), round((ended - item.started_monotonic) * 1000))


class MonitoringService:
    """Control calls manage a worker which alone may step or close WarningMonitor."""

    def __init__(self, history: EventHistory | None = None, *, camera_index: int = 0,
                 camera_factory: Callable[[], AbstractContextManager[CameraSource]] | None = None,
                 detector_factory: Callable[[ExitStack], Detectors] | None = None,
                 audio_enabled: bool = False, launch_audio: Callable[[], Player] | None = None,
                 clock: Callable[[], float] = monotonic, utc_now: Callable[[], datetime] = partial(datetime.now, UTC),
                 queue_capacity: int = 256, flush_timeout: float = 1.) -> None:
        if not isfinite(flush_timeout) or flush_timeout < 0:
            raise ValueError("History flush timeout must be finite and nonnegative")
        self._history = history if history is not None else EventHistory()
        self._writer = EventWriter(self._history, capacity=queue_capacity)
        self._camera_factory = camera_factory if camera_factory is not None else partial(Camera, camera_index)
        self._detector_factory = detector_factory
        self._audio_enabled = audio_enabled
        self._launch_audio = launch_audio
        self._clock = clock
        self._utc_now = utc_now
        self._flush_timeout = flush_timeout
        self._lock = Lock()
        self._stop = Event()
        self._calibrate = Event()
        self._thread: Thread | None = None
        self._camera_attached = False
        self._closed = False
        self._frame: CapturedFrame | None = None
        self._status = self._new_status(MonitoringPhase.IDLE)

    def _new_status(self, phase: MonitoringPhase) -> MonitoringStatus:
        return MonitoringStatus(phase, _UNKNOWN_BEHAVIORS, AudioSnapshot(self._audio_enabled, 0, None, None),
                                self._writer.status())

    def start(self) -> bool:
        """Request a new session. False means no new owner was started."""
        with self._lock:
            if self._closed or (self._thread is not None and self._thread.is_alive()):
                return False
            if not _MONITORING_OWNER.acquire(blocking=False):
                self._status = replace(self._status, phase=MonitoringPhase.ERROR,
                                       error="Monitoring or camera already owned")
                return False
            self._status = self._new_status(MonitoringPhase.STARTING)
            self._stop.clear()
            self._calibrate.clear()
            self._thread = Thread(target=self._run, name="driveguard-monitoring", daemon=True)
            try:
                self._thread.start()
            except RuntimeError as error:
                _MONITORING_OWNER.release()
                self._status = replace(self._status, phase=MonitoringPhase.ERROR, error=str(error))
                return False
        return True

    def stop(self, timeout: float = 7.) -> bool:
        """Request stop and wait up to timeout for finalization and the bounded flush attempt."""
        with self._lock:
            thread = self._thread
            if thread is None or not thread.is_alive():
                return True
            if self._status.phase in (MonitoringPhase.STARTING, MonitoringPhase.RUNNING):
                self._status = replace(self._status, phase=MonitoringPhase.STOPPING)
            self._stop.set()
        thread.join(timeout)
        return not thread.is_alive()

    def close(self, timeout: float = 7.) -> bool:
        """Permanently stop the service and its history writer within the caller's budget."""
        deadline = monotonic() + timeout
        with self._lock:
            self._closed = True
        if not self.stop(max(0., deadline - monotonic())):
            return False
        writer_stopped = self._writer.close(max(0., deadline - monotonic()))
        return writer_stopped and not self._camera_attached

    def status(self) -> MonitoringStatus:
        with self._lock:
            state = self._status
        return replace(state, persistence=self._writer.status())

    def latest_frame(self) -> CapturedFrame | None:
        """Read-only in-memory preview input for a later streaming adapter."""
        with self._lock:
            frame = self._frame
        return frame if frame is not None and self._clock() <= frame.captured + CONTINUITY_SECONDS else None

    def request_calibration(self) -> bool:
        with self._lock:
            if self._status.phase is not MonitoringPhase.RUNNING:
                return False
            self._calibrate.set()
            return True

    def list_recent_events(self, limit: int = 50) -> tuple[CompletedEvent, ...]:
        """Control-path query. SQLite errors are local to the history caller."""
        return self._history.list_recent(limit)

    @contextmanager
    def _capture(self) -> Iterator[CameraSource]:
        # Only the owner thread enters this context; keep ownership if release fails.
        context = self._camera_factory()
        camera = context.__enter__()
        self._camera_attached = True
        try:
            yield camera
        finally:
            context.__exit__(None, None, None)
            self._camera_attached = False

    def _player(self, stack: ExitStack) -> Callable[[], Player]:
        if self._launch_audio is not None:
            return self._launch_audio
        try:
            sound = stack.enter_context(temporary_warning_wav())
        except OSError as error:
            message = str(error)

            def unavailable() -> Player:
                raise OSError(message)

            return unavailable
        return partial(play_warning_wav, sound)

    def _record(self, anchor: _SessionClock, result: EngineResult) -> None:
        started = completed = 0
        for item in result.events:
            if item.kind is EventKind.START:
                started += 1
            elif item.kind is EventKind.END:
                completed += 1
                try:
                    event = anchor.completed(item)
                except (ValueError, OverflowError):
                    self._writer.mark_degraded("invalid_event_time", lost=1)
                else:
                    self._writer.offer(event)
        if not (started or completed or result.alerts):
            return
        with self._lock:
            state = self._status
            self._status = replace(state, behaviors=result.snapshots,
                                   confirmed_events=state.confirmed_events + started,
                                   completed_events=state.completed_events + completed,
                                   alert_intents=state.alert_intents + len(result.alerts))

    def _publish(self, result: EngineResult, anchor: _SessionClock, audio: AudioWorker, core: AIPipeline,
                 source: str, frame: CapturedFrame | None = None, raw: FrameResult | None = None) -> None:
        audio_state = audio.snapshot()
        now = self._clock()
        with self._lock:
            if frame is not None or source != "waiting":
                self._frame = frame
            if frame is not None and raw is not None:
                raw_behaviors, raw_sequence = raw.behaviors, raw.sequence
            elif (source == "waiting" and self._frame is not None
                  and now <= self._frame.captured + CONTINUITY_SECONDS):
                raw_behaviors, raw_sequence = self._status.raw_behaviors, self._status.raw_frame_sequence
            else:
                raw_behaviors, raw_sequence = (), None
            self._status = replace(self._status, source=source, audio=audio_state, behaviors=result.snapshots,
                                   calibrated=core.calibration.calibrated,
                                   elapsed_seconds=now - anchor.monotonic_at_start,
                                   raw_behaviors=raw_behaviors, raw_frame_sequence=raw_sequence)

    def _run(self) -> None:
        failure = None
        audio = None
        try:
            if self._stop.is_set():
                return
            with ExitStack() as stack:
                config = AIConfig(yolo_stride=2)
                core = stack.enter_context(AIPipeline(config, clock=self._clock, factory=self._detector_factory))
                audio = stack.enter_context(AudioWorker(enabled=self._audio_enabled, clock=self._clock,
                                                        launch=self._player(stack)))
                engine = TemporalEngine(clock=self._clock, ai_config=config)
                anchor = _SessionClock(self._utc_now().astimezone(UTC), self._clock())
                if self._stop.is_set():
                    return
                monitor = stack.enter_context(WarningMonitor(core, engine, audio, self._capture, clock=self._clock,
                                                              on_result=partial(self._record, anchor)))
                with self._lock:
                    if not self._stop.is_set():
                        self._status = replace(self._status, phase=MonitoringPhase.RUNNING)
                try:
                    while not self._stop.is_set():
                        if self._calibrate.is_set():
                            self._calibrate.clear()
                            core.calibrate()
                        update = monitor.step()
                        self._publish(update.temporal, anchor, audio, core, update.source,
                                      update.frame, update.last_raw)
                        if update.source == "failed":
                            raise RuntimeError(update.message or "Camera unavailable")
                finally:
                    result = monitor.close()
                    if result is not None:
                        self._publish(result, anchor, audio, core, "closed")
        except Exception as error:
            failure = str(error)
        finally:
            self._writer.flush(self._flush_timeout)
            with self._lock:
                if self._closed:
                    self._writer.request_close()
                self._frame = None
                self._status = replace(self._status, phase=MonitoringPhase.ERROR if failure is not None
                                       else MonitoringPhase.IDLE, error=failure, behaviors=_UNKNOWN_BEHAVIORS,
                                       raw_behaviors=(), raw_frame_sequence=None,
                                       calibrated=False, audio=audio.snapshot() if audio is not None else self._status.audio)
            if not self._camera_attached:
                _MONITORING_OWNER.release()
