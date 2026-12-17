"""Single-caller integration of capture, AI Core, temporal state and audio."""
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from time import monotonic
from typing import ParamSpec, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..ai.pipeline import AIPipeline
from ..ai.types import FrameInput, FrameResult
from .audio import AudioWorker
from .engine import TemporalEngine
from .types import EngineResult

CAMERA_POLL_SECONDS = 0.025
CAMERA_IDLE_TIMEOUT = 12.0
P = ParamSpec("P")
T = TypeVar("T")


class CapturedFrame(Protocol):
    @property
    def sequence(self) -> int: ...
    @property
    def captured(self) -> float: ...
    @property
    def pixels(self) -> NDArray[np.uint8]: ...


class CameraSource(Protocol):
    def poll(self, sequence: int, *, timeout: float) -> CapturedFrame | None: ...


@dataclass(frozen=True, slots=True)
class MonitoringUpdate:
    temporal: EngineResult
    last_raw: FrameResult | None
    source: str
    frame: CapturedFrame | None = None
    processing_ms: float | None = None
    message: str | None = None


class WarningMonitor:
    """Own the camera context and engine session, used by one calling thread."""

    def __init__(self, core: AIPipeline, engine: TemporalEngine, audio: AudioWorker,
                 camera: Callable[[], AbstractContextManager[CameraSource]], *,
                 clock: Callable[[], float] = monotonic, measure: bool = False,
                 on_result: Callable[[EngineResult], None] | None = None) -> None:
        self._core = core
        self._engine = engine
        self._audio = audio
        self._camera_factory = camera
        self._clock = clock
        self._on_result = on_result
        self._resources = ExitStack()
        self._camera: CameraSource | None = None
        self._recovery_used = False
        self._closed = False
        self._sequence = 0
        self._last_frame_at = 0.0
        self._boundary: float | None = None
        self._resolution: tuple[int, int] | None = None
        self._last_raw: FrameResult | None = None
        self.timings_ms: dict[str, float] | None = {} if measure else None

    def _timed(self, stage: str, operation: Callable[P, T], /,
               *args: P.args, **kwargs: P.kwargs) -> T:
        if self.timings_ms is None:
            return operation(*args, **kwargs)
        started = self._clock()
        try:
            return operation(*args, **kwargs)
        finally:
            self.timings_ms[stage] = (self._clock() - started) * 1000

    def __enter__(self) -> "WarningMonitor":
        self._start_camera()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _start_camera(self) -> None:
        self._camera = self._resources.enter_context(self._camera_factory())
        self._sequence = 0
        self._last_frame_at = self._clock()

    def _deliver(self, result: EngineResult) -> None:
        self._timed("audio_dispatch", self._audio.apply, result)
        if self._on_result is not None:
            self._on_result(result)

    def _interrupt(self) -> EngineResult:
        result = self._timed("temporal_interrupt", self._engine.accept, self._core.interrupt())
        self._deliver(result)
        self._boundary = self._clock()
        self._resolution = None
        return result

    def _recover(self, error: Exception) -> MonitoringUpdate:
        self._camera = None
        # On a join failure ExitStack propagates the error and no replacement is opened.
        try:
            result = self._interrupt()
        finally:
            self._resources.close()
        if self._recovery_used:
            return MonitoringUpdate(result, self._last_raw, "failed", message=str(error))
        self._recovery_used = True
        self._start_camera()
        return MonitoringUpdate(result, self._last_raw, "recovering", message=str(error))

    def close(self) -> EngineResult | None:
        if self._closed:
            return None
        self._closed = True
        self._camera = None
        try:
            result = self._engine.end_session()
            self._deliver(result)
            return result
        finally:
            self._resources.close()

    def _waiting(self) -> MonitoringUpdate:
        result = self._timed("temporal_tick", self._engine.tick)
        self._deliver(result)
        return MonitoringUpdate(result, self._last_raw, "waiting")

    def step(self) -> MonitoringUpdate:
        camera = self._camera
        if camera is None:
            raise RuntimeError("Warning monitor has no open camera")
        if self.timings_ms is not None:
            self.timings_ms.clear()
        try:
            frame = self._timed("camera_poll", camera.poll, self._sequence, timeout=CAMERA_POLL_SECONDS)
        except Exception as error:
            return self._recover(error)

        now = self._clock()
        if frame is None or frame.sequence <= self._sequence:
            if now >= self._last_frame_at + CAMERA_IDLE_TIMEOUT:
                return self._recover(RuntimeError("Timed out waiting for webcam frame"))
            return self._waiting()

        self._sequence = frame.sequence
        self._last_frame_at = now
        if self._boundary is not None and frame.captured <= self._boundary:
            return self._waiting()
        resolution = tuple(frame.pixels.shape[:2])
        if self._resolution is not None and self._resolution != resolution:
            result = self._interrupt()
            return MonitoringUpdate(result, self._last_raw, "reset", message="resolution_changed")
        self._resolution = resolution

        if self.timings_ms is not None:
            self.timings_ms["frame_age"] = (self._clock() - frame.captured) * 1000
        self._last_raw = self._timed("ai_pipeline", self._core.process,
                                    FrameInput(frame.sequence, frame.captured, frame.pixels))
        result = self._timed("temporal_accept", self._engine.accept, self._last_raw)
        processing_ms = (self._clock() - frame.captured) * 1000
        self._deliver(result)
        return MonitoringUpdate(result, self._last_raw, "live", frame, processing_ms)
