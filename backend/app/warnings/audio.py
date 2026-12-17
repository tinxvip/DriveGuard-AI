"""Serialize short, local alerts in an audio worker owned by the preview."""
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from math import sin, tau
from pathlib import Path
from struct import pack
from subprocess import DEVNULL, Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from threading import Condition, Thread
from time import monotonic
from typing import Protocol
import wave

from .types import AlertIntent, EngineResult, EventKind

_QUEUE_CAPACITY = 2
_MAX_AGE = 1.0
_PLAY_TIMEOUT = 2.0
_POLL_INTERVAL = 0.02
_STOP_GRACE = 0.2


class Player(Protocol):
    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


def _play_file(path: str | Path) -> Player:
    return Popen(("/usr/bin/afplay", str(path)),
                 stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL)


def play_tink() -> Player:
    return _play_file("/System/Library/Sounds/Tink.aiff")


def play_warning_wav(path: Path) -> Player:
    return _play_file(path)


@contextmanager
def temporary_warning_wav() -> Iterator[Path]:
    """Create the preview's double beep, kept alive by the caller across playback."""
    rate = 48_000
    tone_frames = 10_560
    gap_frames = 8_640
    fade_frames = 480
    peak = round(0.6 * 32_767)
    with TemporaryDirectory(prefix="driveguard-warning-") as directory:
        path = Path(directory) / "warning.wav"
        samples = bytearray()
        for frequency in (880, 1046):
            if samples:
                samples.extend(bytes(2 * gap_frames))
            step = tau * frequency / rate
            for index in range(tone_frames):
                fade = min(1.0, index / fade_frames, (tone_frames - 1 - index) / fade_frames)
                samples.extend(pack("<h", round(peak * fade * sin(step * index))))
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            output.writeframes(samples)
        yield path


class AudioState(str, Enum):
    QUEUED = "queued"
    PLAYING = "playing"
    COMPLETED = "completed"
    MUTED = "muted"
    DROPPED = "dropped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class AudioStatus:
    intent: AlertIntent
    state: AudioState
    reason: str | None = None
    launch_latency_ms: float | None = None


@dataclass(frozen=True, slots=True)
class AudioSnapshot:
    enabled: bool
    queued: int
    active: AudioStatus | None
    latest: AudioStatus | None


@dataclass(slots=True)
class _Playback:
    status: AudioStatus
    cancelled: tuple[AudioState, str] | None = None


class AudioWorker:
    """Accept engine results without waiting for process launch, playback or reap."""

    def __init__(self, *, enabled: bool = False, clock: Callable[[], float] = monotonic,
                 launch: Callable[[], Player] = play_tink) -> None:
        self._enabled = enabled
        self._clock = clock
        self._launch = launch
        self._wake = Condition()
        self._queue: deque[AlertIntent] = deque()
        self._seen: set[str] = set()
        self._events: set[str] = set()
        self._active: _Playback | None = None
        self._latest: AudioStatus | None = None
        self._closed = False
        self._cleanup_failed = False
        self._worker = Thread(target=self._run, name="driveguard-audio")
        self._worker.start()

    def __enter__(self) -> "AudioWorker":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def snapshot(self) -> AudioSnapshot:
        with self._wake:
            active = self._active.status if self._active else None
            return AudioSnapshot(self._enabled, len(self._queue), active, self._latest)

    def _report(self, intent: AlertIntent, state: AudioState, reason: str | None = None,
                launch_latency_ms: float | None = None) -> AudioStatus:
        self._latest = AudioStatus(intent, state, reason, launch_latency_ms)
        self._wake.notify_all()
        return self._latest

    def _cancel(self, state: AudioState, reason: str, *, event_id: str | None = None) -> None:
        retained: deque[AlertIntent] = deque()
        for intent in self._queue:
            if event_id is None or intent.event_id == event_id:
                self._report(intent, state, reason)
            else:
                retained.append(intent)
        self._queue = retained
        job = self._active
        if job and job.cancelled is None and (event_id is None or job.status.intent.event_id == event_id):
            job.cancelled = (state, reason)
        self._wake.notify_all()

    def set_enabled(self, enabled: bool) -> None:
        with self._wake:
            if self._closed:
                return
            self._enabled = enabled
            if not enabled:
                self._cancel(AudioState.MUTED, "muted")

    def _ineligible(self, intent: AlertIntent, now: float) -> tuple[AudioState, str] | None:
        if self._closed:
            return AudioState.DROPPED, "shutdown"
        if not self._enabled:
            return AudioState.MUTED, "muted"
        if self._cleanup_failed:
            return AudioState.FAILED, "player_cleanup_failed"
        if intent.event_id not in self._events:
            return AudioState.DROPPED, "event_closed"
        if now >= intent.issued_monotonic + _MAX_AGE:
            return AudioState.DROPPED, "expired"
        return None

    def apply(self, result: EngineResult) -> None:
        with self._wake:
            if self._closed:
                return
            for event in result.events:
                if event.kind is EventKind.START:
                    self._events.add(event.event_id)
                elif event.kind is EventKind.END:
                    self._events.discard(event.event_id)
                    self._cancel(AudioState.DROPPED, "event_closed", event_id=event.event_id)
            if not result.alerts:
                return
            # Reclaim expired slots even while the current sound is still playing.
            now = self._clock()
            while self._queue and now >= self._queue[0].issued_monotonic + _MAX_AGE:
                self._report(self._queue.popleft(), AudioState.DROPPED, "expired")
            for intent in result.alerts:
                if intent.intent_id in self._seen:
                    continue
                self._seen.add(intent.intent_id)
                rejected = self._ineligible(intent, now)
                if rejected:
                    self._report(intent, *rejected)
                elif len(self._queue) == _QUEUE_CAPACITY:
                    self._report(intent, AudioState.DROPPED, "queue_full")
                else:
                    self._queue.append(intent)
                    self._report(intent, AudioState.QUEUED)

    def close(self) -> None:
        with self._wake:
            self._closed = True
            self._cancel(AudioState.DROPPED, "shutdown")
        self._worker.join()

    def _run(self) -> None:
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._closed or bool(self._queue))
                if self._closed:
                    return
                intent = self._queue.popleft()
                job = self._active = _Playback(AudioStatus(intent, AudioState.QUEUED))
            self._play(job)

    def _finish(self, job: _Playback, state: AudioState, reason: str | None = None) -> None:
        with self._wake:
            if job.cancelled:
                state, reason = job.cancelled
            self._active = None
            self._report(job.status.intent, state, reason, job.status.launch_latency_ms)

    def _play(self, job: _Playback) -> None:
        intent = job.status.intent
        with self._wake:
            started = self._clock()
            rejected = job.cancelled or self._ineligible(intent, started)
        if rejected:
            self._finish(job, *rejected)
            return

        # Spawn without holding the lock. END/mute during spawn marks the job for
        # cancellation and the worker stops the owned process as soon as it has a handle.
        player = None
        state, reason = AudioState.FAILED, None
        try:
            player = self._launch()
            with self._wake:
                launched = self._clock()
                rejected = job.cancelled or self._ineligible(intent, launched)
                if not rejected:
                    job.status = self._report(intent, AudioState.PLAYING,
                                              launch_latency_ms=(launched - intent.issued_monotonic) * 1000)
            if rejected:
                state, reason = rejected
            else:
                state, reason = self._wait_for_player(job, player, started + _PLAY_TIMEOUT)
        except Exception as error:
            state, reason = AudioState.FAILED, f"player_error: {error}"
        finally:
            try:
                if player is not None:
                    self._reap(player)
            except Exception as error:
                state, reason = AudioState.FAILED, f"player_cleanup: {error}"
                with self._wake:
                    self._cleanup_failed = True
                    job.cancelled = None
                    while self._queue:
                        self._report(self._queue.popleft(), AudioState.FAILED, "player_cleanup_failed")
            self._finish(job, state, reason)

    def _wait_for_player(self, job: _Playback, player: Player,
                         deadline: float) -> tuple[AudioState, str | None]:
        while True:
            code = player.poll()
            with self._wake:
                if job.cancelled:
                    return job.cancelled
                if code is not None:
                    if code == 0:
                        return AudioState.COMPLETED, None
                    return AudioState.FAILED, f"exit_code_{code}"
                remaining = deadline - self._clock()
                if remaining <= 0:
                    return AudioState.FAILED, "player_timeout"
                self._wake.wait(min(remaining, _POLL_INTERVAL))

    @staticmethod
    def _reap(player: Player) -> None:
        try:
            if player.poll() is None:
                player.terminate()
            player.wait(timeout=_STOP_GRACE)
        except TimeoutExpired:
            player.kill()
            player.wait()
        except ProcessLookupError:
            player.wait()
