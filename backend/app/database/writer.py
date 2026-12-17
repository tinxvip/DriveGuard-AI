"""Bounded, non-blocking submission to one SQLite writer thread."""
from collections import deque
from dataclasses import dataclass
from threading import Condition, Thread

from .events import CompletedEvent, EventHistory


@dataclass(frozen=True, slots=True)
class PersistenceStatus:
    ready: bool
    degraded: bool
    pending: int
    lost_events: int
    last_error: str | None


class EventWriter:
    def __init__(self, history: EventHistory, *, capacity: int = 256) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("History queue capacity must be a positive integer")
        self._history = history
        self._capacity = capacity
        self._queue: deque[CompletedEvent] = deque()
        self._lock = Condition()
        self._writing = False
        self._closing = False
        self._unavailable = False
        self._ready = False
        self._lost_events = 0
        self._last_error: str | None = None
        self._thread = Thread(target=self._run, name="driveguard-history", daemon=True)
        self._thread.start()

    def offer(self, event: CompletedEvent) -> bool:
        with self._lock:
            if self._unavailable or self._closing:
                self._flag("history_unavailable", lost=1)
                return False
            if len(self._queue) >= self._capacity:
                self._flag("queue_full", lost=1)
                return False
            self._queue.append(event)
            self._lock.notify_all()
            return True

    def _flag(self, reason: str, *, lost: int = 0) -> None:
        self._last_error = reason
        self._lost_events += lost

    def mark_degraded(self, reason: str, *, lost: int = 0) -> None:
        with self._lock:
            self._flag(reason, lost=lost)

    def status(self) -> PersistenceStatus:
        with self._lock:
            return PersistenceStatus(self._ready, self._last_error is not None,
                                     len(self._queue) + int(self._writing), self._lost_events, self._last_error)

    def flush(self, timeout: float) -> bool:
        """Wait on the control path for accepted work, including one in-flight write."""
        with self._lock:
            drained = self._lock.wait_for(lambda: not self._queue and not self._writing, timeout)
            if not drained:
                self._flag("flush_timeout")
            return drained

    def request_close(self) -> None:
        with self._lock:
            self._closing = True
            self._lock.notify_all()

    def close(self, timeout: float) -> bool:
        self.request_close()
        self._thread.join(timeout)
        if self._thread.is_alive():
            self.mark_degraded("flush_timeout")
            return False
        return True

    def _run(self) -> None:
        try:
            self._history.initialize()
        except Exception:
            with self._lock:
                self._unavailable = True
                self._flag("initialize_failed", lost=len(self._queue))
                self._queue.clear()
                self._lock.notify_all()
            return

        with self._lock:
            self._ready = True
        while True:
            with self._lock:
                self._lock.wait_for(lambda: bool(self._queue) or self._closing)
                if not self._queue:
                    return
                event = self._queue.popleft()
                self._writing = True
            try:
                self._history.insert(event)
            except Exception:
                self.mark_degraded("write_failed", lost=1)
            finally:
                with self._lock:
                    self._writing = False
                    self._lock.notify_all()
