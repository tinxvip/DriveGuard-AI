"""One webcam owner publishes a single latest frame in memory."""
from dataclasses import dataclass
from threading import Condition, Event, Thread
from time import monotonic

import cv2
from numpy import generic
from numpy.typing import NDArray

BACKENDS = {"avfoundation": cv2.CAP_AVFOUNDATION, "auto": cv2.CAP_ANY}
Array = NDArray[generic]


@dataclass(frozen=True)
class Frame:
    sequence: int
    captured: float
    pixels: Array


class Camera:
    def __init__(self, index: int, backend: str = "avfoundation", attempts: int = 2) -> None:
        self.index = index
        self.backend = backend
        self.attempts = attempts
        self.active_backend: str | None = None
        self.resolution_mode: str | None = None
        self.startup_errors: list[str] = []
        self.condition = Condition()
        self.stop = Event()
        self.latest: Frame | None = None
        self.failure: Exception | None = None
        self.worker = Thread(target=self.capture, name="m02-camera", daemon=True)

    def __enter__(self) -> "Camera":
        self.worker.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.worker.join(timeout=5)
        if self.worker.is_alive():
            raise RuntimeError("Camera worker did not stop within 5 seconds")

    def capture(self) -> None:
        try:
            for attempt in range(1, self.attempts + 1):
                if self.stop.is_set():
                    return
                try:
                    self.capture_once(configure_resolution=attempt == 1)
                    return
                except (RuntimeError, cv2.error) as error:
                    if self.latest is not None or self.stop.is_set():
                        raise
                    self.startup_errors.append(f"attempt {attempt}: {error}")
                    if attempt < self.attempts:
                        self.stop.wait(0.25)
            raise RuntimeError(
                f"Camera {self.index} ({self.backend}): {'; '.join(self.startup_errors)}. "
                "Check macOS camera permission and close other camera apps."
            )
        except Exception as error:
            with self.condition:
                self.failure = error
                self.condition.notify()

    def capture_once(self, *, configure_resolution: bool) -> None:
        camera = cv2.VideoCapture()
        try:
            if not camera.open(self.index, BACKENDS[self.backend]):
                raise RuntimeError("could not open camera")
            self.active_backend = camera.getBackendName()
            reported = (camera.get(cv2.CAP_PROP_FRAME_WIDTH), camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.resolution_mode = "native"
            if configure_resolution and reported != (640, 480):
                width_set = camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                height_set = camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.resolution_mode = "requested" if width_set and height_set else "request-rejected"
            deadline = monotonic() + 2
            sequence = 0
            while not self.stop.is_set():
                ok, pixels = camera.read()
                captured = monotonic()
                if not ok or pixels is None or not pixels.size:
                    if sequence == 0 and captured < deadline:
                        self.stop.wait(0.05)
                        continue
                    raise RuntimeError("camera opened but failed to read a frame")
                sequence += 1
                with self.condition:
                    self.latest = Frame(sequence, captured, pixels)
                    self.condition.notify()
        finally:
            camera.release()

    def next(self, sequence: int) -> Frame:
        frame = self.poll(sequence, timeout=12)
        if frame is None:
            raise RuntimeError("Timed out waiting for webcam frame")
        return frame

    def poll(self, sequence: int, *, timeout: float) -> Frame | None:
        """Wait for a newer frame, returning None only when the wait expires."""
        with self.condition:
            def ready() -> bool:
                return self.failure is not None or (
                    self.latest is not None and self.latest.sequence > sequence
                )

            if not self.condition.wait_for(ready, timeout=timeout):
                return None
            if self.failure is not None:
                raise self.failure
            assert self.latest is not None
            return self.latest
