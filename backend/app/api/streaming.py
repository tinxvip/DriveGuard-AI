"""A single in-memory JPEG slot shared by asynchronous MJPEG consumers."""
import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from time import monotonic

import cv2

from ..warnings.engine import CONTINUITY_SECONDS
from ..warnings.monitoring import CapturedFrame

MEDIA_TYPE = "multipart/x-mixed-replace; boundary=frame"


def encode_jpeg(frame: CapturedFrame) -> bytes | None:
    ok, encoded = cv2.imencode(".jpg", frame.pixels)
    return encoded.tobytes() if ok else None


@dataclass(frozen=True, slots=True)
class _EncodedFrame:
    generation: int
    captured: float
    part: bytes


class LatestJpeg:
    """The producer and subscribers share one event loop; encoding uses a thread."""

    def __init__(self, source: Callable[[], CapturedFrame | None], *,
                 encode: Callable[[CapturedFrame], bytes | None] = encode_jpeg,
                 clock: Callable[[], float] = monotonic, interval: float = .04) -> None:
        self._source = source
        self._encode = encode
        self._clock = clock
        self._interval = interval
        self._session = 0
        self._generation = 0
        self._key: tuple[int, float] | None = None
        self._latest: _EncodedFrame | None = None
        self._changed = asyncio.Event()
        self._closed = False

    def _signal(self) -> None:
        previous, self._changed = self._changed, asyncio.Event()
        previous.set()

    def invalidate(self) -> None:
        self._session += 1
        self._key = None
        self._discard()

    def _discard(self) -> None:
        # End an active stream on frame loss without ending a session's JPEG wait.
        self._generation += 1
        self._latest = None
        self._signal()

    def close(self) -> None:
        self._closed = True
        self.invalidate()

    def _fresh(self) -> _EncodedFrame | None:
        latest = self._latest
        if latest is not None and self._clock() <= latest.captured + CONTINUITY_SECONDS:
            return latest
        return None

    async def refresh(self) -> None:
        if self._closed:
            return
        frame = self._source()
        if frame is None:
            if self._key is not None:
                self._key = None
                self._discard()
            return
        key = frame.sequence, frame.captured
        if self._key == key:
            return
        generation, self._key = self._generation, key
        try:
            jpeg = await asyncio.to_thread(self._encode, frame)
        except cv2.error:
            jpeg = None
        if generation != self._generation:
            return
        if self._source() is None:
            self._key = None
            self._discard()
        elif jpeg and self._clock() <= frame.captured + CONTINUITY_SECONDS:
            header = (f"--frame\r\nContent-Type: image/jpeg\r\n"
                      f"Content-Length: {len(jpeg)}\r\n\r\n").encode("ascii")
            self._latest = _EncodedFrame(generation, frame.captured, header + jpeg + b"\r\n")
            self._signal()
        elif self._fresh() is None:
            self._discard()

    async def run(self) -> None:
        while not self._closed:
            await self.refresh()
            await asyncio.sleep(self._interval)

    async def first_frame(self, timeout: float = 4.) -> _EncodedFrame | None:
        session = self._session
        try:
            async with asyncio.timeout(timeout):
                while not self._closed and session == self._session:
                    frame = self._fresh()
                    if frame is not None:
                        return frame
                    await self._changed.wait()
        except TimeoutError:
            pass
        return None

    async def parts(self, first: _EncodedFrame) -> AsyncIterator[bytes]:
        sent = None
        while not self._closed and first.generation == self._generation:
            latest = self._fresh()
            if latest is None:
                break
            if latest is sent:
                await self._changed.wait()
            else:
                sent = latest
                yield latest.part
        yield b"--frame--\r\n"
