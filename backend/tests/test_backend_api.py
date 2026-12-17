"""Exercise HTTP and multipart ASGI delivery without opening a camera."""
import asyncio
import sqlite3
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import monotonic
from unittest.mock import Mock, patch

import httpx
import numpy as np

from backend.app.ai.types import Behavior, BehaviorResult, Signal
from backend.app.api.streaming import LatestJpeg, encode_jpeg
from backend.app.database.events import CompletedEvent, EventHistory
from backend.app.database.writer import PersistenceStatus
from backend.app.main import create_app, main
from backend.app.services.monitoring import MonitoringPhase, MonitoringStatus
from backend.app.warnings.audio import AudioSnapshot, AudioState, AudioStatus
from backend.app.warnings.types import AlertIntent, BehaviorSnapshot, WarningState
from backend.tests.test_warning_monitoring import Frame


class FakeMonitoring:
    def __init__(self, history):
        self.history = history
        self.state = MonitoringStatus(MonitoringPhase.IDLE, (), AudioSnapshot(False, 0, None, None),
                                      PersistenceStatus(True, False, 0, 0, None))
        self.frame = None
        self.fail_start = False
        self.release_incomplete = False
        self.stop_entered, self.release_stop = Event(), Event()
        self.release_stop.set()
        self.opened = self.stopped = self.closed = self.calibrations = 0

    def start(self):
        if self.fail_start:
            self.state = replace(self.state, phase=MonitoringPhase.ERROR, error="Camera unavailable")
            return False
        if self.state.phase is not MonitoringPhase.IDLE:
            return False
        self.opened += 1
        self.state = replace(self.state, phase=MonitoringPhase.RUNNING)
        return True

    def stop(self):
        if self.state.phase is MonitoringPhase.IDLE:
            return True
        self.stopped += 1
        self.state = replace(self.state, phase=MonitoringPhase.STOPPING)
        self.stop_entered.set()
        if not self.release_stop.wait(2):
            return False
        self.frame = None
        if self.release_incomplete:
            self.state = replace(self.state, phase=MonitoringPhase.ERROR, error="Camera worker did not release")
        else:
            self.state = replace(self.state, phase=MonitoringPhase.IDLE)
        return True

    def close(self):
        self.closed += 1
        return self.stop() and self.state.phase is MonitoringPhase.IDLE

    def request_calibration(self):
        if self.state.phase is not MonitoringPhase.RUNNING:
            return False
        self.calibrations += 1
        return True

    def status(self):
        return self.state

    def latest_frame(self):
        return self.frame

    def list_recent_events(self, limit):
        return self.history.list_recent(limit)


class BackendApiTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "monitoring.sqlite3"
        self.history = EventHistory(path)
        self.history.initialize()
        self.service = FakeMonitoring(self.history)
        self.factory = Mock(return_value=self.service)
        self.app = create_app(self.factory)
        self.factory.assert_not_called()
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1"))

    async def test_health_and_idle_status_do_not_start_camera(self):
        response = await self.client.get("/api/health")
        self.assertEqual(200, response.status_code)
        self.assertEqual("ok", response.json()["status"])
        self.assertEqual("idle", response.json()["monitoring_phase"])
        state = (await self.client.get("/api/monitoring/status")).json()
        self.assertEqual(["B01", "B02", "B03", "B04"], [item["behavior_code"] for item in state["behaviors"]])
        self.assertTrue(all(item["raw_signal"] == item["temporal_state"] == "UNKNOWN" for item in state["behaviors"]))
        self.assertEqual(0, self.service.opened)
        self.factory.assert_called_once()

    async def test_start_stop_calibration_and_repeated_requests(self):
        rejected = await self.client.post("/api/monitoring/calibrate")
        self.assertEqual(409, rejected.status_code)
        accepted = await self.client.post("/api/monitoring/start")
        self.assertEqual(202, accepted.status_code)
        self.assertEqual("running", accepted.json()["phase"])
        self.assertEqual(200, (await self.client.post("/api/monitoring/start")).status_code)
        self.assertEqual(1, self.service.opened)
        self.assertEqual(202, (await self.client.post("/api/monitoring/calibrate")).status_code)
        self.assertEqual(1, self.service.calibrations)
        stopped = await self.client.post("/api/monitoring/stop")
        self.assertEqual(200, stopped.status_code)
        self.assertEqual("idle", stopped.json()["phase"])
        self.assertEqual(200, (await self.client.post("/api/monitoring/stop")).status_code)
        self.assertEqual(1, self.service.stopped)

    async def test_conflicting_start_and_calibration_while_stop_is_in_progress(self):
        await self.client.post("/api/monitoring/start")
        self.service.release_stop.clear()
        stop = asyncio.create_task(self.client.post("/api/monitoring/stop"))
        try:
            self.assertTrue(await asyncio.to_thread(self.service.stop_entered.wait, 1))
            self.assertEqual(409, (await self.client.post("/api/monitoring/start")).status_code)
            self.assertEqual(409, (await self.client.post("/api/monitoring/calibrate")).status_code)
            self.assertEqual(202, (await self.client.post("/api/monitoring/stop")).status_code)
            self.assertEqual("stopping", (await self.client.get("/api/monitoring/status")).json()["phase"])
            self.assertEqual(409, (await self.client.get("/api/video/stream")).status_code)
        finally:
            self.service.release_stop.set()
            response = await stop
        self.assertEqual(200, response.status_code)
        self.assertEqual(1, self.service.stopped)

    async def test_status_serializes_raw_temporal_event_audio_and_persistence(self):
        behavior = Behavior.PHONE_USAGE
        intent = AlertIntent("intent:7", "event:6", behavior, 15., 5.)
        self.service.state = replace(
            self.service.state, phase=MonitoringPhase.RUNNING, source="live",
            raw_behaviors=(BehaviorResult(behavior, Signal.YES, "opposing_fingers"),),
            raw_frame_sequence=42, confirmed_events=3, completed_events=2, alert_intents=1,
            behaviors=(BehaviorSnapshot(behavior, WarningState.CONFIRMED, "opposing_fingers",
                                        13., 12., 3., "event:6"),),
            audio=AudioSnapshot(True, 0, AudioStatus(intent, AudioState.PLAYING), None),
            persistence=PersistenceStatus(True, True, 1, 2, "queue_full"),
        )
        response = await self.client.get("/api/monitoring/status")
        self.assertEqual(200, response.status_code)
        state = response.json()
        self.assertEqual({"behavior_code": "B01", "raw_signal": "YES", "raw_reason": "opposing_fingers",
                          "temporal_state": "CONFIRMED", "temporal_reason": "opposing_fingers",
                          "yes_duration_seconds": 3.0, "event_id": "event:6"}, state["behaviors"][0])
        self.assertEqual(42, state["raw_frame_sequence"])
        self.assertEqual((3, 2, 1), (state["confirmed_events"], state["completed_events"], state["alert_intents"]))
        self.assertEqual("playing", state["audio"]["active"]["state"])
        self.assertEqual("intent:7", state["audio"]["active"]["intent"]["intent_id"])
        self.assertTrue(state["persistence"]["degraded"])
        self.assertEqual("queue_full", state["persistence"]["last_error"])

    async def test_history_uses_temporary_store_and_validates_limit(self):
        for name in ("event:1", "event:2"):
            self.history.insert(CompletedEvent(name, "B02", "2026-12-17T08:00:00.000000Z",
                                               "2026-12-17T08:00:00.250000Z", 250))
        self.assertEqual(2, len((await self.client.get("/api/events")).json()["items"]))
        response = await self.client.get("/api/events?limit=1")
        self.assertEqual({"items": [{"id": "event:2", "behavior_code": "B02",
                                     "started_at": "2026-12-17T08:00:00.000000Z",
                                     "ended_at": "2026-12-17T08:00:00.250000Z", "duration_ms": 250}]},
                         response.json())
        for limit in (0, 201, "invalid"):
            with self.subTest(limit=limit):
                self.assertEqual(422, (await self.client.get(f"/api/events?limit={limit}")).status_code)
        with patch.object(self.service, "list_recent_events", side_effect=sqlite3.OperationalError("busy")):
            self.assertEqual(503, (await self.client.get("/api/events")).status_code)
            self.assertEqual(200, (await self.client.get("/api/health")).status_code)

    async def test_stopped_unavailable_and_incompletely_released_camera(self):
        self.assertEqual(409, (await self.client.get("/api/video/stream")).status_code)
        await self.client.post("/api/monitoring/start")
        self.assertEqual(503, (await self.client.get("/api/video/stream")).status_code)
        self.service.release_incomplete = True
        self.assertEqual(503, (await self.client.post("/api/monitoring/stop")).status_code)
        self.assertEqual(503, (await self.client.post("/api/monitoring/start")).status_code)
        self.service.fail_start = True
        response = await self.client.post("/api/monitoring/start")
        self.assertEqual({"detail": "Camera unavailable"}, response.json())
        self.assertEqual(503, response.status_code)
        self.assertEqual(503, (await self.client.get("/api/video/stream")).status_code)

    async def connect_video(self, hold=None, *, disconnect=False):
        incoming = asyncio.Queue()
        outgoing = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": b"", "more_body": False})

        async def send(message):
            outgoing.put_nowait(message)
            if message.get("body", b"").startswith(b"--frame\r\n"):
                if disconnect:
                    raise BrokenPipeError("test client disconnected")
                if hold:
                    await hold.wait()

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
                 "method": "GET", "scheme": "http", "path": "/api/video/stream", "root_path": "",
                 "query_string": b"", "headers": [], "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000)}
        task = asyncio.create_task(self.app(scope, incoming.get, send))

        async def cleanup():
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.addAsyncCleanup(cleanup)
        return outgoing, task

    @staticmethod
    async def message(queue):
        return await asyncio.wait_for(queue.get(), timeout=2)

    def set_frame(self, number):
        self.service.frame = Frame(number, monotonic(), np.full((16, 16, 3), number * 30, np.uint8))

    async def connect_waiting_video(self):
        feed = self.app.state.runtime.stream
        waiting = asyncio.Event()
        wait = feed._changed.wait

        async def observe_wait():
            waiting.set()
            return await wait()

        with patch.object(feed._changed, "wait", side_effect=observe_wait):
            queue, task = await self.connect_video()
            await asyncio.wait_for(waiting.wait(), 1)
        self.assertTrue(queue.empty())
        return queue, task

    async def test_mjpeg_waits_from_starting_for_first_jpeg_without_blocking_api(self):
        self.assertEqual(202, (await self.client.post("/api/monitoring/start")).status_code)
        self.service.state = replace(self.service.state, phase=MonitoringPhase.STARTING)
        queue, task = await self.connect_waiting_video()
        health = await asyncio.wait_for(self.client.get("/api/health"), 1)
        self.assertEqual("starting", health.json()["monitoring_phase"])
        self.assertEqual(200, (await self.client.post("/api/monitoring/start")).status_code)
        self.assertEqual(1, self.service.opened)
        self.service.state = replace(self.service.state, phase=MonitoringPhase.RUNNING)
        self.set_frame(1)
        self.assertEqual(200, (await self.message(queue))["status"])
        self.assertTrue((await self.message(queue))["body"].startswith(b"--frame\r\n"))
        self.assertEqual(200, (await self.client.post("/api/monitoring/stop")).status_code)
        await asyncio.wait_for(task, 1)

    async def test_mjpeg_first_jpeg_timeout_returns_503(self):
        await self.client.post("/api/monitoring/start")
        started = monotonic()
        response = await asyncio.wait_for(self.client.get("/api/video/stream"), 6)
        self.assertGreaterEqual(monotonic() - started, 4.)
        self.assertEqual(503, response.status_code)
        self.assertEqual({"detail": "Camera frame unavailable"}, response.json())
        self.assertEqual("running", (await self.client.get("/api/monitoring/status")).json()["phase"])

    async def test_stop_interrupts_jpeg_wait_before_next_session(self):
        await self.client.post("/api/monitoring/start")
        waiting, task = await self.connect_waiting_video()
        self.service.release_stop.clear()
        stop = asyncio.create_task(self.client.post("/api/monitoring/stop"))
        try:
            self.assertTrue(await asyncio.to_thread(self.service.stop_entered.wait, 1))
            self.assertEqual(409, (await self.message(waiting))["status"])
            self.assertIn(b"Monitoring is stopped or stopping", (await self.message(waiting))["body"])
            await asyncio.wait_for(task, 1)
            self.assertEqual("stopping", (await self.client.get("/api/monitoring/status")).json()["phase"])
            self.assertEqual(409, (await self.client.post("/api/monitoring/start")).status_code)
        finally:
            self.service.release_stop.set()
            response = await stop
        self.assertEqual(200, response.status_code)
        self.assertEqual(202, (await self.client.post("/api/monitoring/start")).status_code)
        next_stream, next_task = await self.connect_waiting_video()
        self.set_frame(1)
        self.assertEqual(200, (await self.message(next_stream))["status"])
        self.assertTrue((await self.message(next_stream))["body"].startswith(b"--frame\r\n"))
        self.assertTrue(waiting.empty())
        await self.client.post("/api/monitoring/stop")
        await asyncio.wait_for(next_task, 1)

    async def test_mjpeg_shares_encoded_parts_and_skips_backlog_for_slow_client(self):
        await self.client.post("/api/monitoring/start")
        encoder_threads = []

        def encode(frame):
            encoder_threads.append(get_ident())
            return encode_jpeg(frame)

        runtime = self.app.state.runtime
        with patch.object(runtime.stream, "_encode", side_effect=encode) as encoder:
            self.set_frame(1)
            hold = asyncio.Event()
            slow, slow_task = await self.connect_video(hold)
            fast, fast_task = await self.connect_video()
            for queue in (slow, fast):
                start = await self.message(queue)
                self.assertEqual(200, start["status"])
                self.assertEqual(b"multipart/x-mixed-replace; boundary=frame", dict(start["headers"])[b"content-type"])
                self.assertEqual(b"no-store", dict(start["headers"])[b"cache-control"])
            first_slow, first_fast = await self.message(slow), await self.message(fast)
            self.assertIs(first_slow["body"], first_fast["body"])
            part_header, jpeg = first_fast["body"].split(b"\r\n\r\n", 1)
            self.assertIn(f"Content-Length: {len(jpeg) - 2}".encode(), part_header)
            self.assertIn(b"Content-Type: image/jpeg", part_header)
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))
            self.set_frame(2)
            fast_second = (await self.message(fast))["body"]
            self.set_frame(3)
            fast_third = (await self.message(fast))["body"]
            hold.set()
            self.assertIs((await self.message(slow))["body"], fast_third)
            self.assertNotEqual(fast_second, fast_third)
            self.assertEqual([1, 2, 3], [call.args[0].sequence for call in encoder.call_args_list])
            self.assertNotIn(get_ident(), encoder_threads)
            self.assertEqual(200, (await self.client.post("/api/monitoring/stop")).status_code)
            for queue in (slow, fast):
                self.assertEqual(b"--frame--\r\n", (await self.message(queue))["body"])
            await asyncio.wait_for(asyncio.gather(slow_task, fast_task), 2)

    async def test_disconnected_client_does_not_stop_the_shared_encoder(self):
        await self.client.post("/api/monitoring/start")
        self.set_frame(1)
        disconnected, disconnected_task = await self.connect_video(disconnect=True)
        self.assertEqual(200, (await self.message(disconnected))["status"])
        self.assertTrue((await self.message(disconnected))["body"].startswith(b"--frame\r\n"))
        await asyncio.wait_for(asyncio.gather(disconnected_task, return_exceptions=True), 2)
        self.set_frame(2)
        connected, connected_task = await self.connect_video()
        self.assertEqual(200, (await self.message(connected))["status"])
        self.assertTrue((await self.message(connected))["body"].startswith(b"--frame\r\n"))
        await self.client.post("/api/monitoring/stop")
        await asyncio.wait_for(connected_task, 2)

    async def test_mjpeg_ends_on_frame_loss_and_lifespan_closes_service_once(self):
        service = FakeMonitoring(self.history)
        application = create_app(lambda: service)
        async with application.router.lifespan_context(application):
            service.start()
            service.frame = Frame(1, monotonic(), np.zeros((16, 16, 3), np.uint8))
            feed = application.state.runtime.stream
            first = await feed.first_frame(timeout=1)
            self.assertIsNotNone(first)
            parts = feed.parts(first)
            self.assertTrue((await anext(parts)).startswith(b"--frame\r\n"))
            service.frame = None
            self.assertEqual(b"--frame--\r\n", await asyncio.wait_for(anext(parts), 1))
            await parts.aclose()
        self.assertEqual(1, service.closed)
        self.assertEqual(1, service.stopped)


class LatestJpegTest(unittest.IsolatedAsyncioTestCase):
    async def test_expired_encode_is_discarded_and_waiter_receives_next_fresh_frame(self):
        frame = Frame(1, 1., np.zeros((16, 16, 3), np.uint8))
        now = 1.24
        entered = asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()

        def encode(source):
            if source.sequence == 1:
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(2):
                    raise AssertionError("Timed out waiting to finish first encode")
            return encode_jpeg(source)

        def source():
            return frame if frame is not None and now <= frame.captured + .25 else None

        feed = LatestJpeg(source, clock=lambda: now, encode=encode)
        waiting = asyncio.create_task(feed.first_frame())
        publishing = asyncio.create_task(feed.refresh())
        try:
            await asyncio.wait_for(entered.wait(), 1)
            now = 1.26
            frame = Frame(2, 1.25, np.full((16, 16, 3), 255, np.uint8))
            release.set()
            await asyncio.wait_for(publishing, 1)
            self.assertFalse(waiting.done())
            self.assertIsNone(await feed.first_frame(timeout=0))
            await feed.refresh()
            first = await asyncio.wait_for(waiting, 1)
            self.assertIsNotNone(first)
            self.assertEqual(frame.captured, first.captured)
        finally:
            release.set()
            feed.close()
            await asyncio.gather(waiting, publishing, return_exceptions=True)

    async def test_shutdown_interrupts_first_frame_wait(self):
        feed = LatestJpeg(lambda: None)
        waiting = asyncio.create_task(feed.first_frame())
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        feed.close()
        self.assertIsNone(await asyncio.wait_for(waiting, 1))


class BackendLaunchTest(unittest.TestCase):
    def test_launcher_binds_loopback_with_one_worker_and_no_websocket_protocol(self):
        with patch("sys.argv", ["driveguard"]), patch("uvicorn.run") as run:
            main()
        self.assertEqual("127.0.0.1", run.call_args.kwargs["host"])
        self.assertEqual(1, run.call_args.kwargs["workers"])
        self.assertEqual("none", run.call_args.kwargs["ws"])
