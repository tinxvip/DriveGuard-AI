"""Monitoring integration with fake capture/detectors and temporary SQLite history."""
import sqlite3
import unittest
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock, get_ident
from time import monotonic, sleep
from unittest.mock import Mock, patch

import numpy as np

from backend.app.ai.config import AIConfig
from backend.app.ai.pipeline import Detectors
from backend.app.ai.types import Behavior, DetectorMetadata, Observation, Validity
from backend.app.database.events import EventHistory
from backend.app.services.monitoring import MonitoringPhase, MonitoringService
from backend.app.warnings.audio import AudioState
from backend.tests.test_ai_pipeline import PHONE, Fake, face, grip_hand
from backend.tests.test_warning_audio import FakePlayer
from backend.tests.test_warning_monitoring import FakeClock, Frame


class PhoneFixture(Fake):
    def detect(self, frame):
        self.calls.append(frame.sequence)
        value = (PHONE,) if frame.pixels_bgr[0, 0, 0] else ()
        return Observation(DetectorMetadata(frame.sequence, frame.captured_monotonic), Validity.VALID, value)


class CameraFeed:
    def __init__(self, clock, *, cannot_join=False):
        self.clock = clock
        self.cannot_join = cannot_join
        self.frames = Queue()
        self.opened = 0
        self.closed = 0
        self.owner_ids = set()
        self.sequence = 0

    def __enter__(self):
        self.owner_ids.add(get_ident())
        self.opened += 1
        return self

    def __exit__(self, *_):
        self.owner_ids.add(get_ident())
        self.closed += 1
        if self.cannot_join:
            raise RuntimeError("camera worker did not stop")

    def poll(self, sequence, *, timeout):
        self.owner_ids.add(get_ident())
        try:
            frame = self.frames.get(timeout=timeout)
        except Empty:
            return None
        self.clock.now = frame.captured
        return frame

    def publish(self, at, *, phone=True):
        self.sequence += 1
        pixels = np.zeros((240, 320, 3), dtype=np.uint8)
        pixels[0, 0, 0] = int(phone)
        self.frames.put(Frame(self.sequence, at, pixels))


class MonitoringServiceTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "monitoring.sqlite3"
        self.enterContext(patch("backend.app.services.monitoring._MONITORING_OWNER", Lock()))
        self.clock = FakeClock()
        self.camera = CameraFeed(self.clock)
        self.wall = Mock(return_value=datetime(2026, 12, 17, 1, tzinfo=UTC))
        self.launched = Event()
        self.phones = []

    def make_service(self, *, history=None, camera=None, **options):
        source = self.camera if camera is None else camera

        def detectors(stack):
            phone = PhoneFixture(())
            items = (phone, Fake((face(),)), Fake((grip_hand(),)))
            self.phones.append(phone)
            for item in items:
                stack.callback(item.close)
            return Detectors(*items)

        def launch():
            self.launched.set()
            return FakePlayer(code=0)

        service = MonitoringService(EventHistory(self.path) if history is None else history,
                                    camera_factory=lambda: source, detector_factory=detectors,
                                    audio_enabled=True, launch_audio=launch, clock=self.clock,
                                    utc_now=self.wall, **options)
        self.addCleanup(service.close)
        return service

    def wait_until(self, predicate):
        deadline = monotonic() + 3
        while not predicate() and monotonic() < deadline:
            sleep(.005)
        self.assertTrue(predicate(), "Timed out waiting for monitoring worker")

    def start(self, service):
        self.assertTrue(service.start())
        self.wait_until(lambda: service.status().phase is MonitoringPhase.RUNNING)

    def confirm(self, service, at, *, expected=1):
        # Include the cached interval before the next fresh positive observation.
        for index in range(18):
            self.camera.publish(at + index / 8)
        self.wait_until(lambda: service.status().confirmed_events == expected)

    def test_repeated_start_stop_and_restart_keep_one_owner_and_stride_two(self):
        service = self.make_service()
        self.assertTrue(service.stop())
        self.start(service)
        self.assertFalse(service.start())
        self.confirm(service, 10.)
        self.wait_until(lambda: service.latest_frame() is not None and service.latest_frame().sequence == 18)
        self.assertEqual(list(range(1, 19, 2)), self.phones[0].calls)
        self.assertEqual(3, AIConfig().yolo_stride)
        self.wait_until(lambda: service.status().persistence.ready)
        self.assertEqual((), service.list_recent_events())
        self.assertTrue(service.stop())
        self.assertTrue(service.stop())
        self.assertEqual((1, 1), (self.camera.opened, self.camera.closed))
        self.assertEqual(1, len(self.camera.owner_ids))
        self.assertNotIn(get_ident(), self.camera.owner_ids)
        self.assertIsNone(service.latest_frame())
        self.assertEqual(1, service.status().completed_events)
        self.start(service)
        self.assertEqual(0, service.status().confirmed_events)
        self.assertTrue(service.close())
        self.assertFalse(service.start())
        self.assertEqual((2, 2), (self.camera.opened, self.camera.closed))

    def test_stop_persists_only_end_with_original_id_and_monotonic_duration(self):
        service = self.make_service()
        self.start(service)
        self.confirm(service, 10.)
        self.wait_until(lambda: service.latest_frame() is not None and service.latest_frame().sequence == 18)
        b01 = next(item for item in service.status().behaviors if item.behavior is Behavior.PHONE_USAGE)
        self.assertIsNotNone(b01.event_id)
        self.wait_until(lambda: service.status().persistence.ready)
        self.assertEqual((), service.list_recent_events())
        self.wall.return_value = datetime(2030, 1, 1, tzinfo=UTC)
        self.assertTrue(service.stop())
        self.wall.assert_called_once()
        event, = service.list_recent_events()
        self.assertEqual((b01.event_id, "B01", 125), (event.id, event.behavior_code, event.duration_ms))
        self.assertEqual("2026-12-17T01:00:02.000000Z", event.started_at)
        self.assertEqual("2026-12-17T01:00:02.125000Z", event.ended_at)
        self.assertFalse(service.status().persistence.degraded)

    def test_late_tick_persists_engine_deadline_instead_of_tick_time(self):
        service = self.make_service()
        self.start(service)
        self.confirm(service, 10.)
        self.wait_until(lambda: service.latest_frame() is not None and service.latest_frame().sequence == 18)
        self.clock.now = 12.625
        self.wait_until(lambda: service.status().completed_events == 1)
        self.assertTrue(service.stop())
        event, = service.list_recent_events()
        self.assertEqual("2026-12-17T01:00:02.000000Z", event.started_at)
        self.assertEqual("2026-12-17T01:00:02.350000Z", event.ended_at)
        self.assertEqual(350, event.duration_ms)

    def test_calibration_request_uses_the_existing_core_on_the_owner(self):
        service = self.make_service()
        self.assertFalse(service.request_calibration())
        self.start(service)
        self.camera.publish(10.)
        self.wait_until(lambda: service.latest_frame() is not None)
        self.assertTrue(service.request_calibration())
        self.wait_until(lambda: service.status().calibrated)
        self.assertTrue(service.stop())
        self.assertFalse(service.status().calibrated)

    def test_raw_frame_snapshot_is_cleared_when_source_evidence_expires(self):
        service = self.make_service()
        self.start(service)
        self.camera.publish(10.)
        self.wait_until(lambda: service.status().raw_frame_sequence == 1)
        raw = next(item for item in service.status().raw_behaviors if item.behavior is Behavior.PHONE_USAGE)
        self.assertEqual("YES", raw.signal.value)
        self.clock.now = 10.5
        self.wait_until(lambda: service.status().raw_frame_sequence is None)
        self.assertEqual((), service.status().raw_behaviors)
        self.assertTrue(service.stop())

    def test_second_service_cannot_open_a_camera_while_first_owns_monitoring(self):
        first = self.make_service()
        second_camera = CameraFeed(self.clock)
        second = self.make_service(history=EventHistory(self.path.parent / "other.sqlite3"), camera=second_camera)
        self.start(first)
        self.assertFalse(second.start())
        self.assertEqual(0, second_camera.opened)
        self.assertTrue(first.stop())
        self.start(second)
        self.assertTrue(second.stop())
        self.assertEqual((1, 1), (second_camera.opened, second_camera.closed))

    def test_release_failure_preserves_end_and_prevents_another_capture_owner(self):
        self.camera.cannot_join = True
        service = self.make_service()
        self.start(service)
        self.confirm(service, 10.)
        self.assertTrue(service.stop())
        self.assertEqual(MonitoringPhase.ERROR, service.status().phase)
        self.assertEqual(1, len(service.list_recent_events()))
        self.assertFalse(service.start())
        self.assertEqual(1, self.camera.opened)
        self.assertFalse(service.close())

    def test_database_write_failure_preserves_recognition_and_audio_for_next_event(self):
        history = EventHistory(self.path)
        history.insert = Mock(side_effect=sqlite3.OperationalError("test disk write error"))
        service = self.make_service(history=history)
        self.start(service)
        self.confirm(service, 10.)
        self.assertTrue(self.launched.wait(2))
        for at in (12.25, 12.375):
            self.camera.publish(at, phone=False)
        self.wait_until(lambda: service.status().persistence.lost_events == 1)
        self.assertEqual("write_failed", service.status().persistence.last_error)
        self.assertEqual(MonitoringPhase.RUNNING, service.status().phase)
        self.launched.clear()
        self.confirm(service, 18., expected=2)
        self.assertTrue(self.launched.wait(2))
        self.assertTrue(service.stop())
        self.assertEqual(2, service.status().alert_intents)
        self.assertEqual(2, service.status().completed_events)
        self.assertTrue(service.status().persistence.degraded)

    def test_queue_overflow_and_flush_timeout_keep_monitoring_responsive(self):
        history = EventHistory(self.path)
        writing, release = Event(), Event()
        insert = history.insert

        def slow_insert(event):
            writing.set()
            if not release.wait(4):
                raise sqlite3.OperationalError("test writer not released")
            return insert(event)

        history.insert = slow_insert
        service = self.make_service(history=history, queue_capacity=1, flush_timeout=.02)
        try:
            self.start(service)
            for index, at in enumerate((10., 18., 26.), 1):
                self.confirm(service, at, expected=index)
                for t in (at + 2.25, at + 2.375):
                    self.camera.publish(t, phone=False)
                self.wait_until(lambda: service.status().completed_events == index)
                if index == 1:
                    self.assertTrue(writing.wait(2))
            persistence = service.status().persistence
            self.assertEqual((2, 1, "queue_full"), (persistence.pending, persistence.lost_events,
                                                   persistence.last_error))
            self.assertEqual(3, service.status().alert_intents)
            self.assertTrue(service.stop(timeout=1))
            self.assertEqual("flush_timeout", service.status().persistence.last_error)
            self.assertEqual(1, self.camera.closed)
        finally:
            release.set()
        self.assertTrue(service.close())
        self.assertEqual(2, len(service.list_recent_events()))
        self.assertEqual(0, service.status().persistence.pending)

    def test_history_initialization_failure_does_not_stop_monitoring(self):
        history = EventHistory(self.path)
        history.initialize = Mock(side_effect=sqlite3.OperationalError("test open error"))
        service = self.make_service(history=history)
        self.wait_until(lambda: service.status().persistence.degraded)
        self.start(service)
        self.confirm(service, 10.)
        self.assertTrue(self.launched.wait(2))
        self.wait_until(lambda: service.status().audio.latest is not None)
        self.assertIsNot(service.status().audio.latest.state, AudioState.FAILED)
        self.assertTrue(service.close())
        self.assertEqual(1, service.status().persistence.lost_events)
