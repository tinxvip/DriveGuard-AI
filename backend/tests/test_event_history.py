"""SQLite history tests on a temporary file."""
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.app.database.events import CompletedEvent, EventHistory


class EventHistoryTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "monitoring.sqlite3"
        self.history = EventHistory(self.path)
        self.event = CompletedEvent("engine:1", "B01", "2026-12-17T01:00:00.000000Z",
                                    "2026-12-17T01:00:00.250000Z", 250)

    def test_initialize_creates_only_the_approved_table_and_columns(self):
        self.history.initialize()
        self.history.initialize()
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual([("distraction_events",)], connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'").fetchall())
            self.assertEqual(["id", "behavior_code", "started_at", "ended_at", "duration_ms"],
                             [row[1] for row in connection.execute("PRAGMA table_info(distraction_events)")])
        self.assertEqual((), self.history.list_recent())

    def test_duplicate_preserves_original_and_history_survives_reopening(self):
        self.history.initialize()
        self.assertTrue(self.history.insert(self.event))
        self.assertFalse(self.history.insert(replace(self.event, behavior_code="B02", duration_ms=10)))
        reopened = EventHistory(self.path)
        reopened.initialize()
        self.assertEqual((self.event,), reopened.list_recent())

    def test_recent_history_orders_by_start_and_bounds_the_query(self):
        self.history.initialize()
        newest = replace(self.event, id="engine:3", started_at="2026-12-17T02:00:00.000000Z",
                         ended_at="2026-12-17T02:00:00.250000Z")
        tie = replace(self.event, id="engine:2")
        for item in (tie, newest, self.event):
            self.history.insert(item)
        self.assertEqual((newest, tie), self.history.list_recent(limit=2))
        with self.assertRaises(ValueError):
            self.history.list_recent(limit=201)

    def test_invalid_event_rejected_without_overwriting_history(self):
        self.history.initialize()
        self.history.insert(self.event)
        for item in (replace(self.event, behavior_code="B05"), replace(self.event, duration_ms=-1),
                     replace(self.event, ended_at="2026-12-17T00:00:00.000000Z")):
            with self.subTest(item=item), self.assertRaises(sqlite3.IntegrityError):
                self.history.insert(replace(item, id="invalid"))
        self.assertEqual((self.event,), self.history.list_recent())

    def test_read_before_initialization_does_not_create_database(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.history.list_recent()
        self.assertFalse(self.path.exists())
