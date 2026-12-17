"""The SQLite store contains only completed events and their timestamps."""
import sqlite3
from contextlib import closing
from dataclasses import astuple, dataclass
from pathlib import Path

DEFAULT_HISTORY_PATH = Path(__file__).resolve().parents[3] / ".driveguard" / "monitoring.sqlite3"


@dataclass(frozen=True, slots=True)
class CompletedEvent:
    id: str
    behavior_code: str
    started_at: str
    ended_at: str
    duration_ms: int


class EventHistory:
    """Short-lived connections let readers and the history writer own their I/O."""

    def __init__(self, path: Path = DEFAULT_HISTORY_PATH) -> None:
        self.path = Path(path).resolve()

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=.25)) as connection, connection:
            connection.execute("BEGIN")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS distraction_events (
                    id TEXT PRIMARY KEY NOT NULL CHECK (id <> ''),
                    behavior_code TEXT NOT NULL CHECK (behavior_code IN ('B01', 'B02', 'B03', 'B04')),
                    started_at TEXT NOT NULL,
                    ended_at TEXT NOT NULL CHECK (ended_at >= started_at),
                    duration_ms INTEGER NOT NULL CHECK (typeof(duration_ms) = 'integer' AND duration_ms >= 0)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS distraction_events_started_at
                ON distraction_events(started_at DESC, id DESC)
            """)

    def insert(self, event: CompletedEvent) -> bool:
        with closing(sqlite3.connect(self.path, timeout=.25)) as connection, connection:
            cursor = connection.execute("""
                INSERT INTO distraction_events (id, behavior_code, started_at, ended_at, duration_ms)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
            """, astuple(event))
            return cursor.rowcount == 1

    def list_recent(self, limit: int = 50) -> tuple[CompletedEvent, ...]:
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("History limit must be an integer between 1 and 200")
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=.25)) as connection:
            rows = connection.execute("""
                SELECT id, behavior_code, started_at, ended_at, duration_ms
                FROM distraction_events
                ORDER BY started_at DESC, id DESC
                LIMIT ?
            """, (limit,)).fetchall()
        return tuple(CompletedEvent(*row) for row in rows)
