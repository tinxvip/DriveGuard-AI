"""Public in-memory contracts for the temporal warning engine."""
from dataclasses import dataclass
from enum import Enum

from ..ai.types import Behavior


class WarningState(str, Enum):
    UNKNOWN = "UNKNOWN"
    NORMAL = "NORMAL"
    SUSPECTED = "SUSPECTED"
    CONFIRMED = "CONFIRMED"


class EventKind(str, Enum):
    START = "START"
    UPDATE = "UPDATE"
    END = "END"


@dataclass(frozen=True, slots=True)
class BehaviorSnapshot:
    behavior: Behavior
    state: WarningState
    reason: str
    evidence_monotonic: float | None
    yes_started_monotonic: float | None
    yes_duration_seconds: float
    event_id: str | None


@dataclass(frozen=True, slots=True)
class EventTransition:
    event_id: str
    behavior: Behavior
    kind: EventKind
    started_monotonic: float
    timestamp_monotonic: float
    reason: str
    ended_monotonic: float | None = None


@dataclass(frozen=True, slots=True)
class AlertIntent:
    intent_id: str
    event_id: str
    behavior: Behavior
    issued_monotonic: float
    cooldown_seconds: float


@dataclass(frozen=True, slots=True)
class EngineResult:
    snapshots: tuple[BehaviorSnapshot, ...]
    events: tuple[EventTransition, ...] = ()
    alerts: tuple[AlertIntent, ...] = ()
    rejected_reason: str | None = None
