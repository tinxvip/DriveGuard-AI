"""JSON payloads for the localhost dashboard."""
from pydantic import BaseModel

from ..ai.types import Behavior, Signal
from ..database.events import CompletedEvent
from ..database.writer import PersistenceStatus
from ..services.monitoring import MonitoringPhase, MonitoringStatus
from ..warnings.audio import AudioSnapshot
from ..warnings.types import WarningState


class BehaviorStatus(BaseModel):
    behavior_code: Behavior
    raw_signal: Signal
    raw_reason: str
    temporal_state: WarningState
    temporal_reason: str
    yes_duration_seconds: float
    event_id: str | None


class StatusResponse(BaseModel):
    phase: MonitoringPhase
    source: str | None
    error: str | None
    calibrated: bool
    elapsed_seconds: float
    confirmed_events: int
    completed_events: int
    alert_intents: int
    raw_frame_sequence: int | None
    behaviors: tuple[BehaviorStatus, ...]
    audio: AudioSnapshot
    persistence: PersistenceStatus

    @classmethod
    def from_status(cls, status: MonitoringStatus) -> "StatusResponse":
        raw = {item.behavior: item for item in status.raw_behaviors}
        temporal = {item.behavior: item for item in status.behaviors}
        behaviors = []
        for code in Behavior:
            item, state = raw.get(code), temporal.get(code)
            behaviors.append(BehaviorStatus(
                behavior_code=code,
                raw_signal=item.signal if item else Signal.UNKNOWN,
                raw_reason=item.reason if item else "raw_unavailable",
                temporal_state=state.state if state else WarningState.UNKNOWN,
                temporal_reason=state.reason if state else "awaiting_observation",
                yes_duration_seconds=state.yes_duration_seconds if state else 0.,
                event_id=state.event_id if state else None,
            ))
        return cls(phase=status.phase, source=status.source, error=status.error, calibrated=status.calibrated,
                   elapsed_seconds=status.elapsed_seconds, confirmed_events=status.confirmed_events,
                   completed_events=status.completed_events, alert_intents=status.alert_intents,
                   raw_frame_sequence=status.raw_frame_sequence, behaviors=tuple(behaviors),
                   audio=status.audio, persistence=status.persistence)


class HealthResponse(BaseModel):
    status: str = "ok"
    monitoring_phase: MonitoringPhase
    persistence: PersistenceStatus


class HistoryResponse(BaseModel):
    items: tuple[CompletedEvent, ...]
