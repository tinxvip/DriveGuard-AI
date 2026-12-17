"""Confirm fresh AI signals on a monotonic clock and emit in-memory transitions."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import count
from math import isfinite
from time import monotonic
from uuid import uuid4

from ..ai.config import AIConfig
from ..ai.types import Behavior, BehaviorResult, FrameResult, Signal, Validity
from .types import AlertIntent, BehaviorSnapshot, EngineResult, EventKind, EventTransition, WarningState

CONTINUITY_SECONDS = 0.25
COOLDOWN_SECONDS = 5.0
CONFIRMATION_SECONDS = {
    Behavior.PHONE_USAGE: 2.0,
    Behavior.PHONE_CALL: 2.0,
    Behavior.LOOKING_AWAY: 3.0,
    Behavior.DROWSINESS: 1.5,
}
PHONE_FACE = ("phone", "face")


@dataclass(frozen=True, slots=True)
class _Evidence:
    signal: Signal
    reason: str
    captured_monotonic: float | None = None
    expires_monotonic: float | None = None


@dataclass(slots=True)
class _Track:
    state: WarningState = WarningState.UNKNOWN
    reason: str = "awaiting_observation"
    evidence_at: float | None = None
    deadline: float | None = None
    expiry_reason: str = "observation_gap"
    resume_after: float | None = None
    yes_since: float | None = None
    yes_duration: float = 0.0
    event_id: str | None = None
    event_started: float | None = None
    last_alert_at: float | None = None


@dataclass(slots=True)
class _Changes:
    events: list[EventTransition] = field(default_factory=list)
    alerts: list[AlertIntent] = field(default_factory=list)
    operation: str = "accept"


@dataclass(frozen=True, slots=True)
class ResetObservation:
    """Diagnostic record taken before clearing an active YES streak."""

    behavior: Behavior
    operation: str
    reason: str
    expired: bool
    previous_state: WarningState
    cleared_to: WarningState
    yes_started_monotonic: float
    yes_duration_seconds: float
    deadline_monotonic: float | None
    timestamp_monotonic: float
    observed_monotonic: float | None
    event_id: str | None


class TemporalEngine:
    """A single synchronous caller owns the engine and supplies one clock domain."""

    def __init__(self, *, clock: Callable[[], float] = monotonic, ai_config: AIConfig = AIConfig()) -> None:
        self._clock = clock
        self._ttl = {"phone": ai_config.phone_ttl, "face": ai_config.face_ttl, "hand": ai_config.hand_ttl}
        self._namespace = uuid4().hex
        self._ids = count(1)
        self._tracks = {behavior: _Track() for behavior in Behavior}
        self._last_clock: float | None = None
        self._source_boundary: float | None = None
        self._last_sequence: int | None = None
        self._last_capture: float | None = None
        self._last_evaluation: float | None = None
        self._reset_observations: list[ResetObservation] | None = None

    @contextmanager
    def observe_resets(self) -> Iterator[list[ResetObservation]]:
        """Collect resets until the diagnostic caller consumes them."""
        previous = self._reset_observations
        observations: list[ResetObservation] = []
        self._reset_observations = observations
        try:
            yield observations
        finally:
            self._reset_observations = previous

    def _time(self, now: float | None) -> float:
        now = self._clock() if now is None else now
        if not isfinite(now) or now < 0 or (self._last_clock is not None and now < self._last_clock):
            raise ValueError("Expected a finite, nondecreasing monotonic time")
        self._last_clock = now
        return now

    def _result(self, changes: _Changes, rejected_reason: str | None = None) -> EngineResult:
        snapshots = tuple(
            BehaviorSnapshot(behavior, track.state, track.reason, track.evidence_at,
                             track.yes_since, track.yes_duration, track.event_id)
            for behavior, track in self._tracks.items()
        )
        return EngineResult(snapshots, tuple(changes.events), tuple(changes.alerts), rejected_reason)

    def _id(self) -> str:
        return f"{self._namespace}:{next(self._ids)}"

    def _transition(self, behavior: Behavior, kind: EventKind, now: float,
                    reason: str, changes: _Changes) -> None:
        track = self._tracks[behavior]
        assert track.event_id is not None and track.event_started is not None
        ended = now if kind is EventKind.END else None
        changes.events.append(EventTransition(track.event_id, behavior, kind, track.event_started,
                                              now, reason, ended))

    def _clear(self, behavior: Behavior, state: WarningState, reason: str,
               now: float, changes: _Changes, *, expired: bool = False) -> None:
        track = self._tracks[behavior]
        if self._reset_observations is not None and track.yes_since is not None:
            self._reset_observations.append(ResetObservation(
                behavior, changes.operation, reason, expired, track.state, state,
                track.yes_since, track.yes_duration, track.deadline, now, self._last_clock, track.event_id,
            ))
        if track.event_id is not None:
            self._transition(behavior, EventKind.END, now, reason, changes)
        self._tracks[behavior] = _Track(state=state, reason=reason, last_alert_at=track.last_alert_at)

    def _expire(self, now: float, changes: _Changes) -> None:
        for behavior, track in self._tracks.items():
            # The exact deadline is still valid, including when tick is called first.
            if track.deadline is not None and now > track.deadline:
                self._clear(behavior, WarningState.UNKNOWN, track.expiry_reason, track.deadline, changes, expired=True)
                self._tracks[behavior].resume_after = track.deadline

    def _evidence(self, item: BehaviorResult | None, evaluated: float, now: float) -> _Evidence:
        if item is None or item.evaluated_monotonic != evaluated:
            return _Evidence(Signal.UNKNOWN, "evidence_unavailable")
        if item.signal is Signal.UNKNOWN:
            return _Evidence(Signal.UNKNOWN, item.reason)

        required = ("face",)
        if item.behavior in (Behavior.PHONE_USAGE, Behavior.PHONE_CALL):
            required = PHONE_FACE
            if item.behavior is Behavior.PHONE_USAGE and item.reason != "phone_empty":
                required += ("hand",)
        observed = {entry.detector: entry for entry in item.evidence}
        if len(observed) != len(item.evidence):
            return _Evidence(Signal.UNKNOWN, "evidence_unavailable")
        captures, deadlines = [], []
        for name in required:
            entry = observed.get(name)
            if entry is None:
                return _Evidence(Signal.UNKNOWN, "evidence_unavailable")
            if entry.validity is Validity.STALE:
                return _Evidence(Signal.UNKNOWN, "stale_evidence")
            age = entry.age_ms
            if entry.validity is not Validity.VALID or age is None or not isfinite(age) or age < 0:
                return _Evidence(Signal.UNKNOWN, "evidence_unavailable")
            captured = evaluated - age / 1000
            if captured < 0:
                return _Evidence(Signal.UNKNOWN, "evidence_unavailable")
            captures.append(captured)
            deadlines.append(captured + self._ttl[name])
        deadline = min(deadlines)
        if now > deadline:
            return _Evidence(Signal.UNKNOWN, "stale_evidence")
        return _Evidence(item.signal, item.reason, min(captures), deadline)

    def _apply(self, behavior: Behavior, evidence: _Evidence, evaluated: float,
               now: float, changes: _Changes) -> None:
        resume_after = self._tracks[behavior].resume_after
        if resume_after is not None and evaluated <= resume_after:
            return
        if evidence.signal is not Signal.YES:
            state = WarningState.NORMAL if evidence.signal is Signal.NO else WarningState.UNKNOWN
            self._clear(behavior, state, evidence.reason, now, changes)
        track = self._tracks[behavior]
        track.reason = evidence.reason
        track.evidence_at = evidence.captured_monotonic
        if evidence.expires_monotonic is not None:
            gap_deadline = evaluated + CONTINUITY_SECONDS
            track.deadline = min(gap_deadline, evidence.expires_monotonic)
            track.expiry_reason = ("stale_evidence" if evidence.expires_monotonic <= gap_deadline
                                   else "observation_gap")
        if evidence.signal is not Signal.YES:
            return

        if track.yes_since is None:
            track.yes_since = evaluated
            track.state = WarningState.SUSPECTED
        track.yes_duration = evaluated - track.yes_since
        if evaluated < track.yes_since + CONFIRMATION_SECONDS[behavior]:
            return
        if track.event_id is None:
            track.state = WarningState.CONFIRMED
            track.event_id = self._id()
            track.event_started = now
            self._transition(behavior, EventKind.START, now, evidence.reason, changes)
        else:
            self._transition(behavior, EventKind.UPDATE, now, evidence.reason, changes)
        if track.last_alert_at is None or now >= track.last_alert_at + COOLDOWN_SECONDS:
            changes.alerts.append(AlertIntent(self._id(), track.event_id, behavior, now, COOLDOWN_SECONDS))
            track.last_alert_at = now

    def _reject_frame(self, frame: FrameResult, now: float) -> str | None:
        evaluated, captured = frame.evaluated_monotonic, frame.captured_monotonic
        if not isfinite(evaluated) or not 0 <= evaluated <= now:
            return "invalid_evaluation_time"
        if self._last_evaluation is not None and evaluated < self._last_evaluation:
            return "out_of_order_evaluation"
        if frame.sequence is None:
            if self._source_boundary is not None and evaluated <= self._source_boundary:
                return "frame_before_source_boundary"
            return None
        if type(frame.sequence) is not int or frame.sequence < 0:
            return "invalid_sequence"
        if self._last_sequence is not None and frame.sequence <= self._last_sequence:
            return "duplicate_or_out_of_order_sequence"
        if captured is None or not isfinite(captured) or not 0 <= captured <= evaluated:
            return "invalid_capture_time"
        if self._source_boundary is not None and captured <= self._source_boundary:
            return "frame_before_source_boundary"
        if self._last_capture is not None and captured < self._last_capture:
            return "out_of_order_capture"
        if len({item.behavior for item in frame.behaviors}) != len(frame.behaviors):
            return "duplicate_behavior"
        return None

    def accept(self, frame: FrameResult) -> EngineResult:
        now = self._time(None)
        changes = _Changes()
        rejected = self._reject_frame(frame, now)
        if rejected is not None:
            return self._result(changes, rejected)
        if frame.sequence is None:
            reasons = {item.reason for item in frame.behaviors if item.signal is Signal.UNKNOWN}
            all_unknown = (len(frame.behaviors) == len(Behavior)
                           and {item.behavior for item in frame.behaviors} == set(Behavior)
                           and all(item.signal is Signal.UNKNOWN for item in frame.behaviors))
            if all_unknown and reasons == {"source_interrupted"}:
                changes.operation = "interrupt"
                self._close_source(now, "source_interrupted", changes)
                return self._result(changes)
            if all_unknown and reasons == {"invalid_frame"}:
                self._expire(now, changes)
                for behavior in Behavior:
                    self._clear(behavior, WarningState.UNKNOWN, "invalid_frame", now, changes)
                self._last_evaluation = frame.evaluated_monotonic
                return self._result(changes)
            return self._result(changes, "invalid_or_out_of_order_frame")

        evaluated = frame.evaluated_monotonic
        self._last_sequence, self._last_capture, self._last_evaluation = frame.sequence, frame.captured_monotonic, evaluated
        self._expire(now, changes)
        items = {item.behavior: item for item in frame.behaviors}
        call = self._evidence(items.get(Behavior.PHONE_CALL), evaluated, now)
        call_boundary = self._tracks[Behavior.PHONE_CALL].resume_after
        if call_boundary is not None and evaluated <= call_boundary:
            call = _Evidence(Signal.UNKNOWN, "observation_gap")
        usage_item = items.get(Behavior.PHONE_USAGE)
        priority_reported = (usage_item is not None and usage_item.signal is Signal.NO
                             and usage_item.reason == "b02_priority"
                             and usage_item.evaluated_monotonic == evaluated)
        if call.signal is Signal.YES and priority_reported:
            usage = _Evidence(Signal.NO, "superseded_by_b02", call.captured_monotonic, call.expires_monotonic)
        elif priority_reported:
            usage = _Evidence(Signal.UNKNOWN, "b02_priority_evidence_unavailable")
        else:
            usage = self._evidence(usage_item, evaluated, now)
            if call.signal is Signal.YES:
                # Preserve UNKNOWN if B01's own evidence is absent, even though a valid
                # competing B02 still ends its open event or interrupts its YES streak.
                if usage.signal is Signal.UNKNOWN:
                    usage = _Evidence(Signal.UNKNOWN, "superseded_by_b02")
                else:
                    usage = _Evidence(Signal.NO, "superseded_by_b02",
                                      call.captured_monotonic, call.expires_monotonic)
        self._apply(Behavior.PHONE_USAGE, usage, evaluated, now, changes)
        self._apply(Behavior.PHONE_CALL, call, evaluated, now, changes)
        for behavior in (Behavior.LOOKING_AWAY, Behavior.DROWSINESS):
            self._apply(behavior, self._evidence(items.get(behavior), evaluated, now), evaluated, now, changes)
        return self._result(changes)

    def tick(self, now: float | None = None) -> EngineResult:
        changes = _Changes(operation="tick")
        self._expire(self._time(now), changes)
        return self._result(changes)

    def _close_source(self, now: float, reason: str, changes: _Changes) -> None:
        self._expire(now, changes)
        for behavior in Behavior:
            self._clear(behavior, WarningState.UNKNOWN, reason, now, changes)
        self._source_boundary = now
        self._last_sequence = self._last_capture = self._last_evaluation = None

    def interrupt(self, now: float | None = None) -> EngineResult:
        changes = _Changes(operation="interrupt")
        self._close_source(self._time(now), "source_interrupted", changes)
        return self._result(changes)

    def end_session(self, now: float | None = None) -> EngineResult:
        changes = _Changes(operation="end_session")
        self._close_source(self._time(now), "session_ended", changes)
        for track in self._tracks.values():
            track.last_alert_at = None
        return self._result(changes)
