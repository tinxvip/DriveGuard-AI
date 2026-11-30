"""Local numeric diagnostics. Never changes detector or behavior state."""
from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import isfinite
from time import perf_counter

import numpy as np

from backend.app.ai.phone_geometry import grip_for_phone, visible_hand_points
from backend.app.ai.phone_geometry_candidate import candidate_grip
from backend.app.ai.pipeline import DebugResult
from backend.app.ai.types import Behavior, BehaviorResult, Signal


class SignalStats:
    def __init__(self, max_gap: float) -> None:
        self.max_gap = max_gap
        self.counts: Counter[str] = Counter()
        self.transitions = 0
        self.longest_yes_seconds = 0.0
        self.previous: Signal | None = None
        self.last_time: float | None = None
        self.yes_start: float | None = None

    def observe(self, signal: Signal, now: float) -> None:
        if not isfinite(now):
            raise ValueError("Expected a finite timestamp")
        if self.previous is not None and signal is not self.previous:
            self.transitions += 1
        contiguous = self.last_time is not None and 0 <= now - self.last_time <= self.max_gap
        if signal is Signal.YES:
            if self.yes_start is None or not contiguous:
                self.yes_start = now
            self.longest_yes_seconds = max(self.longest_yes_seconds, now - self.yes_start)
        else:
            self.yes_start = None
        self.counts[signal.value] += 1
        self.previous, self.last_time = signal, now

    def summary(self) -> dict:
        return {"samples": {signal.value: self.counts[signal.value] for signal in Signal},
                "transitions": self.transitions, "longest_yes_seconds": round(self.longest_yes_seconds, 3)}


class B01Diagnostics:
    def __init__(self, max_gap: float) -> None:
        self.max_gap = max_gap
        self.trial = 1
        self.stats = SignalStats(max_gap)
        self.previous = None

    def observe(self, result: DebugResult, resolution: tuple[int, int]) -> None:
        b01 = next(item for item in result.public.behaviors if item.behavior is Behavior.PHONE_USAGE)
        self.stats.observe(b01.signal, result.public.evaluated_monotonic)
        pairs = []
        face = result.face_geometry
        if face is not None and face.width is not None:
            for phone in result.phones or ():
                for hand in result.hands or ():
                    points = visible_hand_points(hand.points_px, resolution)
                    pairs.append(asdict(grip_for_phone(phone, points, face.width)))
        # Log the first sample and changes in decision/evidence category, rather than every frame.
        key = (b01.signal, b01.reason, tuple(item.validity for item in b01.evidence),
               len(result.phones or ()), len(result.hands or ()),
               tuple((pair["reason"], pair["intersects"]) for pair in pairs))
        if key != self.previous:
            self.previous = key
            self.emit("b01_sample", {
                "sequence": result.public.sequence,
                "evaluated_monotonic": result.public.evaluated_monotonic,
                "signal": b01.signal,
                "reason": b01.reason,
                "evidence": [asdict(item) for item in b01.evidence],
                "phone_count": None if result.phones is None else len(result.phones),
                "phone_confidences": [phone.score for phone in result.phones or () if isfinite(phone.score)],
                "hand_count": None if result.hands is None else len(result.hands),
                "grip_pairs": pairs,
            })

    def emit(self, kind: str, payload: dict) -> None:
        print(json.dumps({kind: {"trial": self.trial, **payload}}, allow_nan=False), flush=True)

    def finish(self) -> None:
        self.emit("b01_summary", self.stats.summary())

    def next_trial(self) -> None:
        self.finish()
        self.trial += 1
        self.stats = SignalStats(self.max_gap)
        self.previous = None


@dataclass(frozen=True, slots=True)
class Trial:
    label: str
    expected: Signal


MANUAL_TRIALS = (
    Trial("phone_upright", Signal.YES),
    Trial("phone_slightly_tilted", Signal.YES),
    Trial("phone_horizontal", Signal.YES),
    Trial("phone_partial_finger_occlusion", Signal.YES),
    Trial("hand_no_phone", Signal.NO),
    Trial("hand_near_phone_not_holding", Signal.NO),
)

# These are the only outcomes reached after A's shared phone, face and B02 gates.
GRIP_REASONS = frozenset(("opposing_fingers", "no_opposing_contact", "grip_unavailable"))


def evaluate_candidate(
    result: DebugResult, baseline: BehaviorResult, resolution: tuple[int, int],
) -> tuple[Signal, str, list[dict[str, object]]]:
    if baseline.reason not in GRIP_REASONS:
        return baseline.signal, baseline.reason, []
    face = result.face_geometry
    if face is None or face.width is None or not result.phones or not result.hands:
        return Signal.UNKNOWN, "grip_unavailable", []
    grips = [
        candidate_grip(phone, visible_hand_points(hand.points_px, resolution), face.width)
        for hand in result.hands
        for phone in result.phones
    ]
    details = [
        {"supported": grip.supported, "reason": grip.reason, "intersects": grip.intersects,
         "palm_distance_in_hand_lengths": grip.palm_distance}
        for grip in grips
    ]
    if any(grip.supported is True for grip in grips):
        return Signal.YES, next(grip.reason for grip in grips if grip.supported is True), details
    if any(grip.supported is None for grip in grips):
        return Signal.UNKNOWN, next(grip.reason for grip in grips if grip.supported is None), details
    reasons = {grip.reason for grip in grips}
    return Signal.NO, grips[0].reason if len(reasons) == 1 else "no_supported_grip", details


class B01Comparison:
    def __init__(self, max_gap: float, ready_at: float, trials: tuple[Trial, ...] = MANUAL_TRIALS) -> None:
        self.max_gap = max_gap
        self.trials = trials
        self.index = 0
        self.ready_at = ready_at
        self.started: float | None = None
        self.stats_a = SignalStats(max_gap)
        self.stats_b = SignalStats(max_gap)
        self.disagreements: Counter[tuple[Signal, Signal]] = Counter()
        self.overhead_ms: list[float] = []
        self.geometry_frames = 0
        self.waiting_for_phone = True
        self.interruptions = 0
        self.reasons_a: Counter[str] = Counter()
        self.reasons_b: Counter[str] = Counter()
        self.losses_a = self.losses_b = 0
        self.previous_pair: tuple[Signal, str, Signal, str] | None = None

    def emit(self, kind: str, payload: dict) -> None:
        trial = self.trials[self.index]
        print(json.dumps({kind: {"trial_id": self.index + 1, "label": trial.label,
                                 "expected": trial.expected, **payload}}, allow_nan=False), flush=True)

    def ready(self) -> None:
        if self.index < len(self.trials):
            self.emit("b01_ab_ready", {"start_key": "R", "end_key": "R"})
        else:
            print(json.dumps({"b01_ab_complete": {"trials_finished": self.index}}), flush=True)

    def toggle(self, now: float) -> None:
        if self.index == len(self.trials):
            return
        if self.started is not None:
            self.finish(now, "manual_end")
            self.ready()
            return
        self.started = now
        self.emit("b01_ab_start", {"preparation_seconds": round(now - self.ready_at, 3)})

    def observe(self, result: DebugResult, resolution: tuple[int, int]) -> None:
        if self.started is None:
            return
        public = result.public
        if public.sequence is None:
            self.interruptions += 1
            return
        captured = public.captured_monotonic
        if captured is None or captured < self.started:
            return
        if self.waiting_for_phone:
            if "phone" not in result.ran:
                return
            self.waiting_for_phone = False
        baseline = next(item for item in public.behaviors if item.behavior is Behavior.PHONE_USAGE)
        start = perf_counter()
        signal, reason, pairs = evaluate_candidate(result, baseline, resolution)
        self.overhead_ms.append((perf_counter() - start) * 1000)
        self.geometry_frames += bool(pairs)
        self.reasons_a[baseline.reason] += 1
        self.reasons_b[reason] += 1
        self.losses_a += self.stats_a.previous is Signal.YES and baseline.signal is not Signal.YES
        self.losses_b += self.stats_b.previous is Signal.YES and signal is not Signal.YES
        self.stats_a.observe(baseline.signal, public.evaluated_monotonic)
        self.stats_b.observe(signal, public.evaluated_monotonic)
        if baseline.signal is not signal:
            self.disagreements[baseline.signal, signal] += 1
        pair = baseline.signal, baseline.reason, signal, reason
        if baseline.signal is not signal or pair != self.previous_pair:
            self.emit("b01_ab_sample", {
                "sequence": public.sequence, "evaluated_monotonic": public.evaluated_monotonic,
                "a": {"signal": baseline.signal, "reason": baseline.reason},
                "b": {"signal": signal, "reason": reason, "grip_pairs": pairs},
                "evidence": [asdict(item) for item in baseline.evidence],
            })
        self.previous_pair = pair

    def finish(self, now: float, ended_by: str) -> None:
        if self.started is None:
            return
        overhead = self.overhead_ms
        self.emit("b01_ab_summary", {
            "ended_by": ended_by, "duration_seconds": round(now - self.started, 3),
            "evaluated_frames": len(overhead), "source_interruptions": self.interruptions,
            "a": {**self.stats_a.summary(), "yes_losses": self.losses_a, "reasons": self.reasons_a},
            "b": {**self.stats_b.summary(), "yes_losses": self.losses_b, "reasons": self.reasons_b},
            "a_yes_b_no": self.disagreements[Signal.YES, Signal.NO],
            "a_no_b_yes": self.disagreements[Signal.NO, Signal.YES],
            "unknown_disagreements": {
                f"a_{a.value.lower()}_b_{b.value.lower()}": self.disagreements[a, b]
                for a in Signal for b in Signal if a is not b and Signal.UNKNOWN in (a, b)
            },
            "candidate_overhead_ms": {
                "mean": round(sum(overhead) / len(overhead), 6) if overhead else None,
                "p95": round(float(np.percentile(overhead, 95)), 6) if overhead else None,
                "geometry_frames": self.geometry_frames,
            },
        })
        self.index += 1
        self.ready_at = now
        self.started = None
        self.stats_a = SignalStats(self.max_gap)
        self.stats_b = SignalStats(self.max_gap)
        self.disagreements.clear()
        self.overhead_ms.clear()
        self.geometry_frames = self.interruptions = 0
        self.waiting_for_phone = True
        self.reasons_a.clear()
        self.reasons_b.clear()
        self.losses_a = self.losses_b = 0
        self.previous_pair = None
