"""Local numeric diagnostics. Never changes detector or behavior state."""
from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import isfinite
from time import perf_counter

import numpy as np

from backend.app.ai.behaviors import ear_distance
from backend.app.ai.phone_geometry import box_values, grip_for_phone, trial_grip_for_phone, valid_box, visible_hand_points
from backend.app.ai.phone_geometry_candidate import candidate_grip
from backend.app.ai.pipeline import DebugResult
from backend.app.ai.types import Behavior, BehaviorResult, Observation, PhoneDetection, Signal, Validity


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


@dataclass(frozen=True, slots=True)
class RegressionCase:
    label: str
    behavior: Behavior
    expected: Signal


REGRESSION_GROUPS = {
    "a": tuple(RegressionCase(label, Behavior.PHONE_CALL, signal) for label, signal in (
        ("hand_in_view_no_phone", Signal.NO),
        ("hand_near_left_ear_no_phone", Signal.NO),
        ("hand_near_right_ear_no_phone", Signal.NO),
        ("phone_put_down_then_hand_near_ear", Signal.NO),
        ("phone_call_left_ear", Signal.YES),
        ("phone_call_right_ear", Signal.YES),
    )),
    "b": tuple(RegressionCase(label, Behavior.PHONE_USAGE, signal) for label, signal in (
        ("phone_upright", Signal.YES),
        ("phone_slightly_tilted", Signal.YES),
        ("phone_horizontal_or_edge_on", Signal.YES),
        ("phone_partial_finger_occlusion", Signal.YES),
        ("phone_on_table_hand_far", Signal.NO),
        ("phone_on_table_hand_near", Signal.NO),
    )),
    "phone": tuple(RegressionCase(label, behavior, signal) for label, behavior, signal in (
        ("phone_upright", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_slightly_tilted", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_horizontal", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_partial_finger_occlusion", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_in_front_of_chest", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_in_front_of_face", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_near_left_cheek_not_calling", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_near_right_cheek_not_calling", Behavior.PHONE_USAGE, Signal.YES),
        ("phone_call_left_ear", Behavior.PHONE_CALL, Signal.YES),
        ("phone_call_right_ear", Behavior.PHONE_CALL, Signal.YES),
        ("hand_near_ear_no_phone", Behavior.PHONE_CALL, Signal.NO),
        ("hand_near_phone_not_holding", Behavior.PHONE_USAGE, Signal.NO),
    )),
}


class B01Diagnostics:
    def __init__(self, max_gap: float, group: str = "a", *,
                 start_trial: int = 1, only_trial: int | None = None) -> None:
        self.max_gap = max_gap
        self.group = group
        self.cases = REGRESSION_GROUPS[group]
        if only_trial is not None and start_trial != 1:
            raise ValueError("Choose either a starting trial or a single trial")
        first = only_trial if only_trial is not None else start_trial
        if not 1 <= first <= len(self.cases):
            raise ValueError(f"Trial must be in 1..{len(self.cases)}")
        self.index = first - 1
        self.stop_index = only_trial if only_trial is not None else len(self.cases)
        self.planned = list(range(first, self.stop_index + 1))
        self.completed: list[int] = []
        self.started: float | None = None
        self.recording_since: float | None = None
        self.last_r: float | None = None
        self.closed = False

    def overlay(self, now: float) -> tuple[str, ...]:
        if self.index >= self.stop_index:
            return (f"DONE {len(self.completed)}/{len(self.planned)} selected trials | Q quit",)
        case = self.cases[self.index]
        title = f"TC{self.index + 1:02}/{len(self.cases):02}  {case.label.replace('_', ' ')}"
        if self.started is None:
            return title, "READY 0.0 s | R start  Q quit"
        if self.recording_since is None:
            return title, "WAITING FOR YOLO 0.0 s | R end  Q quit"
        return title, f"RECORDING {now - self.recording_since:.1f} s | R end  Q quit"

    def press_r(self, now: float) -> None:
        # OpenCV exposes key events but no portable key-up event.
        # Repeated R events extend the quiet period without toggling the trial.
        previous = self.last_r
        self.last_r = now
        if previous is None or now - previous >= .65:
            self.toggle(now)

    def close(self, now: float, reason: str) -> None:
        if self.closed:
            return
        last_trial = self.index + 1 if self.index < self.stop_index else None
        state = ("DONE" if last_trial is None else "READY" if self.started is None else
                 "WAITING_FOR_YOLO" if self.recording_since is None else "RECORDING")
        self.finish(now, reason)
        self.closed = True
        print(json.dumps({"b01_session_end": {
            "group": self.group.upper(), "ended_by": reason, "last_trial": last_trial, "state": state,
            "available_trials": len(self.cases), "planned_trials": len(self.planned),
            "planned_trial_ids": self.planned, "completed_trials": len(self.completed),
            "completed_trial_ids": self.completed,
            "all_group_trials_completed": len(self.completed) == len(self.cases),
        }}), flush=True)

    def emit(self, kind: str, payload: dict) -> None:
        case = self.cases[self.index]
        print(json.dumps({kind: {"group": self.group.upper(), "trial": self.index + 1,
                                 "label": case.label, "expected_behavior": case.behavior,
                                 "expected": case.expected, **payload}}, allow_nan=False), flush=True)

    def ready(self) -> None:
        if self.index < self.stop_index:
            self.emit("b01_ready", {"start_key": "R", "end_key": "R"})
        else:
            print(json.dumps({"b01_complete": {"group": self.group.upper(),
                                              "trials_finished": len(self.completed),
                                              "planned_trials": len(self.planned)}}), flush=True)

    def toggle(self, now: float) -> None:
        if self.index >= self.stop_index or self.closed:
            return
        if self.started is not None:
            self.finish(now, "manual_end")
            self.ready()
            return
        self.started = now
        self.waiting_for_phone = True
        self.recording_since = None
        self.rule_sets: dict[str, str] = {}
        self.stats = {item: SignalStats(self.max_gap) for item in (Behavior.PHONE_USAGE, Behavior.PHONE_CALL)}
        self.losses: Counter[Behavior] = Counter()
        self.trial_stats: dict[Behavior, SignalStats] = {}
        self.trial_losses: Counter[Behavior] = Counter()
        self.trial_reasons: dict[Behavior, Counter[str]] = {}
        self.counts: Counter[str] = Counter()
        self.sources: set[tuple[int, float]] = set()
        self.empty_sources: set[tuple[int, float]] = set()
        self.priority_sources: set[tuple[int, float]] = set()
        self.emit("b01_start", {"started_monotonic": now})

    def observe(self, result: DebugResult, resolution: tuple[int, int],
                phone: Observation[tuple[PhoneDetection, ...]] | None,
                source_ear_candidates: tuple[PhoneDetection, ...] | None) -> None:
        if self.started is None:
            return
        public = result.public
        if public.sequence is None:
            if any(item.reason == "source_interrupted" for item in public.behaviors):
                self.counts["source_interruptions"] += 1
            self.emit("b01_no_frame", {"evaluated_monotonic": public.evaluated_monotonic,
                                      "reasons": [item.reason for item in public.behaviors]})
            return
        if public.captured_monotonic is None or public.captured_monotonic < self.started:
            return
        ran_phone = "phone" in result.ran
        if self.waiting_for_phone:
            if not ran_phone:
                return
            self.waiting_for_phone = False
            self.recording_since = public.evaluated_monotonic

        behaviors = {item.behavior: item for item in (result.legacy_phone_rules or public.behaviors)}
        self.rule_sets = {"public": result.public_phone_rule_set,
                          "b01_and_b02": "legacy_a" if result.legacy_phone_rules else result.public_phone_rule_set}
        if result.trial_phone_rules:
            self.rule_sets["trial_rules"] = "task_006_4"
        b01, b02 = (behaviors[key] for key in self.stats)
        for key, stats in self.stats.items():
            value = behaviors[key].signal
            self.losses[key] += stats.previous is Signal.YES and value is not Signal.YES
            stats.observe(value, public.evaluated_monotonic)
        trial_payload = {}
        for item in result.trial_phone_rules or ():
            if item.behavior not in self.trial_stats:
                self.trial_stats[item.behavior] = SignalStats(self.max_gap)
                self.trial_reasons[item.behavior] = Counter()
            stats = self.trial_stats[item.behavior]
            self.trial_losses[item.behavior] += stats.previous is Signal.YES and item.signal is not Signal.YES
            stats.observe(item.signal, public.evaluated_monotonic)
            self.trial_reasons[item.behavior][item.reason] += 1
            trial_payload[item.behavior.value.lower()] = {"signal": item.signal, "reason": item.reason}
        phone_evidence = next((item for item in b01.evidence if item.detector == "phone"), None)
        validity = phone_evidence.validity if phone_evidence else None
        source = (phone.metadata.sequence, phone.metadata.captured_monotonic) if phone else None
        mode = "fresh_inference" if ran_phone else "cached" if phone else "unavailable"
        if validity is Validity.VALID and result.phones is not None:
            state = "valid_with_bbox" if result.phones else "valid_empty"
        else:
            state = validity.value if validity not in (None, Validity.VALID) else "unavailable"
        priority = b01.reason == "b02_priority"
        self.counts.update(("evaluated", mode, state))
        self.counts["b02_priority"] += priority
        if source is not None:
            self.sources.add(source)
            if state == "valid_empty":
                self.empty_sources.add(source)
            if priority:
                self.priority_sources.add(source)

        # A stale source can still have historical boxes. Never pass these back into the rules.
        source_boxes = phone.value if phone else None
        boxes = [
            {"xyxy": box_values(box.box), "confidence": box.score,
             "eligible_near_ear_at_source": (box in source_ear_candidates
                                             if source_ear_candidates is not None else None),
             "current_ear_distance_face_widths": (
                 ear_distance((box,), result.face_geometry) if validity is Validity.VALID else None)}
            for box in source_boxes or () if isfinite(box.score) and valid_box(box.box)
        ]
        pairs = []
        face = result.face_geometry
        if face is not None and face.width is not None:
            for box in result.phones or ():
                for hand in result.hands or ():
                    points = visible_hand_points(hand.points_px, resolution)
                    grip = trial_grip_for_phone if self.rule_sets["b01_and_b02"] == "task_006_4" else grip_for_phone
                    pairs.append(asdict(grip(box, points, face.width)))

        self.emit("b01_sample", {
            "sequence": public.sequence, "captured_monotonic": public.captured_monotonic,
            "evaluated_monotonic": public.evaluated_monotonic,
            "signal": b01.signal, "reason": b01.reason,
            "phone_rule_sets": self.rule_sets,
            "b01": {"signal": b01.signal, "reason": b01.reason},
            "b02": {"signal": b02.signal, "reason": b02.reason},
            "b02_priority": priority,
            **({"trial_rules": trial_payload} if trial_payload else {}),
            "evidence": [asdict(item) for item in b01.evidence],
            "yolo": {"mode": mode, "source_sequence": source[0] if source else None,
                     "source_captured_monotonic": source[1] if source else None,
                     "age_ms": phone_evidence.age_ms if phone_evidence else None,
                     "validity": validity, "state": state,
                     "source_validity": phone.validity if phone else None,
                     "source_bbox_count": len(source_boxes) if source_boxes is not None else None,
                     "source_filtered_boxes": boxes},
            "phone_count": None if result.phones is None else len(result.phones),
            "phone_confidences": [box.score for box in result.phones or () if isfinite(box.score)],
            "ear_distance_face_widths": result.phone_metrics.ear_distance,
            "hand_count": None if result.hands is None else len(result.hands),
            "grip_pairs": pairs,
        })

    def finish(self, now: float, ended_by: str) -> None:
        if self.started is None:
            return
        completed = ended_by == "manual_end" and self.counts["evaluated"] > 0
        if completed:
            self.completed.append(self.index + 1)
        self.emit("b01_summary", {
            "completed": completed,
            "phone_rule_sets": self.rule_sets,
            **self.stats[Behavior.PHONE_USAGE].summary(),
            "ended_by": ended_by, "duration_seconds": round(now - self.started, 3),
            "evaluated_observations": self.counts["evaluated"],
            "unique_yolo_sources": len(self.sources),
            "fresh_yolo_inferences": self.counts["fresh_inference"],
            "cached_observations": self.counts["cached"],
            "phone_states": {state: self.counts[state] for state in
                             ("valid_with_bbox", "valid_empty", "stale", "failed", "invalid", "unavailable")},
            "empty_phone_observations": self.counts["valid_empty"],
            "unique_empty_yolo_sources": len(self.empty_sources),
            "b02_priority_count": self.counts["b02_priority"],
            "unique_b02_priority_yolo_sources": len(self.priority_sources),
            "source_interruptions": self.counts["source_interruptions"],
            **({"trial_rules": {
                behavior.value.lower(): {**stats.summary(), "yes_losses": self.trial_losses[behavior],
                                         "reasons": self.trial_reasons[behavior]}
                for behavior, stats in self.trial_stats.items()
            }} if self.trial_stats else {}),
            **{behavior.value.lower(): {**stats.summary(), "yes_losses": self.losses[behavior]}
               for behavior, stats in self.stats.items()},
        })
        self.started = None
        self.recording_since = None
        self.index += 1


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
