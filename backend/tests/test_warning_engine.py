"""Deterministic tests of the warning engine's public contracts."""
from dataclasses import replace
from math import inf, nextafter
import unittest
from unittest.mock import patch
from uuid import UUID

from backend.app.ai.config import AIConfig
from backend.app.ai.types import Behavior, BehaviorResult, Evidence, FrameResult, Signal, Validity
from backend.app.warnings import EventKind, TemporalEngine, WarningState

B01, B02, B03, B04 = tuple(Behavior)


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now


class WarningEngineTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.engine = TemporalEngine(clock=self.clock)
        self.sequence = 0

    def make_frame(self, at, *, yes=(), unknown=(), ages=None, validity=None,
                   priority=False, phone_empty=False):
        ages, validity = ages or {}, validity or {}
        self.sequence += 1
        results = []
        for behavior in Behavior:
            signal = Signal.UNKNOWN if behavior in unknown else Signal.YES if behavior in yes else Signal.NO
            reason = "phone_empty" if phone_empty and behavior in (B01, B02) else "test_signal"
            if priority and behavior is B01:
                signal, reason = Signal.NO, "b02_priority"
            names = ("phone", "face", "hand") if behavior is B01 else (
                ("phone", "face") if behavior is B02 else ("face",)
            )
            results.append(BehaviorResult(behavior, signal, reason, evaluated_monotonic=at, evidence=tuple(
                Evidence(name, validity.get(name, Validity.VALID), ages.get(name, 0.0)) for name in names
            )))
        return FrameResult(self.sequence, at, tuple(results), at)

    def feed(self, at, **kwargs):
        self.clock.now = at
        return self.engine.accept(self.make_frame(at, **kwargs))

    def sustain(self, start, end, **kwargs):
        """Use exact dyadic samples so interval boundary tests can use nextafter."""
        seen = []
        at = start
        while at < end:
            seen.append(self.feed(at, **kwargs))
            at += .125
        seen.append(self.feed(end, **kwargs))
        return seen

    def state(self, result, behavior):
        return next(s for s in result.snapshots if s.behavior is behavior).state

    def test_observer_records_suspected_restart_inside_one_accept(self):
        with self.engine.observe_resets() as resets:
            first = self.feed(1., yes=(B01,), ages={"phone": 250.})
            restarted = self.feed(1.125, yes=(B01,))
            self.assertIs(first.snapshots[0].state, WarningState.SUSPECTED)
            self.assertIs(restarted.snapshots[0].state, WarningState.SUSPECTED)
            self.assertEqual(1.125, restarted.snapshots[0].yes_started_monotonic)
            self.assertEqual(1, len(resets))
            reset = resets[0]
            self.assertEqual((B01, "accept", "stale_evidence", True),
                             (reset.behavior, reset.operation, reset.reason, reset.expired))
            self.assertEqual((1., 1.10, 1.10, 1.125), (reset.yes_started_monotonic, reset.deadline_monotonic,
                                                       reset.timestamp_monotonic, reset.observed_monotonic))
            self.assertIsNone(reset.event_id)
            self.feed(1.25, phone_empty=True)
            self.assertEqual(("phone_empty", False), (resets[-1].reason, resets[-1].expired))

    def test_observer_distinguishes_continuity_tick_and_interrupt(self):
        engine = self.engine = TemporalEngine(clock=self.clock, ai_config=AIConfig(face_ttl=.5))
        with engine.observe_resets() as resets:
            self.feed(1., yes=(B04,))
            engine.tick(1.251)
            self.feed(1.375, yes=(B04,))
            engine.interrupt(1.5)
            self.assertEqual([("tick", "observation_gap", True), ("interrupt", "source_interrupted", False)],
                             [(reset.operation, reset.reason, reset.expired) for reset in resets])

    def test_observer_preserves_results_ids_and_lifecycle_when_enabled(self):
        with patch("backend.app.warnings.engine.uuid4", return_value=UUID(int=42)):
            observed = TemporalEngine(clock=self.clock)
            reference = TemporalEngine(clock=self.clock)
        with observed.observe_resets() as resets:
            for index in range(53):
                self.clock.now = index / 8
                frame = self.make_frame(self.clock.now, yes=(B04,))
                active = observed.accept(frame)
                self.assertEqual(reference.accept(frame), active)
                if index == 12:
                    self.assertEqual(EventKind.START, active.events[0].kind)
                if index == 52:
                    self.assertEqual(6.5, active.alerts[0].issued_monotonic)
            rejected = observed.accept(frame)
            self.assertEqual(reference.accept(frame), rejected)
            self.assertIsNotNone(rejected.rejected_reason)
            self.assertFalse(resets)
            ended = observed.tick(7.)
            self.assertEqual(reference.tick(7.), ended)
            self.assertEqual(ended.events[0].event_id, resets[0].event_id)
            self.assertIs(resets[0].previous_state, WarningState.CONFIRMED)
            self.assertEqual("stale_evidence", resets[0].reason)
            self.assertEqual(reference.end_session(7.125), observed.end_session(7.125))

    def test_all_confirmation_boundaries(self):
        for behavior, threshold in ((B01, 2.), (B02, 2.), (B03, 3.), (B04, 1.5)):
            for at, expected in ((nextafter(threshold, -inf), WarningState.SUSPECTED),
                                 (threshold, WarningState.CONFIRMED),
                                 (nextafter(threshold, inf), WarningState.CONFIRMED)):
                with self.subTest(behavior=behavior, at=at):
                    self.setUp()
                    results = self.sustain(0., threshold - .125, yes=(behavior,))
                    results.append(self.feed(at, yes=(behavior,)))
                    self.assertEqual(self.state(results[-1], behavior), expected)
                    self.assertFalse(any(result.alerts for result in results[:-1]))
                    if expected is WarningState.CONFIRMED:
                        self.assertEqual(results[-1].events[0].kind, EventKind.START)
                        self.assertEqual(results[-1].alerts[0].event_id, results[-1].events[0].event_id)

    def test_tick_at_continuity_boundary_before_accept(self):
        for at in (nextafter(.25, -inf), .25, nextafter(.25, inf)):
            with self.subTest(at=at):
                self.setUp()
                self.feed(0., yes=(B04,))
                tick = self.engine.tick(at)
                self.assertEqual(self.state(tick, B04),
                                 WarningState.SUSPECTED if at <= .25 else WarningState.UNKNOWN)
                result = self.feed(at, yes=(B04,))
                snap = result.snapshots[3]
                self.assertEqual(snap.yes_started_monotonic, 0. if at <= .25 else at)
                self.assertFalse(tick.alerts or result.alerts)
        # Reverse the call order at the inclusive boundary.
        self.setUp()
        self.feed(0., yes=(B04,))
        accepted = self.feed(.25, yes=(B04,))
        self.assertEqual(accepted, self.engine.tick(.25))

    def test_ttl_boundaries_use_processing_time_and_preserve_cached_age(self):
        for detector, limit in (("phone", .35), ("face", .25), ("hand", .25)):
            for now in (nextafter(limit, -inf), limit, nextafter(limit, inf)):
                with self.subTest(detector=detector, now=now):
                    self.setUp()
                    evaluated = .125
                    frame = self.make_frame(evaluated, yes=(B01,), ages={detector: 125.})
                    self.clock.now = now
                    accepted = self.engine.accept(frame)
                    self.assertEqual(self.state(accepted, B01),
                                     WarningState.SUSPECTED if now <= limit else WarningState.UNKNOWN)
        self.setUp()
        self.feed(.125, yes=(B01,), ages={"phone": 125.})
        self.feed(.25, yes=(B01,), ages={"phone": 250.})
        self.assertEqual(self.state(self.engine.tick(.35), B01), WarningState.SUSPECTED)
        result = self.engine.tick(nextafter(.35, inf))
        self.assertEqual(self.state(result, B01), WarningState.UNKNOWN)
        self.assertEqual(result.snapshots[0].reason, "stale_evidence")

    def test_no_unknown_and_failure_break_chains_and_events(self):
        for kind in ("no", "unknown", "stale", "failed", "missing_age"):
            with self.subTest(kind=kind):
                self.setUp()
                confirmed = self.sustain(0., 1.5, yes=(B04,))[-1]
                if kind == "no":
                    result = self.feed(1.625)
                elif kind == "unknown":
                    result = self.feed(1.625, unknown=(B04,))
                elif kind == "missing_age":
                    result = self.feed(1.625, yes=(B04,), ages={"face": None})
                else:
                    state = Validity.STALE if kind == "stale" else Validity.FAILED
                    result = self.feed(1.625, yes=(B04,), validity={"face": state})
                self.assertEqual(self.state(result, B04),
                                 WarningState.NORMAL if kind == "no" else WarningState.UNKNOWN)
                self.assertEqual((result.events[0].kind, result.events[0].event_id),
                                 (EventKind.END, confirmed.events[0].event_id))
                next_yes = self.feed(1.75, yes=(B04,))
                self.assertEqual(self.state(next_yes, B04), WarningState.SUSPECTED)
                self.assertEqual(next_yes.snapshots[3].yes_duration_seconds, 0.)

    def test_rejections_and_tick_do_not_refresh_or_confirm(self):
        self.sustain(0., 1.375, yes=(B04,))
        duplicate = replace(self.make_frame(1.5, yes=(B04,)), sequence=self.sequence - 1)
        self.clock.now = 1.5
        for frame in (duplicate, replace(self.make_frame(1.25), captured_monotonic=1.25),
                      replace(self.make_frame(1.5), captured_monotonic=1.25)):
            rejected = self.engine.accept(frame)
            self.assertIsNotNone(rejected.rejected_reason)
            self.assertFalse(rejected.events or rejected.alerts)
            self.assertEqual(rejected.snapshots[3].yes_duration_seconds, 1.375)
        tick = self.engine.tick(1.5)
        self.assertEqual(self.state(tick, B04), WarningState.SUSPECTED)
        self.assertFalse(tick.events or tick.alerts)
        expired = self.engine.tick(nextafter(1.625, inf))
        self.assertEqual(self.state(expired, B04), WarningState.UNKNOWN)
        self.assertFalse(expired.events or expired.alerts)

    def test_lifecycle_cooldown_boundaries_and_idempotence(self):
        started = self.sustain(0., 1.5, yes=(B04,))[-1]
        updates = self.sustain(1.625, 6.375, yes=(B04,))
        event = started.events[0]
        self.assertTrue(all(r.events[0].event_id == event.event_id and r.events[0].kind is EventKind.UPDATE
                            for r in updates))
        self.assertFalse(any(r.alerts for r in updates))
        before = self.feed(nextafter(6.5, -inf), yes=(B04,))
        self.assertFalse(before.alerts)
        self.assertFalse(self.engine.tick(6.5).alerts)
        reminder = self.feed(6.5, yes=(B04,))
        self.assertEqual(reminder.alerts[0].event_id, event.event_id)
        self.assertNotEqual(reminder.alerts[0].intent_id, started.alerts[0].intent_id)
        duplicate = replace(self.make_frame(6.5, yes=(B04,)), sequence=self.sequence - 1)
        self.assertFalse(self.engine.accept(duplicate).alerts)
        after = self.feed(nextafter(6.5, inf), yes=(B04,))
        self.assertFalse(after.alerts)
        end = self.feed(6.625).events[0]
        self.assertEqual((end.kind, end.event_id, end.started_monotonic, end.ended_monotonic),
                         (EventKind.END, event.event_id, 1.5, 6.625))
        self.assertFalse(self.feed(6.75).events)

    def test_cooldown_blocks_alert_not_new_event_and_is_per_behavior(self):
        first = self.sustain(0., 1.5, yes=(B04, B03))[-1]
        self.assertEqual([a.behavior for a in first.alerts], [B04])
        self.feed(1.625, yes=(B03,))
        before = self.sustain(1.75, 3., yes=(B03, B04))[-1]
        self.assertEqual([a.behavior for a in before.alerts], [B03])
        second = self.sustain(3.125, 3.25, yes=(B03, B04))[-1]
        start, = (e for e in second.events if e.kind is EventKind.START)
        self.assertEqual(start.behavior, B04)
        self.assertNotEqual(start.event_id, first.events[0].event_id)
        self.assertFalse(second.alerts)
        at = self.sustain(3.375, 6.5, yes=(B03, B04))[-1]
        self.assertEqual([(a.behavior, a.event_id) for a in at.alerts], [(B04, start.event_id)])

    def test_b02_priority_preserves_independent_behaviors(self):
        started = self.sustain(0., 3., yes=(B01, B03, B04))[-1]
        ids = {s.behavior: s.event_id for s in started.snapshots}
        redirected = self.feed(3.125, yes=(B02, B03, B04), priority=True,
                               validity={"hand": Validity.FAILED})
        end, = (e for e in redirected.events if e.kind is EventKind.END)
        self.assertEqual((end.event_id, end.reason), (ids[B01], "superseded_by_b02"))
        self.assertEqual(self.state(redirected, B02), WarningState.SUSPECTED)
        self.assertEqual([s.event_id for s in redirected.snapshots[2:]], [ids[B03], ids[B04]])
        confirmed = self.sustain(3.25, 5.125, yes=(B02, B03, B04), priority=True)[-1]
        self.assertEqual(self.state(confirmed, B02), WarningState.CONFIRMED)
        self.assertEqual(self.state(confirmed, B01), WarningState.NORMAL)

    def test_stale_b02_priority_is_unknown_instead_of_valid_suppression(self):
        self.sustain(0., 2., yes=(B01,))
        result = self.feed(2.125, yes=(B02,), priority=True, validity={"phone": Validity.STALE})
        self.assertEqual(self.state(result, B01), WarningState.UNKNOWN)
        self.assertEqual(self.state(result, B02), WarningState.UNKNOWN)
        self.assertEqual(result.events[0].reason, "b02_priority_evidence_unavailable")
        self.assertFalse(result.alerts)

    def test_valid_phone_empty_does_not_require_hand(self):
        result = self.feed(0., phone_empty=True, validity={"hand": Validity.FAILED})
        self.assertEqual((self.state(result, B01), self.state(result, B02)),
                         (WarningState.NORMAL, WarningState.NORMAL))

    def test_silence_closes_at_deadline_once_without_new_alert(self):
        opening = self.sustain(0., 1.5, yes=(B04,))[-1].events[0]
        self.assertFalse(self.engine.tick(1.75).events)
        expiry = self.engine.tick(2.0)
        ending, = expiry.events
        self.assertEqual((ending.event_id, ending.ended_monotonic, ending.reason),
                         (opening.event_id, 1.75, "stale_evidence"))
        self.assertEqual(self.state(expiry, B04), WarningState.UNKNOWN)
        self.assertFalse(expiry.alerts or self.engine.tick(2.1).events)

    def test_interrupt_and_session_reset_preserve_identity_without_reuse(self):
        first = self.sustain(0., 1.5, yes=(B04,))[-1]
        self.clock.now = 1.625
        sentinel = self.make_frame(1.625, unknown=tuple(Behavior))
        sentinel = replace(sentinel, sequence=None, captured_monotonic=None,
                           behaviors=tuple(replace(i, reason="source_interrupted") for i in sentinel.behaviors))
        stopped = self.engine.accept(sentinel)
        self.assertEqual((stopped.events[0].event_id, stopped.events[0].reason),
                         (first.events[0].event_id, "source_interrupted"))
        self.assertTrue(all(s.state is WarningState.UNKNOWN for s in stopped.snapshots))
        self.assertFalse(self.engine.interrupt().events)
        self.sequence = 0
        second = self.sustain(1.75, 3.25, yes=(B04,))[-1]
        self.assertFalse(second.alerts)  # Same monitoring session retains cooldown on source loss.
        self.assertNotEqual(second.events[0].event_id, first.events[0].event_id)
        ended = self.engine.end_session(3.375)
        self.assertEqual((ended.events[0].event_id, ended.events[0].reason),
                         (second.events[0].event_id, "session_ended"))
        self.clock.now = 3.5
        old = self.make_frame(3.25, yes=(B04,))
        self.assertEqual(self.engine.accept(old).rejected_reason, "frame_before_source_boundary")
        self.sequence = 0
        third = self.sustain(3.5, 5., yes=(B04,))[-1]
        self.assertNotEqual(third.events[0].event_id, second.events[0].event_id)
        self.assertNotEqual(third.alerts[0].intent_id, first.alerts[0].intent_id)
        self.assertEqual(self.state(third, B04), WarningState.CONFIRMED)

    def test_first_frame_after_cooldown_can_remind(self):
        started = self.sustain(0., 1.5, yes=(B04,))[-1]
        self.sustain(1.625, 6.375, yes=(B04,))
        after = nextafter(6.5, inf)
        self.assertFalse(self.engine.tick(after).alerts)
        result = self.feed(after, yes=(B04,))
        intent, = result.alerts
        self.assertEqual((intent.event_id, intent.issued_monotonic), (started.events[0].event_id, after))

    def test_priority_interrupts_suspected_b01_without_treating_missing_as_normal(self):
        self.sustain(0., 1.875, yes=(B01,))
        redirected = self.feed(2., yes=(B02,), unknown=(B01,))
        self.assertEqual(self.state(redirected, B01), WarningState.UNKNOWN)
        self.assertEqual(redirected.snapshots[0].reason, "superseded_by_b02")
        self.assertEqual(self.state(redirected, B02), WarningState.SUSPECTED)
        self.assertFalse(redirected.events or redirected.alerts)
        restarted = self.feed(2.125, yes=(B01,))
        self.assertEqual(restarted.snapshots[0].yes_started_monotonic, 2.125)

    def test_late_frame_cannot_reopen_a_gap_that_already_expired(self):
        self.feed(0., yes=(B04,))
        self.assertEqual(self.state(self.engine.tick(.26), B04), WarningState.UNKNOWN)
        self.clock.now = .27
        late = self.engine.accept(self.make_frame(.24, yes=(B04,)))
        self.assertEqual(self.state(late, B04), WarningState.UNKNOWN)
        self.assertFalse(late.events or late.alerts)
        fresh = self.feed(.28, yes=(B04,))
        self.assertEqual(fresh.snapshots[3].yes_started_monotonic, .28)
