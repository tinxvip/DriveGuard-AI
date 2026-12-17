"""Audio policies with a fake monotonic clock and fake subprocess handles."""
from struct import unpack
from subprocess import TimeoutExpired
from threading import Event, Lock
import unittest
from unittest.mock import Mock, patch
import wave

from backend.app.ai.types import Behavior
from backend.app.warnings.audio import AudioState, AudioWorker, play_tink, play_warning_wav, temporary_warning_wav
from backend.app.warnings.types import AlertIntent, EngineResult, EventKind, EventTransition


class FakeClock:
    def __init__(self):
        self._lock = Lock()
        self._now = 10.0

    def __call__(self):
        with self._lock:
            return self._now

    def set(self, now):
        with self._lock:
            self._now = now


class FakePlayer:
    def __init__(self, *, code=None, ignore_terminate=False):
        self.code = code
        self.ignore_terminate = ignore_terminate
        self.terminated = 0
        self.killed = 0
        self.waited = 0

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated += 1
        if not self.ignore_terminate:
            self.code = -15

    def kill(self):
        self.killed += 1
        self.code = -9

    def wait(self, timeout=None):
        self.waited += 1
        if self.code is None:
            raise TimeoutExpired("fake-player", timeout)
        return self.code


def alert(name, event_id="event", issued=10.0):
    return AlertIntent(name, event_id, Behavior.PHONE_USAGE, issued, 5.0)


def transition(kind, event_id="event"):
    return EventTransition(event_id, Behavior.PHONE_USAGE, kind, 10.0, 10.0, "fixture")


class AudioWorkerTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.player = FakePlayer()
        self.launch = Mock(return_value=self.player)
        self.worker = self.enterContext(AudioWorker(enabled=True, clock=self.clock, launch=self.launch))

    def opening(self, *alerts, event_id="event"):
        return EngineResult((), (transition(EventKind.START, event_id),), alerts)

    def wait_for(self, state, name, *, worker=None):
        worker = self.worker if worker is None else worker

        def matching():
            status = worker.snapshot().latest
            return status if status and status.state is state and status.intent.intent_id == name else None

        with worker._wake:
            result = worker._wake.wait_for(matching, timeout=2.0)
        self.assertIsNotNone(result, worker.snapshot())
        return result

    def test_tink_uses_one_absolute_offline_command(self):
        with patch("backend.app.warnings.audio.Popen") as popen:
            play_tink()
        self.assertEqual(("/usr/bin/afplay", "/System/Library/Sounds/Tink.aiff"), popen.call_args.args[0])
        self.assertNotIn("shell", popen.call_args.kwargs)

    def test_warning_wav_has_two_faded_tones_and_exact_silence(self):
        with temporary_warning_wav() as path:
            with wave.open(str(path), "rb") as audio:
                self.assertEqual((1, 2, 48_000, 29_760, "NONE"), audio.getparams()[:5])
                samples = unpack("<29760h", audio.readframes(audio.getnframes()))
            with patch("backend.app.warnings.audio.Popen") as popen:
                play_warning_wav(path)
            self.assertEqual(("/usr/bin/afplay", str(path)), popen.call_args.args[0])
        self.assertFalse(path.exists())
        first, gap, second = samples[:10_560], samples[10_560:19_200], samples[19_200:]
        self.assertFalse(any(gap))
        for tone, expected in ((first, 880), (second, 1046)):
            with self.subTest(frequency=expected):
                self.assertEqual((0, 0), (tone[0], tone[-1]))
                peak = max(map(abs, tone))
                self.assertTrue(19_000 <= peak <= 19_661)
                self.assertLess(max(map(abs, tone[:240])), peak / 2)
                self.assertLess(max(map(abs, tone[-240:])), peak / 2)
                middle = tone[480:-480]
                crossings = sum(left <= 0 < right for left, right in zip(middle, middle[1:]))
                self.assertLessEqual(abs(crossings * 48_000 / (len(middle) - 1) - expected), 5)

    def test_temporary_warning_wav_outlives_player_cleanup(self):
        paths_at_reap = []
        with temporary_warning_wav() as path:
            player = FakePlayer()
            wait = player.wait

            def check_file_then_wait(timeout=None):
                paths_at_reap.append(path.exists())
                return wait(timeout)

            player.wait = check_file_then_wait
            with patch("backend.app.warnings.audio.Popen", return_value=player):
                with AudioWorker(enabled=True, clock=self.clock, launch=lambda: play_warning_wav(path)) as worker:
                    worker.apply(self.opening(alert("double-beep")))
                    self.wait_for(AudioState.PLAYING, "double-beep", worker=worker)
            self.assertEqual([True], paths_at_reap)
            self.assertFalse(worker._worker.is_alive())
        self.assertFalse(path.exists())

    def test_no_intent_no_launch_and_duplicate_stays_deduplicated(self):
        self.worker.apply(EngineResult(()))
        self.launch.assert_not_called()
        self.launch.return_value = player = FakePlayer(code=0)
        intent = alert("first")
        self.clock.set(10.125)
        self.worker.apply(self.opening(intent, intent))
        completed = self.wait_for(AudioState.COMPLETED, "first")
        self.assertEqual(125., completed.launch_latency_ms)
        self.worker.apply(EngineResult((), alerts=(intent,)))
        self.assertIs(completed, self.worker.snapshot().latest)
        self.assertEqual(1, player.waited)
        self.launch.assert_called_once()

    def test_queue_full_drops_newest_and_preserves_fifo_without_overlap(self):
        second, third = FakePlayer(), FakePlayer()
        self.launch.side_effect = [self.player, second, third]
        self.worker.apply(self.opening(alert("first")))
        self.wait_for(AudioState.PLAYING, "first")
        self.worker.apply(EngineResult((), alerts=(alert("second"), alert("third"), alert("fourth"))))
        snapshot = self.worker.snapshot()
        self.assertEqual(2, snapshot.queued)
        self.assertEqual(("fourth", AudioState.DROPPED, "queue_full"),
                         (snapshot.latest.intent.intent_id, snapshot.latest.state, snapshot.latest.reason))
        self.launch.assert_called_once()
        self.player.code = 0
        self.wait_for(AudioState.PLAYING, "second")
        self.assertEqual(1, self.player.waited)
        second.code = 0
        self.wait_for(AudioState.PLAYING, "third")
        self.assertEqual(1, second.waited)
        self.worker.apply(EngineResult((), alerts=(alert("fourth"),)))
        self.assertEqual(3, self.launch.call_count)
        self.assertEqual(0, self.worker.snapshot().queued)

    def test_age_boundary_checked_again_for_queued_intents(self):
        self.worker.apply(self.opening(alert("first")))
        self.wait_for(AudioState.PLAYING, "first")
        self.worker.apply(EngineResult((), alerts=(alert("queued"),)))
        self.clock.set(11.0)
        self.player.code = 0
        expired = self.wait_for(AudioState.DROPPED, "queued")
        self.assertEqual("expired", expired.reason)
        self.launch.assert_called_once()
        self.worker.apply(EngineResult((), alerts=(alert("already-expired"),)))
        self.assertEqual("expired", self.worker.snapshot().latest.reason)

    def test_end_cancels_same_event_with_other_event_still_eligible(self):
        other = FakePlayer()
        self.launch.side_effect = [self.player, other]
        self.worker.apply(self.opening(alert("first")))
        self.wait_for(AudioState.PLAYING, "first")
        self.worker.apply(EngineResult((), alerts=(alert("same-event-queued"),)))
        self.worker.apply(self.opening(alert("unrelated", "other"), event_id="other"))
        self.worker.apply(EngineResult((), (transition(EventKind.END),), (alert("too-late"),)))
        self.wait_for(AudioState.PLAYING, "unrelated")
        self.assertEqual(1, self.player.terminated)
        self.assertEqual(1, self.player.waited)
        self.assertEqual(2, self.launch.call_count)
        self.assertEqual(0, self.worker.snapshot().queued)

    def test_mute_cancels_pending_and_playing_and_unmute_does_not_replay(self):
        first, second, third = [alert(name) for name in ("first", "second", "third")]
        self.worker.apply(self.opening(first))
        self.wait_for(AudioState.PLAYING, "first")
        self.worker.apply(EngineResult((), alerts=(second,)))
        self.worker.set_enabled(False)
        self.wait_for(AudioState.MUTED, "first")
        self.assertEqual(1, self.player.terminated)
        self.assertEqual(0, self.worker.snapshot().queued)
        self.worker.apply(EngineResult((), alerts=(third,)))
        self.assertEqual(AudioState.MUTED, self.worker.snapshot().latest.state)
        self.worker.set_enabled(True)
        self.worker.apply(EngineResult((), alerts=(first, second, third)))
        self.launch.assert_called_once()
        self.launch.return_value = FakePlayer(code=0)
        self.worker.apply(EngineResult((), alerts=(alert("new"),)))
        self.wait_for(AudioState.COMPLETED, "new")

    def test_default_muted_consumes_intent_id(self):
        with AudioWorker(clock=self.clock, launch=self.launch) as muted:
            intent = alert("first")
            muted.apply(self.opening(intent))
            self.assertEqual(AudioState.MUTED, muted.snapshot().latest.state)
            muted.set_enabled(True)
            muted.apply(EngineResult((), alerts=(intent,)))
            self.assertEqual(0, muted.snapshot().queued)
        self.launch.assert_not_called()

    def test_launch_and_process_failures_leave_worker_ready_for_next_intent(self):
        self.launch.side_effect = [OSError("afplay missing"), FakePlayer(code=4), FakePlayer(code=0)]
        self.worker.apply(self.opening(alert("launch-error")))
        self.assertIn("afplay missing", self.wait_for(AudioState.FAILED, "launch-error").reason)
        self.worker.apply(EngineResult((), alerts=(alert("exit-error"),)))
        self.assertEqual("exit_code_4", self.wait_for(AudioState.FAILED, "exit-error").reason)
        self.worker.apply(EngineResult((), alerts=(alert("success"),)))
        self.wait_for(AudioState.COMPLETED, "success")

    def test_timeout_terminates_kills_and_reaps_owned_player(self):
        self.player.ignore_terminate = True
        self.worker.apply(self.opening(alert("first")))
        self.wait_for(AudioState.PLAYING, "first")
        self.clock.set(12.0)
        failed = self.wait_for(AudioState.FAILED, "first")
        self.assertEqual("player_timeout", failed.reason)
        self.assertEqual((1, 1, 2), (self.player.terminated, self.player.killed, self.player.waited))

    def test_end_during_spawn_remains_nonblocking_and_reaps_on_return(self):
        entering, release = Event(), Event()

        def slow_launch():
            entering.set()
            if not release.wait(timeout=2):
                raise RuntimeError("test launch did not resume")
            return self.player

        self.launch.side_effect = slow_launch
        self.worker.apply(self.opening(alert("first")))
        try:
            self.assertTrue(entering.wait(timeout=2))
            self.worker.apply(EngineResult((), (transition(EventKind.END),)))
        finally:
            release.set()
        cancelled = self.wait_for(AudioState.DROPPED, "first")
        self.assertEqual("event_closed", cancelled.reason)
        self.assertEqual((1, 1), (self.player.terminated, self.player.waited))

    def test_close_drops_queue_and_joins_worker_after_reaping(self):
        self.worker.apply(self.opening(alert("first")))
        self.wait_for(AudioState.PLAYING, "first")
        self.worker.apply(EngineResult((), alerts=(alert("queued"),)))
        self.worker.close()
        self.assertFalse(self.worker._worker.is_alive())
        self.assertEqual(0, self.worker.snapshot().queued)
        self.assertEqual("shutdown", self.worker.snapshot().latest.reason)
        self.assertEqual((1, 1), (self.player.terminated, self.player.waited))
        self.launch.assert_called_once()
