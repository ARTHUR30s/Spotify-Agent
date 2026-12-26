import tempfile
import time
import unittest
from pathlib import Path

from src.db import StateDB
from src.taste import (
    FeedbackDetector,
    backfill_feedback_from_play_events,
    compute_ema_taste_vector,
    compute_taste_drift,
)
from src.embeddings import encode_vector


class Phase3TasteTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = StateDB(str(Path(self._tmp.name) / "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_polling_diff_detector_conservative_skip_and_pause(self) -> None:
        det = FeedbackDetector(max_poll_gap_seconds=120)
        # Start playing Track A at 5s
        self.assertEqual(det.observe({"id": "A", "progress_ms": 5_000, "duration_ms": 200_000, "is_playing": True}, now_ts=1000), [])
        # Pause Track A -> must NOT emit skip
        self.assertEqual(det.observe({"id": "A", "progress_ms": 10_000, "duration_ms": 200_000, "is_playing": False}, now_ts=1010), [])
        # Switch to B while A was paused -> must NOT emit early_skip
        self.assertEqual(det.observe({"id": "B", "progress_ms": 2_000, "duration_ms": 180_000, "is_playing": True}, now_ts=1020), [])

        # Quick skip: B playing at 5s -> switch to C at 10s (gap 15s) -> early_skip!
        evs = det.observe({"id": "C", "progress_ms": 2_000, "duration_ms": 180_000, "is_playing": True}, now_ts=1035)
        self.assertTrue(any(e["track_id"] == "B" and e["event_type"] == "early_skip" for e in evs))

        # Completed: C reaches 85%
        evs2 = det.observe({"id": "C", "progress_ms": 160_000, "duration_ms": 180_000, "is_playing": True}, now_ts=1190)
        self.assertTrue(any(e["track_id"] == "C" and e["event_type"] == "completed" for e in evs2))

        # Replay: switching back to A within 2 hours emits replay
        evs3 = det.observe({"id": "A", "progress_ms": 1_000, "duration_ms": 200_000, "is_playing": True}, now_ts=1205)
        self.assertTrue(any(e["track_id"] == "A" and e["event_type"] == "replay" for e in evs3))

        # Idle/app close -> no fake skip
        self.assertEqual(det.observe(None, now_ts=1220), [])

    def test_backfill_never_fabricates_skips(self) -> None:
        self.db.record_play("t1", played_at=1000, source="live", increment_count=False)
        self.db.record_play("t1", played_at=1500, source="live", increment_count=False)
        self.db.record_play("t2", played_at=2000, source="catch-up", increment_count=False)
        count = backfill_feedback_from_play_events(self.db)
        self.assertEqual(count, 3)
        evs = self.db.get_feedback_events()
        self.assertEqual(len(evs), 3)
        self.assertFalse(any(e["event_type"] == "early_skip" for e in evs))
        self.assertTrue(any(e["track_id"] == "t1" and e["event_type"] == "replay" for e in evs))

    def test_ema_taste_vector_and_drift(self) -> None:
        now = int(time.time())
        t_old = {"id": "t_old", "name": "Old Rock", "artists": "R"}
        t_new = {"id": "t_new", "name": "New Pop", "artists": "P"}
        self.db.save_track(t_old, "Rock & Indie", "Warm Timber", "ok", True)
        self.db.save_track(t_new, "Pop", "Gloss", "ok", True)
        self.db.save_embedding("t_old", "gemini-embedding-001", encode_vector([1.0, 0.0, 0.0, 0.0]), 4, text_hash="1")
        self.db.save_embedding("t_new", "gemini-embedding-001", encode_vector([0.0, 1.0, 0.0, 0.0]), 4, text_hash="2")
        self.db.save_track_tags("t_new", "lastfm", [("synth-pop", 1.0)])

        self.db.record_feedback_event("t_old", "completed", created_at=now - 50 * 86400)
        self.db.record_feedback_event("t_new", "replay", created_at=now - 2 * 86400)

        ema = compute_ema_taste_vector(self.db, model="gemini-embedding-001", dims=4, now_ts=now)
        self.assertIsNotNone(ema)
        # Recent replay of t_new ([0,1,0,0]) must dominate older completed t_old ([1,0,0,0])
        self.assertGreater(float(ema[1]), float(ema[0]))

        drift = compute_taste_drift(self.db, model="gemini-embedding-001", dims=4, recent_days=14, baseline_days=90, now_ts=now)
        self.assertIsNotNone(drift["drift_score"])
        self.assertIn("Pop", drift["era_label"])


if __name__ == "__main__":
    unittest.main()
