import tempfile
import time
import unittest
from pathlib import Path

from src.agent_status import (
    get_agent_status_snapshot,
    get_last_log_activity,
    remove_dummy_drop_row_from_db,
    strip_dummy_drop_items,
)
from src.db import StateDB
from src.spotify import COOLDOWN_META_KEY


class AgentStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db = StateDB(str(self.tmp_path / "state.db"))
        self.log_path = self.tmp_path / "agent.log"
        self.cooldown_path = self.tmp_path / "cooldown.json"

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_status_banner_stopped_running_and_cooldown(self) -> None:
        self.log_path.write_text("2026-12-26 14:55:00 [INFO] test: hello\n", encoding="utf-8")
        self.assertEqual(get_last_log_activity(self.log_path), "2026-12-26 14:55:00")
        self.assertEqual(get_last_log_activity(self.tmp_path / "missing.log"), "No log yet")

        self.db.save_track({"id": "t1", "name": "Demo", "artists": "Art"}, "Pop", "Gloss", "ok", True)
        self.db.record_play("t1", played_at=int(time.time()) - 120, source="live")

        stopped = get_agent_status_snapshot(
            self.db, process_running=False, cooldown_path=self.cooldown_path, log_path=self.log_path
        )
        self.assertEqual(stopped["status_key"], "stopped")
        self.assertIn("Stopped", stopped["badge"])
        self.assertIn("main.py", stopped["hint"])
        self.assertEqual(stopped["last_track"]["name"], "Demo")

        running = get_agent_status_snapshot(
            self.db, process_running=True, cooldown_path=self.cooldown_path, log_path=self.log_path
        )
        self.assertEqual(running["status_key"], "running")
        self.assertIn("Running", running["badge"])

        self.db.set_meta(COOLDOWN_META_KEY, str(int(time.time()) + 1800))
        cooldown = get_agent_status_snapshot(
            self.db, process_running=True, cooldown_path=self.cooldown_path, log_path=self.log_path
        )
        self.assertEqual(cooldown["status_key"], "cooldown")
        self.assertIn("Cooldown Active", cooldown["badge"])

    def test_dummy_drop_cleanup_preserves_real_entries(self) -> None:
        items = [
            {"query_title": "Example Unreleased Snippet", "artist": "Example Artist", "category": "unreleased"},
            {"query_title": "Real OST Track", "artist": "Real Composer", "category": "game_ost"},
        ]
        kept, removed = strip_dummy_drop_items(items)
        self.assertEqual(removed, 1)
        self.assertEqual([k["query_title"] for k in kept], ["Real OST Track"])

        with self.db.conn:
            self.db.conn.execute(
                "INSERT INTO drop_watchlist (query_title, artist, category, status) VALUES (?, ?, 'unreleased', 'watching')",
                ("Example Unreleased Snippet", "Example Artist"),
            )
            self.db.conn.execute(
                "INSERT INTO drop_watchlist (query_title, artist, category, status) VALUES (?, ?, 'anime_ost', 'watching')",
                ("Real Anime Track", "Composer"),
            )
        deleted = remove_dummy_drop_row_from_db(self.db)
        self.assertEqual(deleted, 1)
        left = self.db.conn.execute("SELECT query_title FROM drop_watchlist").fetchall()
        self.assertEqual([r[0] for r in left], ["Real Anime Track"])


if __name__ == "__main__":
    unittest.main()
