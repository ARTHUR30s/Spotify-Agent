import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.context_autopilot import (
    classify_app_category,
    evaluate_context_rule,
    load_autopilot_rules,
    parse_ics_events,
    parse_weather_bucket,
    run_autopilot_tick,
)
from src.db import StateDB
from src.drop_radar import (
    check_drop_watchlist,
    parse_rss_or_atom_matches,
    sync_watchlist_into_db,
    tag_local_audio_files,
)
from src.matchday import evaluate_matchday_state


class BatchBTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db = StateDB(str(self.tmp_path / "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_autopilot_suggest_rules_weather_and_ics(self) -> None:
        rules = load_autopilot_rules(Path("watchlists/autopilot_rules.json"))
        self.assertEqual(classify_app_category("Code.exe", "main.py - VS Code", rules), "coding")
        self.assertEqual(classify_app_category("Discord.exe", "Voice Connected", rules), "call_active")
        self.assertEqual(parse_weather_bucket({"current_weather": {"weathercode": 61, "is_day": 0}}), "rainy")

        ics = "BEGIN:VEVENT\nSUMMARY:Midterm Exam\nDTSTART:20261226T100000Z\nDTEND:20261226T120000Z\nEND:VEVENT\n"
        evs = parse_ics_events(ics)
        self.assertEqual(evs[0]["summary"], "Midterm Exam")

        dec = evaluate_context_rule(
            app_category="coding",
            weather_bucket="clear_night",
            calendar_state="free",
            time_of_day="late_night",
            rules=rules,
        )
        self.assertEqual(dec["matched_rule"], "Coding Deep Focus")

        state = run_autopilot_tick(
            state_path=self.tmp_path / "ap_state.json",
            window_info={"process_name": "Code.exe", "title": "main.py"},
            weather_bucket="rainy",
            calendar_info={"state": "free", "active_event": None},
        )
        self.assertEqual(state["mode"], "suggest")
        self.assertTrue((self.tmp_path / "ap_state.json").exists())

    def test_matchday_state_machine(self) -> None:
        cfg = {
            "teams": [
                {
                    "name": "FC Barcelona",
                    "pre_match_playlist": "Matchday Warm-Up",
                    "win_playlist": "Gloss & Stereo · Pop",
                    "cooldown_playlist": "Velvet Hours · R&B",
                }
            ]
        }
        ko = 10_000
        self.assertEqual(evaluate_matchday_state(cfg, [{"team": "FC Barcelona", "kickoff_epoch": ko}], now_ts=ko - 600)["state"], "pre_match")
        self.assertEqual(evaluate_matchday_state(cfg, [{"team": "FC Barcelona", "kickoff_epoch": ko}], now_ts=ko + 1800)["state"], "live")
        self.assertEqual(evaluate_matchday_state(cfg, [{"team": "FC Barcelona", "kickoff_epoch": ko, "status": "finished", "result": "win"}], now_ts=ko + 8000)["state"], "post_match_win")
        self.assertEqual(evaluate_matchday_state(cfg, [{"team": "FC Barcelona", "kickoff_epoch": ko, "status": "finished", "result": "loss"}], now_ts=ko + 8000)["state"], "post_match_loss")

    def test_drop_radar_rss_and_spotify_opt_in_and_tagger_dry_run(self) -> None:
        rss = """
        <rss><channel>
          <item><title>Cool Track (Official Audio) - Hero Artist</title><link>https://example.com/1</link></item>
          <item><title>Unrelated News</title><link>https://example.com/2</link></item>
        </channel></rss>
        """
        m = parse_rss_or_atom_matches(rss, "Cool Track", "Hero Artist")
        self.assertEqual(len(m), 1)
        self.assertTrue(m[0]["official_marker"])

        sync_watchlist_into_db(self.db, [{"query_title": "Cool Track", "artist": "Hero Artist", "rss_or_feed_url": "https://feed.test/rss"}])
        mock_sp = MagicMock()
        res = check_drop_watchlist(self.db, check_spotify=False, spotify=mock_sp, feed_fetcher=lambda url: rss)
        self.assertEqual(len(res["hits"]), 1)
        self.assertEqual(res["spotify_checks"], 0)
        self.assertEqual(mock_sp.search_track.call_count, 0)

        folder = self.tmp_path / "local_audio"
        folder.mkdir()
        (folder / "unreleased_demo.mp3").write_bytes(b"fake")
        dry = tag_local_audio_files(folder, artist="Hero", apply=False)
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["files"], 1)
        self.assertEqual(dry["updated"], 0)


if __name__ == "__main__":
    unittest.main()
