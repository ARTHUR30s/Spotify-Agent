import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import autopilot as autopilot_cli
from src.context_autopilot import (
    _resolve_process_name,
    evaluate_context_rule,
    load_autopilot_rules,
    maybe_execute_playback_control,
    run_autopilot_tick,
)
from src.db import StateDB
from src.spotify import COOLDOWN_META_KEY


class AutopilotUpgradeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        live_rules = Path("watchlists/autopilot_rules.json")
        self.rules_path = live_rules if live_rules.exists() else Path("watchlists/autopilot_rules.example.json")
        self.state_path = self.tmp_path / "autopilot_state.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_resolve_process_name_ctypes_and_access_denied(self) -> None:
        fake_k32 = MagicMock()
        fake_k32.OpenProcess.return_value = 42

        def _fake_query(handle, flags, buf, size_ptr):
            buf.value = r"C:\Program Files\Microsoft VS Code\Code.exe"
            return 1

        fake_k32.QueryFullProcessImageNameW.side_effect = _fake_query
        with patch("src.context_autopilot.sys.platform", "win32"):
            with patch("src.context_autopilot.ctypes.windll", create=True) as mock_windll:
                mock_windll.kernel32 = fake_k32
                self.assertEqual(_resolve_process_name(1234), "Code.exe")
                fake_k32.CloseHandle.assert_called_once_with(42)

        # Access denied (OpenProcess returns 0) -> returns "" safely
        fake_k32_denied = MagicMock()
        fake_k32_denied.OpenProcess.return_value = 0
        with patch("src.context_autopilot.sys.platform", "win32"):
            with patch("src.context_autopilot.ctypes.windll", create=True) as mock_windll:
                mock_windll.kernel32 = fake_k32_denied
                self.assertEqual(_resolve_process_name(9999), "")

    def test_multi_rule_priority_specificity_and_gaming_default(self) -> None:
        rules = load_autopilot_rules(self.rules_path)
        gaming = evaluate_context_rule(
            app_category="gaming",
            weather_bucket="clear",
            calendar_state="free",
            time_of_day="evening",
            rules=rules,
        )
        if self.rules_path.name == "autopilot_rules.json":
            self.assertEqual(gaming["recommended_playlist"], "Death Stranding: Director's Cut Playlist")
        else:
            self.assertTrue(bool(gaming["recommended_playlist"]))

        # Rainy Evening (priority=25) beats Coding Deep Focus (priority=20), both recorded
        both = evaluate_context_rule(
            app_category="coding",
            weather_bucket="rainy",
            calendar_state="free",
            time_of_day="evening",
            rules=rules,
        )
        self.assertEqual(both["matched_rule"], "Rainy Evening")
        self.assertIn("Rainy Evening", both["all_matched_rules"])
        self.assertIn("Coding Deep Focus", both["all_matched_rules"])

        # call_active always wins
        call = evaluate_context_rule(
            app_category="call_active",
            weather_bucket="rainy",
            calendar_state="busy_focus",
            time_of_day="evening",
            rules=rules,
        )
        self.assertEqual(call["matched_rule"], "Voice or Video Call")
        self.assertGreaterEqual(len(call["all_matched_rules"]), 3)

    def test_change_only_toast_deduplication_and_utf8(self) -> None:
        notifier = MagicMock(return_value=(True, "mock", "ok"))
        s1 = run_autopilot_tick(
            rules_path=self.rules_path,
            state_path=self.state_path,
            notify=True,
            window_info={"process_name": "Code.exe", "title": "app.py"},
            weather_bucket="clear",
            calendar_info={"state": "free", "active_event": None},
            time_of_day_override="afternoon",
            notifier=notifier,
        )
        s2 = run_autopilot_tick(
            rules_path=self.rules_path,
            state_path=self.state_path,
            notify=True,
            window_info={"process_name": "Code.exe", "title": "other.py"},
            weather_bucket="clear",
            calendar_info={"state": "free", "active_event": None},
            time_of_day_override="afternoon",
            notifier=notifier,
        )
        s3 = run_autopilot_tick(
            rules_path=self.rules_path,
            state_path=self.state_path,
            notify=True,
            window_info={"process_name": "DeathStranding.exe", "title": "Death Stranding"},
            weather_bucket="clear",
            calendar_info={"state": "free", "active_event": None},
            time_of_day_override="afternoon",
            notifier=notifier,
        )
        self.assertTrue(s1["toast_sent"])
        self.assertFalse(s2["toast_sent"])
        self.assertTrue(s3["toast_sent"])
        self.assertEqual(notifier.call_count, 2)

        # UTF-8 middle dot preserved without \u00b7 escaping
        raw_json = self.rules_path.read_text(encoding="utf-8")
        self.assertIn("·", raw_json)
        self.assertNotIn(r"\u00b7", raw_json)

    def test_cli_loop_simulate_and_test_toast(self) -> None:
        # --test-toast
        buf = io.StringIO()
        with patch("scripts.autopilot.send_toast_notification", return_value=(True, "mock_winrt", "ok")) as mock_t:
            with redirect_stdout(buf):
                rc = autopilot_cli.main(["--test-toast"])
        self.assertEqual(rc, 0)
        mock_t.assert_called_once()
        self.assertIn("mock_winrt", buf.getvalue())

        # --simulate-* must NOT overwrite existing state file
        self.state_path.write_text('{"sentinel": "keep_me"}', encoding="utf-8")
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = autopilot_cli.main([
                "--state", str(self.state_path),
                "--simulate-app", "coding",
                "--simulate-weather", "rainy",
                "--simulate-time", "evening",
            ])
        self.assertEqual(rc2, 0)
        sim_out = json.loads(buf2.getvalue())
        self.assertTrue(sim_out["simulated"])
        self.assertEqual(sim_out["recommendation"]["matched_rule"], "Rainy Evening")
        self.assertEqual(json.loads(self.state_path.read_text(encoding="utf-8")), {"sentinel": "keep_me"})

        # --loop --max-ticks 2 --interval 2 --no-notify exits cleanly
        with patch("scripts.autopilot.time.sleep") as mock_sleep:
            with redirect_stdout(io.StringIO()):
                rc3 = autopilot_cli.main([
                    "--state", str(self.state_path),
                    "--loop", "--max-ticks", "2", "--interval", "2", "--no-notify",
                ])
        self.assertEqual(rc3, 0)
        mock_sleep.assert_called_once_with(2)

    def test_control_mode_blocked_when_env_false_or_cooldown_active(self) -> None:
        dec = {"action": "pause_if_control"}
        with patch.dict(os.environ, {"AUTOPILOT_CONTROL_PLAYBACK": "false"}):
            self.assertEqual(maybe_execute_playback_control("control", dec), "blocked_env_disabled")

        db_path = self.tmp_path / "state.db"
        db = StateDB(str(db_path))
        db.set_meta(COOLDOWN_META_KEY, str(int(time.time()) + 3600))
        db.close()
        with patch.dict(os.environ, {"AUTOPILOT_CONTROL_PLAYBACK": "true"}):
            self.assertEqual(maybe_execute_playback_control("control", dec, db_path=db_path), "blocked_cooldown")


if __name__ == "__main__":
    unittest.main()
