import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.db import StateDB
from src.desktop_sync import (
    build_desktop_sync_payload,
    extract_palette_from_image,
    interpolate_active_lyric,
    maybe_update_discord_rpc,
)
from src.group_queue import export_group_queue, parse_playlist_file_bytes, solve_fair_group_queue


class BatchCTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db = StateDB(str(self.tmp_path / "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_group_queue_veto_balance_and_artist_spacing(self) -> None:
        csv_a = "title,artists\nSong A1,ArtX\nSong A2,ArtX\nShared Hit,OverlapArt\nBanned Song,BadGuy\n"
        csv_b = "title,artists\nSong B1,ArtY\nShared Hit,OverlapArt\nSong B2,ArtZ\n"
        pl_a = parse_playlist_file_bytes("alice.csv", csv_a.encode("utf-8"))
        pl_b = parse_playlist_file_bytes("bob.csv", csv_b.encode("utf-8"))

        res = solve_fair_group_queue({"alice": pl_a, "bob": pl_b}, veto_terms=["badguy"], limit=10)
        names = [t["name"] for t in res["queue"]]
        self.assertNotIn("Banned Song", names)
        self.assertEqual(res["summary"]["vetoed_removed"], 1)
        self.assertEqual(res["queue"][0]["name"], "Shared Hit")
        self.assertEqual(res["summary"]["overlap_tracks"], 1)

        # No back-to-back ArtX
        for i in range(1, len(res["queue"])):
            a1 = res["queue"][i - 1]["artists"].lower()
            a2 = res["queue"][i]["artists"].lower()
            self.assertNotEqual(a1, a2)

        csv_p, m3u_p = export_group_queue(res, output_dir=self.tmp_path / "exp")
        self.assertTrue(csv_p.exists() and m3u_p.exists())

    def test_desktop_sync_palette_lyric_and_discord_default_off(self) -> None:
        img_path = self.tmp_path / "cover.png"
        Image.new("RGB", (64, 64), (20, 120, 220)).save(img_path)
        pal = extract_palette_from_image(img_path)
        self.assertTrue(pal["primary"].startswith("#"))
        self.assertTrue(pal["accent"].startswith("#"))
        self.assertTrue(pal["bg_tint"].startswith("#"))

        lrc = "[00:05.00] First line\n[00:10.00] Second line\n[00:20.00] Third line"
        self.assertEqual(interpolate_active_lyric(lrc, 6_000, polled_at=100, is_playing=True, now_ts=105), "Second line")

        with patch.dict(os.environ, {"ENABLE_DISCORD_RPC": "false"}):
            self.assertFalse(maybe_update_discord_rpc({"name": "X", "artists": "Y"}))

        np_path = self.tmp_path / "now_playing.json"
        np_path.write_text(
            json.dumps({"polled_at": 100, "track": {"id": "tr1", "name": "Demo", "artists": "Art", "progress_ms": 11_000, "is_playing": False}}),
            encoding="utf-8",
        )
        with self.db.conn:
            self.db.conn.execute(
                "INSERT INTO track_lyrics (track_id, source, plain_lyrics, synced_lrc, is_instrumental, status, fetched_at, next_retry_at) VALUES ('tr1', 'lrclib', 'First line\nSecond line', ?, 0, 'ok', 100, 0)",
                (lrc,),
            )

        payload = build_desktop_sync_payload(
            self.db,
            now_playing_path=np_path,
            cover_path=img_path,
            sync_json_path=self.tmp_path / "desktop_sync.json",
            hud_html_path=self.tmp_path / "hud.html",
            now_ts=100,
        )
        self.assertEqual(payload["active_lyric"], "Second line")
        self.assertTrue((self.tmp_path / "hud.html").exists())


if __name__ == "__main__":
    unittest.main()
