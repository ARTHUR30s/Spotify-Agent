import json
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.archaeology import compute_archaeology_report, import_extended_history_files
from src.db import StateDB
from src.embeddings import encode_vector
from src.lyrics import (
    LrcLibClient,
    chunk_lyrics,
    embed_lyric_chunks,
    export_lyric_diary,
    parse_lrc_lines,
    search_lyrics_keyword,
    search_lyrics_semantic,
    sync_lyrics_for_tracks,
)
from src.sentinel import (
    compute_playlist_diff,
    export_library_snapshots,
    list_graveyard,
    run_sentinel_snapshot,
)


class BatchATests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db = StateDB(str(self.tmp_path / "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    # ---------------- Sentinel ----------------
    def test_sentinel_cache_hit_swaps_graveyard_and_exports(self) -> None:
        sp = MagicMock()
        sp.get_current_user_id.return_value = "me"
        sp.get_all_playlists_detailed.return_value = [
            {"id": "pl_fol", "name": "Favorite Mix", "owner_id": "other", "snapshot_id": "snap1", "track_count": 2}
        ]
        sp.get_playlist_items_for_sentinel.return_value = [
            {"id": "t1", "uri": "spotify:track:t1", "name": "Song A", "artists": "Art", "album": "Alb", "isrc": "US1", "is_playable": 1, "is_local": 0},
            {"id": "t2", "uri": "spotify:track:t2", "name": "Song B", "artists": "Art2", "album": "Alb2", "isrc": "US2", "is_playable": 1, "is_local": 0},
        ]
        r1 = run_sentinel_snapshot(self.db, sp)
        self.assertEqual(r1["fetched"], 1)
        self.assertEqual(r1["cache_hits"], 0)

        # Unchanged snapshot_id -> skips item fetch completely
        r2 = run_sentinel_snapshot(self.db, sp)
        self.assertEqual(r2["fetched"], 0)
        self.assertEqual(r2["cache_hits"], 1)
        self.assertEqual(sp.get_playlist_items_for_sentinel.call_count, 1)

        # Changed snapshot_id: t1 swapped by ISRC, t2 removed
        sp.get_all_playlists_detailed.return_value = [
            {"id": "pl_fol", "name": "Favorite Mix", "owner_id": "other", "snapshot_id": "snap2", "track_count": 1}
        ]
        sp.get_playlist_items_for_sentinel.return_value = [
            {"id": "t1_remaster", "uri": "spotify:track:t1_remaster", "name": "Song A (Remaster)", "artists": "Art", "album": "Alb", "isrc": "US1", "is_playable": 1, "is_local": 0},
        ]
        r3 = run_sentinel_snapshot(self.db, sp)
        types = {e["diff_type"] for e in r3["diff_events"]}
        self.assertIn("replaced_or_swapped", types)
        self.assertIn("removed", types)
        self.assertEqual(len(list_graveyard(self.db)), 1)
        self.assertEqual(sp.replace_playlist_items.call_count, 0)  # never mutates followed

        exports = export_library_snapshots(self.db, ("json", "csv", "m3u"), output_dir=self.tmp_path / "exp")
        self.assertEqual(len(exports), 3)
        for p in exports:
            self.assertTrue(p.exists() and p.stat().st_size > 0)

    def test_sentinel_playability_regression(self) -> None:
        prev = [{"id": "t1", "name": "A", "artists": "B", "isrc": "X", "is_playable": True}]
        curr = [{"id": "t1", "name": "A", "artists": "B", "isrc": "X", "is_playable": False}]
        evs = compute_playlist_diff(prev, curr)
        self.assertEqual(evs[0]["diff_type"], "became_unplayable")

    # ---------------- Lyrics & Diary ----------------
    def test_lyrics_lrc_negative_cache_search_and_diary(self) -> None:
        parsed = parse_lrc_lines("[00:12.50] Rain on the glass\n[00:18.00] Coming home tonight")
        self.assertEqual(parsed, [(12500, "Rain on the glass"), (18000, "Coming home tonight")])

        t1 = {"id": "tr1", "name": "Rain Song", "artists": "Artist X", "album": "Night", "duration_ms": 180000}
        self.db.save_track(t1, "Electronic & Chill", "Neon Pulse", "ok", True)
        self.db.record_play("tr1", played_at=int(time.time()) - 100, source="live")

        ok_resp = MagicMock(status_code=200, ok=True, headers={})
        ok_resp.json.return_value = {
            "plainLyrics": "Rain on the glass\nComing home tonight\nOutgrowing the city\nQuiet lights glow",
            "syncedLyrics": "[00:12.50] Rain on the glass\n[00:18.00] Coming home tonight",
            "instrumental": False,
        }
        client = LrcLibClient(pace_seconds=0)
        with patch("src.lyrics.requests.get", return_value=ok_resp):
            s = sync_lyrics_for_tracks(self.db, client=client, limit=5)
        self.assertEqual(s["ok"], 1)

        # Negative cache on 404
        t2 = {"id": "tr2", "name": "Ghost Song", "artists": "Nobody"}
        self.db.save_track(t2, "Pop", "Gloss", "ok", True)
        miss_resp = MagicMock(status_code=404, ok=False, headers={})
        with patch("src.lyrics.requests.get", return_value=miss_resp) as mock_get:
            s1 = sync_lyrics_for_tracks(self.db, client=client, limit=5)
            s2 = sync_lyrics_for_tracks(self.db, client=client, limit=5)
        self.assertEqual(s1["not_found"], 1)
        self.assertEqual(s2["skipped_cached"], 2)
        self.assertEqual(mock_get.call_count, 2)  # /api/get + /api/search once

        # Keyword search offline
        kw = search_lyrics_keyword(self.db, "rain on the glass")
        self.assertEqual(len(kw), 1)
        self.assertEqual(kw[0]["timestamp"], "00:12")

        # Chunk embed + semantic search
        fake_emb = MagicMock()
        fake_emb.embed_texts_batch.side_effect = lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts]
        stored = embed_lyric_chunks(self.db, fake_emb, model="gemini-embedding-001", dims=4)
        self.assertGreaterEqual(stored, 1)
        sem = search_lyrics_semantic(self.db, [1.0, 0.0, 0.0, 0.0], model="gemini-embedding-001", dims=4)
        self.assertEqual(sem[0]["track_id"], "tr1")

        # Diary export
        notes = export_lyric_diary(self.db, output_dir=self.tmp_path / "diary", days=7)
        self.assertEqual(len(notes), 1)
        self.assertIn("Rain Song", notes[0].read_text(encoding="utf-8"))

    # ---------------- Archaeology ----------------
    def test_archaeology_import_dedup_debt_burnout_and_skips(self) -> None:
        hdir = self.tmp_path / "hist"
        hdir.mkdir()
        now_dt = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        now_ts = int(now_dt.timestamp())

        records = [
            # 10 old plays 1 year ago (Rediscovery Debt + On This Day + Burnout burst)
            *[
                {
                    "ts": f"2025-12-26T{10+i:02d}:00:00Z",
                    "ms_played": 180000,
                    "master_metadata_track_name": "Old Anthem",
                    "master_metadata_album_artist_name": "Burst Band",
                    "master_metadata_album_album_name": "Peak Album",
                    "spotify_track_uri": "spotify:track:old1",
                    "skipped": False,
                }
                for i in range(9)
            ],
            # Legacy schema quick skip (<10s)
            {
                "endTime": "2026-12-20 14:00:00",
                "msPlayed": 4500,
                "trackName": "Skip Me",
                "artistName": "Nope",
                "reason_end": "fwdbtn",
                "skipped": True,
            },
        ]
        (hdir / "Streaming_History_Audio_2025_2026.json").write_text(json.dumps(records), encoding="utf-8")

        imp1 = import_extended_history_files(self.db, hdir)
        imp2 = import_extended_history_files(self.db, hdir)
        self.assertEqual(imp1["inserted"], 10)
        self.assertEqual(imp2["inserted"], 0)
        self.assertEqual(imp2["duplicates_skipped"], 10)

        rep = compute_archaeology_report(self.db, min_listen_ms=30_000, now_ts=now_ts)
        self.assertEqual(rep["totals"]["valid_plays"], 9)
        self.assertAlmostEqual(rep["totals"]["total_hours"], (9 * 180000 + 4500) / 3_600_000.0, places=2)
        self.assertEqual(rep["rediscovery_debt"][0]["track"], "Old Anthem")
        self.assertEqual(rep["burnout_curves"][0]["artist"], "Burst Band")
        self.assertIn("2025", rep["on_this_day"])
        self.assertEqual(rep["early_skips"][0]["track"], "Skip Me")


if __name__ == "__main__":
    unittest.main()
