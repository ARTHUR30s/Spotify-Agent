import base64
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
from PIL import Image

from scripts.cleanup_and_fix import run_cleanup
from src.branding import (
    BRAND_PRESETS,
    DISCOVERY_KEY,
    FOLDER_CLEANUP_QUEUE,
    FOLDER_COLLECTIONS,
    FOLDER_MY_SOUND,
    FOLDER_ORDER,
    FOLDER_PINNED,
    FOLDER_PRE_AGENT_REVIEW,
    HEAVY_ROTATION_KEY,
    INBOX_KEY,
    get_all_brand_specs,
    get_brand_spec,
    sync_playlist_cover,
)
from src.classifier import map_legacy_genre
from src.covers import COVER_SIZE, MAX_BASE64_BYTES, generate_cover_image
from src.db import StateDB
from src.organizer import (
    get_effective_protected_set,
    run_organizer,
    sort_my_sound_entries,
    write_two_folder_blueprint,
)
from src.spotify import SpotifyQuotaError


def _http_error(status_code: int, message: str = "Forbidden") -> requests.HTTPError:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = message
    return requests.HTTPError(f"{status_code} {message}", response=resp)


def _track(tid: str, name: str = "Track", artists: str = "Artist") -> dict:
    return {
        "id": tid,
        "uri": f"spotify:track:{tid}",
        "name": name,
        "artists": artists,
        "album": "Album",
        "duration_ms": 180000,
    }


class TwoFolderLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db = StateDB(str(self.tmp_path / "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_branding_two_folder_constants_and_accents(self) -> None:
        self.assertEqual(FOLDER_ORDER, (FOLDER_PINNED, FOLDER_MY_SOUND, FOLDER_COLLECTIONS))
        hr = get_brand_spec(HEAVY_ROTATION_KEY, preset="studio")
        radar = get_brand_spec(DISCOVERY_KEY, preset="studio")
        inbox = get_brand_spec(INBOX_KEY, preset="studio")
        hiphop = get_brand_spec("genre:Hip-Hop & Rap", preset="studio")

        self.assertEqual(hr.folder_group, FOLDER_PINNED)
        self.assertEqual(hr.accent_hex, "#FF5A36")
        self.assertEqual(radar.folder_group, FOLDER_MY_SOUND)
        self.assertEqual(radar.accent_hex, "#A8FF60")
        self.assertEqual(inbox.folder_group, FOLDER_MY_SOUND)
        self.assertEqual(inbox.accent_hex, "#7C828D")
        self.assertEqual(hiphop.folder_group, FOLDER_MY_SOUND)
        self.assertEqual(hiphop.accent_hex, "#E6D5B8")

    def test_covers_are_640_rgb_deterministic_and_within_limit(self) -> None:
        for preset in BRAND_PRESETS:
            specs = get_all_brand_specs(preset)
            self.assertEqual(len(specs), 9)  # HR + Radar + 6 genres + Inbox
            for spec in specs:
                jpeg_1, hash_1 = generate_cover_image(spec, preset=preset)
                jpeg_2, hash_2 = generate_cover_image(spec, preset=preset)
                self.assertEqual(hash_1, hash_2)
                self.assertEqual(jpeg_1, jpeg_2)
                b64_len = len(base64.b64encode(jpeg_1))
                self.assertLessEqual(b64_len, MAX_BASE64_BYTES)
                img = Image.open(io.BytesIO(jpeg_1))
                self.assertEqual(img.size, (COVER_SIZE, COVER_SIZE))
                self.assertEqual(img.mode, "RGB")

    def test_effective_protected_set_merges_env_and_sqlite(self) -> None:
        self.db.add_protected_playlist("PL_SQL_1", name="Roadtrip Memories", reason="shared")
        merged = get_effective_protected_set(self.db, raw_env="My Env List, PL_ENV_2")
        self.assertIn("pl_sql_1", merged)
        self.assertIn("roadtrip memories", merged)
        self.assertIn("my env list", merged)
        self.assertIn("pl_env_2", merged)

        self.db.remove_protected_playlist("PL_SQL_1")
        merged_after = get_effective_protected_set(self.db, raw_env="PL_ENV_2")
        self.assertNotIn("pl_sql_1", merged_after)
        self.assertIn("pl_env_2", merged_after)

    def test_habit_ordering_and_inbox_last(self) -> None:
        now = int(time.time())
        t_pop = _track("4iV5W9uYEdYUVa79Axb701", "Pop Song", "Pop Artist")
        t_hip = _track("4iV5W9uYEdYUVa79Axb702", "Rap Song", "Rap Artist")
        t_rnb = _track("4iV5W9uYEdYUVa79Axb703", "RnB Song", "RnB Artist")
        self.db.save_track(t_pop, "Pop", "Gloss & Stereo · Pop", "ok", True)
        self.db.save_track(t_hip, "Hip-Hop & Rap", "Concrete Verse · Hip-Hop", "ok", True)
        self.db.save_track(t_rnb, "R&B & Soul", "Velvet Hours · R&B", "ok", True)

        for _ in range(4):
            self.db.record_play(t_pop["id"], played_at=now - 100, source="live")
        self.db.record_play(t_hip["id"], played_at=now - 100, source="catch-up")
        # Older than 30 days should not count
        self.db.record_play(t_rnb["id"], played_at=now - 40 * 86400, source="live")

        plays = self.db.get_genre_play_counts_window(map_legacy_genre, window_days=30, now_ts=now)
        self.assertEqual(plays.get("Pop"), 4)
        self.assertEqual(plays.get("Hip-Hop & Rap"), 1)
        self.assertNotIn("R&B & Soul", plays)

        entries = [
            {"internal_key": INBOX_KEY, "name": "Inbox · Gathering", "count": 1, "plays_30d": 0},
            {"internal_key": DISCOVERY_KEY, "name": "Fresh Press · Radar", "count": 18, "plays_30d": 0},
            {"internal_key": "genre:Hip-Hop & Rap", "name": "Concrete Verse · Hip-Hop", "count": 50, "plays_30d": plays.get("Hip-Hop & Rap", 0)},
            {"internal_key": "genre:Pop", "name": "Gloss & Stereo · Pop", "count": 20, "plays_30d": plays.get("Pop", 0)},
            {"internal_key": "genre:R&B & Soul", "name": "Velvet Hours · R&B", "count": 30, "plays_30d": plays.get("R&B & Soul", 0)},
            {"internal_key": "genre:Rock & Indie", "name": "Warm Timber · Rock & Indie", "count": 40, "plays_30d": 0},
        ]
        ordered = sort_my_sound_entries(entries)
        self.assertEqual(
            [e["internal_key"] for e in ordered],
            [
                "genre:Pop",
                "genre:Hip-Hop & Rap",
                "genre:Rock & Indie",
                "genre:R&B & Soul",
                DISCOVERY_KEY,
                INBOX_KEY,
            ],
        )

    def test_blueprint_includes_subfolder_suggestion_and_urls(self) -> None:
        bp_path = self.tmp_path / "FOLDER_BLUEPRINT.md"
        collections = [{"id": f"c{i}", "name": f"Mix {i}", "count": 10, "origin": "followed"} for i in range(13)]
        collections[0]["name"] = "Late Night Chill Memories"
        content = write_two_folder_blueprint(
            pinned=[{"name": "Liked Songs", "count": None, "note": "Always pinned"}],
            my_sound=[
                {"internal_key": "genre:Pop", "name": "Gloss & Stereo · Pop", "count": 10, "plays_30d": 5},
                {"internal_key": DISCOVERY_KEY, "name": "Fresh Press · Radar", "count": 18, "plays_30d": 0},
                {"internal_key": INBOX_KEY, "name": "Inbox · Gathering", "count": 2, "plays_30d": 0},
            ],
            collections=collections,
            pre_agent_review=[{"id": "pa1", "name": "Old Mix", "count": 8, "origin": "pre-agent"}],
            manual_delete=[{"id": "pl_legacy_chamber_01", "name": "OLD — Chamber & Keys", "count": 0}],
            output_path=bp_path,
        )
        self.assertIn("Custom order", content)
        self.assertIn("By You", content)
        self.assertIn("Exclude from your taste profile", content)
        self.assertIn("Recently added", content)
        self.assertIn("Optional `02 · COLLECTIONS` Subfolder Suggestion", content)
        self.assertIn("Mood & Nostalgia", content)
        self.assertIn("https://open.spotify.com/playlist/pl_legacy_chamber_01", content)
        self.assertLess(content.index("Fresh Press · Radar"), content.index("Inbox · Gathering"))

    def test_cleanup_handles_403_unfollow_fallback_and_protects_followed(self) -> None:
        # 5 Hip-Hop tracks -> dedicated playlist; 1 Desi track -> Inbox; Chamber & Keys leftover -> 403 unfollow fallback
        hh_tracks = [_track(f"4iV5W9uYEdYUVa79AxbH0{i}", f"Rap {i}") for i in range(5)]
        desi_track = _track("4iV5W9uYEdYUVa79AxbD01", "Desi 1")
        for t in hh_tracks:
            self.db.save_track(t, "Hip-Hop & Rap", "Concrete Verse", "ok", True)
        self.db.save_track(desi_track, "Hindi & Desi", "Bombay Tape", "ok", True)

        self.db.add_protected_playlist("pl_prot", name="Memories", reason="keep")
        # Stale registry row pointing to leftover playlist
        self.db.upsert_registered_playlist(
            internal_key="genre:Classical & Instrumental",
            playlist_id="pl_legacy_chamber_01",
            display_name="Chamber & Keys",
            folder_group="02 · SONICS",
            catalog_code="02.10",
            description="",
            accent_hex="#E6D5B8",
        )

        playlists = [
            {"id": "pl_hh", "name": "Concrete Verse", "description": "", "public": True, "collaborative": False, "owner_id": "me", "track_count": 5},
            {"id": "pl_legacy_chamber_01", "name": "Chamber & Keys", "description": "", "public": True, "collaborative": False, "owner_id": "me", "track_count": 1},
            {"id": "pl_old_done", "name": "OLD — Redline", "description": "", "public": False, "collaborative": False, "owner_id": "me", "track_count": 0},
            {"id": "pl_prot", "name": "Memories", "description": "", "public": False, "collaborative": False, "owner_id": "me", "track_count": 1},
            {"id": "pl_pre", "name": "My Playlist #1", "description": "", "public": False, "collaborative": False, "owner_id": "me", "track_count": 1},
            {"id": "pl_fol", "name": "Top Hits", "description": "", "public": True, "collaborative": False, "owner_id": "spotify", "track_count": 10},
        ]
        items = {
            "pl_hh": hh_tracks,
            "pl_legacy_chamber_01": [hh_tracks[0]],  # verified present in destination
            "pl_old_done": [],
            "pl_prot": [_track("4iV5W9uYEdYUVa79AxbP01")],
            "pl_pre": [_track("4iV5W9uYEdYUVa79AxbM01")],
            "pl_fol": [_track("4iV5W9uYEdYUVa79AxbF01")],
        }

        spotify = MagicMock()
        spotify.get_current_user_id.return_value = "me"
        spotify.get_all_playlists_detailed.return_value = playlists
        spotify.get_playlist_items_detailed.side_effect = lambda pid: items[pid]
        spotify.get_or_create_playlist.return_value = "pl_inbox"
        spotify.unfollow_playlist.side_effect = _http_error(403, "Forbidden")

        res = run_cleanup(
            db=self.db,
            spotify=spotify,
            apply=True,
            unfollow_old=True,
            backups_dir=self.tmp_path / "backups",
            blueprint_path=self.tmp_path / "FOLDER_BLUEPRINT.md",
        )

        # Snapshot created before mutations
        self.assertIsNotNone(res["snapshot_path"])
        snap = json.loads(Path(res["snapshot_path"]).read_text(encoding="utf-8"))
        self.assertEqual(len(snap["playlists"]), 5)  # owned only

        # 403 unfollow fell back safely to empty + private + OLD — Chamber & Keys
        self.assertIn("OLD — Chamber & Keys", res["marked_old"])
        self.assertIsNone(self.db.get_registered_playlist_by_id("pl_legacy_chamber_01"))
        queue_urls = [q["url"] for q in res["manual_delete_queue"]]
        self.assertIn("https://open.spotify.com/playlist/pl_legacy_chamber_01", queue_urls)
        self.assertIn("https://open.spotify.com/playlist/pl_old_done", queue_urls)

        # Already-emptied private OLD — Redline skipped redundant replace/update writes
        called_replace_ids = [c.args[0] for c in spotify.replace_playlist_items.call_args_list]
        self.assertNotIn("pl_old_done", called_replace_ids)

        # Followed & protected untouched; pre-agent untouched
        called_update_ids = [c.args[0] for c in spotify.update_playlist_details.call_args_list]
        self.assertNotIn("pl_fol", called_update_ids)
        self.assertNotIn("pl_prot", called_update_ids)
        self.assertNotIn("pl_pre", called_update_ids)
        self.assertNotIn("pl_old_done", called_update_ids)

        # Cover counts accurate (Hip-Hop + Inbox uploaded)
        self.assertEqual(res["covers_uploaded"], 2)
        self.assertEqual(res["covers_skipped_unchanged"], 0)
        self.assertEqual(res["covers_failed"], [])

        # Grouped sections match 2-folder blueprint
        self.assertEqual([x["name"] for x in res["grouped_sections"][FOLDER_PRE_AGENT_REVIEW]], ["My Playlist #1"])
        self.assertEqual({x["name"] for x in res["grouped_sections"][FOLDER_COLLECTIONS]}, {"Memories", "Top Hits"})
        self.assertEqual(len(res["grouped_sections"][FOLDER_CLEANUP_QUEUE]), 2)

    def test_sync_playlist_cover_propagates_quota_error(self) -> None:
        spec = get_brand_spec("genre:Pop", preset="studio")
        spotify = MagicMock()
        spotify.upload_playlist_cover.side_effect = SpotifyQuotaError(
            "quota", reset_at=int(time.time()) + 3600, reason="QUOTA_EXCEEDED"
        )
        with self.assertRaises(SpotifyQuotaError):
            sync_playlist_cover(self.db, spotify, "pl_pop", spec, preset="studio")

    def test_organizer_respects_protected_playlists_and_counts_covers(self) -> None:
        self.db.add_protected_playlist("pl_prot", name="Handpicked", reason="personal")
        playlists = [
            {"id": "pl_pop", "name": "Auto: Pop", "description": "", "public": False, "collaborative": False, "owner_id": "me", "track_count": 2},
            {"id": "pl_prot", "name": "Handpicked", "description": "", "public": False, "collaborative": False, "owner_id": "me", "track_count": 2},
            {"id": "pl_fol", "name": "Spotify Mix", "description": "", "public": True, "collaborative": False, "owner_id": "spotify", "track_count": 1},
        ]
        dupe = _track("4iV5W9uYEdYUVa79AxbZ01", "Dup")
        items = {"pl_pop": [dupe, dupe], "pl_prot": [dupe, dupe], "pl_fol": [dupe]}

        spotify = MagicMock()
        spotify.get_current_user_id.return_value = "me"
        spotify.get_all_playlists_detailed.return_value = playlists
        spotify.get_playlist_items_detailed.side_effect = lambda pid: items[pid]

        # First apply uploads 1 cover (Pop)
        rep1 = run_organizer(
            db=self.db,
            spotify=spotify,
            apply=True,
            blueprint_path=self.tmp_path / "bp1.md",
            backups_dir=self.tmp_path / "b1",
        )
        self.assertEqual(rep1.covers_uploaded, 1)
        self.assertEqual(rep1.covers_skipped_unchanged, 0)
        self.assertEqual(rep1.covers_failed, [])
        self.assertIn("Handpicked", rep1.protected_skipped)
        self.assertNotIn("Handpicked", rep1.exact_duplicates)
        self.assertEqual([c.args[0] for c in spotify.replace_playlist_items.call_args_list], ["pl_pop"])

        # Second apply skips unchanged cover
        rep2 = run_organizer(
            db=self.db,
            spotify=spotify,
            apply=True,
            dedupe=False,
            blueprint_path=self.tmp_path / "bp2.md",
            backups_dir=self.tmp_path / "b2",
        )
        self.assertEqual(rep2.covers_uploaded, 0)
        self.assertEqual(rep2.covers_skipped_unchanged, 1)
        self.assertEqual(rep2.covers_failed, [])

    def test_cli_rejects_dry_run_and_apply_together(self) -> None:
        for script in ("scripts/organize_spotify.py", "scripts/cleanup_and_fix.py"):
            proc = subprocess.run(
                [sys.executable, script, "--dry-run", "--apply"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, msg=f"{script} should reject --dry-run + --apply")
            self.assertIn("not allowed with argument", proc.stderr)


if __name__ == "__main__":
    unittest.main()
