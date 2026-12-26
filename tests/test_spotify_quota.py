import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.db import StateDB
from src.spotify import COOLDOWN_META_KEY, SpotifyClient, SpotifyQuotaError


def _mock_response(status_code: int, payload: dict, headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.headers = headers or {}
    resp.text = json.dumps(payload)
    resp.json.return_value = payload
    resp.request = None
    return resp


class SpotifyQuotaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db = StateDB(str(self.tmp_path / "state.db"))
        self.cooldown_file = self.tmp_path / "cooldown.json"
        self.auth = MagicMock()
        self.auth.get_access_token.return_value = "fake-token-never-logged"

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def _make_client(self, min_interval_ms: int = 0) -> SpotifyClient:
        return SpotifyClient(
            auth=self.auth,
            db=self.db,
            cooldown_path=self.cooldown_file,
            min_request_interval_ms=min_interval_ms,
        )

    def test_quota_exceeded_persists_cooldown_with_zero_retries(self) -> None:
        client = self._make_client()
        resp_429 = _mock_response(
            429,
            {"error": {"status": 429, "reason": "QUOTA_EXCEEDED", "message": "Daily quota exceeded."}},
            headers={"Retry-After": "3600"},
        )

        with patch("src.spotify.requests.request", return_value=resp_429) as mock_req:
            with patch("src.spotify.time.sleep") as mock_sleep:
                with self.assertRaises(SpotifyQuotaError) as ctx:
                    client._request("GET", "/me/player/currently-playing?market=US")

        # Must fail immediately with zero retries and zero sleep
        self.assertEqual(mock_req.call_count, 1)
        self.assertEqual(mock_sleep.call_count, 0)
        self.assertEqual(ctx.exception.reason, "QUOTA_EXCEEDED")
        self.assertGreater(ctx.exception.reset_at, int(time.time()) + 3500)
        self.assertNotIn("fake-token-never-logged", str(ctx.exception))

        # Cooldown persisted in both SQLite agent_meta and cooldown.json
        db_val = self.db.get_meta(COOLDOWN_META_KEY)
        self.assertIsNotNone(db_val)
        self.assertEqual(int(db_val), ctx.exception.reset_at)
        self.assertTrue(self.cooldown_file.exists())
        file_data = json.loads(self.cooldown_file.read_text(encoding="utf-8"))
        self.assertEqual(file_data[COOLDOWN_META_KEY], ctx.exception.reset_at)

    def test_active_cooldown_fails_fast_without_hitting_requests(self) -> None:
        future_reset = int(time.time()) + 1800
        self.db.set_meta(COOLDOWN_META_KEY, str(future_reset))

        client = self._make_client()
        with patch("src.spotify.requests.request") as mock_req:
            with self.assertRaises(SpotifyQuotaError) as ctx:
                client.get_currently_playing()

        self.assertEqual(mock_req.call_count, 0)
        self.assertEqual(ctx.exception.reason, "COOLDOWN_ACTIVE")
        self.assertEqual(ctx.exception.reset_at, future_reset)

    def test_short_rate_limit_429_retries_cleanly(self) -> None:
        client = self._make_client()
        resp_429 = _mock_response(
            429,
            {"error": {"status": 429, "message": "API rate limit exceeded"}},
            headers={"Retry-After": "2"},
        )
        resp_ok = _mock_response(200, {"id": "user123"})

        with patch("src.spotify.requests.request", side_effect=[resp_429, resp_ok]) as mock_req:
            with patch("src.spotify.time.sleep") as mock_sleep:
                user_id = client.get_current_user_id()

        self.assertEqual(user_id, "user123")
        self.assertEqual(mock_req.call_count, 2)
        mock_sleep.assert_called_once_with(2)
        self.assertEqual(client.get_cooldown_until(), 0)

    def test_single_run_caching_avoids_redundant_fetches(self) -> None:
        client = self._make_client()
        pls_payload = {
            "items": [
                {
                    "id": "pl_1",
                    "name": "Warm Timber · Rock & Indie",
                    "description": "Guitars",
                    "public": False,
                    "owner": {"id": "me"},
                    "items": {"total": 1},
                }
            ],
            "next": None,
        }
        items_payload = {
            "items": [
                {
                    "item": {
                        "id": "4iV5W9uYEdYUVa79Axb7Rh",
                        "uri": "spotify:track:4iV5W9uYEdYUVa79Axb7Rh",
                        "name": "Song",
                        "artists": [{"name": "Artist"}],
                        "album": {"name": "Album"},
                        "duration_ms": 180000,
                    }
                }
            ],
            "next": None,
        }

        with patch(
            "src.spotify.requests.request",
            side_effect=[_mock_response(200, pls_payload), _mock_response(200, items_payload)],
        ) as mock_req:
            first_pls = client.get_all_playlists_detailed()
            second_pls = client.get_all_playlists_detailed()
            first_items = client.get_playlist_items_detailed("pl_1")
            second_items = client.get_playlist_items_detailed("pl_1")

        self.assertEqual(first_pls, second_pls)
        self.assertEqual(first_items, second_items)
        self.assertEqual(mock_req.call_count, 2)

    def test_request_pacing_sleeps_between_burst_calls(self) -> None:
        client = self._make_client(min_interval_ms=350)
        ok = _mock_response(200, {"id": "u"})
        with patch("src.spotify.requests.request", return_value=ok):
            with patch("src.spotify.time.monotonic", side_effect=[10.0, 10.0, 10.1, 10.35]):
                with patch("src.spotify.time.sleep") as mock_sleep:
                    client._request("GET", "/me")
                    client._request("GET", "/me")
        mock_sleep.assert_called_once()
        self.assertAlmostEqual(mock_sleep.call_args[0][0], 0.25, places=2)


if __name__ == "__main__":
    unittest.main()
