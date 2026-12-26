import base64
import json
import os
import re
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import requests

from src.auth import SpotifyAuth
from src.logger import get_logger, setup_logging

if TYPE_CHECKING:
    from src.db import StateDB

API_BASE = "https://api.spotify.com/v1"
MAX_COVER_BASE64_BYTES = 256 * 1024  # 262,144 bytes (Spotify API limit)
MAX_ERROR_BODY_CHARS = 400
MAX_RATE_LIMIT_SLEEP_SECONDS = 120
COOLDOWN_META_KEY = "spotify_cooldown_until"
DEFAULT_COOLDOWN_FILE = Path("cooldown.json")
DEFAULT_MIN_REQUEST_INTERVAL_MS = int(os.getenv("SPOTIFY_MIN_REQUEST_INTERVAL_MS", "350"))
_VALID_TRACK_URI_RE = re.compile(r"^spotify:track:[A-Za-z0-9]{10,}$")

logger = get_logger(__name__)


class SpotifyQuotaError(requests.HTTPError):
    """Raised when Spotify returns QUOTA_EXCEEDED or a long cooldown is active."""

    def __init__(
        self,
        message: str,
        *,
        reset_at: int,
        reason: str = "QUOTA_EXCEEDED",
        retry_after: int = 0,
        response: requests.Response | None = None,
        request: requests.PreparedRequest | None = None,
    ):
        super().__init__(message, response=response, request=request)
        self.reset_at = int(reset_at)
        self.reason = reason
        self.retry_after = int(retry_after)


def _sanitize_url(url: str) -> str:
    """Strips query strings from URLs before logging."""
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _format_local_ts(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(epoch_seconds).strftime("%Y-%m-%d %H:%M:%S")


def _extract_error_info(resp: requests.Response) -> tuple[str, str]:
    """Returns (reason, detail) safely from a Spotify HTTP error response."""
    raw = (getattr(resp, "text", None) or "").strip()
    if not raw:
        return "", "(empty response body)"
    try:
        payload = resp.json()
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            reason = str(err.get("reason") or "")
            msg = str(err.get("message") or "")
            status = err.get("status")
            detail = msg or reason or "(no message)"
            if status is not None:
                detail = f"{detail} (status={status})"
            return reason, detail
        if isinstance(err, str) and err:
            desc = str(payload.get("error_description") or "")
            return err, f"{err}: {desc}".strip(": ")
    except ValueError:
        pass
    single_line = " ".join(raw.split())
    if len(single_line) > MAX_ERROR_BODY_CHARS:
        return "", single_line[:MAX_ERROR_BODY_CHARS] + "..."
    return "", single_line


def _extract_error_detail(resp: requests.Response) -> str:
    """Safely extracts a short, human-readable error message from a Spotify HTTP response."""
    _, detail = _extract_error_info(resp)
    return detail


class SpotifyClient:
    def __init__(
        self,
        auth: SpotifyAuth | None = None,
        db: StateDB | None = None,
        cooldown_path: str | Path = DEFAULT_COOLDOWN_FILE,
        max_rate_limit_retries: int = 5,
        max_rate_limit_sleep_seconds: int = MAX_RATE_LIMIT_SLEEP_SECONDS,
        min_request_interval_ms: int | None = None,
    ):
        self.auth = auth or SpotifyAuth()
        self.db = db
        self.cooldown_path = Path(cooldown_path)
        self.max_rate_limit_retries = max_rate_limit_retries
        self.max_rate_limit_sleep_seconds = max_rate_limit_sleep_seconds
        self.min_request_interval_s = (
            max(0, DEFAULT_MIN_REQUEST_INTERVAL_MS if min_request_interval_ms is None else int(min_request_interval_ms))
            / 1000.0
        )
        self._last_request_mono = 0.0
        # In-memory caches: {playlist_name: playlist_id}, {playlist_id: set(track_ids)}, and detailed run caches
        self.playlist_cache: dict[str, str] = {}
        self._playlist_lookup: dict[str, str] = {}
        self._playlists_loaded = False
        self._playlists_detailed_cache: list[dict] | None = None
        self.playlist_tracks_cache: dict[str, set[str]] = {}
        self._playlist_items_cache: dict[str, list[dict]] = {}
        self._user_id: str | None = None

    def get_cooldown_until(self) -> int:
        """Returns the persisted Spotify cooldown epoch timestamp (0 if none)."""
        timestamps: list[int] = []
        if self.db is not None:
            try:
                raw = self.db.get_meta(COOLDOWN_META_KEY)
                if raw and raw.isdigit():
                    timestamps.append(int(raw))
            except Exception:
                pass
        if self.cooldown_path.exists():
            try:
                data = json.loads(self.cooldown_path.read_text(encoding="utf-8"))
                val = int(data.get(COOLDOWN_META_KEY, 0) or 0)
                if val > 0:
                    timestamps.append(val)
            except (OSError, ValueError, TypeError):
                pass
        return max(timestamps, default=0)

    def _save_cooldown(self, reset_at: int, reason: str, retry_after: int) -> None:
        if self.db is not None:
            try:
                self.db.set_meta(COOLDOWN_META_KEY, str(int(reset_at)))
            except Exception as exc:
                logger.warning("Could not persist cooldown to SQLite agent_meta: %s", exc)
        try:
            payload = {
                COOLDOWN_META_KEY: int(reset_at),
                "reason": reason,
                "retry_after": int(retry_after),
                "reset_local": _format_local_ts(reset_at),
            }
            self.cooldown_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not persist cooldown to %s: %s", self.cooldown_path, exc)

    def _clear_expired_cooldown(self) -> None:
        if self.db is not None:
            try:
                raw = self.db.get_meta(COOLDOWN_META_KEY)
                if raw and raw.isdigit() and int(raw) <= int(time.time()):
                    self.db.set_meta(COOLDOWN_META_KEY, "0")
            except Exception:
                pass
        if self.cooldown_path.exists():
            try:
                data = json.loads(self.cooldown_path.read_text(encoding="utf-8"))
                if int(data.get(COOLDOWN_META_KEY, 0) or 0) <= int(time.time()):
                    self.cooldown_path.unlink(missing_ok=True)
            except (OSError, ValueError, TypeError):
                pass

    def _enforce_cooldown(self, method: str, safe_url: str) -> None:
        cooldown_until = self.get_cooldown_until()
        now = int(time.time())
        if cooldown_until > now:
            remaining = cooldown_until - now
            reset_str = _format_local_ts(cooldown_until)
            raise SpotifyQuotaError(
                f"Spotify cooldown active until {reset_str} ({remaining}s remaining); "
                f"skipping {method} {safe_url}.",
                reset_at=cooldown_until,
                reason="COOLDOWN_ACTIVE",
                retry_after=remaining,
            )
        if cooldown_until > 0:
            self._clear_expired_cooldown()

    def _pace_request(self) -> None:
        if self.min_request_interval_s <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_mono
        if self._last_request_mono > 0 and elapsed < self.min_request_interval_s:
            time.sleep(self.min_request_interval_s - elapsed)
        self._last_request_mono = time.monotonic()

    def _request(self, method: str, endpoint: str, **kwargs) -> requests.Response:
        url = endpoint if endpoint.startswith("http") else f"{API_BASE}{endpoint}"
        safe_url = _sanitize_url(url)
        self._enforce_cooldown(method, safe_url)

        base_headers = dict(kwargs.pop("headers", {}))

        for attempt in range(self.max_rate_limit_retries + 1):
            self._pace_request()
            headers = {
                **base_headers,
                "Authorization": f"Bearer {self.auth.get_access_token()}",
            }
            resp = requests.request(method, url, headers=headers, timeout=15, **kwargs)

            if resp.status_code == 429:
                reason, detail = _extract_error_info(resp)
                retry_header = resp.headers.get("Retry-After", "5")
                try:
                    retry_after = max(1, int(float(retry_header)))
                except ValueError:
                    retry_after = 5

                logger.warning(
                    "Spotify 429: method=%s url=%s status=%d reason=%s retry_after=%ds",
                    method,
                    safe_url,
                    resp.status_code,
                    reason or "none",
                    retry_after,
                )

                is_quota_exceeded = (
                    reason.upper() == "QUOTA_EXCEEDED"
                    or retry_after > self.max_rate_limit_sleep_seconds
                )
                if is_quota_exceeded:
                    reset_at = int(time.time()) + retry_after
                    resolved_reason = reason or "LONG_RETRY_AFTER"
                    self._save_cooldown(reset_at, resolved_reason, retry_after)
                    reset_str = _format_local_ts(reset_at)
                    logger.error(
                        "Spotify quota cooldown saved (%s). No retries until %s.",
                        resolved_reason,
                        reset_str,
                    )
                    raise SpotifyQuotaError(
                        f"429 {resolved_reason} for {method} {safe_url}: retry after {retry_after}s "
                        f"(resets at {reset_str}). {detail}",
                        reset_at=reset_at,
                        reason=resolved_reason,
                        retry_after=retry_after,
                        response=resp,
                        request=getattr(resp, "request", None),
                    )

                if attempt >= self.max_rate_limit_retries:
                    logger.error(
                        "Spotify API error: method=%s url=%s status=%d reason=%s | %s",
                        method,
                        safe_url,
                        resp.status_code,
                        reason or "none",
                        detail,
                    )
                    raise requests.HTTPError(
                        f"{resp.status_code} Error for {method} {safe_url}: {detail}",
                        response=resp,
                        request=getattr(resp, "request", None),
                    )

                logger.warning("Short Spotify rate limit (429). Sleeping %ds before retry...", retry_after)
                time.sleep(retry_after)
                continue

            if not resp.ok:
                reason, detail = _extract_error_info(resp)
                logger.error(
                    "Spotify API error: method=%s url=%s status=%d reason=%s | %s",
                    method,
                    safe_url,
                    resp.status_code,
                    reason or "none",
                    detail,
                )
                raise requests.HTTPError(
                    f"{resp.status_code} Error for {method} {safe_url}: {detail}",
                    response=resp,
                    request=getattr(resp, "request", None),
                )
            return resp

        raise RuntimeError("Exceeded maximum Spotify rate-limit retries.")

    def get_current_user_id(self) -> str:
        """Fetches and caches the authenticated Spotify user's ID via GET /me."""
        if not self._user_id:
            data = self._request("GET", "/me").json()
            self._user_id = str(data.get("id") or "")
        return self._user_id

    @staticmethod
    def _track_uri(track: dict) -> str:
        return track.get("uri") or f"spotify:track:{track['id']}"

    @staticmethod
    def _uri_to_track_id(uri: str) -> str | None:
        if uri and uri.startswith("spotify:track:"):
            return uri.split(":", 2)[2]
        return None

    @staticmethod
    def _parse_iso_epoch(value: str | None) -> int | None:
        if not value:
            return None
        try:
            normalized = value.replace("Z", "+00:00")
            return int(datetime.fromisoformat(normalized).timestamp())
        except ValueError:
            return None

    @staticmethod
    def _parse_track(item: dict) -> dict | None:
        if not item or item.get("is_local") or not item.get("id"):
            return None
        return {
            "id": item["id"],
            "uri": item.get("uri") or f"spotify:track:{item['id']}",
            "name": item["name"],
            "artists": ", ".join(a["name"] for a in item.get("artists", [])),
            "album": item.get("album", {}).get("name", ""),
            "duration_ms": item.get("duration_ms", 0),
        }

    def get_currently_playing(self) -> dict | None:
        """Returns live playback info for a track, or None if idle/podcast/ad."""
        resp = self._request("GET", "/me/player/currently-playing")
        if resp.status_code == 204 or not resp.text:
            return None

        data = resp.json()
        if data.get("currently_playing_type") != "track":
            return None

        track = self._parse_track(data.get("item"))
        if not track:
            return None

        track["is_playing"] = data.get("is_playing", False)
        track["progress_ms"] = data.get("progress_ms", 0)
        return track

    def get_recently_played(
        self,
        after_ms: int | None = None,
        limit: int = 50,
    ) -> tuple[list[dict], int | None]:
        """Returns recently played tracks and the newest cursor timestamp."""
        params: dict[str, int] = {"limit": limit}
        if after_ms:
            params["after"] = after_ms

        data = self._request("GET", "/me/player/recently-played", params=params).json()
        tracks = []
        for entry in data.get("items", []):
            track = self._parse_track(entry.get("track"))
            if track:
                track["played_at"] = self._parse_iso_epoch(entry.get("played_at"))
                tracks.append(track)

        cursors = data.get("cursors") or {}
        newest_cursor = int(cursors["after"]) if cursors.get("after") else after_ms
        return tracks, newest_cursor

    def get_saved_tracks(self, limit: int = 50, offset: int = 0) -> tuple[list[dict], int, bool]:
        """Fetches a page of the user's Spotify Liked Songs via GET /me/tracks."""
        params = {"limit": max(1, min(50, limit)), "offset": max(0, offset)}
        data = self._request("GET", "/me/tracks", params=params).json()
        tracks: list[dict] = []
        for entry in data.get("items", []):
            track = self._parse_track(entry.get("track"))
            if track:
                track["added_at"] = self._parse_iso_epoch(entry.get("added_at"))
                tracks.append(track)

        total = int(data.get("total", len(tracks)))
        has_more = bool(data.get("next"))
        return tracks, total, has_more

    def iter_saved_tracks(
        self,
        start_offset: int = 0,
        page_size: int = 50,
    ) -> Iterator[tuple[int, list[dict], int, int]]:
        """Yields (offset, tracks, total, next_offset) pages from GET /me/tracks."""
        offset = max(0, start_offset)
        step = max(1, min(50, page_size))
        while True:
            tracks, total, has_more = self.get_saved_tracks(limit=step, offset=offset)
            next_offset = offset + step
            yield offset, tracks, total, next_offset
            if not has_more or not tracks:
                break
            offset = next_offset

    def load_playlists(self, force_refresh: bool = False) -> dict[str, str]:
        """Loads all user playlists into the in-memory {playlist_name: playlist_id} cache."""
        if self._playlists_loaded and not force_refresh:
            return self.playlist_cache

        playlist_cache: dict[str, str] = {}
        lookup: dict[str, str] = {}
        next_url: str | None = "/me/playlists?limit=50"

        while next_url:
            data = self._request("GET", next_url).json()
            for pl in data.get("items", []):
                if not pl or not pl.get("id") or not pl.get("name"):
                    continue
                pl_name = pl["name"].strip()
                pl_id = pl["id"]
                playlist_cache[pl_name] = pl_id
                lookup[pl_name.lower()] = pl_id
            next_url = data.get("next")

        self.playlist_cache = playlist_cache
        self._playlist_lookup = lookup
        self._playlists_loaded = True
        return self.playlist_cache

    def get_all_playlists_detailed(self, force_refresh: bool = False) -> list[dict]:
        """Fetches all user playlists with full metadata (cached per run unless force_refresh=True)."""
        if self._playlists_detailed_cache is not None and not force_refresh:
            return self._playlists_detailed_cache

        results: list[dict] = []
        playlist_cache: dict[str, str] = {}
        lookup: dict[str, str] = {}
        next_url: str | None = "/me/playlists?limit=50"

        while next_url:
            data = self._request("GET", next_url).json()
            for pl in data.get("items", []):
                if not pl or not pl.get("id") or not pl.get("name"):
                    continue
                pl_name = pl["name"].strip()
                pl_id = pl["id"]
                playlist_cache[pl_name] = pl_id
                lookup[pl_name.lower()] = pl_id
                owner = pl.get("owner") or {}
                items_meta = pl.get("items") or pl.get("tracks") or {}
                results.append({
                    "id": pl_id,
                    "name": pl_name,
                    "description": pl.get("description") or "",
                    "public": bool(pl.get("public", False)),
                    "collaborative": bool(pl.get("collaborative", False)),
                    "owner_id": owner.get("id") or "",
                    "owner_name": owner.get("display_name") or "",
                    "track_count": int(items_meta.get("total", 0) or 0),
                    "snapshot_id": pl.get("snapshot_id") or "",
                })
            next_url = data.get("next")

        self.playlist_cache = playlist_cache
        self._playlist_lookup = lookup
        self._playlists_loaded = True
        self._playlists_detailed_cache = results
        return results

    def find_playlist_id(self, name: str) -> str | None:
        """Returns cached playlist ID if it exists (case-insensitive), without creating it."""
        self.load_playlists()
        return self._playlist_lookup.get(name.strip().lower())

    def get_or_create_playlist(self, name: str, description: str | None = None) -> str:
        """Returns a cached playlist ID by name, creating a new private playlist if absent."""
        clean_name = name.strip()
        self.load_playlists()

        existing_id = self._playlist_lookup.get(clean_name.lower())
        if existing_id:
            return existing_id

        created = self._request(
            "POST",
            "/me/playlists",
            json={
                "name": clean_name,
                "public": False,
                "description": description or "Automatically curated by genre via Spotify Agent.",
            },
        ).json()
        playlist_id = created["id"]
        self.playlist_cache[clean_name] = playlist_id
        self._playlist_lookup[clean_name.lower()] = playlist_id
        self.playlist_tracks_cache[playlist_id] = set()
        return playlist_id

    def update_playlist_details(
        self,
        playlist_id: str,
        name: str | None = None,
        description: str | None = None,
        public: bool | None = None,
    ) -> None:
        """Updates playlist metadata via PUT /playlists/{playlist_id}."""
        payload: dict[str, object] = {}
        if name is not None:
            payload["name"] = name.strip()
        if description is not None:
            payload["description"] = description
        if public is not None:
            payload["public"] = bool(public)
        if not payload:
            return

        self._request("PUT", f"/playlists/{playlist_id}", json=payload)

        if "name" in payload:
            new_name = str(payload["name"])
            for old_name, cached_id in list(self.playlist_cache.items()):
                if cached_id == playlist_id:
                    del self.playlist_cache[old_name]
                    self._playlist_lookup.pop(old_name.lower(), None)
            self.playlist_cache[new_name] = playlist_id
            self._playlist_lookup[new_name.lower()] = playlist_id
        if self._playlists_detailed_cache is not None:
            for pl in self._playlists_detailed_cache:
                if pl["id"] == playlist_id:
                    if "name" in payload:
                        pl["name"] = str(payload["name"])
                    if "description" in payload:
                        pl["description"] = str(payload["description"])
                    if "public" in payload:
                        pl["public"] = bool(payload["public"])
                    break

    def upload_playlist_cover(self, playlist_id: str, jpeg_bytes: bytes) -> None:
        """Uploads a JPEG cover via PUT /playlists/{playlist_id}/images (base64 <= 256 KB)."""
        encoded = base64.b64encode(jpeg_bytes).decode("ascii")
        if len(encoded) > MAX_COVER_BASE64_BYTES:
            raise ValueError(
                f"Base64 cover payload ({len(encoded)} bytes) exceeds Spotify's 256 KB limit "
                f"({MAX_COVER_BASE64_BYTES} bytes)."
            )
        self._request(
            "PUT",
            f"/playlists/{playlist_id}/images",
            headers={"Content-Type": "image/jpeg"},
            data=encoded.encode("ascii"),
        )

    def get_playlist_track_ids(self, playlist_id: str, force_refresh: bool = False) -> set[str]:
        """Returns cached track IDs for a playlist, fetching /playlists/{id}/items if needed."""
        if not force_refresh and playlist_id in self.playlist_tracks_cache:
            return self.playlist_tracks_cache[playlist_id]

        track_ids: set[str] = set()
        next_url: str | None = f"/playlists/{playlist_id}/items?limit=100"
        while next_url:
            data = self._request("GET", next_url).json()
            for entry in data.get("items", []):
                # Spotify renamed 'track' to 'item' in 2026; check both safely
                item = entry.get("item") or entry.get("track")
                if item and item.get("id"):
                    track_ids.add(item["id"])
            next_url = data.get("next")

        self.playlist_tracks_cache[playlist_id] = track_ids
        return track_ids

    def get_playlist_items_detailed(self, playlist_id: str, force_refresh: bool = False) -> list[dict]:
        """Fetches ordered tracks in a playlist (cached per run), preserving duplicates."""
        if not force_refresh and playlist_id in self._playlist_items_cache:
            return self._playlist_items_cache[playlist_id]

        tracks: list[dict] = []
        next_url: str | None = f"/playlists/{playlist_id}/items?limit=100"
        while next_url:
            data = self._request("GET", next_url).json()
            for entry in data.get("items", []):
                item = entry.get("item") or entry.get("track")
                parsed = self._parse_track(item)
                if parsed:
                    tracks.append(parsed)
            next_url = data.get("next")

        self.playlist_tracks_cache[playlist_id] = {t["id"] for t in tracks}
        self._playlist_items_cache[playlist_id] = tracks
        return tracks

    def get_playlist_items_for_sentinel(self, playlist_id: str) -> list[dict]:
        """Fetches playlist items including ISRC, is_playable, and is_local for diff snapshots."""
        rows: list[dict] = []
        next_url: str | None = f"/playlists/{playlist_id}/items?limit=100"
        while next_url:
            data = self._request("GET", next_url).json()
            for entry in data.get("items", []):
                item = entry.get("item") or entry.get("track")
                if not item:
                    continue
                ext_ids = item.get("external_ids") or {}
                rows.append({
                    "id": item.get("id") or "",
                    "uri": item.get("uri") or (f"spotify:track:{item['id']}" if item.get("id") else ""),
                    "name": item.get("name") or "",
                    "artists": ", ".join(a.get("name", "") for a in (item.get("artists") or []) if a.get("name")),
                    "album": (item.get("album") or {}).get("name") or "",
                    "isrc": ext_ids.get("isrc") or "",
                    "is_playable": int(bool(item.get("is_playable", True))),
                    "is_local": int(bool(item.get("is_local", False))),
                })
            next_url = data.get("next")
        return rows

    def add_tracks_to_playlist(
        self,
        playlist_id: str,
        track_uris: list[str],
        track_ids: list[str] | None = None,
    ) -> None:
        """Adds tracks to the playlist in batches of 100 and updates the in-memory cache."""
        for i in range(0, len(track_uris), 100):
            batch = track_uris[i : i + 100]
            self._request(
                "POST",
                f"/playlists/{playlist_id}/items",
                json={"uris": batch},
            )
            if playlist_id in self.playlist_tracks_cache:
                if track_ids is not None:
                    self.playlist_tracks_cache[playlist_id].update(track_ids[i : i + 100])
                else:
                    derived = [tid for u in batch if (tid := self._uri_to_track_id(u))]
                    self.playlist_tracks_cache[playlist_id].update(derived)

    def remove_tracks_from_playlist(
        self,
        playlist_id: str,
        track_uris: list[str],
        track_ids: list[str] | None = None,
    ) -> None:
        """Removes tracks using DELETE /playlists/{id}/items in batches of 100 and updates cache."""
        if not track_uris:
            return
        for i in range(0, len(track_uris), 100):
            batch = track_uris[i : i + 100]
            self._request(
                "DELETE",
                f"/playlists/{playlist_id}/items",
                json={"items": [{"uri": uri} for uri in batch]},
            )
            if playlist_id in self.playlist_tracks_cache:
                if track_ids is not None:
                    self.playlist_tracks_cache[playlist_id].difference_update(track_ids[i : i + 100])
                else:
                    derived = [tid for u in batch if (tid := self._uri_to_track_id(u))]
                    self.playlist_tracks_cache[playlist_id].difference_update(derived)

    @staticmethod
    def _validate_track_uris(track_uris: list[str], playlist_id: str) -> list[str]:
        """Filters strictly to valid spotify:track:<id> URIs, warning on invalid/non-track URIs."""
        clean: list[str] = []
        skipped = 0
        for raw_uri in track_uris:
            uri = (raw_uri or "").strip()
            if _VALID_TRACK_URI_RE.match(uri):
                clean.append(uri)
            else:
                skipped += 1
        if skipped:
            logger.warning(
                "Skipped %d invalid or non-track URI(s) while updating playlist %s.",
                skipped,
                playlist_id,
            )
        return clean

    def replace_playlist_items(
        self,
        playlist_id: str,
        track_uris: list[str],
        track_ids: list[str] | None = None,
    ) -> None:
        """
        Replaces all items in a playlist safely (PUT first 100 URIs, POST remaining batches of 100).
        Validates URIs strictly, handles empty lists cleanly, and keeps playlist_tracks_cache in sync.
        """
        clean_uris = self._validate_track_uris(track_uris, playlist_id)
        if track_uris and not clean_uris:
            logger.warning(
                "No valid track URIs remained for playlist %s; skipping replace to avoid wiping it.",
                playlist_id,
            )
            return

        first_batch = clean_uris[:100]
        self._request(
            "PUT",
            f"/playlists/{playlist_id}/items",
            json={"uris": first_batch},
        )
        for i in range(100, len(clean_uris), 100):
            batch = clean_uris[i : i + 100]
            self._request(
                "POST",
                f"/playlists/{playlist_id}/items",
                json={"uris": batch},
            )

        derived = {tid for u in clean_uris if (tid := self._uri_to_track_id(u))}
        if derived or not track_uris:
            self.playlist_tracks_cache[playlist_id] = derived
        self._playlist_items_cache.pop(playlist_id, None)

    def unfollow_playlist(self, playlist_id: str) -> None:
        """
        Unfollows/removes an owned empty playlist from the user's Spotify sidebar via
        DELETE /playlists/{playlist_id}/followers (explicit opt-in cleanup only).
        """
        self._request("DELETE", f"/playlists/{playlist_id}/followers")
        for name, cached_id in list(self.playlist_cache.items()):
            if cached_id == playlist_id:
                del self.playlist_cache[name]
                self._playlist_lookup.pop(name.lower(), None)
        if self._playlists_detailed_cache is not None:
            self._playlists_detailed_cache = [
                p for p in self._playlists_detailed_cache if p["id"] != playlist_id
            ]
        self.playlist_tracks_cache.pop(playlist_id, None)
        self._playlist_items_cache.pop(playlist_id, None)

    def add_track_to_playlist_id(self, playlist_id: str, track: dict) -> bool:
        """Adds a single track to an already-resolved playlist_id with strict cache deduplication."""
        existing_ids = self.get_playlist_track_ids(playlist_id)
        if track["id"] in existing_ids:
            return False
        self.add_tracks_to_playlist(
            playlist_id,
            track_uris=[self._track_uri(track)],
            track_ids=[track["id"]],
        )
        return True

    def ensure_track_in_playlist(
        self,
        playlist_name: str,
        track: dict,
        genre: str | None = None,
        description: str | None = None,
    ) -> tuple[str, bool, bool]:
        """Ensures the target playlist exists by name and adds the track if not already present."""
        clean_name = playlist_name.strip()
        self.load_playlists()
        created_playlist = clean_name.lower() not in self._playlist_lookup

        resolved_desc = description or (
            f"Automatically curated {genre} songs."
            if genre
            else "Automatically curated by Spotify Agent."
        )
        playlist_id = self.get_or_create_playlist(clean_name, description=resolved_desc)
        added = self.add_track_to_playlist_id(playlist_id, track)
        return playlist_id, created_playlist, added

    def move_track_between_playlists(
        self,
        track: dict,
        old_playlist_name: str | None,
        new_playlist_name: str,
        genre: str | None = None,
    ) -> tuple[bool, bool]:
        """Removes a track from old_playlist_name (if present) and ensures it is in new_playlist_name."""
        removed = False
        track_id = track["id"]
        track_uri = self._track_uri(track)

        if old_playlist_name and old_playlist_name.strip().lower() != new_playlist_name.strip().lower():
            old_id = self.find_playlist_id(old_playlist_name)
            if old_id:
                existing_old = self.get_playlist_track_ids(old_id)
                if track_id in existing_old:
                    self.remove_tracks_from_playlist(old_id, [track_uri], [track_id])
                    removed = True

        _, _, added = self.ensure_track_in_playlist(new_playlist_name, track, genre=genre)
        return removed, added

    def move_track_between_playlist_ids(
        self,
        track: dict,
        old_playlist_id: str | None,
        new_playlist_id: str,
    ) -> tuple[bool, bool]:
        """Moves a track using stable playlist IDs (independent of display name)."""
        removed = False
        track_id = track["id"]
        track_uri = self._track_uri(track)
        if old_playlist_id and old_playlist_id != new_playlist_id:
            existing_old = self.get_playlist_track_ids(old_playlist_id)
            if track_id in existing_old:
                self.remove_tracks_from_playlist(old_playlist_id, [track_uri], [track_id])
                removed = True
        added = self.add_track_to_playlist_id(new_playlist_id, track)
        return removed, added

    def create_playlist_with_tracks(
        self,
        name: str,
        tracks: list[dict],
        description: str | None = None,
    ) -> tuple[str, bool, int]:
        """Creates or reuses a private playlist and adds unique tracks in batches of 100."""
        clean_name = name.strip()
        created = self.find_playlist_id(clean_name) is None
        playlist_id = self.get_or_create_playlist(clean_name, description=description)
        existing_ids = self.get_playlist_track_ids(playlist_id)

        uris_to_add: list[str] = []
        ids_to_add: list[str] = []
        seen_batch: set[str] = set()
        for track in tracks:
            tid = track["id"]
            if tid in existing_ids or tid in seen_batch:
                continue
            seen_batch.add(tid)
            ids_to_add.append(tid)
            uris_to_add.append(self._track_uri(track))

        if uris_to_add:
            self.add_tracks_to_playlist(playlist_id, uris_to_add, ids_to_add)

        return playlist_id, created, len(ids_to_add)

    def search_track(self, query: str, limit: int = 1) -> dict | None:
        """Searches Spotify tracks via GET /search (type=track) and returns the top match."""
        resp = self._request(
            "GET",
            "/search",
            params={"q": query, "type": "track", "limit": max(1, min(10, limit))},
        )
        items = (resp.json().get("tracks") or {}).get("items") or []
        for item in items:
            parsed = self._parse_track(item)
            if parsed:
                return parsed
        return None


if __name__ == "__main__":
    setup_logging()
    client = SpotifyClient()
    playlists = client.load_playlists()
    logger.info("Cached %d playlists.", len(playlists))

    current = client.get_currently_playing()
    if current:
        status = "Playing" if current["is_playing"] else "Paused"
        sec = current["progress_ms"] // 1000
        logger.info("Live [%s @ %ds]: %s - %s", status, sec, current["name"], current["artists"])
    else:
        logger.info("Nothing playing right now. Start a song on Spotify and re-run to test live detection.")
