from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

from src.db import StateDB
from src.logger import get_logger
from src.spotify import SpotifyClient, SpotifyQuotaError

logger = get_logger(__name__)

DEFAULT_WATCHLIST_PATH = Path("watchlists/drops.json")
RELEASE_MARKERS = ("official audio", "official video", "out now", "single", "ost", "soundtrack", "release")


def load_drop_watchlist_file(path: Path = DEFAULT_WATCHLIST_PATH) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("items") or []) if isinstance(data, dict) else []
    except (OSError, ValueError):
        return []


def sync_watchlist_into_db(db: StateDB, items: list[dict]) -> int:
    inserted = 0
    existing = {
        (r[0].lower(), r[1].lower())
        for r in db.conn.execute("SELECT query_title, artist FROM drop_watchlist").fetchall()
    }
    with db.conn:
        for it in items:
            title = str(it.get("query_title") or it.get("title") or "").strip()
            artist = str(it.get("artist") or "").strip()
            if not title or (title.lower(), artist.lower()) in existing:
                continue
            db.conn.execute(
                """
                INSERT INTO drop_watchlist (
                    query_title, artist, category, rss_or_feed_url, status, matched_spotify_id, last_checked_at, notes
                )
                VALUES (?, ?, ?, ?, 'watching', '', 0, ?)
                """,
                (title, artist, str(it.get("category") or "unreleased"), str(it.get("rss_or_feed_url") or ""), str(it.get("notes") or "")),
            )
            inserted += 1
    return inserted


def parse_rss_or_atom_matches(xml_text: str, query_title: str, artist: str = "") -> list[dict]:
    """Parses RSS or Atom XML feeds for matching titles or official-drop announcements."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    q_title = query_title.strip().lower()
    q_artist = artist.strip().lower()
    matches: list[dict] = []

    for elem in root.iter():
        tag = elem.tag.split("}", 1)[-1].lower()
        if tag not in ("item", "entry"):
            continue
        title = ""
        link = ""
        for child in elem:
            ctag = child.tag.split("}", 1)[-1].lower()
            if ctag == "title" and child.text:
                title = child.text.strip()
            elif ctag == "link":
                link = (child.attrib.get("href") or child.text or "").strip()
        tl = title.lower()
        if not q_title or q_title not in tl:
            continue
        if q_artist and q_artist not in tl and not any(m in tl for m in RELEASE_MARKERS):
            continue
        has_release_marker = any(m in tl for m in RELEASE_MARKERS)
        matches.append({"title": title, "link": link, "official_marker": has_release_marker})
    return matches


def check_drop_watchlist(
    db: StateDB,
    *,
    check_spotify: bool = False,
    spotify: SpotifyClient | None = None,
    max_spotify_checks: int = 5,
    feed_fetcher=None,
) -> dict:
    """Checks RSS/Atom feeds (zero Spotify quota). Spotify search is strictly opt-in & quota-guarded."""
    now = int(time.time())
    rows = db.conn.execute(
        "SELECT id, query_title, artist, category, rss_or_feed_url, status FROM drop_watchlist WHERE status = 'watching'"
    ).fetchall()

    hits: list[dict] = []
    spotify_checks = 0
    for row_id, q_title, artist, category, feed_url, _ in rows:
        matched_status = "watching"
        matched_sp_id = ""

        if feed_url:
            try:
                if feed_fetcher is not None:
                    xml_text = feed_fetcher(feed_url)
                else:
                    resp = requests.get(feed_url, timeout=10, headers={"User-Agent": "SpotifyAgent/4.0"})
                    resp.raise_for_status()
                    xml_text = resp.text
                found = parse_rss_or_atom_matches(xml_text, q_title, artist)
                if found:
                    matched_status = "feed_match"
                    hits.append({"id": row_id, "title": q_title, "artist": artist, "source": "rss", "details": found[0]})
            except Exception as exc:
                logger.debug("Feed check failed for '%s': %s", q_title, exc)

        if check_spotify and spotify is not None and spotify_checks < max_spotify_checks:
            spotify_checks += 1
            try:
                match = spotify.search_track(f"track:{q_title} artist:{artist}".strip(), limit=1)
                if match:
                    matched_status = "spotify_found"
                    matched_sp_id = match["id"]
                    hits.append({"id": row_id, "title": q_title, "artist": artist, "source": "spotify", "spotify_id": match["id"]})
            except SpotifyQuotaError:
                raise

        with db.conn:
            db.conn.execute(
                "UPDATE drop_watchlist SET status = ?, matched_spotify_id = ?, last_checked_at = ? WHERE id = ?",
                (matched_status, matched_sp_id, now, row_id),
            )

    return {"watched": len(rows), "spotify_checks": spotify_checks, "hits": hits}


def tag_local_audio_files(
    folder: Path,
    *,
    artist: str = "",
    album: str = "",
    cover_path: Path | None = None,
    apply: bool = False,
) -> dict:
    """Safely prepares local .mp3/.m4a/.flac files for Spotify Local Files (dry-run by default)."""
    if not folder.exists():
        return {"files": 0, "updated": 0, "dry_run": not apply, "items": []}

    audio_files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".mp3", ".m4a", ".flac")
    )
    items = [{"file": str(p), "title": p.stem, "artist": artist, "album": album} for p in audio_files]
    if not apply:
        return {"files": len(audio_files), "updated": 0, "dry_run": True, "items": items}

    try:
        from mutagen.easyid3 import EasyID3
        from mutagen.flac import FLAC
        from mutagen.mp4 import MP4
    except ImportError:
        return {"files": len(audio_files), "updated": 0, "dry_run": False, "error": "mutagen not installed", "items": items}

    updated = 0
    for p in audio_files:
        ext = p.suffix.lower()
        if ext == ".mp3":
            tags = EasyID3(str(p))
            tags["title"] = p.stem
            if artist:
                tags["artist"] = artist
            if album:
                tags["album"] = album
            tags.save()
        elif ext == ".flac":
            tags = FLAC(str(p))
            tags["title"] = p.stem
            if artist:
                tags["artist"] = artist
            if album:
                tags["album"] = album
            tags.save()
        elif ext == ".m4a":
            tags = MP4(str(p))
            tags["\xa9nam"] = [p.stem]
            if artist:
                tags["\xa9ART"] = [artist]
            if album:
                tags["\xa9alb"] = [album]
            tags.save()
        updated += 1

    return {"files": len(audio_files), "updated": updated, "dry_run": False, "items": items}
