from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

from src.db import SECONDS_PER_DAY, StateDB
from src.embeddings import (
    DEFAULT_EMBEDDING_DIMS,
    DEFAULT_EMBEDDING_MODEL,
    compute_text_hash,
    decode_vector,
    encode_vector,
    normalize_vector,
)
from src.logger import get_logger

load_dotenv()

logger = get_logger(__name__)

DEFAULT_LRCLIB_BASE_URL = os.getenv("LRCLIB_BASE_URL", "https://lrclib.net").rstrip("/")
DEFAULT_TIMEOUT = int(os.getenv("LRCLIB_TIMEOUT_SECONDS", "10"))
DEFAULT_PACE_S = float(os.getenv("LRCLIB_PACE_SECONDS", "0.35"))
DEFAULT_NEGATIVE_CACHE_DAYS = int(os.getenv("LRCLIB_NEGATIVE_CACHE_DAYS", "30"))
DEFAULT_DIARY_DIR = Path("diary")

_LRC_LINE_RE = re.compile(r"^\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]\s*(.*)$")


def parse_lrc_lines(synced_lrc: str | None) -> list[tuple[int, str]]:
    """Parses LRC `[mm:ss.xx] line` strings into sorted (ms, text) tuples."""
    if not synced_lrc:
        return []
    parsed: list[tuple[int, str]] = []
    for raw in synced_lrc.splitlines():
        m = _LRC_LINE_RE.match(raw.strip())
        if not m:
            continue
        mins = int(m.group(1))
        secs = int(m.group(2))
        frac = m.group(3) or "0"
        ms_frac = int(frac.ljust(3, "0")[:3])
        total_ms = (mins * 60 + secs) * 1000 + ms_frac
        text = m.group(4).strip()
        if text:
            parsed.append((total_ms, text))
    parsed.sort(key=lambda pair: pair[0])
    return parsed


def format_timestamp_ms(ms: int | None) -> str:
    if ms is None:
        return ""
    total_s = max(0, int(ms) // 1000)
    return f"{total_s // 60:02d}:{total_s % 60:02d}"


def chunk_lyrics(plain_lyrics: str, max_lines: int = 4, overlap: int = 1) -> list[str]:
    """Splits plain lyrics into overlapping stanza chunks for semantic search."""
    lines = [ln.strip() for ln in (plain_lyrics or "").splitlines() if ln.strip()]
    if not lines:
        return []
    step = max(1, max_lines - overlap)
    chunks: list[str] = []
    for i in range(0, len(lines), step):
        block = "\n".join(lines[i : i + max_lines])
        if block:
            chunks.append(block)
        if i + max_lines >= len(lines):
            break
    return chunks


class LrcLibClient:
    """Polite zero-Spotify-quota client for https://lrclib.net."""

    def __init__(
        self,
        base_url: str = DEFAULT_LRCLIB_BASE_URL,
        timeout: int = DEFAULT_TIMEOUT,
        pace_seconds: float = DEFAULT_PACE_S,
        max_retries: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.pace_seconds = max(0.0, pace_seconds)
        self.max_retries = max_retries
        self._last_call = 0.0

    def _pace(self) -> None:
        if self.pace_seconds <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_call
        if self._last_call > 0 and elapsed < self.pace_seconds:
            time.sleep(self.pace_seconds - elapsed)
        self._last_call = time.monotonic()

    def _get_json(self, path: str, params: dict) -> tuple[int, dict | list | None]:
        headers = {"User-Agent": "SpotifyAgent/4.0 (personal-lyric-index)"}
        url = f"{self.base_url}{path}"
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                resp = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            except requests.RequestException:
                if attempt >= self.max_retries:
                    return 0, None
                time.sleep(min(2 ** attempt, 5))
                continue

            if resp.status_code == 404:
                return 404, None
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt >= self.max_retries:
                    return resp.status_code, None
                retry_after = int(resp.headers.get("Retry-After", "2")) if str(resp.headers.get("Retry-After", "")).isdigit() else (2 ** attempt)
                time.sleep(min(retry_after, 10))
                continue
            if not resp.ok:
                return resp.status_code, None
            try:
                return resp.status_code, resp.json()
            except ValueError:
                return resp.status_code, None
        return 0, None

    def fetch_lyrics(self, track: dict) -> tuple[str, dict | None]:
        """
        Looks up exact track via `/api/get`, falling back to `/api/search` when album/duration misses.
        Returns `(status, payload)` where status is `ok`, `instrumental`, `not_found`, or `error`.
        """
        title = str(track.get("name") or "").strip()
        artist = str(track.get("artists") or "").split(",", 1)[0].strip()
        album = str(track.get("album") or "").strip()
        duration_s = int((track.get("duration_ms") or 0) // 1000)

        if not title or not artist:
            return "not_found", None

        params = {"track_name": title, "artist_name": artist}
        if album:
            params["album_name"] = album
        if duration_s > 0:
            params["duration"] = duration_s

        code, data = self._get_json("/api/get", params)
        if code == 200 and isinstance(data, dict):
            return self._classify_payload(data)
        if code not in (200, 404):
            return "error", None

        # Fallback search by title + artist
        s_code, s_data = self._get_json("/api/search", {"track_name": title, "artist_name": artist})
        if s_code == 200 and isinstance(s_data, list) and s_data:
            best = s_data[0]
            if isinstance(best, dict):
                return self._classify_payload(best)
        if s_code in (200, 404):
            return "not_found", None
        return "error", None

    @staticmethod
    def _classify_payload(data: dict) -> tuple[str, dict]:
        if data.get("instrumental"):
            return "instrumental", {"plain_lyrics": "", "synced_lrc": "", "is_instrumental": 1}
        plain = (data.get("plainLyrics") or "").strip()
        synced = (data.get("syncedLyrics") or "").strip()
        if not plain and not synced:
            return "not_found", {"plain_lyrics": "", "synced_lrc": "", "is_instrumental": 0}
        if not plain and synced:
            plain = "\n".join(line for _, line in parse_lrc_lines(synced))
        return "ok", {"plain_lyrics": plain, "synced_lrc": synced, "is_instrumental": 0}


def sync_lyrics_for_tracks(
    db: StateDB,
    client: LrcLibClient | None = None,
    limit: int = 30,
    negative_cache_days: int = DEFAULT_NEGATIVE_CACHE_DAYS,
    dry_run: bool = False,
    now_ts: int | None = None,
) -> dict:
    """Syncs missing lyrics from LRCLIB into `track_lyrics` with negative caching."""
    lrclib = client or LrcLibClient()
    now = int(now_ts if now_ts is not None else time.time())
    tracks = db.get_all_tracks()
    stats = {"ok": 0, "instrumental": 0, "not_found": 0, "error": 0, "skipped_cached": 0, "would_fetch": 0}

    for tr in tracks[: max(0, int(limit))]:
        tid = tr["id"]
        row = db.conn.execute(
            "SELECT status, next_retry_at FROM track_lyrics WHERE track_id = ?",
            (tid,),
        ).fetchone()
        if row:
            status, next_retry = row[0], int(row[1] or 0)
            if status in ("ok", "instrumental") or (next_retry > now):
                stats["skipped_cached"] += 1
                continue
        if dry_run:
            stats["would_fetch"] += 1
            continue

        status, payload = lrclib.fetch_lyrics(tr)
        if status in ("ok", "instrumental") and payload is not None:
            with db.conn:
                db.conn.execute(
                    """
                    INSERT OR REPLACE INTO track_lyrics (
                        track_id, source, plain_lyrics, synced_lrc, is_instrumental, status, fetched_at, next_retry_at
                    )
                    VALUES (?, 'lrclib', ?, ?, ?, ?, ?, 0)
                    """,
                    (tid, payload["plain_lyrics"], payload["synced_lrc"], payload["is_instrumental"], status, now),
                )
            stats[status] += 1
        elif status == "not_found":
            retry_at = now + max(1, negative_cache_days) * SECONDS_PER_DAY
            with db.conn:
                db.conn.execute(
                    """
                    INSERT OR REPLACE INTO track_lyrics (
                        track_id, source, plain_lyrics, synced_lrc, is_instrumental, status, fetched_at, next_retry_at
                    )
                    VALUES (?, 'lrclib', '', '', 0, 'not_found', ?, ?)
                    """,
                    (tid, now, retry_at),
                )
            stats["not_found"] += 1
        else:
            retry_at = now + 6 * 3600
            with db.conn:
                db.conn.execute(
                    """
                    INSERT OR REPLACE INTO track_lyrics (
                        track_id, source, plain_lyrics, synced_lrc, is_instrumental, status, fetched_at, next_retry_at
                    )
                    VALUES (?, 'lrclib', '', '', 0, 'error', ?, ?)
                    """,
                    (tid, now, retry_at),
                )
            stats["error"] += 1

    return stats


def embed_lyric_chunks(
    db: StateDB,
    embedder,
    model: str = DEFAULT_EMBEDDING_MODEL,
    dims: int = DEFAULT_EMBEDDING_DIMS,
    limit_tracks: int = 50,
) -> int:
    """Embeds overlapping lyric chunks into `lyric_embeddings`, skipping unchanged hashes."""
    rows = db.conn.execute(
        "SELECT track_id, plain_lyrics FROM track_lyrics WHERE status = 'ok' AND plain_lyrics != '' LIMIT ?",
        (int(limit_tracks),),
    ).fetchall()
    existing = {
        (r[0], int(r[1])): r[2]
        for r in db.conn.execute(
            "SELECT track_id, chunk_index, text_hash FROM lyric_embeddings WHERE model = ? AND dims = ?",
            (model, int(dims)),
        ).fetchall()
    }

    pending: list[tuple[str, int, str, str]] = []
    for tid, plain in rows:
        for idx, chunk in enumerate(chunk_lyrics(plain)):
            h = compute_text_hash(chunk)
            if existing.get((tid, idx)) == h:
                continue
            pending.append((tid, idx, chunk, h))

    if not pending:
        return 0

    vectors = embedder.embed_texts_batch([p[2] for p in pending])
    stored = 0
    now = int(time.time())
    with db.conn:
        for (tid, idx, chunk, h), vec in zip(pending, vectors):
            if vec is None:
                continue
            db.conn.execute(
                """
                INSERT OR REPLACE INTO lyric_embeddings (
                    track_id, chunk_index, chunk_text, model, dims, text_hash, vector, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tid, idx, chunk, model, int(dims), h, encode_vector(vec), now),
            )
            stored += 1
    return stored


def _find_matching_lrc_timestamp(synced_lrc: str | None, snippet: str) -> int | None:
    first_line = snippet.splitlines()[0].strip().lower() if snippet else ""
    if not synced_lrc or not first_line:
        return None
    for ms, line in parse_lrc_lines(synced_lrc):
        if first_line in line.lower():
            return ms
    return None


def search_lyrics_keyword(db: StateDB, query: str, limit: int = 15) -> list[dict]:
    """100% offline keyword/phrase lyric search returning matching stanza + timestamp."""
    q = query.strip().lower()
    if not q:
        return []
    tracks_by_id = {t["id"]: t for t in db.get_all_tracks()}
    rows = db.conn.execute(
        "SELECT track_id, plain_lyrics, synced_lrc FROM track_lyrics WHERE status = 'ok' AND LOWER(plain_lyrics) LIKE ?",
        (f"%{q}%",),
    ).fetchall()
    hits: list[dict] = []
    for tid, plain, synced in rows:
        tr = tracks_by_id.get(tid) or {"name": tid, "artists": ""}
        snippet = ""
        for chunk in chunk_lyrics(plain):
            if q in chunk.lower():
                snippet = chunk
                break
        if not snippet:
            snippet = plain[:180]
        ts_ms = _find_matching_lrc_timestamp(synced, snippet)
        hits.append({
            "track_id": tid,
            "name": tr["name"],
            "artists": tr["artists"],
            "score": 1.0,
            "snippet": snippet,
            "timestamp_ms": ts_ms,
            "timestamp": format_timestamp_ms(ts_ms),
        })
        if len(hits) >= limit:
            break
    return hits


def search_lyrics_semantic(
    db: StateDB,
    query_vec: np.ndarray,
    model: str = DEFAULT_EMBEDDING_MODEL,
    dims: int = DEFAULT_EMBEDDING_DIMS,
    limit: int = 15,
) -> list[dict]:
    """Searches `lyric_embeddings` strictly within matching (model, dims) via NumPy cosine similarity."""
    rows = db.conn.execute(
        """
        SELECT le.track_id, le.chunk_text, le.vector, COALESCE(tl.synced_lrc, '')
        FROM lyric_embeddings le
        LEFT JOIN track_lyrics tl ON tl.track_id = le.track_id
        WHERE le.model = ? AND le.dims = ?
        """,
        (model, int(dims)),
    ).fetchall()
    if not rows:
        return []

    q = normalize_vector(query_vec)
    tracks_by_id = {t["id"]: t for t in db.get_all_tracks()}
    scored: list[tuple[float, str, str, str]] = []
    for tid, chunk_text, blob, synced in rows:
        try:
            vec = normalize_vector(decode_vector(blob, expected_dims=dims))
        except ValueError:
            continue
        score = float(np.dot(vec, q))
        scored.append((score, tid, chunk_text, synced))

    scored.sort(key=lambda x: x[0], reverse=True)
    seen_tracks: set[str] = set()
    results: list[dict] = []
    for score, tid, snippet, synced in scored:
        if tid in seen_tracks:
            continue
        seen_tracks.add(tid)
        tr = tracks_by_id.get(tid) or {"name": tid, "artists": ""}
        ts_ms = _find_matching_lrc_timestamp(synced, snippet)
        results.append({
            "track_id": tid,
            "name": tr["name"],
            "artists": tr["artists"],
            "score": round(score, 4),
            "snippet": snippet,
            "timestamp_ms": ts_ms,
            "timestamp": format_timestamp_ms(ts_ms),
        })
        if len(results) >= limit:
            break
    return results


def export_lyric_diary(
    db: StateDB,
    output_dir: Path = DEFAULT_DIARY_DIR,
    days: int = 14,
    now_ts: int | None = None,
) -> list[Path]:
    """Exports Obsidian/Markdown daily listening notes pairing play_events with brief 1-2 line lyric excerpts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    now = int(now_ts if now_ts is not None else time.time())
    cutoff = now - max(1, int(days)) * SECONDS_PER_DAY

    tracks_by_id = {t["id"]: t for t in db.get_all_tracks()}
    lyrics_map = {
        r[0]: r[1]
        for r in db.conn.execute("SELECT track_id, plain_lyrics FROM track_lyrics WHERE status = 'ok' AND plain_lyrics != ''").fetchall()
    }
    play_rows = db.conn.execute(
        "SELECT track_id, played_at FROM play_events WHERE played_at >= ? ORDER BY played_at ASC",
        (cutoff,),
    ).fetchall()

    by_day: dict[str, list[str]] = defaultdict(list)
    for tid, played_at in play_rows:
        day_str = datetime.fromtimestamp(int(played_at)).strftime("%Y-%m-%d")
        by_day[day_str].append(tid)

    written: list[Path] = []
    for day_str, tids in sorted(by_day.items()):
        counts: dict[str, int] = {}
        for tid in tids:
            counts[tid] = counts.get(tid, 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]

        lines = [
            f"# Listening Diary — {day_str}",
            "",
            f"Tracks played: **{len(tids)}** ({len(counts)} unique)",
            "",
        ]
        for tid, cnt in top:
            tr = tracks_by_id.get(tid) or {"name": tid, "artists": ""}
            lines.append(f"## {tr['name']} — {tr['artists']} ({cnt}×)")
            plain = lyrics_map.get(tid, "")
            if plain:
                excerpt = [ln.strip() for ln in plain.splitlines() if ln.strip()][:2]
                if excerpt:
                    lines.append("> " + " / ".join(excerpt))
            lines.append("")

        out_path = output_dir / f"{day_str}.md"
        out_path.write_text("\n".join(lines), encoding="utf-8")
        written.append(out_path)
    return written
