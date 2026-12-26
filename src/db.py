import json
import sqlite3
import time
from pathlib import Path

SECONDS_PER_DAY = 86400


def _parse_vibe_tags(raw: str | list[str] | None) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(v) for v in raw]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
    except ValueError:
        pass
    return []


class StateDB:
    def __init__(self, db_path: str = "agent_state.db", check_same_thread: bool = True):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=check_same_thread)
        self._init_tables()

    def _init_tables(self) -> None:
        with self.conn:
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS checked_tracks (
                    track_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    artists TEXT NOT NULL,
                    album TEXT DEFAULT '',
                    genre TEXT NOT NULL,
                    playlist_name TEXT NOT NULL,
                    confidence REAL,
                    reason TEXT,
                    added_to_playlist INTEGER NOT NULL DEFAULT 0,
                    checked_at INTEGER NOT NULL,
                    vibe_tags TEXT DEFAULT '[]',
                    mood_summary TEXT DEFAULT '',
                    play_count INTEGER NOT NULL DEFAULT 1,
                    last_played_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS play_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id TEXT NOT NULL,
                    played_at INTEGER NOT NULL,
                    source TEXT NOT NULL
                )
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_play_events_track_time
                ON play_events (track_id, played_at)
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_play_events_time
                ON play_events (played_at)
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS track_embeddings (
                    track_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    dims INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS genre_corrections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    artists TEXT NOT NULL,
                    old_genre TEXT NOT NULL,
                    new_genre TEXT NOT NULL,
                    old_vibes TEXT DEFAULT '[]',
                    new_vibes TEXT DEFAULT '[]',
                    created_at INTEGER NOT NULL
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS playlist_registry (
                    internal_key TEXT PRIMARY KEY,
                    playlist_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    folder_group TEXT NOT NULL,
                    catalog_code TEXT,
                    description TEXT,
                    accent_hex TEXT,
                    cover_hash TEXT,
                    updated_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS discovery_tracks (
                    track_id TEXT PRIMARY KEY,
                    seed_context TEXT,
                    status TEXT,
                    suggested_at INTEGER,
                    listened_ratio REAL
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS library_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at INTEGER,
                    file_path TEXT,
                    summary TEXT
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS protected_playlists (
                    playlist_id TEXT PRIMARY KEY,
                    name TEXT,
                    reason TEXT,
                    added_at INTEGER
                )
            """)
            # Phase 1: External enrichment & negative cache tables
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS track_audio_features (
                    track_id TEXT PRIMARY KEY,
                    source TEXT,
                    tempo REAL,
                    energy REAL,
                    valence REAL,
                    danceability REAL,
                    acousticness REAL,
                    instrumentalness REAL,
                    speechiness REAL,
                    liveness REAL,
                    loudness REAL,
                    raw_json TEXT,
                    fetched_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS track_tags (
                    track_id TEXT,
                    source TEXT,
                    tag TEXT,
                    weight REAL,
                    fetched_at INTEGER,
                    PRIMARY KEY (track_id, source, tag)
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS track_neighbors (
                    track_id TEXT,
                    neighbor_title TEXT,
                    neighbor_artist TEXT,
                    neighbor_spotify_id TEXT,
                    source TEXT,
                    score REAL,
                    fetched_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_track_neighbors_track_source
                ON track_neighbors (track_id, source)
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS enrichment_cache_meta (
                    track_id TEXT,
                    source TEXT,
                    status TEXT,
                    next_retry_at INTEGER,
                    error_note TEXT,
                    updated_at INTEGER,
                    PRIMARY KEY (track_id, source)
                )
            """)
            # Phase 3: Implicit feedback events
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS track_feedback_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id TEXT,
                    event_type TEXT,
                    progress_ms INTEGER,
                    duration_ms INTEGER,
                    confidence REAL,
                    source TEXT,
                    created_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_events_track_time
                ON track_feedback_events (track_id, created_at)
            """)
            # Phase 4: Active learning & review queue
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS label_corrections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id TEXT UNIQUE,
                    title TEXT,
                    artist TEXT,
                    old_genre TEXT,
                    new_genre TEXT,
                    tags_snapshot TEXT,
                    notes TEXT,
                    created_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS classification_review (
                    track_id TEXT PRIMARY KEY,
                    predicted_genre TEXT,
                    confidence REAL,
                    reason TEXT,
                    tag_hint_genre TEXT,
                    status TEXT,
                    updated_at INTEGER
                )
            """)
            # Batch A1: Playlist Git-Diff & Loss-Prevention Sentinel
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS playlist_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    playlist_id TEXT,
                    name TEXT,
                    owner_id TEXT,
                    is_followed INTEGER,
                    snapshot_id TEXT,
                    track_count INTEGER,
                    taken_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_playlist_snapshots_pl_time
                ON playlist_snapshots (playlist_id, taken_at)
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS playlist_snapshot_items (
                    snapshot_id_ref INTEGER,
                    position INTEGER,
                    track_id TEXT,
                    track_uri TEXT,
                    title TEXT,
                    artists TEXT,
                    album TEXT,
                    isrc TEXT,
                    is_playable INTEGER,
                    is_local INTEGER
                )
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_snapshot_items_ref
                ON playlist_snapshot_items (snapshot_id_ref)
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS playlist_diff_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    playlist_id TEXT,
                    playlist_name TEXT,
                    diff_type TEXT,
                    old_track_id TEXT,
                    new_track_id TEXT,
                    title TEXT,
                    artists TEXT,
                    isrc TEXT,
                    detected_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS graveyard_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    playlist_id TEXT,
                    playlist_name TEXT,
                    track_id TEXT,
                    title TEXT,
                    artists TEXT,
                    album TEXT,
                    isrc TEXT,
                    reason TEXT,
                    last_seen_at INTEGER,
                    resolved INTEGER DEFAULT 0
                )
            """)
            # Batch A2: Lyrics & Semantic Lyric Embeddings
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS track_lyrics (
                    track_id TEXT PRIMARY KEY,
                    source TEXT,
                    plain_lyrics TEXT,
                    synced_lrc TEXT,
                    is_instrumental INTEGER,
                    status TEXT,
                    fetched_at INTEGER,
                    next_retry_at INTEGER
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS lyric_embeddings (
                    track_id TEXT,
                    chunk_index INTEGER,
                    chunk_text TEXT,
                    model TEXT,
                    dims INTEGER,
                    text_hash TEXT,
                    vector BLOB,
                    updated_at INTEGER,
                    PRIMARY KEY (track_id, chunk_index)
                )
            """)
            # Batch A3: Extended Streaming History Archaeology
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS extended_history_plays (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_hash TEXT UNIQUE,
                    ts_utc TEXT,
                    ts_epoch INTEGER,
                    ms_played INTEGER,
                    track_name TEXT,
                    artist_name TEXT,
                    album_name TEXT,
                    spotify_track_uri TEXT,
                    track_id TEXT,
                    reason_start TEXT,
                    reason_end TEXT,
                    shuffle INTEGER,
                    skipped INTEGER,
                    platform TEXT
                )
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ext_history_ts
                ON extended_history_plays (ts_epoch)
            """)
            # Batch B6: Drop Radar Watchlist
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS drop_watchlist (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_title TEXT,
                    artist TEXT,
                    category TEXT,
                    rss_or_feed_url TEXT,
                    status TEXT,
                    matched_spotify_id TEXT,
                    last_checked_at INTEGER,
                    notes TEXT
                )
            """)
            self._migrate_checked_tracks_if_needed()
            self._migrate_track_embeddings_if_needed()

    def _migrate_checked_tracks_if_needed(self) -> None:
        """Upgrades legacy v0 (is_soft) and v1 schemas in place without losing checked history."""
        columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(checked_tracks)").fetchall()
        }
        if not columns:
            return

        # Legacy v0 schema migration (had is_soft instead of genre/playlist_name)
        if "is_soft" in columns or "genre" not in columns or "playlist_name" not in columns:
            self.conn.execute("""
                CREATE TABLE checked_tracks_new (
                    track_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    artists TEXT NOT NULL,
                    album TEXT DEFAULT '',
                    genre TEXT NOT NULL,
                    playlist_name TEXT NOT NULL,
                    confidence REAL,
                    reason TEXT,
                    added_to_playlist INTEGER NOT NULL DEFAULT 0,
                    checked_at INTEGER NOT NULL,
                    vibe_tags TEXT DEFAULT '[]',
                    mood_summary TEXT DEFAULT '',
                    play_count INTEGER NOT NULL DEFAULT 1,
                    last_played_at INTEGER
                )
            """)
            album_expr = "album" if "album" in columns else "''"
            genre_expr = "genre" if "genre" in columns else "''"
            playlist_expr = "playlist_name" if "playlist_name" in columns else "''"
            confidence_expr = "confidence" if "confidence" in columns else "NULL"
            reason_expr = "reason" if "reason" in columns else "NULL"
            added_expr = "added_to_playlist" if "added_to_playlist" in columns else "0"
            checked_expr = "checked_at" if "checked_at" in columns else "0"
            vibes_expr = "vibe_tags" if "vibe_tags" in columns else "'[]'"
            mood_expr = "mood_summary" if "mood_summary" in columns else "''"
            plays_expr = "COALESCE(play_count, 1)" if "play_count" in columns else "1"
            last_played_expr = "last_played_at" if "last_played_at" in columns else checked_expr

            self.conn.execute(f"""
                INSERT INTO checked_tracks_new (
                    track_id, name, artists, album, genre, playlist_name,
                    confidence, reason, added_to_playlist, checked_at,
                    vibe_tags, mood_summary, play_count, last_played_at
                )
                SELECT track_id, name, artists, {album_expr}, {genre_expr}, {playlist_expr},
                       {confidence_expr}, {reason_expr}, {added_expr}, {checked_expr},
                       {vibes_expr}, {mood_expr}, {plays_expr}, {last_played_expr}
                FROM checked_tracks
            """)
            self.conn.execute("DROP TABLE checked_tracks")
            self.conn.execute("ALTER TABLE checked_tracks_new RENAME TO checked_tracks")
            return

        # In-place v1 -> v2 column additions
        alter_statements = [
            ("album", "ALTER TABLE checked_tracks ADD COLUMN album TEXT DEFAULT ''"),
            ("vibe_tags", "ALTER TABLE checked_tracks ADD COLUMN vibe_tags TEXT DEFAULT '[]'"),
            ("mood_summary", "ALTER TABLE checked_tracks ADD COLUMN mood_summary TEXT DEFAULT ''"),
            ("play_count", "ALTER TABLE checked_tracks ADD COLUMN play_count INTEGER NOT NULL DEFAULT 1"),
            ("last_played_at", "ALTER TABLE checked_tracks ADD COLUMN last_played_at INTEGER"),
        ]
        for col_name, ddl in alter_statements:
            if col_name not in columns:
                self.conn.execute(ddl)

        self.conn.execute(
            "UPDATE checked_tracks SET vibe_tags = '[]' WHERE vibe_tags IS NULL"
        )
        self.conn.execute(
            "UPDATE checked_tracks SET mood_summary = '' WHERE mood_summary IS NULL"
        )
        self.conn.execute(
            "UPDATE checked_tracks SET play_count = 1 WHERE play_count IS NULL OR play_count < 1"
        )
        self.conn.execute(
            "UPDATE checked_tracks SET last_played_at = checked_at WHERE last_played_at IS NULL"
        )

    def _migrate_track_embeddings_if_needed(self) -> None:
        """Adds text_hash column to track_embeddings idempotently."""
        columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(track_embeddings)").fetchall()
        }
        if not columns:
            return
        if "text_hash" not in columns:
            self.conn.execute(
                "ALTER TABLE track_embeddings ADD COLUMN text_hash TEXT DEFAULT ''"
            )

    @staticmethod
    def _row_to_track_dict(row: tuple) -> dict:
        return {
            "id": row[0],
            "track_id": row[0],
            "name": row[1],
            "artists": row[2],
            "album": row[3] or "",
            "genre": row[4],
            "playlist_name": row[5],
            "confidence": row[6],
            "reason": row[7] or "",
            "added_to_playlist": bool(row[8]),
            "checked_at": row[9],
            "vibe_tags": _parse_vibe_tags(row[10]),
            "mood_summary": row[11] or "",
            "play_count": int(row[12] or 1),
            "last_played_at": row[13],
        }

    def is_checked(self, track_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM checked_tracks WHERE track_id = ?",
            (track_id,),
        ).fetchone()
        return row is not None

    def get_track(self, track_id: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT track_id, name, artists, album, genre, playlist_name,
                   confidence, reason, added_to_playlist, checked_at,
                   vibe_tags, mood_summary, play_count, last_played_at
            FROM checked_tracks
            WHERE track_id = ?
            """,
            (track_id,),
        ).fetchone()
        return self._row_to_track_dict(row) if row else None

    def get_all_tracks(self) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT track_id, name, artists, album, genre, playlist_name,
                   confidence, reason, added_to_playlist, checked_at,
                   vibe_tags, mood_summary, play_count, last_played_at
            FROM checked_tracks
            ORDER BY COALESCE(last_played_at, checked_at) DESC, rowid DESC
            """
        ).fetchall()
        return [self._row_to_track_dict(r) for r in rows]

    def save_track(
        self,
        track: dict,
        genre: str,
        playlist_name: str,
        reason: str,
        added_to_playlist: bool,
        confidence: float | None = None,
        vibe_tags: list[str] | None = None,
        mood_summary: str = "",
        play_count: int = 1,
        last_played_at: int | None = None,
    ) -> None:
        now = int(time.time())
        vibes_json = json.dumps(list(vibe_tags or []))
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO checked_tracks (
                    track_id, name, artists, album, genre, playlist_name,
                    confidence, reason, added_to_playlist, checked_at,
                    vibe_tags, mood_summary, play_count, last_played_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    track["id"],
                    track["name"],
                    track["artists"],
                    track.get("album", ""),
                    genre,
                    playlist_name,
                    confidence,
                    reason,
                    int(added_to_playlist),
                    now,
                    vibes_json,
                    mood_summary or "",
                    max(0, int(play_count)),
                    last_played_at if last_played_at is not None else now,
                ),
            )

    def update_track_classification(
        self,
        track_id: str,
        genre: str,
        playlist_name: str,
        vibe_tags: list[str],
        reason: str | None = None,
    ) -> None:
        vibes_json = json.dumps(list(vibe_tags))
        with self.conn:
            if reason is not None:
                self.conn.execute(
                    """
                    UPDATE checked_tracks
                    SET genre = ?, playlist_name = ?, vibe_tags = ?, reason = ?, confidence = 1.0
                    WHERE track_id = ?
                    """,
                    (genre, playlist_name, vibes_json, reason, track_id),
                )
            else:
                self.conn.execute(
                    """
                    UPDATE checked_tracks
                    SET genre = ?, playlist_name = ?, vibe_tags = ?, confidence = 1.0
                    WHERE track_id = ?
                    """,
                    (genre, playlist_name, vibes_json, track_id),
                )

    def record_play(
        self,
        track_id: str,
        played_at: int | None = None,
        source: str = "live",
        increment_count: bool = True,
    ) -> None:
        """Records a time-series play event and optionally increments checked_tracks.play_count."""
        ts = int(played_at if played_at is not None else time.time())
        with self.conn:
            self.conn.execute(
                "INSERT INTO play_events (track_id, played_at, source) VALUES (?, ?, ?)",
                (track_id, ts, source),
            )
            if increment_count:
                self.conn.execute(
                    """
                    UPDATE checked_tracks
                    SET play_count = COALESCE(play_count, 0) + 1,
                        last_played_at = MAX(COALESCE(last_played_at, 0), ?)
                    WHERE track_id = ?
                    """,
                    (ts, track_id),
                )

    def get_total_plays(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM play_events WHERE source IN ('live', 'catch-up')"
        ).fetchone()
        return int(row[0]) if row else 0

    def get_play_count_in_window(
        self,
        track_id: str,
        window_days: int = 14,
        now_ts: int | None = None,
        sources: tuple[str, ...] = ("live", "catch-up"),
    ) -> int:
        now = int(now_ts if now_ts is not None else time.time())
        cutoff = now - window_days * SECONDS_PER_DAY
        placeholders = ",".join("?" for _ in sources)
        row = self.conn.execute(
            f"""
            SELECT COUNT(*)
            FROM play_events
            WHERE track_id = ? AND played_at >= ? AND source IN ({placeholders})
            """,
            (track_id, cutoff, *sources),
        ).fetchone()
        return int(row[0]) if row else 0

    def get_heavy_rotation_candidates(
        self,
        min_plays: int = 3,
        window_days: int = 14,
        now_ts: int | None = None,
        sources: tuple[str, ...] = ("live", "catch-up"),
    ) -> list[dict]:
        """Returns tracks with >= min_plays listening events in the rolling window."""
        now = int(now_ts if now_ts is not None else time.time())
        cutoff = now - window_days * SECONDS_PER_DAY
        placeholders = ",".join("?" for _ in sources)
        rows = self.conn.execute(
            f"""
            SELECT ct.track_id, ct.name, ct.artists, ct.album, ct.genre,
                   ct.playlist_name, ct.vibe_tags, ct.play_count,
                   COUNT(pe.id) AS window_plays,
                   MAX(pe.played_at) AS window_last_played
            FROM play_events pe
            JOIN checked_tracks ct ON ct.track_id = pe.track_id
            WHERE pe.played_at >= ? AND pe.source IN ({placeholders})
            GROUP BY ct.track_id
            HAVING COUNT(pe.id) >= ?
            ORDER BY window_plays DESC, window_last_played DESC
            """,
            (cutoff, *sources, min_plays),
        ).fetchall()
        return [
            {
                "id": r[0],
                "track_id": r[0],
                "name": r[1],
                "artists": r[2],
                "album": r[3] or "",
                "genre": r[4],
                "playlist_name": r[5],
                "vibe_tags": _parse_vibe_tags(r[6]),
                "play_count": int(r[7] or 0),
                "window_plays": int(r[8]),
                "last_played_at": r[9],
            }
            for r in rows
        ]

    def get_stale_heavy_rotation_track_ids(
        self,
        playlist_track_ids: set[str] | list[str],
        decay_days: int = 30,
        now_ts: int | None = None,
        sources: tuple[str, ...] = ("live", "catch-up"),
    ) -> list[str]:
        """
        Returns track IDs from playlist_track_ids that have NOT been played in the last decay_days.
        Tracks absent from play_events fall back to checked_tracks.last_played_at / checked_at.
        """
        ids = list(playlist_track_ids)
        if not ids:
            return []

        now = int(now_ts if now_ts is not None else time.time())
        cutoff = now - decay_days * SECONDS_PER_DAY
        id_placeholders = ",".join("?" for _ in ids)
        src_placeholders = ",".join("?" for _ in sources)

        event_rows = self.conn.execute(
            f"""
            SELECT track_id, MAX(played_at)
            FROM play_events
            WHERE track_id IN ({id_placeholders}) AND source IN ({src_placeholders})
            GROUP BY track_id
            """,
            (*ids, *sources),
        ).fetchall()
        last_event_map = {r[0]: r[1] for r in event_rows}

        track_rows = self.conn.execute(
            f"""
            SELECT track_id, COALESCE(last_played_at, checked_at)
            FROM checked_tracks
            WHERE track_id IN ({id_placeholders})
            """,
            ids,
        ).fetchall()
        fallback_map = {r[0]: r[1] for r in track_rows}

        stale: list[str] = []
        for tid in ids:
            last_played = last_event_map.get(tid)
            if last_played is None:
                last_played = fallback_map.get(tid)
            if last_played is None or last_played < cutoff:
                stale.append(tid)
        return stale

    def get_hourly_play_distribution(self) -> list[tuple[int, int]]:
        """Returns [(hour_0_to_23, count), ...] in local time from play_events."""
        rows = self.conn.execute(
            """
            SELECT CAST(strftime('%H', played_at, 'unixepoch', 'localtime') AS INTEGER) AS hr,
                   COUNT(*) AS cnt
            FROM play_events
            WHERE source IN ('live', 'catch-up')
            GROUP BY hr
            ORDER BY hr ASC
            """
        ).fetchall()
        counts = {int(r[0]): int(r[1]) for r in rows}
        return [(hr, counts.get(hr, 0)) for hr in range(24)]

    def save_embedding(
        self,
        track_id: str,
        model: str,
        vector_bytes: bytes,
        dims: int,
        updated_at: int | None = None,
        text_hash: str = "",
    ) -> None:
        ts = int(updated_at if updated_at is not None else time.time())
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO track_embeddings (track_id, model, dims, text_hash, vector, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (track_id, model, int(dims), text_hash or "", vector_bytes, ts),
            )

    def load_embeddings(
        self,
        model: str | None = None,
        dims: int | None = None,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []
        if model:
            clauses.append("model = ?")
            params.append(model)
        if dims is not None:
            clauses.append("dims = ?")
            params.append(int(dims))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT track_id, model, dims, COALESCE(text_hash, ''), vector, updated_at FROM track_embeddings{where}",
            params,
        ).fetchall()
        return [
            {
                "track_id": r[0],
                "model": r[1],
                "dims": int(r[2]),
                "text_hash": r[3] or "",
                "vector": r[4],
                "updated_at": int(r[5]),
            }
            for r in rows
        ]

    def get_embedding_stats(self) -> dict:
        rows = self.conn.execute(
            "SELECT model, dims, COUNT(*) FROM track_embeddings GROUP BY model, dims"
        ).fetchall()
        return {
            "total": sum(int(r[2]) for r in rows),
            "by_model_dims": [
                {"model": r[0], "dims": int(r[1]), "count": int(r[2])}
                for r in rows
            ],
        }

    def get_tracks_missing_embeddings(self, model: str | None = None) -> list[dict]:
        if model:
            rows = self.conn.execute(
                """
                SELECT ct.track_id, ct.name, ct.artists, ct.album, ct.genre, ct.playlist_name,
                       ct.confidence, ct.reason, ct.added_to_playlist, ct.checked_at,
                       ct.vibe_tags, ct.mood_summary, ct.play_count, ct.last_played_at
                FROM checked_tracks ct
                LEFT JOIN track_embeddings te
                       ON te.track_id = ct.track_id AND te.model = ?
                WHERE te.track_id IS NULL
                ORDER BY ct.checked_at ASC
                """,
                (model,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT ct.track_id, ct.name, ct.artists, ct.album, ct.genre, ct.playlist_name,
                       ct.confidence, ct.reason, ct.added_to_playlist, ct.checked_at,
                       ct.vibe_tags, ct.mood_summary, ct.play_count, ct.last_played_at
                FROM checked_tracks ct
                LEFT JOIN track_embeddings te ON te.track_id = ct.track_id
                WHERE te.track_id IS NULL
                ORDER BY ct.checked_at ASC
                """
            ).fetchall()
        return [self._row_to_track_dict(r) for r in rows]

    def record_correction(
        self,
        track_id: str,
        name: str,
        artists: str,
        old_genre: str,
        new_genre: str,
        old_vibes: list[str] | None = None,
        new_vibes: list[str] | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO genre_corrections
                (track_id, name, artists, old_genre, new_genre, old_vibes, new_vibes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    track_id,
                    name,
                    artists,
                    old_genre,
                    new_genre,
                    json.dumps(list(old_vibes or [])),
                    json.dumps(list(new_vibes or [])),
                    int(time.time()),
                ),
            )

    def get_recent_corrections(self, limit: int = 15) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT id, track_id, name, artists, old_genre, new_genre,
                   old_vibes, new_vibes, created_at
            FROM genre_corrections
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": r[0],
                "track_id": r[1],
                "name": r[2],
                "artists": r[3],
                "old_genre": r[4],
                "new_genre": r[5],
                "old_vibes": _parse_vibe_tags(r[6]),
                "new_vibes": _parse_vibe_tags(r[7]),
                "created_at": r[8],
            }
            for r in rows
        ]

    def get_correction_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM genre_corrections").fetchone()
        return int(row[0]) if row else 0

    def get_top_genres(self, limit: int = 5) -> list[tuple[str, int]]:
        rows = self.conn.execute(
            """
            SELECT genre, COUNT(*) AS cnt
            FROM checked_tracks
            WHERE genre != ''
            GROUP BY genre
            ORDER BY cnt DESC, genre ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [(r[0], int(r[1])) for r in rows]

    def get_top_moods(self, limit: int = 8) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT mood_summary
            FROM checked_tracks
            WHERE mood_summary IS NOT NULL AND mood_summary != ''
            ORDER BY COALESCE(last_played_at, checked_at) DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [r[0] for r in rows]

    def get_known_track_ids(self) -> set[str]:
        """Returns all track IDs seen in checked_tracks or play_events."""
        checked = {r[0] for r in self.conn.execute("SELECT track_id FROM checked_tracks").fetchall()}
        played = {r[0] for r in self.conn.execute("SELECT DISTINCT track_id FROM play_events").fetchall()}
        return checked | played

    # ---------------- v3 Playlist Registry ----------------
    def get_registered_playlist(self, internal_key: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT internal_key, playlist_id, display_name, folder_group,
                   catalog_code, description, accent_hex, cover_hash, updated_at
            FROM playlist_registry
            WHERE internal_key = ?
            """,
            (internal_key,),
        ).fetchone()
        if not row:
            return None
        return {
            "internal_key": row[0],
            "playlist_id": row[1],
            "display_name": row[2],
            "folder_group": row[3],
            "catalog_code": row[4] or "",
            "description": row[5] or "",
            "accent_hex": row[6] or "",
            "cover_hash": row[7] or "",
            "updated_at": row[8],
        }

    def get_registered_playlist_by_id(self, playlist_id: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT internal_key, playlist_id, display_name, folder_group,
                   catalog_code, description, accent_hex, cover_hash, updated_at
            FROM playlist_registry
            WHERE playlist_id = ?
            """,
            (playlist_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "internal_key": row[0],
            "playlist_id": row[1],
            "display_name": row[2],
            "folder_group": row[3],
            "catalog_code": row[4] or "",
            "description": row[5] or "",
            "accent_hex": row[6] or "",
            "cover_hash": row[7] or "",
            "updated_at": row[8],
        }

    def list_registered_playlists(self) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT internal_key, playlist_id, display_name, folder_group,
                   catalog_code, description, accent_hex, cover_hash, updated_at
            FROM playlist_registry
            ORDER BY folder_group ASC, catalog_code ASC, display_name ASC
            """
        ).fetchall()
        return [
            {
                "internal_key": r[0],
                "playlist_id": r[1],
                "display_name": r[2],
                "folder_group": r[3],
                "catalog_code": r[4] or "",
                "description": r[5] or "",
                "accent_hex": r[6] or "",
                "cover_hash": r[7] or "",
                "updated_at": r[8],
            }
            for r in rows
        ]

    def upsert_registered_playlist(
        self,
        internal_key: str,
        playlist_id: str,
        display_name: str,
        folder_group: str,
        catalog_code: str | None = None,
        description: str | None = None,
        accent_hex: str | None = None,
        cover_hash: str | None = None,
    ) -> None:
        now = int(time.time())
        with self.conn:
            existing = self.get_registered_playlist(internal_key)
            final_cover_hash = cover_hash if cover_hash is not None else (existing["cover_hash"] if existing else None)
            self.conn.execute(
                """
                INSERT OR REPLACE INTO playlist_registry (
                    internal_key, playlist_id, display_name, folder_group,
                    catalog_code, description, accent_hex, cover_hash, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    internal_key,
                    playlist_id,
                    display_name,
                    folder_group,
                    catalog_code,
                    description,
                    accent_hex,
                    final_cover_hash,
                    now,
                ),
            )

    def update_registered_cover_hash(self, internal_key: str, cover_hash: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE playlist_registry SET cover_hash = ?, updated_at = ? WHERE internal_key = ?",
                (cover_hash, int(time.time()), internal_key),
            )

    def delete_registered_playlist(self, internal_key: str) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM playlist_registry WHERE internal_key = ?",
                (internal_key,),
            )

    def delete_registered_playlist_by_id(self, playlist_id: str) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM playlist_registry WHERE playlist_id = ?",
                (playlist_id,),
            )

    def prune_stale_registry_keys(self, valid_keys: set[str] | tuple[str, ...]) -> int:
        """Removes legacy internal_key rows no longer part of the active taxonomy."""
        keep = list(valid_keys)
        if not keep:
            return 0
        placeholders = ",".join("?" for _ in keep)
        with self.conn:
            cur = self.conn.execute(
                f"DELETE FROM playlist_registry WHERE internal_key NOT IN ({placeholders})",
                keep,
            )
            return int(cur.rowcount or 0)

    def update_track_genre_and_playlist(
        self,
        track_id: str,
        genre: str,
        playlist_name: str,
    ) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE checked_tracks SET genre = ?, playlist_name = ? WHERE track_id = ?",
                (genre, playlist_name, track_id),
            )

    def get_tracks_by_core_genre(self, core_genre: str, mapper_fn) -> list[dict]:
        """Returns all checked tracks whose mapped legacy/core genre equals core_genre."""
        return [t for t in self.get_all_tracks() if mapper_fn(t.get("genre")) == core_genre]

    def get_genre_play_counts_window(
        self,
        mapper_fn,
        window_days: int = 30,
        now_ts: int | None = None,
        sources: tuple[str, ...] = ("live", "catch-up"),
    ) -> dict[str, int]:
        """Returns {core_genre: play_events_count} in the rolling window (default 30 days)."""
        now = int(now_ts if now_ts is not None else time.time())
        cutoff = now - window_days * SECONDS_PER_DAY
        placeholders = ",".join("?" for _ in sources)
        rows = self.conn.execute(
            f"""
            SELECT ct.genre, COUNT(pe.id) AS plays
            FROM play_events pe
            JOIN checked_tracks ct ON ct.track_id = pe.track_id
            WHERE pe.played_at >= ? AND pe.source IN ({placeholders})
            GROUP BY ct.genre
            """,
            (cutoff, *sources),
        ).fetchall()
        counts: dict[str, int] = {}
        for raw_genre, plays in rows:
            core = mapper_fn(raw_genre)
            counts[core] = counts.get(core, 0) + int(plays)
        return counts

    # ---------------- Protected Playlists ----------------
    def add_protected_playlist(
        self,
        playlist_id: str,
        name: str = "",
        reason: str = "",
        added_at: int | None = None,
    ) -> None:
        ts = int(added_at if added_at is not None else time.time())
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO protected_playlists (playlist_id, name, reason, added_at)
                VALUES (?, ?, ?, ?)
                """,
                (playlist_id.strip(), name.strip(), reason.strip(), ts),
            )

    def remove_protected_playlist(self, playlist_id: str) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM protected_playlists WHERE playlist_id = ?",
                (playlist_id.strip(),),
            )

    def list_protected_playlists(self) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT playlist_id, name, reason, added_at
            FROM protected_playlists
            ORDER BY added_at ASC, name ASC
            """
        ).fetchall()
        return [
            {
                "playlist_id": r[0],
                "name": r[1] or "",
                "reason": r[2] or "",
                "added_at": r[3],
            }
            for r in rows
        ]

    def get_protected_playlist_tokens(self) -> set[str]:
        """Returns lowercased playlist IDs and names stored in protected_playlists."""
        tokens: set[str] = set()
        for row in self.list_protected_playlists():
            if row["playlist_id"]:
                tokens.add(row["playlist_id"].strip().lower())
            if row["name"]:
                tokens.add(row["name"].strip().lower())
        return tokens

    # ---------------- v3 Discovery Tracks ----------------
    def save_discovery_track(
        self,
        track_id: str,
        seed_context: str,
        status: str = "suggested",
        suggested_at: int | None = None,
        listened_ratio: float | None = None,
    ) -> None:
        ts = int(suggested_at if suggested_at is not None else time.time())
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO discovery_tracks
                (track_id, seed_context, status, suggested_at, listened_ratio)
                VALUES (?, ?, ?, ?, ?)
                """,
                (track_id, seed_context, status, ts, listened_ratio),
            )

    def update_discovery_status(
        self,
        track_id: str,
        status: str,
        listened_ratio: float | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE discovery_tracks SET status = ?, listened_ratio = ? WHERE track_id = ?",
                (status, listened_ratio, track_id),
            )

    def get_discovery_tracks(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self.conn.execute(
                """
                SELECT track_id, seed_context, status, suggested_at, listened_ratio
                FROM discovery_tracks
                WHERE status = ?
                ORDER BY suggested_at DESC
                """,
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT track_id, seed_context, status, suggested_at, listened_ratio
                FROM discovery_tracks
                ORDER BY suggested_at DESC
                """
            ).fetchall()
        return [
            {
                "track_id": r[0],
                "seed_context": r[1] or "",
                "status": r[2] or "",
                "suggested_at": r[3],
                "listened_ratio": r[4],
            }
            for r in rows
        ]

    # ---------------- v3 Library Snapshots ----------------
    def record_library_snapshot(
        self,
        file_path: str,
        summary: str,
        created_at: int | None = None,
    ) -> int:
        ts = int(created_at if created_at is not None else time.time())
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO library_snapshots (created_at, file_path, summary) VALUES (?, ?, ?)",
                (ts, file_path, summary),
            )
            return int(cur.lastrowid)

    def list_library_snapshots(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT id, created_at, file_path, summary
            FROM library_snapshots
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": int(r[0]),
                "created_at": r[1],
                "file_path": r[2] or "",
                "summary": r[3] or "",
            }
            for r in rows
        ]

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT value FROM agent_meta WHERE key = ?",
            (key,),
        ).fetchone()
        return row[0] if row else None

    # ---------------- Phase 1: External Enrichment ----------------
    def save_audio_features(self, track_id: str, features: dict, source: str) -> None:
        ts = int(time.time())
        raw_json = json.dumps(features.get("raw_json", features)) if not isinstance(features.get("raw_json"), str) else features["raw_json"]
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO track_audio_features (
                    track_id, source, tempo, energy, valence, danceability,
                    acousticness, instrumentalness, speechiness, liveness,
                    loudness, raw_json, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    track_id,
                    source,
                    features.get("tempo"),
                    features.get("energy"),
                    features.get("valence"),
                    features.get("danceability"),
                    features.get("acousticness"),
                    features.get("instrumentalness"),
                    features.get("speechiness"),
                    features.get("liveness"),
                    features.get("loudness"),
                    raw_json,
                    ts,
                ),
            )

    def get_audio_features(self, track_id: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT track_id, source, tempo, energy, valence, danceability,
                   acousticness, instrumentalness, speechiness, liveness,
                   loudness, raw_json, fetched_at
            FROM track_audio_features
            WHERE track_id = ?
            """,
            (track_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "track_id": row[0],
            "source": row[1] or "",
            "tempo": row[2],
            "energy": row[3],
            "valence": row[4],
            "danceability": row[5],
            "acousticness": row[6],
            "instrumentalness": row[7],
            "speechiness": row[8],
            "liveness": row[9],
            "loudness": row[10],
            "raw_json": row[11] or "",
            "fetched_at": row[12],
        }

    def get_all_audio_features(self) -> dict[str, dict]:
        rows = self.conn.execute(
            """
            SELECT track_id, source, tempo, energy, valence, danceability,
                   acousticness, instrumentalness, speechiness, liveness,
                   loudness, fetched_at
            FROM track_audio_features
            """
        ).fetchall()
        return {
            r[0]: {
                "track_id": r[0],
                "source": r[1] or "",
                "tempo": r[2],
                "energy": r[3],
                "valence": r[4],
                "danceability": r[5],
                "acousticness": r[6],
                "instrumentalness": r[7],
                "speechiness": r[8],
                "liveness": r[9],
                "loudness": r[10],
                "fetched_at": r[11],
            }
            for r in rows
        }

    def save_track_tags(self, track_id: str, source: str, tags: list[tuple[str, float]]) -> None:
        ts = int(time.time())
        with self.conn:
            self.conn.execute(
                "DELETE FROM track_tags WHERE track_id = ? AND source = ?",
                (track_id, source),
            )
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO track_tags (track_id, source, tag, weight, fetched_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(track_id, source, str(tag).strip().lower(), float(weight), ts) for tag, weight in tags if str(tag).strip()],
            )

    def get_track_tags(self, track_id: str, source: str | None = None) -> list[dict]:
        if source:
            rows = self.conn.execute(
                "SELECT track_id, source, tag, weight, fetched_at FROM track_tags WHERE track_id = ? AND source = ? ORDER BY weight DESC, tag ASC",
                (track_id, source),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT track_id, source, tag, weight, fetched_at FROM track_tags WHERE track_id = ? ORDER BY weight DESC, tag ASC",
                (track_id,),
            ).fetchall()
        return [
            {"track_id": r[0], "source": r[1], "tag": r[2], "weight": float(r[3] or 0.0), "fetched_at": r[4]}
            for r in rows
        ]

    def get_all_track_tags_map(self) -> dict[str, list[dict]]:
        rows = self.conn.execute(
            "SELECT track_id, source, tag, weight, fetched_at FROM track_tags ORDER BY weight DESC, tag ASC"
        ).fetchall()
        out: dict[str, list[dict]] = {}
        for r in rows:
            out.setdefault(r[0], []).append({
                "track_id": r[0],
                "source": r[1],
                "tag": r[2],
                "weight": float(r[3] or 0.0),
                "fetched_at": r[4],
            })
        return out

    def save_track_neighbors(self, track_id: str, source: str, neighbors: list[dict]) -> None:
        ts = int(time.time())
        with self.conn:
            self.conn.execute(
                "DELETE FROM track_neighbors WHERE track_id = ? AND source = ?",
                (track_id, source),
            )
            self.conn.executemany(
                """
                INSERT INTO track_neighbors (
                    track_id, neighbor_title, neighbor_artist, neighbor_spotify_id, source, score, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        track_id,
                        str(n.get("neighbor_title") or n.get("title") or "").strip(),
                        str(n.get("neighbor_artist") or n.get("artist") or "").strip(),
                        n.get("neighbor_spotify_id") or n.get("spotify_id"),
                        source,
                        float(n.get("score") or 0.0),
                        ts,
                    )
                    for n in neighbors
                    if str(n.get("neighbor_title") or n.get("title") or n.get("neighbor_artist") or n.get("artist") or "").strip()
                ],
            )

    def get_track_neighbors(self, track_id: str, source: str | None = None) -> list[dict]:
        if source:
            rows = self.conn.execute(
                "SELECT track_id, neighbor_title, neighbor_artist, neighbor_spotify_id, source, score, fetched_at FROM track_neighbors WHERE track_id = ? AND source = ? ORDER BY score DESC",
                (track_id, source),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT track_id, neighbor_title, neighbor_artist, neighbor_spotify_id, source, score, fetched_at FROM track_neighbors WHERE track_id = ? ORDER BY score DESC",
                (track_id,),
            ).fetchall()
        return [
            {
                "track_id": r[0],
                "neighbor_title": r[1] or "",
                "neighbor_artist": r[2] or "",
                "neighbor_spotify_id": r[3],
                "source": r[4] or "",
                "score": float(r[5] or 0.0),
                "fetched_at": r[6],
            }
            for r in rows
        ]

    def set_enrichment_meta(
        self,
        track_id: str,
        source: str,
        status: str,
        next_retry_at: int = 0,
        error_note: str = "",
    ) -> None:
        ts = int(time.time())
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO enrichment_cache_meta (
                    track_id, source, status, next_retry_at, error_note, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (track_id, source, status, int(next_retry_at), (error_note or "")[:300], ts),
            )

    def get_enrichment_meta(self, track_id: str, source: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT track_id, source, status, next_retry_at, error_note, updated_at
            FROM enrichment_cache_meta
            WHERE track_id = ? AND source = ?
            """,
            (track_id, source),
        ).fetchone()
        if not row:
            return None
        return {
            "track_id": row[0],
            "source": row[1],
            "status": row[2],
            "next_retry_at": int(row[3] or 0),
            "error_note": row[4] or "",
            "updated_at": int(row[5] or 0),
        }

    def get_enrichment_coverage(self) -> dict:
        total = int(self.conn.execute("SELECT COUNT(*) FROM checked_tracks").fetchone()[0])
        af = int(self.conn.execute("SELECT COUNT(*) FROM track_audio_features").fetchone()[0])
        tagged = int(self.conn.execute("SELECT COUNT(DISTINCT track_id) FROM track_tags").fetchone()[0])
        neigh = int(self.conn.execute("SELECT COUNT(DISTINCT track_id) FROM track_neighbors").fetchone()[0])
        meta_rows = self.conn.execute(
            "SELECT source, status, COUNT(*) FROM enrichment_cache_meta GROUP BY source, status"
        ).fetchall()
        by_source: dict[str, dict[str, int]] = {}
        for src, status, cnt in meta_rows:
            by_source.setdefault(src, {})[status] = int(cnt)
        return {
            "total_tracks": total,
            "audio_features": af,
            "with_tags": tagged,
            "with_neighbors": neigh,
            "by_source_status": by_source,
        }

    # ---------------- Phase 3: Implicit Feedback Events ----------------
    def record_feedback_event(
        self,
        track_id: str,
        event_type: str,
        progress_ms: int = 0,
        duration_ms: int = 0,
        confidence: float = 1.0,
        source: str = "polling",
        created_at: int | None = None,
    ) -> int:
        ts = int(created_at if created_at is not None else time.time())
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO track_feedback_events (
                    track_id, event_type, progress_ms, duration_ms, confidence, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (track_id, event_type, int(progress_ms), int(duration_ms), float(confidence), source, ts),
            )
            return int(cur.lastrowid)

    def get_feedback_events(
        self,
        since_ts: int | None = None,
        track_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []
        if since_ts is not None:
            clauses.append("created_at >= ?")
            params.append(int(since_ts))
        if track_id:
            clauses.append("track_id = ?")
            params.append(track_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = f" LIMIT {int(limit)}" if limit is not None else ""
        rows = self.conn.execute(
            f"""
            SELECT id, track_id, event_type, progress_ms, duration_ms, confidence, source, created_at
            FROM track_feedback_events{where}
            ORDER BY created_at DESC, id DESC{lim}
            """,
            params,
        ).fetchall()
        return [
            {
                "id": int(r[0]),
                "track_id": r[1],
                "event_type": r[2],
                "progress_ms": int(r[3] or 0),
                "duration_ms": int(r[4] or 0),
                "confidence": float(r[5] or 0.0),
                "source": r[6] or "",
                "created_at": int(r[7] or 0),
            }
            for r in rows
        ]

    # ---------------- Phase 4: Active Learning & Classification Review ----------------
    def upsert_label_correction(
        self,
        track_id: str,
        title: str,
        artist: str,
        old_genre: str,
        new_genre: str,
        tags_snapshot: list[str] | str | None = None,
        notes: str = "",
        created_at: int | None = None,
    ) -> None:
        ts = int(created_at if created_at is not None else time.time())
        if isinstance(tags_snapshot, list):
            tags_str = json.dumps(tags_snapshot)
        else:
            tags_str = tags_snapshot or "[]"
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO label_corrections (
                    track_id, title, artist, old_genre, new_genre, tags_snapshot, notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (track_id, title, artist, old_genre, new_genre, tags_str, notes or "", ts),
            )

    def get_label_corrections(
        self,
        exclude_track_id: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        if exclude_track_id:
            rows = self.conn.execute(
                """
                SELECT id, track_id, title, artist, old_genre, new_genre, tags_snapshot, notes, created_at
                FROM label_corrections
                WHERE track_id != ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (exclude_track_id, int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT id, track_id, title, artist, old_genre, new_genre, tags_snapshot, notes, created_at
                FROM label_corrections
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "id": int(r[0]),
                "track_id": r[1],
                "title": r[2] or "",
                "artist": r[3] or "",
                "old_genre": r[4] or "",
                "new_genre": r[5] or "",
                "tags_snapshot": _parse_vibe_tags(r[6]),
                "notes": r[7] or "",
                "created_at": int(r[8] or 0),
            }
            for r in rows
        ]

    def upsert_classification_review(
        self,
        track_id: str,
        predicted_genre: str,
        confidence: float,
        reason: str = "",
        tag_hint_genre: str | None = None,
        status: str = "pending",
    ) -> None:
        ts = int(time.time())
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO classification_review (
                    track_id, predicted_genre, confidence, reason, tag_hint_genre, status, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    track_id,
                    predicted_genre,
                    float(confidence),
                    reason or "",
                    tag_hint_genre or "",
                    status,
                    ts,
                ),
            )

    def get_classification_reviews(
        self,
        status: str | None = "pending",
        limit: int = 50,
    ) -> list[dict]:
        if status:
            rows = self.conn.execute(
                """
                SELECT cr.track_id, cr.predicted_genre, cr.confidence, cr.reason,
                       cr.tag_hint_genre, cr.status, cr.updated_at,
                       COALESCE(ct.name, ''), COALESCE(ct.artists, '')
                FROM classification_review cr
                LEFT JOIN checked_tracks ct ON ct.track_id = cr.track_id
                WHERE cr.status = ?
                ORDER BY cr.updated_at DESC
                LIMIT ?
                """,
                (status, int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT cr.track_id, cr.predicted_genre, cr.confidence, cr.reason,
                       cr.tag_hint_genre, cr.status, cr.updated_at,
                       COALESCE(ct.name, ''), COALESCE(ct.artists, '')
                FROM classification_review cr
                LEFT JOIN checked_tracks ct ON ct.track_id = cr.track_id
                ORDER BY cr.updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "track_id": r[0],
                "predicted_genre": r[1] or "",
                "confidence": float(r[2] or 0.0),
                "reason": r[3] or "",
                "tag_hint_genre": r[4] or "",
                "status": r[5] or "",
                "updated_at": int(r[6] or 0),
                "title": r[7] or "",
                "artist": r[8] or "",
            }
            for r in rows
        ]

    def update_classification_review_status(self, track_id: str, status: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE classification_review SET status = ?, updated_at = ? WHERE track_id = ?",
                (status, int(time.time()), track_id),
            )

    def set_meta(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO agent_meta (key, value) VALUES (?, ?)",
                (key, str(value)),
            )

    def close(self) -> None:
        self.conn.close()
