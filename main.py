from __future__ import annotations

import argparse
import os
import time
from typing import TYPE_CHECKING

import requests
from dotenv import load_dotenv
from google.genai import errors as genai_errors

from src.branding import (
    DEFAULT_BRAND_PRESET,
    HEAVY_ROTATION_KEY,
    INBOX_KEY,
    genre_key,
    resolve_or_create_playlist,
)
from src.classifier import (
    CONFIDENCE_GATE_THRESHOLD,
    GenreClassifier,
    GenreVerdict,
    map_legacy_genre,
    retrieve_few_shot_corrections,
    should_gate_to_review,
)
from src.db import StateDB
from src.desktop_sync import save_now_playing_snapshot
from src.logger import get_logger, setup_logging
from src.spotify import SpotifyClient, SpotifyQuotaError
from src.taste import FeedbackDetector

if TYPE_CHECKING:
    from src.embeddings import EmbeddingEngine

load_dotenv()

MIN_LISTEN_SECONDS = int(os.getenv("MIN_LISTEN_SECONDS", "30"))
MIN_LISTEN_MS = MIN_LISTEN_SECONDS * 1000
POLL_PLAYING_SECONDS = int(os.getenv("POLL_PLAYING_SECONDS", "30"))
POLL_PAUSED_SECONDS = int(os.getenv("POLL_PAUSED_SECONDS", "90"))
POLL_IDLE_SECONDS = int(os.getenv("POLL_IDLE_SECONDS", "180"))
HISTORY_SWEEP_SECONDS = int(os.getenv("HISTORY_SWEEP_SECONDS", "1800"))
HEAVY_ROTATION_SWEEP_SECONDS = int(os.getenv("HEAVY_ROTATION_SWEEP_SECONDS", "3600"))
ERROR_BACKOFF_SECONDS = int(os.getenv("ERROR_BACKOFF_SECONDS", "20"))
MAX_ERROR_BACKOFF_SECONDS = 120
DB_PATH = os.getenv("DB_PATH", "agent_state.db")

ENABLE_VIBE_PLAYLISTS = os.getenv("ENABLE_VIBE_PLAYLISTS", "false").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MIN_TRACKS_TO_SPAWN = int(os.getenv("MIN_TRACKS_TO_SPAWN", "5"))
HEAVY_ROTATION_PLAYLIST = os.getenv("HEAVY_ROTATION_PLAYLIST", "On Loop · Rotation")
HEAVY_ROTATION_MIN_PLAYS = int(os.getenv("HEAVY_ROTATION_MIN_PLAYS", "3"))
HEAVY_ROTATION_MIN_TRACKS = int(os.getenv("HEAVY_ROTATION_MIN_TRACKS", "3"))
HEAVY_ROTATION_WINDOW_DAYS = int(os.getenv("HEAVY_ROTATION_WINDOW_DAYS", "14"))
HEAVY_ROTATION_DECAY_DAYS = int(os.getenv("HEAVY_ROTATION_DECAY_DAYS", "30"))
LIKED_BATCH_SIZE = int(os.getenv("LIKED_BATCH_SIZE", "15"))

HISTORY_CURSOR_KEY = "last_history_cursor"
LIKED_SYNC_OFFSET_KEY = "liked_sync_offset"
LIKED_SYNC_COMPLETED_KEY = "liked_sync_completed_at"

logger = get_logger("spotify_agent")


def required_listen_ms(track: dict, default_min_ms: int = MIN_LISTEN_MS) -> int:
    """Returns 30s for standard tracks, or 50% duration for interludes shorter than 30s."""
    duration_ms = track.get("duration_ms") or 0
    if 0 < duration_ms < default_min_ms:
        return duration_ms // 2
    return default_min_ms


def _init_embedding_engine() -> EmbeddingEngine | None:
    try:
        from src.embeddings import EmbeddingEngine

        return EmbeddingEngine()
    except ImportError:
        logger.warning(
            "Embedding engine unavailable (install requirements.txt for numpy support); continuing without vector embeddings."
        )
        return None
    except Exception:
        logger.exception("Embedding engine unavailable; continuing without vector embeddings.")
        return None


def _route_track_to_playlists(
    track: dict,
    verdict: GenreVerdict,
    db: StateDB,
    spotify: SpotifyClient,
    enable_vibe_playlists: bool = ENABLE_VIBE_PLAYLISTS,
    preset: str = DEFAULT_BRAND_PRESET,
    min_tracks_to_spawn: int = MIN_TRACKS_TO_SPAWN,
) -> tuple[bool, bool, str, list[str]]:
    """
    Smart Threshold Routing:
    1. If genre:<G> already exists in playlist_registry -> add directly.
    2. Otherwise count unique tracks of core genre <G> in checked_tracks (including this track):
       - If count < MIN_TRACKS_TO_SPAWN -> route temporarily to system:inbox (Inbox · Gathering).
       - If count >= MIN_TRACKS_TO_SPAWN -> Smart Promote: create/register genre:<G> (auto-uploading
         its 640x640 matte cover), move all known <G> tracks out of Inbox into it, and add this track.

    Returns:
        (created_genre_playlist, added_to_target, target_display_name, added_vibe_playlists)
    """
    core_genre = map_legacy_genre(verdict.primary_genre)
    cached_tags = db.get_track_tags(track["id"])
    gated, tag_hint, gate_reason = should_gate_to_review(
        verdict,
        tags=cached_tags,
        threshold=CONFIDENCE_GATE_THRESHOLD,
    )
    if gated:
        inbox_id, created_playlist, display_name = resolve_or_create_playlist(
            db=db,
            spotify=spotify,
            internal_key=INBOX_KEY,
            preset=preset,
        )
        added = spotify.add_track_to_playlist_id(inbox_id, track)
        db.upsert_classification_review(
            track_id=track["id"],
            predicted_genre=core_genre,
            confidence=verdict.confidence,
            reason=f"{gate_reason} | {verdict.reason}",
            tag_hint_genre=tag_hint,
            status="pending",
        )
        logger.info(
            "[confidence-gate] '%s - %s' held in '%s': %s",
            track["name"],
            track["artists"],
            display_name,
            gate_reason,
        )
        return created_playlist, added, display_name, []

    target_key = genre_key(core_genre)
    registered_genre = db.get_registered_playlist(target_key)

    if registered_genre:
        pl_id = registered_genre["playlist_id"]
        display_name = registered_genre["display_name"]
        created_playlist = False
        added = spotify.add_track_to_playlist_id(pl_id, track)
    else:
        existing_genre_tracks = db.get_tracks_by_core_genre(core_genre, map_legacy_genre)
        unique_ids = {t["id"] for t in existing_genre_tracks} | {track["id"]}

        if len(unique_ids) < min_tracks_to_spawn:
            inbox_id, created_playlist, display_name = resolve_or_create_playlist(
                db=db,
                spotify=spotify,
                internal_key=INBOX_KEY,
                preset=preset,
            )
            added = spotify.add_track_to_playlist_id(inbox_id, track)
            logger.info(
                "[routing] %s (%d/%d tracks toward dedicated playlist) -> held in '%s'",
                core_genre,
                len(unique_ids),
                min_tracks_to_spawn,
                display_name,
            )
        else:
            pl_id, created_playlist, display_name = resolve_or_create_playlist(
                db=db,
                spotify=spotify,
                internal_key=target_key,
                preset=preset,
            )
            inbox_reg = db.get_registered_playlist(INBOX_KEY)
            moved_count = 0
            if inbox_reg:
                inbox_id = inbox_reg["playlist_id"]
                inbox_track_ids = spotify.get_playlist_track_ids(inbox_id)
                for held in existing_genre_tracks:
                    if held["id"] == track["id"]:
                        continue
                    if held["id"] in inbox_track_ids:
                        removed, moved_add = spotify.move_track_between_playlist_ids(
                            track=held,
                            old_playlist_id=inbox_id,
                            new_playlist_id=pl_id,
                        )
                        if removed or moved_add:
                            moved_count += 1
                    db.update_track_genre_and_playlist(held["id"], core_genre, display_name)

            added = spotify.add_track_to_playlist_id(pl_id, track)
            logger.info(
                "[smart-promote] Promoted '%s' -> '%s' (%d tracks; moved %d from Inbox).",
                core_genre,
                display_name,
                len(unique_ids),
                moved_count,
            )

    return created_playlist, added, display_name, []


def _persist_classified_track(
    track: dict,
    verdict: GenreVerdict,
    db: StateDB,
    spotify: SpotifyClient,
    embedder: EmbeddingEngine | None,
    source: str,
    played_at: int | None = None,
    record_listen_count: bool = True,
    enable_vibe_playlists: bool = ENABLE_VIBE_PLAYLISTS,
) -> bool:
    """Routes track via playlist_registry, saves to SQLite, records play event, and stores embedding."""
    created_playlist, added, display_name, added_vibes = _route_track_to_playlists(
        track=track,
        verdict=verdict,
        db=db,
        spotify=spotify,
        enable_vibe_playlists=enable_vibe_playlists,
    )

    ts = int(played_at if played_at is not None else time.time())
    core_genre = map_legacy_genre(verdict.primary_genre)
    db.save_track(
        track=track,
        genre=core_genre,
        playlist_name=display_name,
        confidence=verdict.confidence,
        reason=verdict.reason,
        added_to_playlist=added,
        vibe_tags=verdict.vibe_tags,
        mood_summary=verdict.mood_summary,
        play_count=1 if record_listen_count else 0,
        last_played_at=ts if record_listen_count else None,
    )
    db.record_play(track["id"], played_at=ts, source=source, increment_count=False)

    if embedder is not None:
        try:
            embed_input = {
                **track,
                "genre": verdict.primary_genre,
                "vibe_tags": verdict.vibe_tags,
                "mood_summary": verdict.mood_summary,
            }
            embedder.embed_and_store_track(db, embed_input)
        except Exception as exc:
            logger.warning(
                "[%s] Failed to store embedding for '%s - %s': %s",
                source,
                track["name"],
                track["artists"],
                exc,
            )

    playlist_note = " (created playlist)" if created_playlist else ""
    vibe_note = f" | Vibes: {verdict.vibe_tags}" if verdict.vibe_tags else ""
    vibe_added_note = f" (+{', '.join(added_vibes)})" if added_vibes else ""
    action = "Added" if added else "Already present (skipped duplicate)"
    logger.info(
        "[%s] %s - %s -> Genre: %s (%.2f) | Playlist: '%s'%s%s%s | %s | %s",
        source,
        track["name"],
        track["artists"],
        verdict.primary_genre,
        verdict.confidence,
        display_name,
        playlist_note,
        vibe_note,
        vibe_added_note,
        action,
        verdict.reason,
    )
    return added


def process_track(
    track: dict,
    db: StateDB,
    spotify: SpotifyClient,
    classifier: GenreClassifier,
    source: str,
    embedder: EmbeddingEngine | None = None,
    record_play_if_checked: bool = False,
    played_at: int | None = None,
) -> tuple[bool, bool]:
    """
    Classifies a track and routes it into its genre + vibe playlists if not yet checked.
    Optionally records a repeat play event when the track was already classified.

    Returns:
        (classified, added_to_genre_playlist)
    """
    if db.is_checked(track["id"]):
        if record_play_if_checked:
            db.record_play(track["id"], played_at=played_at, source=source, increment_count=True)
            logger.info(
                "[%s] Recorded repeat play: %s - %s",
                source,
                track["name"],
                track["artists"],
            )
        return False, False

    cached_tags = db.get_track_tags(track["id"])
    corrections = retrieve_few_shot_corrections(
        db,
        track,
        exclude_track_id=track["id"],
        k=8,
        tags=cached_tags,
    )
    verdict = classifier.classify(track, corrections=corrections, tags=cached_tags)
    added = _persist_classified_track(
        track=track,
        verdict=verdict,
        db=db,
        spotify=spotify,
        embedder=embedder,
        source=source,
        played_at=played_at or track.get("played_at"),
        record_listen_count=True,
    )
    return True, added


def sync_heavy_rotation(
    db: StateDB,
    spotify: SpotifyClient,
    playlist_name: str = HEAVY_ROTATION_PLAYLIST,
    min_plays: int = HEAVY_ROTATION_MIN_PLAYS,
    window_days: int = HEAVY_ROTATION_WINDOW_DAYS,
    decay_days: int = HEAVY_ROTATION_DECAY_DAYS,
    min_tracks_to_create: int = HEAVY_ROTATION_MIN_TRACKS,
    now_ts: int | None = None,
) -> tuple[int, int]:
    """
    Promotes tracks with >= min_plays in the last window_days into On Loop · Rotation
    (only creating the playlist once >= min_tracks_to_create tracks qualify),
    and removes tracks not played in the last decay_days.
    """
    candidates = db.get_heavy_rotation_candidates(
        min_plays=min_plays,
        window_days=window_days,
        now_ts=now_ts,
    )
    active_ids = {c["id"] for c in candidates}

    existing_reg = db.get_registered_playlist(HEAVY_ROTATION_KEY)
    existing_pl_id = (
        existing_reg["playlist_id"]
        if existing_reg
        else spotify.find_playlist_id(playlist_name)
    )
    existing_ids: set[str] = set()
    if existing_pl_id:
        existing_ids = set(spotify.get_playlist_track_ids(existing_pl_id))

    to_promote = [c for c in candidates if c["id"] not in existing_ids]
    promoted_count = 0
    if to_promote and (existing_pl_id or len(candidates) >= min_tracks_to_create):
        pl_id, _, resolved_name = resolve_or_create_playlist(
            db=db,
            spotify=spotify,
            internal_key=HEAVY_ROTATION_KEY,
        )
        uris = [c.get("uri") or f"spotify:track:{c['id']}" for c in to_promote]
        ids = [c["id"] for c in to_promote]
        spotify.add_tracks_to_playlist(pl_id, uris, ids)
        promoted_count = len(to_promote)
        existing_pl_id = pl_id
        for c in to_promote:
            logger.info(
                "[heavy-rotation] Promoted to '%s': %s - %s (%d plays in %dd)",
                resolved_name,
                c["name"],
                c["artists"],
                c["window_plays"],
                window_days,
            )
    elif to_promote and not existing_pl_id:
        logger.info(
            "[heavy-rotation] Waiting for %d/%d qualifying tracks before creating '%s'.",
            len(candidates),
            min_tracks_to_create,
            playlist_name,
        )

    removed_count = 0
    if existing_pl_id and existing_ids:
        non_active_existing = existing_ids - active_ids
        stale_ids = db.get_stale_heavy_rotation_track_ids(
            non_active_existing,
            decay_days=decay_days,
            now_ts=now_ts,
        )
        if stale_ids:
            stale_uris = [f"spotify:track:{tid}" for tid in stale_ids]
            spotify.remove_tracks_from_playlist(existing_pl_id, stale_uris, stale_ids)
            removed_count = len(stale_ids)
            logger.info(
                "[heavy-rotation] Removed %d stale track(s) idle for >%d days.",
                removed_count,
                decay_days,
            )

    logger.info(
        "[heavy-rotation] Sync complete: %d promoted, %d removed (%d active candidates).",
        promoted_count,
        removed_count,
        len(active_ids),
    )
    return promoted_count, removed_count


def catch_up_history(
    db: StateDB,
    spotify: SpotifyClient,
    classifier: GenreClassifier,
    embedder: EmbeddingEngine | None = None,
    source: str = "catch-up",
) -> None:
    """Processes recently played tracks since the last stored cursor."""
    raw_cursor = db.get_meta(HISTORY_CURSOR_KEY)
    last_cursor = int(raw_cursor) if raw_cursor and raw_cursor.isdigit() else None

    tracks, newest_cursor = spotify.get_recently_played(after_ms=last_cursor, limit=50)
    if not tracks:
        logger.info("[%s] No new recently played tracks.", source)
        return

    classified_count = 0
    added_count = 0
    repeat_count = 0
    had_error = False

    # Spotify returns recently played newest-first; process oldest-first chronologically.
    for track in reversed(tracks):
        try:
            # Record repeat plays only on incremental cursor-based sweeps (avoid double-counting
            # on first-ever run if the user re-runs startup without a cursor).
            record_repeat = last_cursor is not None
            classified, added = process_track(
                track=track,
                db=db,
                spotify=spotify,
                classifier=classifier,
                embedder=embedder,
                source=source,
                record_play_if_checked=record_repeat,
                played_at=track.get("played_at"),
            )
            if classified:
                classified_count += 1
            elif record_repeat:
                repeat_count += 1
            if added:
                added_count += 1
        except (genai_errors.APIError, requests.RequestException, ValueError) as exc:
            had_error = True
            logger.error(
                "[%s] Failed to process '%s - %s': %s (will retry later)",
                source,
                track["name"],
                track["artists"],
                exc,
            )
        except Exception:
            had_error = True
            logger.exception(
                "[%s] Unexpected error processing '%s - %s' (will retry later)",
                source,
                track["name"],
                track["artists"],
            )

    if newest_cursor and not had_error:
        db.set_meta(HISTORY_CURSOR_KEY, str(newest_cursor))

    logger.info(
        "[%s] Summary: %d classified, %d added, %d repeat plays recorded.",
        source,
        classified_count,
        added_count,
        repeat_count,
    )


def _sleep_until_reset(reset_at: int, chunk_seconds: int = 60) -> None:
    """Sleeps silently in responsive chunks until the Spotify cooldown expires."""
    while True:
        remaining = int(reset_at) - int(time.time())
        if remaining <= 0:
            break
        time.sleep(min(remaining, chunk_seconds))


def sync_liked_songs(reset_cursor: bool = False) -> None:
    """Batch-syncs all Spotify Liked Songs (GET /me/tracks) with checkpointed offset resume."""
    db = StateDB(DB_PATH)
    spotify = SpotifyClient(db=db)
    classifier = GenreClassifier()
    embedder = _init_embedding_engine()

    try:
        if reset_cursor:
            db.set_meta(LIKED_SYNC_OFFSET_KEY, "0")
            logger.info("[liked-sync] Reset checkpoint offset to 0.")

        raw_offset = db.get_meta(LIKED_SYNC_OFFSET_KEY)
        start_offset = int(raw_offset) if raw_offset and raw_offset.isdigit() else 0

        spotify.load_playlists()
        corrections = db.get_recent_corrections(limit=15)
        logger.info("[liked-sync] Starting from offset %d (batch_size=%d).", start_offset, LIKED_BATCH_SIZE)

        total_classified = 0
        total_added = 0
        total_skipped = 0
        completed_cleanly = True

        for offset, tracks, total, next_offset in spotify.iter_saved_tracks(
            start_offset=start_offset,
            page_size=50,
        ):
            uncached = [t for t in tracks if not db.is_checked(t["id"])]
            skipped = len(tracks) - len(uncached)
            total_skipped += skipped

            logger.info(
                "[liked-sync] Page offset %d/%d: %d track(s) (%d new, %d already cached).",
                offset,
                total,
                len(tracks),
                len(uncached),
                skipped,
            )

            page_error = False
            if uncached:
                verdicts = classifier.classify_batch(
                    uncached,
                    corrections=corrections,
                    batch_size=LIKED_BATCH_SIZE,
                )
                for track in uncached:
                    verdict = verdicts.get(track["id"])
                    if not verdict:
                        page_error = True
                        completed_cleanly = False
                        logger.warning(
                            "[liked-sync] No verdict returned for '%s - %s'; will retry later.",
                            track["name"],
                            track["artists"],
                        )
                        continue
                    try:
                        added = _persist_classified_track(
                            track=track,
                            verdict=verdict,
                            db=db,
                            spotify=spotify,
                            embedder=embedder,
                            source="liked-sync",
                            played_at=track.get("added_at"),
                            record_listen_count=False,
                        )
                        total_classified += 1
                        if added:
                            total_added += 1
                    except Exception:
                        page_error = True
                        completed_cleanly = False
                        logger.exception(
                            "[liked-sync] Failed to persist/route '%s - %s'",
                            track["name"],
                            track["artists"],
                        )

            if not page_error:
                db.set_meta(LIKED_SYNC_OFFSET_KEY, str(next_offset))
            else:
                logger.warning(
                    "[liked-sync] Encountered error(s) on offset %d; keeping checkpoint so next run retries.",
                    offset,
                )

        if completed_cleanly:
            db.set_meta(LIKED_SYNC_OFFSET_KEY, "0")
            db.set_meta(LIKED_SYNC_COMPLETED_KEY, str(int(time.time())))

        logger.info(
            "[liked-sync] Done: %d classified, %d added to genre playlists, %d skipped (completed=%s).",
            total_classified,
            total_added,
            total_skipped,
            completed_cleanly,
        )
    except KeyboardInterrupt:
        logger.info("[liked-sync] Interrupted; progress checkpoint saved for resume.")
    finally:
        db.close()


def run_heavy_rotation_once() -> None:
    db = StateDB(DB_PATH)
    spotify = SpotifyClient(db=db)
    try:
        sync_heavy_rotation(db, spotify)
    except SpotifyQuotaError as exc:
        logger.warning("[heavy-rotation] %s", exc)
    finally:
        db.close()


def run_agent() -> None:
    db = StateDB(DB_PATH)
    spotify = SpotifyClient(db=db)
    classifier = GenreClassifier()
    embedder = _init_embedding_engine()

    try:
        playlists = spotify.load_playlists()
        auto_count = sum(1 for name in playlists if name.startswith(("Auto: ", "Vibe: ")))
        logger.info(
            "Loaded %d playlists into cache (%d 'Auto:'/'Vibe:' playlists).",
            len(playlists),
            auto_count,
        )
        logger.info(
            "Starting live monitor (model=%s, skip_protection=%ds, min_tracks_to_spawn=%d).",
            classifier.model,
            MIN_LISTEN_SECONDS,
            MIN_TRACKS_TO_SPAWN,
        )

        # Startup catch-up from recently played history
        try:
            catch_up_history(db, spotify, classifier, embedder=embedder, source="startup")
        except SpotifyQuotaError as exc:
            logger.warning("[startup] Spotify quota cooldown active — %s", exc)
            _sleep_until_reset(exc.reset_at)
        except (genai_errors.APIError, requests.RequestException) as exc:
            logger.error("[startup] History catch-up failed: %s", exc)
        except Exception:
            logger.exception("[startup] Unexpected error during history catch-up")

        # Initial Heavy Rotation sync on startup
        try:
            sync_heavy_rotation(db, spotify)
        except Exception:
            logger.exception("[startup] Heavy Rotation sync failed")

        last_history_sweep = time.monotonic()
        last_heavy_rotation_sweep = time.monotonic()
        last_status_key: str | None = None
        last_recorded_live_track_id: str | None = None
        consecutive_errors = 0
        feedback_detector = FeedbackDetector()

        while True:
            sleep_seconds = POLL_IDLE_SECONDS
            try:
                now_mono = time.monotonic()
                if now_mono - last_history_sweep >= HISTORY_SWEEP_SECONDS:
                    catch_up_history(db, spotify, classifier, embedder=embedder, source="sweep")
                    last_history_sweep = now_mono

                if now_mono - last_heavy_rotation_sweep >= HEAVY_ROTATION_SWEEP_SECONDS:
                    sync_heavy_rotation(db, spotify)
                    last_heavy_rotation_sweep = now_mono

                current = spotify.get_currently_playing()
                save_now_playing_snapshot(current)
                for fb_ev in feedback_detector.observe(current):
                    db.record_feedback_event(
                        track_id=fb_ev["track_id"],
                        event_type=fb_ev["event_type"],
                        progress_ms=fb_ev["progress_ms"],
                        duration_ms=fb_ev["duration_ms"],
                        confidence=fb_ev["confidence"],
                        source=fb_ev["source"],
                        created_at=fb_ev["created_at"],
                    )

                if not current:
                    if last_status_key != "idle":
                        logger.info(
                            "[live] Nothing playing (idle/podcast/ad). Polling every %ds.",
                            POLL_IDLE_SECONDS,
                        )
                        last_status_key = "idle"
                    last_recorded_live_track_id = None
                    sleep_seconds = POLL_IDLE_SECONDS
                else:
                    track_id = current["id"]
                    is_playing = current["is_playing"]
                    progress_ms = current["progress_ms"]
                    threshold_ms = required_listen_ms(current)

                    # Reset session guard when user restarts/loops the same song.
                    if track_id == last_recorded_live_track_id and progress_ms < threshold_ms:
                        last_recorded_live_track_id = None

                    if progress_ms < threshold_ms:
                        remaining_s = max(1, (threshold_ms - progress_ms) // 1000)
                        if is_playing:
                            status_key = f"waiting:{track_id}"
                            if last_status_key != status_key:
                                logger.info(
                                    "[live] Waiting for %ds skip protection: %s - %s (%ds/%ds)",
                                    threshold_ms // 1000,
                                    current["name"],
                                    current["artists"],
                                    progress_ms // 1000,
                                    threshold_ms // 1000,
                                )
                                last_status_key = status_key
                            sleep_seconds = max(3, min(remaining_s + 1, POLL_PLAYING_SECONDS))
                        else:
                            status_key = f"paused:{track_id}"
                            if last_status_key != status_key:
                                logger.info(
                                    "[live] Paused before skip threshold: %s - %s (%ds/%ds)",
                                    current["name"],
                                    current["artists"],
                                    progress_ms // 1000,
                                    threshold_ms // 1000,
                                )
                                last_status_key = status_key
                            sleep_seconds = POLL_PAUSED_SECONDS
                    elif track_id != last_recorded_live_track_id:
                        process_track(
                            track=current,
                            db=db,
                            spotify=spotify,
                            classifier=classifier,
                            embedder=embedder,
                            source="live",
                            record_play_if_checked=True,
                        )
                        last_recorded_live_track_id = track_id
                        last_status_key = f"checked:{track_id}:{'playing' if is_playing else 'paused'}"
                        sleep_seconds = POLL_PLAYING_SECONDS if is_playing else POLL_PAUSED_SECONDS
                    else:
                        state = "playing" if is_playing else "paused"
                        status_key = f"checked:{track_id}:{state}"
                        if last_status_key != status_key:
                            logger.debug(
                                "[live] Already recorded this session (%s): %s - %s",
                                state,
                                current["name"],
                                current["artists"],
                            )
                            last_status_key = status_key
                        sleep_seconds = POLL_PLAYING_SECONDS if is_playing else POLL_PAUSED_SECONDS

                consecutive_errors = 0

            except SpotifyQuotaError as exc:
                consecutive_errors = 0
                logger.warning("Spotify quota cooldown active — sleeping cleanly until reset. %s", exc)
                _sleep_until_reset(exc.reset_at)
                sleep_seconds = 0
            except genai_errors.APIError as exc:
                consecutive_errors += 1
                backoff = min(ERROR_BACKOFF_SECONDS * consecutive_errors, MAX_ERROR_BACKOFF_SECONDS)
                if exc.code == 429:
                    backoff = max(backoff, 60)
                logger.warning("Gemini API error (%s): %s. Retrying in %ds.", exc.code, exc.message, backoff)
                sleep_seconds = backoff
            except requests.HTTPError as exc:
                consecutive_errors += 1
                status = exc.response.status_code if exc.response is not None else "unknown"
                backoff = min(ERROR_BACKOFF_SECONDS * consecutive_errors, MAX_ERROR_BACKOFF_SECONDS)
                logger.warning("Spotify HTTP error (%s): %s. Retrying in %ds.", status, exc, backoff)
                sleep_seconds = backoff
            except requests.RequestException as exc:
                consecutive_errors += 1
                backoff = min(ERROR_BACKOFF_SECONDS * consecutive_errors, MAX_ERROR_BACKOFF_SECONDS)
                logger.warning("Network error: %s. Retrying in %ds.", exc, backoff)
                sleep_seconds = backoff
            except ValueError as exc:
                consecutive_errors += 1
                backoff = min(ERROR_BACKOFF_SECONDS * consecutive_errors, MAX_ERROR_BACKOFF_SECONDS)
                logger.warning("Unexpected response payload: %s. Retrying in %ds.", exc, backoff)
                sleep_seconds = backoff
            except Exception:
                consecutive_errors += 1
                backoff = min(ERROR_BACKOFF_SECONDS * consecutive_errors, MAX_ERROR_BACKOFF_SECONDS)
                logger.exception("Unexpected error in polling loop. Retrying in %ds.", backoff)
                sleep_seconds = backoff

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    except KeyboardInterrupt:
        logger.info("Shutting down Spotify genre agent...")
    finally:
        db.close()


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Spotify Multi-Genre & Vibe Agent v2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sync-liked",
        action="store_true",
        help="Batch-classify and route all Spotify Liked Songs (resumes from checkpoint).",
    )
    mode.add_argument(
        "--sync-heavy-rotation",
        action="store_true",
        help="Run a single Heavy Rotation promotion/decay sync and exit.",
    )
    parser.add_argument(
        "--reset-liked-cursor",
        action="store_true",
        help="Used with --sync-liked to restart pagination from offset 0.",
    )
    args = parser.parse_args()

    if args.sync_liked:
        sync_liked_songs(reset_cursor=args.reset_liked_cursor)
    elif args.sync_heavy_rotation:
        run_heavy_rotation_once()
    else:
        run_agent()


if __name__ == "__main__":
    main()
