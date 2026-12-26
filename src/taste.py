from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
from dotenv import load_dotenv

from src.classifier import map_legacy_genre
from src.db import SECONDS_PER_DAY, StateDB
from src.logger import get_logger, setup_logging
from src.embeddings import (
    DEFAULT_EMBEDDING_DIMS,
    DEFAULT_EMBEDDING_MODEL,
    load_matching_embeddings,
    normalize_vector,
)

load_dotenv()

logger = get_logger(__name__)

DEFAULT_TASTE_HALF_LIFE_DAYS = float(os.getenv("TASTE_HALF_LIFE_DAYS", "18"))
REPLAY_WINDOW_SECONDS = 2 * 3600  # 2 hours
EVENT_WEIGHTS: dict[str, float] = {
    "replay": 2.0,
    "completed": 1.2,
    "partial_listen": 0.5,
    "early_skip": -0.35,
}


@dataclass
class PollSnapshot:
    track_id: str
    progress_ms: int
    duration_ms: int
    is_playing: bool
    polled_at: int


class FeedbackDetector:
    """
    Conservative polling-diff listener feedback detector accounting for ~30s polling
    granularity so pauses, idle gaps, app closes, or network timeouts are NOT flagged as skips.
    """

    def __init__(
        self,
        max_poll_gap_seconds: int = 120,
        early_skip_ms: int = 30_000,
        early_skip_ratio: float = 0.25,
        completed_ratio: float = 0.80,
        replay_window_seconds: int = REPLAY_WINDOW_SECONDS,
    ):
        self.max_poll_gap_seconds = max_poll_gap_seconds
        self.early_skip_ms = early_skip_ms
        self.early_skip_ratio = early_skip_ratio
        self.completed_ratio = completed_ratio
        self.replay_window_seconds = replay_window_seconds
        self.prev: PollSnapshot | None = None
        self.last_seen_start: dict[str, int] = {}
        self.last_completed_tid: str | None = None

    def observe(self, current: dict | None, now_ts: int | None = None) -> list[dict]:
        """
        Inspects the latest Spotify currently-playing payload (or None if idle) and returns
        zero or more feedback events to persist in `track_feedback_events`.
        """
        ts = int(now_ts if now_ts is not None else time.time())
        if not current or not current.get("id"):
            # App closed/idle: conservatively reset prev without inventing a skip.
            self.prev = None
            return []

        snap = PollSnapshot(
            track_id=str(current["id"]),
            progress_ms=max(0, int(current.get("progress_ms") or 0)),
            duration_ms=max(0, int(current.get("duration_ms") or 0)),
            is_playing=bool(current.get("is_playing", False)),
            polled_at=ts,
        )

        events: list[dict] = []
        prev = self.prev

        if prev is None:
            self.prev = snap
            self.last_seen_start.setdefault(snap.track_id, ts)
            return events

        gap_s = max(0, ts - prev.polled_at)

        # Case 1: Same track
        if snap.track_id == prev.track_id:
            if prev.duration_ms > 0 and snap.progress_ms < prev.progress_ms - 10_000:
                if snap.progress_ms < self.early_skip_ms:
                    events.append({
                        "track_id": snap.track_id,
                        "event_type": "replay",
                        "progress_ms": prev.progress_ms,
                        "duration_ms": prev.duration_ms,
                        "confidence": 0.90,
                        "source": "polling",
                        "created_at": ts,
                    })
                    self.last_seen_start[snap.track_id] = ts
            elif prev.duration_ms > 0 and snap.progress_ms / prev.duration_ms >= self.completed_ratio:
                if self.last_completed_tid != snap.track_id:
                    events.append({
                        "track_id": snap.track_id,
                        "event_type": "completed",
                        "progress_ms": snap.progress_ms,
                        "duration_ms": snap.duration_ms,
                        "confidence": 0.90,
                        "source": "polling",
                        "created_at": ts,
                    })
                    self.last_completed_tid = snap.track_id
            self.prev = snap
            return events

        # Case 2: Track A -> different Track B
        if prev.is_playing and gap_s <= self.max_poll_gap_seconds and prev.duration_ms > 0:
            # Conservative upper bound of how far Track A could have played before switching.
            observed_ratio = prev.progress_ms / prev.duration_ms
            estimated_end_ms = prev.progress_ms + max(0, gap_s * 1000 - snap.progress_ms)
            inferred_ratio = estimated_end_ms / prev.duration_ms

            if self.last_completed_tid == prev.track_id or observed_ratio >= self.completed_ratio:
                if self.last_completed_tid != prev.track_id:
                    events.append({
                        "track_id": prev.track_id,
                        "event_type": "completed",
                        "progress_ms": prev.progress_ms,
                        "duration_ms": prev.duration_ms,
                        "confidence": 0.85,
                        "source": "polling",
                        "created_at": ts,
                    })
            elif inferred_ratio >= self.completed_ratio:
                events.append({
                    "track_id": prev.track_id,
                    "event_type": "completed",
                    "progress_ms": min(prev.duration_ms, estimated_end_ms),
                    "duration_ms": prev.duration_ms,
                    "confidence": 0.65,
                    "source": "polling",
                    "created_at": ts,
                })
            elif estimated_end_ms < self.early_skip_ms or inferred_ratio < self.early_skip_ratio:
                events.append({
                    "track_id": prev.track_id,
                    "event_type": "early_skip",
                    "progress_ms": prev.progress_ms,
                    "duration_ms": prev.duration_ms,
                    "confidence": 0.65 if gap_s <= 45 else 0.45,
                    "source": "polling",
                    "created_at": ts,
                })
            else:
                events.append({
                    "track_id": prev.track_id,
                    "event_type": "partial_listen",
                    "progress_ms": prev.progress_ms,
                    "duration_ms": prev.duration_ms,
                    "confidence": 0.60,
                    "source": "polling",
                    "created_at": ts,
                })

        # Short-window replay detection for Track B
        prev_start = self.last_seen_start.get(snap.track_id)
        if prev_start is not None and (ts - prev_start) <= self.replay_window_seconds:
            events.append({
                "track_id": snap.track_id,
                "event_type": "replay",
                "progress_ms": snap.progress_ms,
                "duration_ms": snap.duration_ms,
                "confidence": 0.80,
                "source": "polling",
                "created_at": ts,
            })

        self.last_seen_start[snap.track_id] = ts
        self.last_completed_tid = None
        self.prev = snap
        return events


def backfill_feedback_from_play_events(
    db: StateDB,
    replay_window_seconds: int = REPLAY_WINDOW_SECONDS,
) -> int:
    """
    Conservatively converts existing live/catch-up play_events into feedback events
    (labeling short-window repeats as `replay` and others as soft `completed`).
    Never fabricates `early_skip` events.
    """
    existing_backfill = db.conn.execute(
        "SELECT COUNT(*) FROM track_feedback_events WHERE source = 'history_backfill'"
    ).fetchone()[0]
    if existing_backfill:
        logger.info("History feedback backfill already present (%d rows); skipping.", existing_backfill)
        return 0

    rows = db.conn.execute(
        """
        SELECT track_id, played_at
        FROM play_events
        WHERE source IN ('live', 'catch-up')
        ORDER BY played_at ASC
        """
    ).fetchall()

    last_seen: dict[str, int] = {}
    inserted = 0
    for track_id, played_at in rows:
        ts = int(played_at or 0)
        prev_ts = last_seen.get(track_id)
        event_type = "replay" if (prev_ts is not None and ts - prev_ts <= replay_window_seconds) else "completed"
        db.record_feedback_event(
            track_id=track_id,
            event_type=event_type,
            progress_ms=0,
            duration_ms=0,
            confidence=0.60,
            source="history_backfill",
            created_at=ts,
        )
        last_seen[track_id] = ts
        inserted += 1
    return inserted


def compute_ema_taste_vector(
    db: StateDB,
    model: str = DEFAULT_EMBEDDING_MODEL,
    dims: int = DEFAULT_EMBEDDING_DIMS,
    half_life_days: float = DEFAULT_TASTE_HALF_LIFE_DAYS,
    window_days: int | None = None,
    now_ts: int | None = None,
) -> np.ndarray | None:
    """
    Computes an exponentially weighted moving average (EMA) user-taste vector in NumPy
    from `track_embeddings` weighted by `track_feedback_events` (replay > completed > partial,
    mildly penalizing early_skip).
    """
    track_ids, matrix, _ = load_matching_embeddings(db, model=model, dims=dims)
    if not track_ids:
        return None
    vec_map = {tid: matrix[i] for i, tid in enumerate(track_ids)}

    now = int(now_ts if now_ts is not None else time.time())
    since_ts = (now - int(window_days) * SECONDS_PER_DAY) if window_days else None
    events = db.get_feedback_events(since_ts=since_ts)

    accum = np.zeros(dims, dtype=np.float64)
    total_abs = 0.0

    if events:
        for ev in events:
            vec = vec_map.get(ev["track_id"])
            if vec is None:
                continue
            base_w = EVENT_WEIGHTS.get(ev["event_type"], 0.0)
            conf = max(0.1, min(1.0, float(ev["confidence"] or 0.7)))
            age_days = max(0.0, (now - int(ev["created_at"])) / SECONDS_PER_DAY)
            decay = math.exp(-math.log(2.0) * (age_days / max(1.0, half_life_days)))
            w = base_w * conf * decay
            accum += vec.astype(np.float64) * w
            total_abs += abs(w)
    else:
        # Graceful fallback to checked_tracks recency before feedback events accumulate
        for tr in db.get_all_tracks():
            vec = vec_map.get(tr["id"])
            if vec is None:
                continue
            ts = int(tr.get("last_played_at") or tr.get("checked_at") or now)
            if since_ts is not None and ts < since_ts:
                continue
            age_days = max(0.0, (now - ts) / SECONDS_PER_DAY)
            decay = math.exp(-math.log(2.0) * (age_days / max(1.0, half_life_days)))
            accum += vec.astype(np.float64) * decay
            total_abs += decay

    if total_abs == 0.0 or float(np.linalg.norm(accum)) == 0.0:
        return None
    return normalize_vector(accum.astype(np.float32))


def compute_taste_drift(
    db: StateDB,
    model: str = DEFAULT_EMBEDDING_MODEL,
    dims: int = DEFAULT_EMBEDDING_DIMS,
    recent_days: int = 14,
    baseline_days: int = 90,
    half_life_days: float = DEFAULT_TASTE_HALF_LIFE_DAYS,
    now_ts: int | None = None,
) -> dict:
    """
    Compares the recent taste centroid against the 90-day baseline centroid and identifies
    shifting genres and Last.fm micro-tags to summarize the listener's Current Listening Era.
    """
    now = int(now_ts if now_ts is not None else time.time())
    recent_vec = compute_ema_taste_vector(db, model=model, dims=dims, half_life_days=half_life_days, window_days=recent_days, now_ts=now)
    baseline_vec = compute_ema_taste_vector(db, model=model, dims=dims, half_life_days=max(half_life_days, 45.0), window_days=baseline_days, now_ts=now)

    drift_score: float | None = None
    cosine_sim: float | None = None
    if recent_vec is not None and baseline_vec is not None:
        cosine_sim = round(float(np.dot(recent_vec, baseline_vec)), 4)
        drift_score = round(max(0.0, 1.0 - cosine_sim), 4)

    recent_cutoff = now - recent_days * SECONDS_PER_DAY
    baseline_cutoff = now - baseline_days * SECONDS_PER_DAY

    tracks_by_id = {t["id"]: t for t in db.get_all_tracks()}
    tags_map = db.get_all_track_tags_map()
    events = db.get_feedback_events(since_ts=baseline_cutoff)

    recent_genres: Counter[str] = Counter()
    baseline_genres: Counter[str] = Counter()
    recent_tags: Counter[str] = Counter()
    baseline_tags: Counter[str] = Counter()
    skip_count = 0
    total_events = 0

    for ev in events:
        if ev["event_type"] == "early_skip":
            if ev["created_at"] >= recent_cutoff:
                skip_count += 1
            continue
        tr = tracks_by_id.get(ev["track_id"])
        if not tr:
            continue
        genre = map_legacy_genre(tr.get("genre"))
        baseline_genres[genre] += 1
        for tg in tags_map.get(ev["track_id"], [])[:5]:
            baseline_tags[tg["tag"]] += 1
        if ev["created_at"] >= recent_cutoff:
            total_events += 1
            recent_genres[genre] += 1
            for tg in tags_map.get(ev["track_id"], [])[:5]:
                recent_tags[tg["tag"]] += 1

    def _share_deltas(recent_c: Counter[str], base_c: Counter[str], top_n: int = 5) -> list[dict]:
        r_tot = max(1, sum(recent_c.values()))
        b_tot = max(1, sum(base_c.values()))
        keys = set(recent_c.keys()) | set(base_c.keys())
        deltas = []
        for k in keys:
            r_share = recent_c.get(k, 0) / r_tot
            b_share = base_c.get(k, 0) / b_tot
            deltas.append({"name": k, "recent_share": round(r_share, 3), "baseline_share": round(b_share, 3), "delta": round(r_share - b_share, 3)})
        deltas.sort(key=lambda d: (-abs(d["delta"]), -d["recent_share"]))
        return deltas[:top_n]

    genre_shifts = _share_deltas(recent_genres, baseline_genres, top_n=6)
    tag_shifts = _share_deltas(recent_tags, baseline_tags, top_n=8)
    top_genres = [g for g, _ in recent_genres.most_common(3)] or [g for g, _ in baseline_genres.most_common(3)]
    top_tags = [t for t, _ in recent_tags.most_common(3)] or [t for t, _ in baseline_tags.most_common(3)]

    if top_genres:
        era_label = " × ".join(top_genres[:2])
        if top_tags:
            era_label += f" ({', '.join(top_tags[:2])})"
    else:
        era_label = "Warming up (collect more listening events)"

    return {
        "recent_days": recent_days,
        "baseline_days": baseline_days,
        "era_label": era_label,
        "cosine_similarity": cosine_sim,
        "drift_score": drift_score,
        "shifting_genres": genre_shifts,
        "shifting_tags": tag_shifts,
        "recent_feedback_events": total_events,
        "recent_early_skips": skip_count,
    }


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Backfill implicit feedback & inspect taste drift.")
    parser.add_argument("--backfill", action="store_true", help="Conservatively backfill play_events into track_feedback_events.")
    parser.add_argument("--days", type=int, default=14, help="Recent window days (default: 14).")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    try:
        if args.backfill:
            count = backfill_feedback_from_play_events(db)
            print(f"Backfilled {count} conservative feedback event(s) from play_events.")
        summary = compute_taste_drift(db, recent_days=args.days)
        print(f"\n=== Current Listening Era ({args.days}d vs {summary['baseline_days']}d) ===")
        print(f"Era        : {summary['era_label']}")
        print(f"Drift      : {summary['drift_score'] if summary['drift_score'] is not None else '— (need embeddings)'}")
        print(f"Events     : {summary['recent_feedback_events']} positive | {summary['recent_early_skips']} early skip(s)")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
