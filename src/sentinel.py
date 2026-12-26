from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

from src.db import StateDB
from src.logger import get_logger
from src.organizer import normalize_track_signature
from src.spotify import SpotifyClient

logger = get_logger(__name__)

DEFAULT_EXPORTS_DIR = Path("exports")


def _latest_playlist_snapshot(db: StateDB, playlist_id: str) -> dict | None:
    row = db.conn.execute(
        """
        SELECT id, playlist_id, name, owner_id, is_followed, snapshot_id, track_count, taken_at
        FROM playlist_snapshots
        WHERE playlist_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (playlist_id,),
    ).fetchone()
    if not row:
        return None
    return {
        "id": int(row[0]),
        "playlist_id": row[1],
        "name": row[2] or "",
        "owner_id": row[3] or "",
        "is_followed": bool(row[4]),
        "snapshot_id": row[5] or "",
        "track_count": int(row[6] or 0),
        "taken_at": int(row[7] or 0),
    }


def _load_snapshot_items(db: StateDB, snapshot_id_ref: int) -> list[dict]:
    rows = db.conn.execute(
        """
        SELECT position, track_id, track_uri, title, artists, album, isrc, is_playable, is_local
        FROM playlist_snapshot_items
        WHERE snapshot_id_ref = ?
        ORDER BY position ASC
        """,
        (snapshot_id_ref,),
    ).fetchall()
    return [
        {
            "position": int(r[0]),
            "id": r[1] or "",
            "uri": r[2] or "",
            "name": r[3] or "",
            "artists": r[4] or "",
            "album": r[5] or "",
            "isrc": r[6] or "",
            "is_playable": bool(r[7]),
            "is_local": bool(r[8]),
        }
        for r in rows
    ]


def compute_playlist_diff(prev_items: list[dict], curr_items: list[dict]) -> list[dict]:
    """
    Computes lossless track diff events between two playlist snapshots.
    Matches removed vs. added by ISRC first, then normalized (title, primary_artist)
    to detect silent remaster/clean-version swaps (`replaced_or_swapped`).
    """
    prev_by_id: dict[str, dict] = {}
    for it in prev_items:
        key = it.get("id") or it.get("uri") or f"{it.get('name')}:{it.get('artists')}"
        prev_by_id.setdefault(key, it)

    curr_by_id: dict[str, dict] = {}
    for it in curr_items:
        key = it.get("id") or it.get("uri") or f"{it.get('name')}:{it.get('artists')}"
        curr_by_id.setdefault(key, it)

    events: list[dict] = []

    # Check playability regressions on persisting tracks
    for key in set(prev_by_id.keys()) & set(curr_by_id.keys()):
        p = prev_by_id[key]
        c = curr_by_id[key]
        if p.get("is_playable", True) and not c.get("is_playable", True):
            events.append({
                "diff_type": "became_unplayable",
                "old_track_id": p.get("id", ""),
                "new_track_id": c.get("id", ""),
                "title": c.get("name", ""),
                "artists": c.get("artists", ""),
                "album": c.get("album", ""),
                "isrc": c.get("isrc", "") or p.get("isrc", ""),
            })

    removed = [prev_by_id[k] for k in prev_by_id if k not in curr_by_id]
    added = [curr_by_id[k] for k in curr_by_id if k not in prev_by_id]

    matched_rem: set[int] = set()
    matched_add: set[int] = set()

    # Pass 1: Match swaps by ISRC
    add_by_isrc: dict[str, list[int]] = {}
    for j, a in enumerate(added):
        isrc = (a.get("isrc") or "").strip().upper()
        if isrc:
            add_by_isrc.setdefault(isrc, []).append(j)

    for i, r in enumerate(removed):
        isrc = (r.get("isrc") or "").strip().upper()
        if not isrc:
            continue
        candidates = [j for j in add_by_isrc.get(isrc, []) if j not in matched_add]
        if candidates:
            j = candidates[0]
            a = added[j]
            matched_rem.add(i)
            matched_add.add(j)
            events.append({
                "diff_type": "replaced_or_swapped",
                "old_track_id": r.get("id", ""),
                "new_track_id": a.get("id", ""),
                "title": a.get("name", "") or r.get("name", ""),
                "artists": a.get("artists", "") or r.get("artists", ""),
                "album": a.get("album", "") or r.get("album", ""),
                "isrc": isrc,
            })

    # Pass 2: Match swaps by normalized (title, primary_artist)
    add_by_sig: dict[tuple[str, str], list[int]] = {}
    for j, a in enumerate(added):
        if j in matched_add:
            continue
        sig = normalize_track_signature(a.get("name", ""), a.get("artists", ""))
        if sig[0] and sig[1]:
            add_by_sig.setdefault(sig, []).append(j)

    for i, r in enumerate(removed):
        if i in matched_rem:
            continue
        sig = normalize_track_signature(r.get("name", ""), r.get("artists", ""))
        candidates = [j for j in add_by_sig.get(sig, []) if j not in matched_add]
        if candidates:
            j = candidates[0]
            a = added[j]
            matched_rem.add(i)
            matched_add.add(j)
            events.append({
                "diff_type": "replaced_or_swapped",
                "old_track_id": r.get("id", ""),
                "new_track_id": a.get("id", ""),
                "title": a.get("name", "") or r.get("name", ""),
                "artists": a.get("artists", "") or r.get("artists", ""),
                "album": a.get("album", "") or r.get("album", ""),
                "isrc": a.get("isrc", "") or r.get("isrc", ""),
            })

    for i, r in enumerate(removed):
        if i not in matched_rem:
            events.append({
                "diff_type": "removed",
                "old_track_id": r.get("id", ""),
                "new_track_id": "",
                "title": r.get("name", ""),
                "artists": r.get("artists", ""),
                "album": r.get("album", ""),
                "isrc": r.get("isrc", ""),
            })

    for j, a in enumerate(added):
        if j not in matched_add:
            events.append({
                "diff_type": "added",
                "old_track_id": "",
                "new_track_id": a.get("id", ""),
                "title": a.get("name", ""),
                "artists": a.get("artists", ""),
                "album": a.get("album", ""),
                "isrc": a.get("isrc", ""),
            })

    return events


def format_diff_alert(playlist_name: str, events: list[dict]) -> str | None:
    if not events:
        return None
    counts: dict[str, int] = {}
    for ev in events:
        t = ev["diff_type"]
        counts[t] = counts.get(t, 0) + 1
    parts: list[str] = []
    if counts.get("removed"):
        parts.append(f"-{counts['removed']} removed")
    if counts.get("became_unplayable"):
        parts.append(f"{counts['became_unplayable']} unplayable")
    if counts.get("replaced_or_swapped"):
        parts.append(f"+{counts['replaced_or_swapped']} swapped")
    if counts.get("added"):
        parts.append(f"+{counts['added']} added")
    return f"{playlist_name}: {', '.join(parts)}"


def run_sentinel_snapshot(
    db: StateDB,
    spotify: SpotifyClient,
    force: bool = False,
    dry_run: bool = False,
    now_ts: int | None = None,
) -> dict:
    """
    Takes read-only snapshots of all owned + followed playlists (zero mutations on Spotify).
    Skips fetching items whenever a playlist's snapshot_id matches the latest SQLite row.
    """
    now = int(now_ts if now_ts is not None else time.time())
    current_user_id = spotify.get_current_user_id()
    playlists = spotify.get_all_playlists_detailed()

    fetched = 0
    cache_hits = 0
    all_events: list[dict] = []
    alerts: list[str] = []
    snapshot_rows: list[dict] = []

    for pl in playlists:
        pl_id = pl["id"]
        pl_name = pl["name"]
        owner_id = (pl.get("owner_id") or "").strip()
        is_followed = bool(current_user_id and owner_id != current_user_id)
        snap_id = pl.get("snapshot_id") or ""

        prev_snap = _latest_playlist_snapshot(db, pl_id)
        if not force and prev_snap and snap_id and prev_snap["snapshot_id"] == snap_id:
            cache_hits += 1
            snapshot_rows.append({"playlist_id": pl_id, "name": pl_name, "status": "unchanged_cached", "track_count": prev_snap["track_count"]})
            continue

        if dry_run:
            snapshot_rows.append({"playlist_id": pl_id, "name": pl_name, "status": "would_fetch", "track_count": pl.get("track_count", 0)})
            continue

        curr_items = spotify.get_playlist_items_for_sentinel(pl_id)
        fetched += 1
        prev_items = _load_snapshot_items(db, prev_snap["id"]) if prev_snap else []

        with db.conn:
            cur = db.conn.execute(
                """
                INSERT INTO playlist_snapshots (
                    playlist_id, name, owner_id, is_followed, snapshot_id, track_count, taken_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (pl_id, pl_name, owner_id, int(is_followed), snap_id, len(curr_items), now),
            )
            new_snap_ref = int(cur.lastrowid)
            db.conn.executemany(
                """
                INSERT INTO playlist_snapshot_items (
                    snapshot_id_ref, position, track_id, track_uri, title, artists, album, isrc, is_playable, is_local
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        new_snap_ref,
                        idx,
                        it.get("id", ""),
                        it.get("uri", ""),
                        it.get("name", ""),
                        it.get("artists", ""),
                        it.get("album", ""),
                        it.get("isrc", ""),
                        int(bool(it.get("is_playable", True))),
                        int(bool(it.get("is_local", False))),
                    )
                    for idx, it in enumerate(curr_items)
                ],
            )

        events = compute_playlist_diff(prev_items, curr_items) if prev_snap else []
        if events:
            with db.conn:
                for ev in events:
                    db.conn.execute(
                        """
                        INSERT INTO playlist_diff_events (
                            playlist_id, playlist_name, diff_type, old_track_id, new_track_id,
                            title, artists, isrc, detected_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pl_id,
                            pl_name,
                            ev["diff_type"],
                            ev["old_track_id"],
                            ev["new_track_id"],
                            ev["title"],
                            ev["artists"],
                            ev["isrc"],
                            now,
                        ),
                    )
                    if ev["diff_type"] in ("removed", "became_unplayable"):
                        db.conn.execute(
                            """
                            INSERT INTO graveyard_ledger (
                                playlist_id, playlist_name, track_id, title, artists, album, isrc,
                                reason, last_seen_at, resolved
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                            """,
                            (
                                pl_id,
                                pl_name,
                                ev["old_track_id"],
                                ev["title"],
                                ev["artists"],
                                ev.get("album", ""),
                                ev["isrc"],
                                ev["diff_type"],
                                now,
                            ),
                        )
            alert = format_diff_alert(pl_name, events)
            if alert:
                alerts.append(alert)
            all_events.extend([{**ev, "playlist_id": pl_id, "playlist_name": pl_name} for ev in events])

        snapshot_rows.append({"playlist_id": pl_id, "name": pl_name, "status": "snapshotted", "track_count": len(curr_items)})

    return {
        "dry_run": dry_run,
        "playlists_total": len(playlists),
        "fetched": fetched,
        "cache_hits": cache_hits,
        "diff_events": all_events,
        "alerts": alerts,
        "snapshots": snapshot_rows,
    }


def list_graveyard(db: StateDB, query: str = "", include_resolved: bool = False) -> list[dict]:
    where = [] if include_resolved else ["resolved = 0"]
    params: list[object] = []
    if query.strip():
        q = f"%{query.strip().lower()}%"
        where.append("(LOWER(title) LIKE ? OR LOWER(artists) LIKE ? OR LOWER(playlist_name) LIKE ? OR LOWER(isrc) LIKE ?)")
        params.extend([q, q, q, q])
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    rows = db.conn.execute(
        f"""
        SELECT id, playlist_id, playlist_name, track_id, title, artists, album, isrc, reason, last_seen_at, resolved
        FROM graveyard_ledger{clause}
        ORDER BY last_seen_at DESC, id DESC
        """,
        params,
    ).fetchall()
    return [
        {
            "id": int(r[0]),
            "playlist_id": r[1] or "",
            "playlist_name": r[2] or "",
            "track_id": r[3] or "",
            "title": r[4] or "",
            "artists": r[5] or "",
            "album": r[6] or "",
            "isrc": r[7] or "",
            "reason": r[8] or "",
            "last_seen_at": int(r[9] or 0),
            "resolved": bool(r[10]),
        }
        for r in rows
    ]


def list_recent_diffs(db: StateDB, limit: int = 100) -> list[dict]:
    rows = db.conn.execute(
        """
        SELECT id, playlist_id, playlist_name, diff_type, old_track_id, new_track_id, title, artists, isrc, detected_at
        FROM playlist_diff_events
        ORDER BY detected_at DESC, id DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    return [
        {
            "id": int(r[0]),
            "playlist_id": r[1] or "",
            "playlist_name": r[2] or "",
            "diff_type": r[3] or "",
            "old_track_id": r[4] or "",
            "new_track_id": r[5] or "",
            "title": r[6] or "",
            "artists": r[7] or "",
            "isrc": r[8] or "",
            "detected_at": int(r[9] or 0),
        }
        for r in rows
    ]


def export_library_snapshots(
    db: StateDB,
    formats: tuple[str, ...] = ("json", "csv", "m3u"),
    output_dir: Path = DEFAULT_EXPORTS_DIR,
) -> list[Path]:
    """Exports latest stored playlist snapshots locally to JSON, CSV, and M3U (zero Spotify quota)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    latest_snaps = db.conn.execute(
        """
        SELECT ps.id, ps.playlist_id, ps.name, ps.owner_id, ps.is_followed, ps.snapshot_id, ps.track_count, ps.taken_at
        FROM playlist_snapshots ps
        INNER JOIN (
            SELECT playlist_id, MAX(id) AS max_id
            FROM playlist_snapshots
            GROUP BY playlist_id
        ) latest ON ps.id = latest.max_id
        ORDER BY ps.name ASC
        """
    ).fetchall()

    bundle: list[dict] = []
    for r in latest_snaps:
        items = _load_snapshot_items(db, int(r[0]))
        bundle.append({
            "playlist_id": r[1],
            "name": r[2],
            "owner_id": r[3],
            "is_followed": bool(r[4]),
            "snapshot_id": r[5],
            "track_count": int(r[6]),
            "taken_at": int(r[7]),
            "items": items,
        })

    written: list[Path] = []
    norm_fmts = {f.strip().lower() for f in formats}

    if "json" in norm_fmts:
        jp = output_dir / f"sentinel_library_{stamp}.json"
        jp.write_text(json.dumps({"exported_at": int(time.time()), "playlists": bundle}, indent=2), encoding="utf-8")
        written.append(jp)

    if "csv" in norm_fmts:
        cp = output_dir / f"sentinel_library_{stamp}.csv"
        with cp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["playlist_name", "playlist_id", "is_followed", "position", "track_id", "title", "artists", "album", "isrc", "is_playable"])
            for pl in bundle:
                for it in pl["items"]:
                    writer.writerow([
                        pl["name"], pl["playlist_id"], pl["is_followed"], it["position"],
                        it["id"], it["name"], it["artists"], it["album"], it["isrc"], it["is_playable"],
                    ])
        written.append(cp)

    if "m3u" in norm_fmts:
        mp = output_dir / f"sentinel_library_{stamp}.m3u"
        lines = ["#EXTM3U"]
        for pl in bundle:
            lines.append(f"#PLAYLIST:{pl['name']}")
            for it in pl["items"]:
                lines.append(f"#EXTINF:-1,{it['artists']} - {it['name']}")
                lines.append(it["uri"] or f"spotify:track:{it['id']}")
        mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(mp)

    return written
