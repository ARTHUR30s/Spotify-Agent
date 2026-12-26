from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.db import SECONDS_PER_DAY, StateDB
from src.logger import get_logger

logger = get_logger(__name__)

DEFAULT_HISTORY_DIR = Path("data/extended_history")
DEFAULT_REPORT_PATH = Path("exports/archaeology_report.md")


def _parse_ts_epoch(ts_str: str) -> int:
    if not ts_str:
        return 0
    try:
        norm = ts_str.replace("Z", "+00:00")
        return int(datetime.fromisoformat(norm).timestamp())
    except ValueError:
        try:
            return int(datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
        except ValueError:
            return 0


def _extract_track_id(uri: str | None) -> str:
    if uri and uri.startswith("spotify:track:"):
        return uri.split(":", 2)[2]
    return ""


def _record_hash(ts_utc: str, ms_played: int, track_name: str, artist_name: str, uri: str) -> str:
    payload = f"{ts_utc}|{ms_played}|{track_name}|{artist_name}|{uri}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def import_extended_history_files(
    db: StateDB,
    history_dir: Path = DEFAULT_HISTORY_DIR,
) -> dict:
    """
    Idempotently imports Spotify Extended Streaming History JSON files
    (`Streaming_History_Audio_*.json` or legacy `endsong_*.json`).
    Handles older & newer field variations without double-counting.
    """
    if not history_dir.exists():
        return {"files": 0, "rows_seen": 0, "inserted": 0, "duplicates_skipped": 0}

    files = sorted(
        list(history_dir.glob("Streaming_History_Audio_*.json"))
        + list(history_dir.glob("endsong_*.json"))
    )
    if not files:
        files = sorted(history_dir.glob("*.json"))

    rows_seen = 0
    inserted = 0
    duplicates_skipped = 0

    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable history file %s: %s", fp, exc)
            continue
        if not isinstance(data, list):
            continue

        batch = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            track_name = str(entry.get("master_metadata_track_name") or entry.get("trackName") or "").strip()
            artist_name = str(entry.get("master_metadata_album_artist_name") or entry.get("artistName") or "").strip()
            album_name = str(entry.get("master_metadata_album_album_name") or "").strip()
            uri = str(entry.get("spotify_track_uri") or "").strip()
            ts_utc = str(entry.get("ts") or entry.get("endTime") or "").strip()
            ms_played = int(entry.get("ms_played") if entry.get("ms_played") is not None else entry.get("msPlayed") or 0)

            # Skip podcasts/audiobooks/empty entries
            if not track_name or not ts_utc:
                continue

            rows_seen += 1
            dedup = _record_hash(ts_utc, ms_played, track_name, artist_name, uri)
            ts_epoch = _parse_ts_epoch(ts_utc)
            batch.append((
                dedup,
                ts_utc,
                ts_epoch,
                ms_played,
                track_name,
                artist_name,
                album_name,
                uri,
                _extract_track_id(uri),
                str(entry.get("reason_start") or ""),
                str(entry.get("reason_end") or ""),
                int(bool(entry.get("shuffle", False))),
                int(bool(entry.get("skipped", False))),
                str(entry.get("platform") or ""),
            ))

        with db.conn:
            for row in batch:
                cur = db.conn.execute(
                    """
                    INSERT OR IGNORE INTO extended_history_plays (
                        dedup_hash, ts_utc, ts_epoch, ms_played, track_name, artist_name,
                        album_name, spotify_track_uri, track_id, reason_start, reason_end,
                        shuffle, skipped, platform
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    row,
                )
                if cur.rowcount and cur.rowcount > 0:
                    inserted += 1
                else:
                    duplicates_skipped += 1

    return {
        "files": len(files),
        "rows_seen": rows_seen,
        "inserted": inserted,
        "duplicates_skipped": duplicates_skipped,
    }


def compute_archaeology_report(
    db: StateDB,
    min_listen_ms: int = 30_000,
    now_ts: int | None = None,
) -> dict:
    """Computes exact lifetime stats, Rediscovery Debt, Burnout Curves, On This Day, and <10s Skip Audit."""
    now = int(now_ts if now_ts is not None else time.time())
    now_dt = datetime.fromtimestamp(now, tz=timezone.utc)

    rows = db.conn.execute(
        """
        SELECT ts_epoch, ms_played, track_name, artist_name, album_name, track_id, reason_end, skipped
        FROM extended_history_plays
        ORDER BY ts_epoch ASC
        """
    ).fetchall()

    total_ms = 0
    total_valid_plays = 0
    artist_ms: Counter[str] = Counter()
    artist_plays: Counter[str] = Counter()
    track_ms: Counter[tuple[str, str]] = Counter()
    track_plays: Counter[tuple[str, str]] = Counter()
    album_ms: Counter[tuple[str, str]] = Counter()
    yearly_hours: dict[int, float] = defaultdict(float)
    monthly_hours: dict[str, float] = defaultdict(float)

    # For Rediscovery Debt & Burnout
    cutoff_90d = now - 90 * SECONDS_PER_DAY
    cutoff_6m = now - 180 * SECONDS_PER_DAY
    cutoff_24m = now - 730 * SECONDS_PER_DAY
    debt_old_plays: Counter[tuple[str, str]] = Counter()
    debt_recent_plays: Counter[tuple[str, str]] = Counter()
    debt_last_seen: dict[tuple[str, str], int] = {}

    artist_day_buckets: dict[str, Counter[int]] = defaultdict(Counter)
    early_skips: Counter[tuple[str, str]] = Counter()
    on_this_day: dict[int, Counter[tuple[str, str]]] = defaultdict(Counter)

    for ts_epoch, ms_played, t_name, a_name, alb_name, _tid, reason_end, skipped in rows:
        ts = int(ts_epoch or 0)
        ms = int(ms_played or 0)
        t_key = (t_name or "", a_name or "")
        total_ms += ms

        # True Early-Skip Audit (<10s and skipped or fwdbtn)
        if ms < 10_000 and (bool(skipped) or reason_end == "fwdbtn"):
            early_skips[t_key] += 1

        if ms >= min_listen_ms:
            total_valid_plays += 1
            artist_ms[a_name] += ms
            artist_plays[a_name] += 1
            track_ms[t_key] += ms
            track_plays[t_key] += 1
            if alb_name:
                album_ms[(alb_name, a_name)] += ms

            if ts > 0:
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                yearly_hours[dt.year] += ms / 3_600_000.0
                monthly_hours[dt.strftime("%Y-%m")] += ms / 3_600_000.0
                day_num = ts // SECONDS_PER_DAY
                artist_day_buckets[a_name][day_num] += 1

                if ts >= cutoff_90d:
                    debt_recent_plays[t_key] += 1
                elif cutoff_24m <= ts <= cutoff_6m:
                    debt_old_plays[t_key] += 1
                debt_last_seen[t_key] = max(debt_last_seen.get(t_key, 0), ts)

                # On This Day (+/- 3 calendar days in prior years)
                if dt.year < now_dt.year and dt.month == now_dt.month and abs(dt.day - now_dt.day) <= 3:
                    on_this_day[dt.year][t_key] += 1

    rediscovery_debt = [
        {
            "track": k[0],
            "artist": k[1],
            "old_plays": cnt,
            "last_played": datetime.fromtimestamp(debt_last_seen.get(k, 0), tz=timezone.utc).strftime("%Y-%m-%d"),
        }
        for k, cnt in debt_old_plays.most_common(50)
        if cnt >= 5 and debt_recent_plays.get(k, 0) == 0
    ][:20]

    # Burnout & Obsession Curves: peak 14-day burst followed by steep drop-off/dormancy
    burnouts: list[dict] = []
    for artist, day_counts in artist_day_buckets.items():
        if sum(day_counts.values()) < 8:
            continue
        days_sorted = sorted(day_counts.keys())
        best_burst = 0
        best_end = days_sorted[0]
        left = 0
        running = 0
        for right, d in enumerate(days_sorted):
            running += day_counts[d]
            while d - days_sorted[left] >= 14:
                running -= day_counts[days_sorted[left]]
                left += 1
            if running > best_burst:
                best_burst = running
                best_end = d
        after_plays = sum(cnt for d, cnt in day_counts.items() if best_end < d <= best_end + 90)
        if best_burst >= 8 and after_plays <= max(1, int(best_burst * 0.25)):
            burnouts.append({
                "artist": artist,
                "burst_plays_14d": best_burst,
                "burst_end_date": datetime.fromtimestamp(best_end * SECONDS_PER_DAY, tz=timezone.utc).strftime("%Y-%m-%d"),
                "plays_next_90d": after_plays,
            })
    burnouts.sort(key=lambda x: -x["burst_plays_14d"])

    return {
        "totals": {
            "rows": len(rows),
            "valid_plays": total_valid_plays,
            "total_hours": round(total_ms / 3_600_000.0, 2),
            "unique_tracks": len(track_plays),
            "unique_artists": len(artist_plays),
        },
        "top_artists": [
            {"artist": a, "hours": round(ms / 3_600_000.0, 2), "plays": artist_plays[a]}
            for a, ms in artist_ms.most_common(15)
        ],
        "top_tracks": [
            {"track": k[0], "artist": k[1], "hours": round(ms / 3_600_000.0, 2), "plays": track_plays[k]}
            for k, ms in track_ms.most_common(15)
        ],
        "top_albums": [
            {"album": k[0], "artist": k[1], "hours": round(ms / 3_600_000.0, 2)}
            for k, ms in album_ms.most_common(10)
        ],
        "yearly_hours": {str(y): round(h, 2) for y, h in sorted(yearly_hours.items())},
        "monthly_hours": {m: round(h, 2) for m, h in sorted(monthly_hours.items())},
        "rediscovery_debt": rediscovery_debt,
        "burnout_curves": burnouts[:15],
        "on_this_day": {
            str(year): [{"track": k[0], "artist": k[1], "plays": c} for k, c in ctr.most_common(5)]
            for year, ctr in sorted(on_this_day.items(), reverse=True)
        },
        "early_skips": [
            {"track": k[0], "artist": k[1], "skips_under_10s": cnt}
            for k, cnt in early_skips.most_common(15)
        ],
    }


def export_archaeology_report(report: dict, output_path: Path = DEFAULT_REPORT_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t = report["totals"]
    lines = [
        "# Lifetime Extended History Archaeology Report",
        "",
        f"- **Valid plays (≥30s):** {t['valid_plays']:,} (from {t['rows']:,} raw entries)",
        f"- **Total listening hours:** {t['total_hours']:,.2f} hrs",
        f"- **Unique tracks / artists:** {t['unique_tracks']:,} / {t['unique_artists']:,}",
        "",
        "## Top Artists (Hours)",
        "",
    ]
    for idx, a in enumerate(report["top_artists"][:10], start=1):
        lines.append(f"{idx}. **{a['artist']}** — {a['hours']:.1f} hrs ({a['plays']} plays)")

    if report["rediscovery_debt"]:
        lines.extend(["", "## Rediscovery Debt (6–24m ago ≥5 plays, 0 in last 90d)", ""])
        for item in report["rediscovery_debt"][:10]:
            lines.append(f"- **{item['track']}** — {item['artist']} ({item['old_plays']} old plays, last {item['last_played']})")

    if report["burnout_curves"]:
        lines.extend(["", "## Burnout & Obsession Curves", ""])
        for b in report["burnout_curves"][:10]:
            lines.append(f"- **{b['artist']}**: {b['burst_plays_14d']} plays in 14d (ended {b['burst_end_date']}) → {b['plays_next_90d']} in next 90d")

    if report["on_this_day"]:
        lines.extend(["", "## On This Day", ""])
        for yr, items in report["on_this_day"].items():
            summary = ", ".join(f"{i['track']} ({i['plays']}×)" for i in items[:3])
            lines.append(f"- **{yr}:** {summary}")

    if report["early_skips"]:
        lines.extend(["", "## True Early-Skip Audit (<10s)", ""])
        for s in report["early_skips"][:10]:
            lines.append(f"- **{s['track']}** — {s['artist']}: {s['skips_under_10s']} quick skip(s)")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
