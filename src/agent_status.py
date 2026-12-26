from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from src.db import StateDB
from src.spotify import COOLDOWN_META_KEY, DEFAULT_COOLDOWN_FILE

DUMMY_DROP_TITLE = "Example Unreleased Snippet"
DUMMY_DROP_ARTIST = "Example Artist"
_LOG_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})")


def is_dummy_drop_entry(item: dict) -> bool:
    return (
        str(item.get("query_title") or "").strip() == DUMMY_DROP_TITLE
        and str(item.get("artist") or "").strip() == DUMMY_DROP_ARTIST
    )


def strip_dummy_drop_items(items: list[dict]) -> tuple[list[dict], int]:
    kept = [it for it in items if not is_dummy_drop_entry(it)]
    return kept, len(items) - len(kept)


def remove_dummy_drop_row_from_db(db: StateDB) -> int:
    with db.conn:
        cur = db.conn.execute(
            "DELETE FROM drop_watchlist WHERE query_title = ? AND artist = ?",
            (DUMMY_DROP_TITLE, DUMMY_DROP_ARTIST),
        )
        return int(cur.rowcount or 0)


def detect_main_agent_running() -> bool | None:
    """
    Detects whether `main.py` is currently running locally without calling Spotify.
    Returns True (running), False (stopped), or None (unknown).
    """
    # Preferred: psutil if installed
    try:
        import psutil

        for proc in psutil.process_iter(["name", "cmdline"]):
            name = str(proc.info.get("name") or "").lower()
            if "python" not in name:
                continue
            cmdline = " ".join(str(p) for p in (proc.info.get("cmdline") or [])).lower()
            if "main.py" in cmdline and "streamlit" not in cmdline:
                return True
        return False
    except ImportError:
        pass
    except Exception:
        pass

    # Fallback on Windows: lightweight PowerShell CIM query
    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | Select-Object -ExpandProperty CommandLine",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    low = line.lower()
                    if "main.py" in low and "streamlit" not in low:
                        return True
                return False
        except Exception:
            return None

    return None


def read_cooldown_status(
    db: StateDB,
    cooldown_path: str | Path = DEFAULT_COOLDOWN_FILE,
    now_ts: int | None = None,
) -> dict:
    timestamps: list[int] = []
    try:
        raw = db.get_meta(COOLDOWN_META_KEY)
        if raw and str(raw).isdigit():
            timestamps.append(int(raw))
    except Exception:
        pass

    cp = Path(cooldown_path)
    if cp.exists():
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
            val = int(data.get(COOLDOWN_META_KEY, 0) or 0)
            if val > 0:
                timestamps.append(val)
        except (OSError, ValueError, TypeError):
            pass

    now = int(now_ts if now_ts is not None else time.time())
    until = max(timestamps, default=0)
    active = until > now
    return {
        "active": active,
        "until": until if active else 0,
        "reset_local": datetime.fromtimestamp(until).strftime("%Y-%m-%d %H:%M") if active else None,
        "remaining_seconds": max(0, until - now) if active else 0,
    }


def get_last_track_logged(db: StateDB) -> dict | None:
    """Read-only SQLite lookup for the most recently logged track."""
    try:
        row = db.conn.execute(
            """
            SELECT pe.played_at, COALESCE(ct.name, pe.track_id), COALESCE(ct.artists, '')
            FROM play_events pe
            LEFT JOIN checked_tracks ct ON ct.track_id = pe.track_id
            ORDER BY pe.played_at DESC, pe.id DESC
            LIMIT 1
            """
        ).fetchone()
        if row and row[0]:
            return {
                "timestamp": int(row[0]),
                "formatted_time": datetime.fromtimestamp(int(row[0])).strftime("%Y-%m-%d %H:%M"),
                "name": row[1] or "",
                "artists": row[2] or "",
            }
        fallback = db.conn.execute(
            """
            SELECT COALESCE(last_played_at, checked_at), name, artists
            FROM checked_tracks
            ORDER BY COALESCE(last_played_at, checked_at) DESC
            LIMIT 1
            """
        ).fetchone()
        if fallback and fallback[0]:
            return {
                "timestamp": int(fallback[0]),
                "formatted_time": datetime.fromtimestamp(int(fallback[0])).strftime("%Y-%m-%d %H:%M"),
                "name": fallback[1] or "",
                "artists": fallback[2] or "",
            }
    except Exception:
        return None
    return None


def get_last_log_activity(log_path: str | Path = "agent.log") -> str:
    """Returns the timestamp of the latest line in agent.log (or 'No log yet')."""
    p = Path(log_path)
    if not p.exists():
        return "No log yet"
    try:
        size = p.stat().st_size
        if size == 0:
            return "No log yet"
        with p.open("rb") as fh:
            fh.seek(max(0, size - 4096))
            tail = fh.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(tail):
            m = _LOG_TS_RE.match(line.strip())
            if m:
                return m.group(1)
        return "No log yet"
    except OSError:
        return "No log yet"


def get_agent_status_snapshot(
    db: StateDB,
    *,
    process_running: bool | None = None,
    cooldown_path: str | Path = DEFAULT_COOLDOWN_FILE,
    log_path: str | Path = "agent.log",
    now_ts: int | None = None,
) -> dict:
    """Computes the complete local Agent Status banner payload (zero Spotify API calls)."""
    cooldown = read_cooldown_status(db, cooldown_path=cooldown_path, now_ts=now_ts)
    running = detect_main_agent_running() if process_running is None else process_running

    if cooldown["active"]:
        status_key = "cooldown"
        badge = "🟡 Cooldown Active"
        hint = f"Resets {cooldown['reset_local']}"
    elif running is True:
        status_key = "running"
        badge = "🟢 Running"
        hint = "Live tracking active"
    elif running is False:
        status_key = "stopped"
        badge = "🔴 Stopped"
        hint = "Run python main.py in a separate terminal"
    else:
        status_key = "unknown"
        badge = "⚪ Unknown"
        hint = "Could not inspect local processes"

    return {
        "status_key": status_key,
        "badge": badge,
        "hint": hint,
        "process_running": running,
        "cooldown": cooldown,
        "last_track": get_last_track_logged(db),
        "last_log": get_last_log_activity(log_path),
    }
