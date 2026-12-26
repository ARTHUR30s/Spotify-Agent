from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

from src.db import StateDB
from src.logger import get_logger
from src.lyrics import parse_lrc_lines

load_dotenv()

logger = get_logger(__name__)

DEFAULT_NOW_PLAYING_PATH = Path("state/now_playing.json")
DEFAULT_SYNC_JSON_PATH = Path("state/desktop_sync.json")
DEFAULT_HUD_HTML_PATH = Path("state/now_playing_hud.html")


def save_now_playing_snapshot(current: dict | None, path: Path = DEFAULT_NOW_PLAYING_PATH, now_ts: int | None = None) -> None:
    """Lightweight zero-quota writer called from main.py's existing polling loop."""
    ts = int(now_ts if now_ts is not None else time.time())
    payload = {"polled_at": ts, "track": current}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def extract_palette_from_image(image_path: str | Path | None) -> dict:
    """Extracts a cohesive 3-color hex palette (`primary`, `accent`, `bg_tint`) via Pillow."""
    default = {"primary": "#E6D5B8", "accent": "#FF5A36", "bg_tint": "#0E0F12"}
    if not image_path:
        return default
    p = Path(image_path)
    if not p.exists():
        return default
    try:
        img = Image.open(p).convert("RGB").resize((64, 64))
        quant = img.quantize(colors=6, method=Image.Quantize.MEDIANCUT)
        raw_pal = quant.getpalette()[:18]
        counts = sorted(quant.getcolors() or [], key=lambda pair: -pair[0])
        colors = [
            (raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2])
            for _, idx in counts
            if idx * 3 + 2 < len(raw_pal)
        ]
        if not colors:
            return default
        bg = colors[0]
        accent = colors[1] if len(colors) > 1 else colors[0]
        primary = max(colors, key=lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
        bg_dark = (int(bg[0] * 0.22), int(bg[1] * 0.22), int(bg[2] * 0.22))
        return {
            "primary": _rgb_to_hex(primary),
            "accent": _rgb_to_hex(accent),
            "bg_tint": _rgb_to_hex(bg_dark),
        }
    except Exception:
        return default


def interpolate_active_lyric(
    synced_lrc: str | None,
    progress_ms: int,
    polled_at: int,
    is_playing: bool,
    now_ts: int | None = None,
) -> str:
    """Returns the active lyric line interpolated smoothly from `polled_at` + `progress_ms`."""
    lines = parse_lrc_lines(synced_lrc)
    if not lines:
        return ""
    now = int(now_ts if now_ts is not None else time.time())
    elapsed_ms = max(0, (now - int(polled_at)) * 1000) if is_playing else 0
    cursor_ms = max(0, int(progress_ms) + elapsed_ms)

    active = ""
    for ms, text in lines:
        if ms <= cursor_ms:
            active = text
        else:
            break
    return active


def maybe_update_discord_rpc(track: dict | None, active_lyric: str = "") -> bool:
    """Opt-in Discord Rich Presence hook (strictly off unless ENABLE_DISCORD_RPC=true)."""
    enabled = os.getenv("ENABLE_DISCORD_RPC", "false").strip().lower() in ("1", "true", "yes", "on")
    if not enabled:
        return False
    client_id = os.getenv("DISCORD_CLIENT_ID", "").strip()
    if not client_id:
        return False
    try:
        from pypresence import Presence

        rpc = Presence(client_id)
        rpc.connect()
        if track:
            rpc.update(details=track.get("name", "")[:120], state=(active_lyric or track.get("artists", ""))[:120])
        else:
            rpc.clear()
        rpc.close()
        return True
    except Exception as exc:
        logger.debug("Discord RPC skipped: %s", exc)
        return False


def build_desktop_sync_payload(
    db: StateDB,
    *,
    now_playing_path: Path = DEFAULT_NOW_PLAYING_PATH,
    cover_path: str | Path | None = None,
    sync_json_path: Path = DEFAULT_SYNC_JSON_PATH,
    hud_html_path: Path | None = DEFAULT_HUD_HTML_PATH,
    now_ts: int | None = None,
) -> dict:
    now = int(now_ts if now_ts is not None else time.time())
    snapshot = {"polled_at": now, "track": None}
    if now_playing_path.exists():
        try:
            snapshot = json.loads(now_playing_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

    track = snapshot.get("track")
    active_lyric = ""
    if track and track.get("id"):
        row = db.conn.execute(
            "SELECT synced_lrc FROM track_lyrics WHERE track_id = ? AND status = 'ok'",
            (track["id"],),
        ).fetchone()
        if row and row[0]:
            active_lyric = interpolate_active_lyric(
                row[0],
                progress_ms=int(track.get("progress_ms") or 0),
                polled_at=int(snapshot.get("polled_at") or now),
                is_playing=bool(track.get("is_playing", False)),
                now_ts=now,
            )

    palette = extract_palette_from_image(cover_path)
    payload = {
        "updated_at": now,
        "track": track,
        "active_lyric": active_lyric,
        "palette": palette,
    }
    sync_json_path.parent.mkdir(parents=True, exist_ok=True)
    sync_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if hud_html_path is not None:
        title = (track.get("name") if track else "Idle") or "Idle"
        artist = (track.get("artists") if track else "") or ""
        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="3">
<style>
  body {{ margin:0; padding:18px; background:{palette['bg_tint']}; color:{palette['primary']}; font-family:Segoe UI, sans-serif; }}
  .title {{ font-size:20px; font-weight:700; }}
  .artist {{ font-size:14px; opacity:0.8; margin-top:4px; }}
  .lyric {{ font-size:15px; color:{palette['accent']}; margin-top:12px; font-style:italic; }}
</style></head>
<body>
  <div class="title">{title}</div>
  <div class="artist">{artist}</div>
  <div class="lyric">{active_lyric}</div>
</body></html>
"""
        hud_html_path.parent.mkdir(parents=True, exist_ok=True)
        hud_html_path.write_text(html, encoding="utf-8")

    maybe_update_discord_rpc(track, active_lyric)
    return payload
