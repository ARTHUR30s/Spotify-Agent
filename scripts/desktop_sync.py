from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.db import StateDB
from src.desktop_sync import (
    DEFAULT_HUD_HTML_PATH,
    DEFAULT_NOW_PLAYING_PATH,
    DEFAULT_SYNC_JSON_PATH,
    build_desktop_sync_payload,
)
from src.logger import setup_logging

load_dotenv()


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Ambient Desktop Vibe Sync (reads local now_playing.json — zero Spotify quota).")
    parser.add_argument("--cover", default=None, help="Optional cover image path for Pillow palette extraction.")
    parser.add_argument("--now-playing", default=str(DEFAULT_NOW_PLAYING_PATH), help="Input local now_playing.json path.")
    parser.add_argument("--out", default=str(DEFAULT_SYNC_JSON_PATH), help="Output state/desktop_sync.json path.")
    parser.add_argument("--hud", default=str(DEFAULT_HUD_HTML_PATH), help="Output auto-refresh HTML HUD path.")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    try:
        payload = build_desktop_sync_payload(
            db,
            now_playing_path=Path(args.now_playing),
            cover_path=args.cover,
            sync_json_path=Path(args.out),
            hud_html_path=Path(args.hud),
        )
        print(json.dumps(payload, indent=2))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
