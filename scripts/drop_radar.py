from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.db import StateDB
from src.drop_radar import (
    DEFAULT_WATCHLIST_PATH,
    check_drop_watchlist,
    load_drop_watchlist_file,
    sync_watchlist_into_db,
    tag_local_audio_files,
)
from src.logger import setup_logging
from src.spotify import SpotifyClient, SpotifyQuotaError

load_dotenv()


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Unreleased Leak, Anime/Game OST Drop Radar & Local File Tagger.")
    parser.add_argument("--watchlist", default=str(DEFAULT_WATCHLIST_PATH), help="Path to watchlists/drops.json.")
    parser.add_argument("--check-spotify", action="store_true", help="Opt-in quota-guarded Spotify catalog search.")
    parser.add_argument("--tag-local", default=None, help="Folder of local .mp3/.m4a/.flac files to prep (dry-run by default).")
    parser.add_argument("--artist", default="", help="Artist tag for --tag-local.")
    parser.add_argument("--album", default="", help="Album tag for --tag-local.")
    parser.add_argument("--apply", action="store_true", help="Write ID3 tags during --tag-local.")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    if args.tag_local:
        res = tag_local_audio_files(Path(args.tag_local), artist=args.artist, album=args.album, apply=args.apply)
        print(f"Local tagger ({'DRY-RUN' if res['dry_run'] else 'APPLY'}): {res['files']} file(s), updated={res['updated']}")
        if res.get("error"):
            print(f"Note: {res['error']}")
        return 0

    db = StateDB(args.db)
    try:
        items = load_drop_watchlist_file(Path(args.watchlist))
        added = sync_watchlist_into_db(db, items)
        sp = SpotifyClient(db=db) if args.check_spotify else None
        try:
            res = check_drop_watchlist(db, check_spotify=args.check_spotify, spotify=sp)
        except SpotifyQuotaError as exc:
            print(f"\n[COOLDOWN] {exc}")
            return 1
        print(f"\n=== Drop Radar (synced={added} | watched={res['watched']} | spotify_checks={res['spotify_checks']}) ===")
        for h in res["hits"]:
            print(f"  ! [{h['source']}] {h['title']} — {h['artist']}")
        if not res["hits"]:
            print("No new matches found.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
