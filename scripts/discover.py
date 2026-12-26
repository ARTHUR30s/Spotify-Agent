import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.branding import DEFAULT_BRAND_PRESET
from src.db import StateDB
from src.discovery import generate_fresh_press
from src.logger import setup_logging
from src.spotify import SpotifyClient

load_dotenv()


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Generate taste-safe music recommendations into 'Fresh Press // Radar'."
    )
    parser.add_argument("--count", type=int, default=18, help="Target number of recommendations (default: 18).")
    parser.add_argument("--dry-run", action="store_true", help="Preview verified tracks without updating Spotify.")
    parser.add_argument("--no-cover", action="store_true", help="Skip uploading the Acid Lime Radar cover.")
    parser.add_argument("--preset", default=DEFAULT_BRAND_PRESET, help="Brand preset name.")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite state DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    spotify = SpotifyClient(db=db)
    try:
        res = generate_fresh_press(
            db=db,
            spotify=spotify,
            count=args.count,
            dry_run=args.dry_run,
            preset=args.preset,
            upload_cover=not args.no_cover,
        )
        print(f"\n=== Fresh Press · Radar ({len(res['verified'])} verified tracks) ===")
        print(f"Seed context : {res['seed_context']}")
        print(f"Filtered out : {res['skipped_known']} already-known/liked, {res['unresolved']} unresolved")
        for idx, track in enumerate(res["verified"], start=1):
            print(f"  {idx:>2}. {track['name']} - {track['artists']} | {track.get('reason', '')}")

        if args.dry_run:
            print("\nDry run enabled — no Spotify playlist was created or modified.")
        elif res["playlist_id"]:
            print(f"\nUpdated '{res['playlist_name']}' (id: {res['playlist_id']}).")

        print(f"\n{res['taste_profile_note']}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
