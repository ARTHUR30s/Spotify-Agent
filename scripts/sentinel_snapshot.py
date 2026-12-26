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
from src.logger import setup_logging
from src.sentinel import (
    DEFAULT_EXPORTS_DIR,
    export_library_snapshots,
    list_graveyard,
    list_recent_diffs,
    run_sentinel_snapshot,
)
from src.spotify import SpotifyClient, SpotifyQuotaError

load_dotenv()


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Playlist Git-Diff & Loss-Prevention Sentinel (read-only).")
    parser.add_argument("--force", action="store_true", help="Ignore snapshot_id cache and re-fetch all playlist items.")
    parser.add_argument("--dry-run", action="store_true", help="Preview which playlists changed without storing new items.")
    parser.add_argument("--diff-only", action="store_true", help="Show latest stored diffs & graveyard locally (zero Spotify calls).")
    parser.add_argument("--export", default="", help="Comma-separated export formats: csv,json,m3u.")
    parser.add_argument("--export-dir", default=str(DEFAULT_EXPORTS_DIR), help="Directory for portable exports.")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    try:
        if args.diff_only:
            diffs = list_recent_diffs(db, limit=50)
            grave = list_graveyard(db)
            print(f"\n=== Sentinel Local Diffs ({len(diffs)} recent | {len(grave)} in graveyard) ===")
            for d in diffs[:20]:
                print(f"  [{d['diff_type']:<18}] {d['playlist_name']}: {d['title']} - {d['artists']}")
        else:
            spotify = SpotifyClient(db=db)
            try:
                res = run_sentinel_snapshot(db=db, spotify=spotify, force=args.force, dry_run=args.dry_run)
            except SpotifyQuotaError as exc:
                print(f"\n[COOLDOWN] {exc}")
                return 1
            mode = "DRY-RUN" if res["dry_run"] else "SNAPSHOT"
            print(f"\n=== Playlist Sentinel ({mode}) ===")
            print(f"Playlists scanned : {res['playlists_total']}")
            print(f"Items fetched     : {res['fetched']} (cache_hits={res['cache_hits']} unchanged snapshot_id)")
            if res["alerts"]:
                print("\n--- Change Alerts ---")
                for alert in res["alerts"]:
                    print(f"  ! {alert}")
            else:
                print("No track losses or swaps detected.")

        if args.export.strip():
            fmts = tuple(f.strip().lower() for f in args.export.split(",") if f.strip())
            paths = export_library_snapshots(db, formats=fmts, output_dir=Path(args.export_dir))
            print("\nExports written:")
            for p in paths:
                print(f"  - {p}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
