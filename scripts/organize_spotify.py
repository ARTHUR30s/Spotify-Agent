import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.branding import BRAND_PRESETS, DEFAULT_BRAND_PRESET
from src.db import StateDB
from src.logger import setup_logging
from src.organizer import format_grouped_library_table, restore_snapshot, run_organizer
from src.spotify import SpotifyClient, SpotifyQuotaError

load_dotenv()


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Audit, rebrand, deduplicate, cover-sync, and blueprint your Spotify library."
    )
    parser.add_argument(
        "--preset",
        choices=BRAND_PRESETS,
        default=DEFAULT_BRAND_PRESET,
        help=f"Brand aesthetic preset (default: {DEFAULT_BRAND_PRESET}).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes and generate FOLDER_BLUEPRINT.md without modifying Spotify (default).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Execute changes on Spotify (creates a backup snapshot first). Dry-run by default.",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Skip exact duplicate removal.",
    )
    parser.add_argument(
        "--no-covers",
        action="store_true",
        help="Skip generating/uploading custom 640x640 JPEG cover art.",
    )
    parser.add_argument(
        "--force-covers",
        action="store_true",
        help="Re-upload cover art even when cover_hash already matches.",
    )
    parser.add_argument(
        "--triage",
        action="store_true",
        help="Archive generic 'My Playlist #...' playlists to private 'Vault — ...' names.",
    )
    parser.add_argument(
        "--sort-tracks",
        choices=("artist", "play_count", "recent"),
        help="Optionally reorder playlist tracks when --apply is set.",
    )
    parser.add_argument(
        "--restore",
        metavar="SNAPSHOT_JSON",
        help="Restore playlist metadata and exact track order from a snapshot JSON file.",
    )
    parser.add_argument(
        "--db",
        default=os.getenv("DB_PATH", "agent_state.db"),
        help="Path to SQLite state DB.",
    )
    args = parser.parse_args()

    db = StateDB(args.db)
    spotify = SpotifyClient(db=db)
    if args.restore:
        try:
            restored = restore_snapshot(spotify, args.restore)
            print(f"Restored {restored} playlist(s) from {args.restore}.")
            return 0
        except SpotifyQuotaError as exc:
            print(f"\n[COOLDOWN] {exc}")
            return 1
        finally:
            db.close()

    try:
        try:
            report = run_organizer(
                db=db,
                spotify=spotify,
                preset=args.preset,
                apply=args.apply,
                dedupe=not args.no_dedupe,
                sync_covers=not args.no_covers,
                force_covers=args.force_covers,
                include_triage=args.triage,
                sort_mode=args.sort_tracks,
            )
        except SpotifyQuotaError as exc:
            print(f"\n[COOLDOWN] {exc}")
            return 1

        mode = "APPLY" if args.apply else "DRY-RUN"
        print(f"\n=== Spotify Library Organizer ({mode} | preset={report.preset}) ===")
        print(f"Playlists scanned   : {len(report.playlists)}")
        print(f"Brand mappings      : {len(report.brand_actions)}")
        print(f"Exact dupes found   : {sum(len(v) for v in report.exact_duplicates.values())}")
        print(f"Near dupes flagged  : {sum(len(v) for v in report.near_duplicates.values())}")
        print(f"High-overlap pairs  : {len(report.overlap_pairs)}")
        print(f"Sparse playlists    : {len(report.consolidation_recs)}")
        if report.protected_skipped:
            print(f"Protected (skipped) : {', '.join(report.protected_skipped)}")
        if report.read_only_skipped:
            print(f"Read-only (skipped) : {len(report.read_only_skipped)} followed playlist(s)")
        if report.snapshot_path:
            print(f"Backup snapshot     : {report.snapshot_path}")
        if args.apply:
            print(
                f"Covers              : uploaded={report.covers_uploaded}, "
                f"skipped_unchanged={report.covers_skipped_unchanged}, "
                f"failed={len(report.covers_failed)}"
            )
            for fail in report.covers_failed:
                print(f"  [COVER FAIL] {fail['name']}: {fail['error']}")

        if report.brand_actions:
            print("\n--- Branding Plan ---")
            for ba in report.brand_actions:
                tag = "RENAME" if ba["needs_rename"] else "KEEP  "
                print(f"  [{tag}] {ba['old_name']} -> {ba['new_name']} ({ba['folder_group']})")

        if report.exact_duplicates:
            print("\n--- Exact Duplicates (safe to remove) ---")
            for pl_name, dupes in report.exact_duplicates.items():
                print(f"  {pl_name}: {len(dupes)} duplicate(s)")

        if report.near_duplicates:
            print("\n--- Near Duplicates (review manually; NOT auto-removed) ---")
            for pl_name, pairs in report.near_duplicates.items():
                for pair in pairs[:5]:
                    print(f"  {pl_name}: '{pair['kept']['name']}' vs '{pair['candidate']['name']}'")

        if report.overlap_pairs:
            print("\n--- High Overlap Pairs (Jaccard >= 0.65) ---")
            for op in report.overlap_pairs:
                print(f"  {op['a']} <-> {op['b']} (similarity={op['similarity']:.2f}, shared={op['shared']})")

        if report.consolidation_recs:
            print("\n--- Sparse / Consolidation Recommendations ---")
            for rec in report.consolidation_recs:
                print(f"  {rec['name']} ({rec['track_count']}): {rec['recommendation']}")

        if report.grouped_sections:
            print(format_grouped_library_table(report.grouped_sections))

        print("\nGenerated FOLDER_BLUEPRINT.md for ~2-minute Spotify Desktop/Mobile 2-Folder setup.")
        if not args.apply:
            print("Dry-run complete — zero changes were made to Spotify. Re-run with --apply to execute.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
