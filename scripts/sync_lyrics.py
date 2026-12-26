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
from src.lyrics import DEFAULT_DIARY_DIR, embed_lyric_chunks, export_lyric_diary, sync_lyrics_for_tracks

load_dotenv()


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Sync lyrics via LRCLIB, embed chunks, or export Markdown Life Diary.")
    parser.add_argument("--limit", type=int, default=30, help="Max tracks to fetch from LRCLIB (default: 30).")
    parser.add_argument("--dry-run", action="store_true", help="Preview missing lyrics count without calling LRCLIB.")
    parser.add_argument("--embed", action="store_true", help="Embed synced lyric chunks with Gemini.")
    parser.add_argument("--export-diary", action="store_true", help="Export Obsidian/Markdown listening notes under diary/.")
    parser.add_argument("--diary-days", type=int, default=14, help="Days to include in Life Diary export (default: 14).")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    try:
        if args.export_diary:
            paths = export_lyric_diary(db, output_dir=DEFAULT_DIARY_DIR, days=args.diary_days)
            print(f"Exported {len(paths)} diary note(s) to {DEFAULT_DIARY_DIR}/.")
            if not args.embed and not args.dry_run and args.limit == 0:
                return 0

        stats = sync_lyrics_for_tracks(db, limit=args.limit, dry_run=args.dry_run)
        print(f"\n=== LRCLIB Sync ({'DRY-RUN' if args.dry_run else 'RUN'}) ===")
        print(f"  {stats}")

        if args.embed and not args.dry_run:
            from src.embeddings import EmbeddingEngine

            engine = EmbeddingEngine()
            stored = embed_lyric_chunks(db, engine, model=engine.model, dims=engine.dims, limit_tracks=args.limit)
            print(f"Embedded {stored} new lyric chunk(s) using ({engine.model}, {engine.dims}).")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
