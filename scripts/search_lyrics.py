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
from src.lyrics import search_lyrics_keyword, search_lyrics_semantic

load_dotenv()


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Search your local lyric library by meaning or offline keyword.")
    parser.add_argument("query", help="Meaning query or exact phrase.")
    parser.add_argument("--keyword", action="store_true", help="Offline keyword search (no Gemini API call).")
    parser.add_argument("--limit", type=int, default=12, help="Max results (default: 12).")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    try:
        if args.keyword:
            hits = search_lyrics_keyword(db, args.query, limit=args.limit)
        else:
            from src.embeddings import EmbeddingEngine

            engine = EmbeddingEngine()
            q_vec = engine.embed_text(args.query)
            hits = search_lyrics_semantic(db, q_vec, model=engine.model, dims=engine.dims, limit=args.limit)

        print(f"\n=== Lyric Search: '{args.query}' ({len(hits)} match(es)) ===")
        for idx, h in enumerate(hits, start=1):
            ts = f" @{h['timestamp']}" if h.get("timestamp") else ""
            print(f"\n{idx:>2}. [{h['score']:.3f}] {h['name']} — {h['artists']}{ts}")
            for line in h["snippet"].splitlines()[:3]:
                print(f"    > {line}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
