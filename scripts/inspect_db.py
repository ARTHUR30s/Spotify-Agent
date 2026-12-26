import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def format_ts(epoch_seconds: int | None) -> str:
    if not epoch_seconds:
        return "unknown"
    return datetime.fromtimestamp(epoch_seconds).strftime("%Y-%m-%d %H:%M")


def _format_vibes(raw: str | None) -> str:
    if not raw:
        return ""
    try:
        tags = json.loads(raw)
        if isinstance(tags, list) and tags:
            return ", ".join(str(t) for t in tags)
    except ValueError:
        pass
    return ""


def inspect_database(
    db_path: Path,
    recent_limit: int = 15,
    confidence_threshold: float = 0.7,
) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not db_path.exists():
        print(f"Database not found: {db_path}")
        print("Run `python main.py` first to create it and classify some tracks.")
        return 0

    conn = sqlite3.connect(db_path)
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        if "checked_tracks" not in tables:
            print(f"Table 'checked_tracks' not found in {db_path}.")
            return 0

        columns = {r[1] for r in conn.execute("PRAGMA table_info(checked_tracks)").fetchall()}
        has_v2_cols = "vibe_tags" in columns and "play_count" in columns

        total, added_total = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(added_to_playlist), 0) FROM checked_tracks"
        ).fetchone()

        print(f"=== Spotify Genre Agent DB Summary ({db_path}) ===")
        print(f"Total tracks evaluated : {total}")
        print(f"Total tracks added     : {added_total}")

        if "play_events" in tables:
            plays = conn.execute(
                "SELECT COUNT(*) FROM play_events WHERE source IN ('live', 'catch-up')"
            ).fetchone()[0]
            print(f"Play events recorded   : {plays}")
        if "track_embeddings" in tables:
            emb_count = conn.execute("SELECT COUNT(*) FROM track_embeddings").fetchone()[0]
            print(f"Stored embeddings      : {emb_count}")
        if "genre_corrections" in tables:
            corr_count = conn.execute("SELECT COUNT(*) FROM genre_corrections").fetchone()[0]
            print(f"Taste corrections      : {corr_count}")

        if total == 0:
            print("\nNo tracks classified yet.")
            return 0

        # Breakdown per genre / playlist
        print("\n--- Breakdown by Genre / Playlist ---")
        rows = conn.execute(
            """
            SELECT genre, playlist_name, COUNT(*) AS cnt,
                   COALESCE(SUM(added_to_playlist), 0) AS added_cnt
            FROM checked_tracks
            GROUP BY genre, playlist_name
            ORDER BY cnt DESC, genre ASC
            """
        ).fetchall()
        for genre, playlist_name, cnt, added_cnt in rows:
            genre_label = genre or "(empty)"
            playlist_label = playlist_name or "(none)"
            print(f"  {genre_label:<25} | {playlist_label:<32} | {cnt:>4} tracks ({added_cnt} added)")

        # Most recently classified tracks
        print(f"\n--- {recent_limit} Most Recently Classified Tracks ---")
        if has_v2_cols:
            recent_rows = conn.execute(
                """
                SELECT checked_at, name, artists, genre, confidence, playlist_name,
                       added_to_playlist, vibe_tags, play_count
                FROM checked_tracks
                ORDER BY checked_at DESC, rowid DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()
            for checked_at, name, artists, genre, confidence, playlist_name, added, vibe_tags, play_count in recent_rows:
                conf_str = f"{confidence:.2f}" if confidence is not None else " n/a"
                status = "added" if added else "exists"
                vibes = _format_vibes(vibe_tags)
                vibes_part = f" | vibes: {vibes}" if vibes else ""
                print(
                    f"  [{format_ts(checked_at)}] {name} - {artists} "
                    f"-> {genre or '(empty)'} ({conf_str}) | {playlist_name or '(none)'}"
                    f"{vibes_part} | plays={play_count or 0} [{status}]"
                )
        else:
            recent_rows = conn.execute(
                """
                SELECT checked_at, name, artists, genre, confidence, playlist_name, added_to_playlist
                FROM checked_tracks
                ORDER BY checked_at DESC, rowid DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()
            for checked_at, name, artists, genre, confidence, playlist_name, added in recent_rows:
                conf_str = f"{confidence:.2f}" if confidence is not None else " n/a"
                status = "added" if added else "exists"
                print(
                    f"  [{format_ts(checked_at)}] {name} - {artists} "
                    f"-> {genre or '(empty)'} ({conf_str}) | {playlist_name or '(none)'} [{status}]"
                )

        # Low-confidence or 'Other' tracks for manual review
        print(f"\n--- Needs Review (genre = 'Other' or confidence < {confidence_threshold:.2f}) ---")
        review_rows = conn.execute(
            """
            SELECT checked_at, name, artists, genre, confidence, playlist_name, reason
            FROM checked_tracks
            WHERE genre = 'Other'
               OR (confidence IS NOT NULL AND confidence < ?)
            ORDER BY COALESCE(confidence, -1.0) ASC, checked_at DESC
            """,
            (confidence_threshold,),
        ).fetchall()
        if not review_rows:
            print("  None — all classified tracks look confident.")
        else:
            for checked_at, name, artists, genre, confidence, playlist_name, reason in review_rows:
                conf_str = f"{confidence:.2f}" if confidence is not None else " n/a"
                print(
                    f"  [{format_ts(checked_at)}] {name} - {artists} "
                    f"-> {genre} ({conf_str}) | {playlist_name}"
                )
                if reason:
                    print(f"      Reason: {reason}")

        return 0
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect Spotify Genre Agent SQLite stats and review low-confidence tracks."
    )
    parser.add_argument(
        "--db",
        default=os.getenv("DB_PATH", "agent_state.db"),
        help="Path to the SQLite state database (default: agent_state.db or DB_PATH env var).",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=15,
        help="Number of most recent tracks to display (default: 15).",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.7,
        help="Flag tracks with confidence below this threshold (default: 0.7).",
    )
    args = parser.parse_args()
    return inspect_database(
        db_path=Path(args.db),
        recent_limit=args.recent,
        confidence_threshold=args.confidence_threshold,
    )


if __name__ == "__main__":
    raise SystemExit(main())
