from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.archaeology import (
    DEFAULT_HISTORY_DIR,
    DEFAULT_REPORT_PATH,
    compute_archaeology_report,
    export_archaeology_report,
    import_extended_history_files,
)
from src.db import StateDB
from src.logger import setup_logging

load_dotenv()


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Import Spotify Extended Streaming History JSON & run local archaeology.")
    parser.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR), help="Folder containing Streaming_History_Audio_*.json.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="Output Markdown report path.")
    parser.add_argument("--min-ms", type=int, default=30_000, help="Min ms_played for a valid play (default: 30000).")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    try:
        imp = import_extended_history_files(db, history_dir=Path(args.history_dir))
        print(
            f"\n=== Extended History Import ===\n"
            f"Files scanned : {imp['files']}\n"
            f"Rows seen     : {imp['rows_seen']}\n"
            f"Inserted      : {imp['inserted']} (duplicates skipped: {imp['duplicates_skipped']})"
        )
        rep = compute_archaeology_report(db, min_listen_ms=args.min_ms)
        out = export_archaeology_report(rep, output_path=Path(args.report))
        print(
            f"\n=== Lifetime Stats ===\n"
            f"Valid plays       : {rep['totals']['valid_plays']:,}\n"
            f"Total hours       : {rep['totals']['total_hours']:,.2f}\n"
            f"Rediscovery debt  : {len(rep['rediscovery_debt'])} track(s)\n"
            f"Burnout curves    : {len(rep['burnout_curves'])} artist(s)\n"
            f"Early skips (<10s): {len(rep['early_skips'])} track(s)\n"
            f"Report saved      : {out}"
        )
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
