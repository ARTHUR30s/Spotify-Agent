from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.group_queue import (
    DEFAULT_EXPORTS_DIR,
    export_group_queue,
    parse_playlist_file_bytes,
    solve_fair_group_queue,
)
from src.logger import setup_logging


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="'No-Veto' Group Queue fairness solver (zero Spotify quota).")
    parser.add_argument("files", nargs="+", help="2-5 exported CSV/JSON playlist files.")
    parser.add_argument("--veto", default="", help="Comma-separated vetoed artists/tracks.")
    parser.add_argument("--limit", type=int, default=30, help="Target queue length (default: 30).")
    parser.add_argument("--output-dir", default=str(DEFAULT_EXPORTS_DIR), help="Export directory (default: exports/).")
    args = parser.parse_args()

    by_contrib: dict[str, list[dict]] = {}
    for fp_str in args.files[:5]:
        fp = Path(fp_str)
        by_contrib[fp.stem] = parse_playlist_file_bytes(fp.name, fp.read_bytes(), contributor=fp.stem)

    vetos = [v.strip() for v in args.veto.split(",") if v.strip()]
    res = solve_fair_group_queue(by_contrib, veto_terms=vetos, limit=args.limit)
    csv_p, m3u_p = export_group_queue(res, output_dir=Path(args.output_dir))
    print(f"\n=== Group Queue Built ({res['summary']['total_tracks']} tracks) ===")
    print(f"Overlap picks : {res['summary']['overlap_tracks']}")
    print(f"Vetoed dropped: {res['summary']['vetoed_removed']}")
    print(f"Per person    : {res['summary']['picks_per_contributor']}")
    print(f"Exported      : {csv_p}, {m3u_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
