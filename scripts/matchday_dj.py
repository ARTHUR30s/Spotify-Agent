from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.logger import setup_logging
from src.matchday import DEFAULT_MATCHDAY_PATH, DEFAULT_MATCHDAY_STATE_PATH, run_matchday_check

load_dotenv()


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Matchday reactive DJ state checker (local config / .ics).")
    parser.add_argument("--config", default=str(DEFAULT_MATCHDAY_PATH), help="Path to watchlists/matchday.json.")
    parser.add_argument("--state", default=str(DEFAULT_MATCHDAY_STATE_PATH), help="Output matchday state JSON path.")
    args = parser.parse_args()

    state = run_matchday_check(config_path=Path(args.config), state_path=Path(args.state))
    print(json.dumps(state, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
