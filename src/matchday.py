from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.context_autopilot import _parse_ics_ts, parse_ics_events
from src.logger import get_logger

load_dotenv()

logger = get_logger(__name__)

DEFAULT_MATCHDAY_PATH = Path("watchlists/matchday.json")
DEFAULT_MATCHDAY_STATE_PATH = Path("state/matchday_state.json")


def load_matchday_config(path: Path = DEFAULT_MATCHDAY_PATH) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"teams": [], "fixtures": []}


def evaluate_matchday_state(
    config: dict,
    fixtures: list[dict] | None = None,
    now_ts: int | None = None,
) -> dict:
    """
    Deterministic Matchday state machine:
      - pre_match (T-30m before kickoff) -> hype queue suggestion
      - live (kickoff to kickoff + 120m) -> matchday standby / halftime
      - post_match_win -> celebratory high-energy picks
      - post_match_loss / post_match_draw -> moody cooldown picks
      - idle -> no active match window
    """
    now = int(now_ts if now_ts is not None else time.time())
    all_fixtures = fixtures if fixtures is not None else (config.get("fixtures") or [])
    teams_cfg = {t.get("name", "").lower(): t for t in (config.get("teams") or [])}

    for fx in all_fixtures:
        team_name = str(fx.get("team") or "")
        team_meta = teams_cfg.get(team_name.lower(), {})
        kickoff = int(fx.get("kickoff_epoch") or 0)
        if not kickoff:
            continue
        status = str(fx.get("status") or "").lower()
        result = str(fx.get("result") or "").lower()

        if kickoff - 1800 <= now < kickoff:
            return {
                "state": "pre_match",
                "team": team_name,
                "opponent": fx.get("opponent", ""),
                "playlist": team_meta.get("pre_match_playlist", "Concrete Verse · Hip-Hop"),
                "mood": "hype pre-match warm-up",
                "updated_at": now,
            }
        if kickoff <= now <= kickoff + 7200 and status != "finished":
            return {
                "state": "live",
                "team": team_name,
                "opponent": fx.get("opponent", ""),
                "playlist": team_meta.get("halftime_playlist", "On Loop · Rotation"),
                "mood": "live match standby / halftime",
                "updated_at": now,
            }
        if (status == "finished" or kickoff + 7200 < now) and now <= kickoff + 21600:
            if result == "win":
                return {
                    "state": "post_match_win",
                    "team": team_name,
                    "opponent": fx.get("opponent", ""),
                    "playlist": team_meta.get("win_playlist", "Gloss & Stereo · Pop"),
                    "mood": "celebratory high-energy",
                    "updated_at": now,
                }
            if result in ("loss", "draw"):
                return {
                    "state": f"post_match_{result}",
                    "team": team_name,
                    "opponent": fx.get("opponent", ""),
                    "playlist": team_meta.get("cooldown_playlist", "Velvet Hours · R&B"),
                    "mood": "moody post-match cooldown",
                    "updated_at": now,
                }

    return {"state": "idle", "team": None, "opponent": "", "playlist": None, "mood": "none", "updated_at": now}


def load_fixtures_from_ics(ics_path: str | Path) -> list[dict]:
    p = Path(ics_path)
    if not p.exists():
        return []
    fixtures: list[dict] = []
    for ev in parse_ics_events(p.read_text(encoding="utf-8", errors="replace")):
        ko = _parse_ics_ts(ev.get("dtstart", ""))
        if not ko:
            continue
        fixtures.append({"team": ev.get("summary", ""), "opponent": "", "kickoff_epoch": ko, "status": "scheduled", "result": ""})
    return fixtures


def fetch_football_data_fixtures(team_id: int | None = None, api_key: str | None = None) -> list[dict]:
    """Optional API adapter gated on FOOTBALL_DATA_API_KEY (graceful skip when unset)."""
    key = (os.getenv("FOOTBALL_DATA_API_KEY", "") if api_key is None else api_key).strip()
    if not key or not team_id:
        return []
    try:
        resp = requests.get(
            f"https://api.football-data.org/v4/teams/{team_id}/matches",
            headers={"X-Auth-Token": key},
            params={"limit": 5},
            timeout=10,
        )
        resp.raise_for_status()
        out: list[dict] = []
        for m in resp.json().get("matches", []):
            utc_date = str(m.get("utcDate") or "")
            ko = _parse_ics_ts(utc_date.replace("-", "").replace(":", "").split(".")[0]) if utc_date else 0
            out.append({
                "team": (m.get("homeTeam") or {}).get("name", ""),
                "opponent": (m.get("awayTeam") or {}).get("name", ""),
                "kickoff_epoch": ko,
                "status": str(m.get("status") or "").lower(),
                "result": "",
            })
        return out
    except Exception as exc:
        logger.debug("football-data lookup skipped: %s", exc)
        return []


def run_matchday_check(
    config_path: Path = DEFAULT_MATCHDAY_PATH,
    state_path: Path = DEFAULT_MATCHDAY_STATE_PATH,
    now_ts: int | None = None,
) -> dict:
    cfg = load_matchday_config(config_path)
    fixtures = list(cfg.get("fixtures") or [])
    ics_env = os.getenv("MATCHDAY_CALENDAR_ICS_PATH", "").strip()
    if ics_env:
        fixtures.extend(load_fixtures_from_ics(ics_env))
    state = evaluate_matchday_state(cfg, fixtures=fixtures, now_ts=now_ts)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state
