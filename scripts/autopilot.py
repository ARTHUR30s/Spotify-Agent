from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.context_autopilot import (
    DEFAULT_RULES_PATH,
    DEFAULT_STATE_PATH,
    run_autopilot_tick,
    send_toast_notification,
)
from src.logger import setup_logging

load_dotenv()


def _build_simulated_window(sim_app: str) -> dict:
    low = sim_app.strip().lower()
    mapping = {
        "coding": {"process_name": "Code.exe", "title": "main.py - VS Code"},
        "gaming": {"process_name": "DeathStranding.exe", "title": "Death Stranding"},
        "call_active": {"process_name": "Discord.exe", "title": "Voice Connected"},
        "general": {"process_name": "explorer.exe", "title": "Desktop"},
    }
    if low in mapping:
        return mapping[low]
    return {"process_name": "", "title": sim_app}


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Context-aware Windows PC Autopilot (suggestion-first by default).")
    parser.add_argument("--mode", choices=("suggest", "control"), default="suggest", help="Run mode (default: suggest).")
    parser.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Path to autopilot_rules.json.")
    parser.add_argument("--state", default=str(DEFAULT_STATE_PATH), help="Output autopilot state JSON path.")
    parser.add_argument("--loop", action="store_true", help="Run continuously until Ctrl+C.")
    parser.add_argument("--interval", type=int, default=30, help="Seconds between polls in --loop mode (default: 30, min: 2).")
    parser.add_argument("--max-ticks", type=int, default=None, help="Optional max loop iterations before clean exit.")

    notify_group = parser.add_mutually_exclusive_group()
    notify_group.add_argument("--notify", action="store_true", help="Enable Windows toast notifications.")
    notify_group.add_argument("--no-notify", action="store_true", help="Disable Windows toast notifications.")
    parser.add_argument("--test-toast", action="store_true", help="Send one immediate test toast and exit.")

    parser.add_argument("--simulate-app", default=None, help="Dry-run override: coding, gaming, call_active, or custom title.")
    parser.add_argument("--simulate-weather", default=None, help="Dry-run override: rainy, clear, cloudy, hot, etc.")
    parser.add_argument("--simulate-calendar", default=None, help="Dry-run override: busy_focus, free, etc.")
    parser.add_argument("--simulate-time", default=None, help="Dry-run override: morning, afternoon, evening, night.")
    args = parser.parse_args(argv)

    if args.test_toast:
        ok, backend, msg = send_toast_notification("Autopilot Toast Test", "Windows toast backend is working.")
        status = "OK" if ok else "FAILED"
        print(f"[test-toast] {status} (backend={backend}): {msg}")
        return 0 if ok else 1

    notify_enabled = bool(args.notify) if not args.loop else (not args.no_notify)
    interval = max(2, int(args.interval))
    simulated = any(
        val is not None
        for val in (args.simulate_app, args.simulate_weather, args.simulate_calendar, args.simulate_time)
    )

    win_override = _build_simulated_window(args.simulate_app) if args.simulate_app is not None else None
    cal_override = (
        {"state": args.simulate_calendar, "active_event": "Simulated Event" if args.simulate_calendar == "busy_focus" else None, "note": "simulated"}
        if args.simulate_calendar is not None
        else None
    )

    def _run_once(last_key: str | None = None) -> dict:
        return run_autopilot_tick(
            rules_path=Path(args.rules),
            state_path=Path(args.state),
            mode=args.mode,
            daemon_mode=bool(args.loop and not simulated),
            notify=notify_enabled,
            simulated=simulated,
            window_info=win_override,
            weather_bucket=args.simulate_weather,
            calendar_info=cal_override,
            time_of_day_override=args.simulate_time,
            last_notified_key=last_key,
        )

    if not args.loop or simulated:
        state = _run_once()
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return 0

    ticks = 0
    last_key: str | None = None
    print(f"Autopilot daemon started (mode={args.mode}, interval={interval}s, notify={notify_enabled}). Press Ctrl+C to stop.")
    try:
        while True:
            state = _run_once(last_key=last_key)
            last_key = state.get("last_notified_key") or last_key
            rec = state["recommendation"]
            ctx = state["context"]
            ticks += 1
            print(
                f"[tick {ticks}] app={ctx['app_category']} ({ctx['process_name'] or 'unknown'}) "
                f"rule='{rec['matched_rule']}' -> '{rec['recommended_playlist']}' toast={state['toast_sent']}"
            )
            if args.max_ticks is not None and ticks >= int(args.max_ticks):
                print(f"Autopilot stopped cleanly after {ticks} tick(s).")
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nAutopilot daemon stopped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
