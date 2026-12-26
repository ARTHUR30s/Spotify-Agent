from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.logger import get_logger

load_dotenv()

logger = get_logger(__name__)

DEFAULT_RULES_PATH = Path("watchlists/autopilot_rules.json")
DEFAULT_STATE_PATH = Path("state/autopilot_state.json")
WEATHER_CACHE_PATH = Path("state/weather_cache.json")
WEATHER_CACHE_TTL_S = 3600
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_toast_failure_logged = False


def _resolve_process_name(pid: int) -> str:
    """
    Resolves a process executable basename (e.g., 'Code.exe') from PID.
    Tries `psutil` first, then pure `ctypes` QueryFullProcessImageNameW on Windows.
    Gracefully returns '' on elevated/protected/non-Windows contexts.
    """
    if not pid or pid <= 0:
        return ""

    try:
        import psutil

        name = psutil.Process(int(pid)).name()
        if name:
            return str(name)
    except ImportError:
        pass
    except Exception:
        pass

    if sys.platform == "win32":
        handle = None
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return ""
            buf_len = ctypes.c_ulong(1024)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len))
            if ok and buf.value:
                return Path(buf.value).name
        except Exception:
            return ""
        finally:
            if handle:
                try:
                    ctypes.windll.kernel32.CloseHandle(handle)
                except Exception:
                    pass
    return ""


def get_active_window_info() -> dict:
    """
    Windows foreground window title + executable name detector.
    Inspects ONLY the foreground window so minimized tray apps (Discord/Steam)
    do not trigger false positives.
    """
    title = ""
    process_name = ""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value
                pid = ctypes.c_ulong()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value:
                    process_name = _resolve_process_name(int(pid.value))
        except Exception as exc:
            logger.debug("Foreground window lookup skipped: %s", exc)
    return {"title": title, "process_name": process_name}


def classify_app_category(process_name: str, window_title: str, rules: dict | None = None) -> str:
    proc = (process_name or "").lower()
    title = (window_title or "").lower()
    cats = (rules or {}).get("app_keywords") or {
        "call_active": ["discord", "zoom", "teams", "ms-teams", "slack huddle"],
        "coding": ["code.exe", "pycharm", "cursor", "windowsterminal", "powershell", "wt.exe", "neovim"],
        "gaming": ["cyberpunk", "death stranding", "gta", "elden ring", "steam", "valorant", "fc 25", "eafc"],
    }
    for cat in ("call_active", "coding", "gaming"):
        kws = [str(k).lower() for k in cats.get(cat, [])]
        if any(kw in proc or kw in title for kw in kws):
            return cat
    return "general"


def parse_weather_bucket(payload: dict) -> str:
    """Maps Open-Meteo current_weather payload to a simple mood bucket."""
    cw = payload.get("current_weather") or payload.get("current") or {}
    code = int(cw.get("weathercode", cw.get("weather_code", 0)) or 0)
    is_day = int(cw.get("is_day", 1) if cw.get("is_day") is not None else 1)
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99):
        return "rainy"
    if code in (71, 73, 75, 77, 85, 86):
        return "snowy"
    if code in (45, 48):
        return "foggy"
    if is_day == 0:
        return "clear_night"
    if code in (1, 2, 3):
        return "cloudy"
    return "sunny"


def fetch_weather_info(
    lat: float | None = None,
    lon: float | None = None,
    cache_path: Path = WEATHER_CACHE_PATH,
    now_ts: int | None = None,
) -> dict:
    """Fetches Open-Meteo weather (no API key required) with 60-minute cache and diagnostics."""
    now = int(now_ts if now_ts is not None else time.time())
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if now - int(cached.get("fetched_at", 0)) < WEATHER_CACHE_TTL_S:
                return {
                    "bucket": str(cached.get("bucket", "unknown")),
                    "temp_c": cached.get("temp_c"),
                    "note": str(cached.get("note", "cached")),
                }
        except (OSError, ValueError):
            pass

    raw_lat = str(lat if lat is not None else os.getenv("OPEN_METEO_LAT", "")).strip()
    raw_lon = str(lon if lon is not None else os.getenv("OPEN_METEO_LON", "")).strip()
    if raw_lat == "" or raw_lon == "":
        return {"bucket": "unknown", "temp_c": None, "note": "OPEN_METEO_LAT/LON not set"}

    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": raw_lat, "longitude": raw_lon, "current_weather": "true"},
            timeout=8,
        )
        resp.raise_for_status()
        payload = resp.json()
        bucket = parse_weather_bucket(payload)
        cw = payload.get("current_weather") or payload.get("current") or {}
        temp_c = cw.get("temperature")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"fetched_at": now, "bucket": bucket, "temp_c": temp_c, "note": "ok"}, ensure_ascii=False),
            encoding="utf-8",
        )
        return {"bucket": bucket, "temp_c": temp_c, "note": "ok"}
    except Exception as exc:
        logger.debug("Open-Meteo weather lookup skipped: %s", exc)
        return {"bucket": "unknown", "temp_c": None, "note": f"weather fetch failed: {exc}"}


def fetch_weather_bucket(
    lat: float | None = None,
    lon: float | None = None,
    cache_path: Path = WEATHER_CACHE_PATH,
    now_ts: int | None = None,
) -> str:
    """Backward-compatible wrapper returning only the weather bucket string."""
    return str(fetch_weather_info(lat=lat, lon=lon, cache_path=cache_path, now_ts=now_ts)["bucket"])


def parse_ics_events(ics_text: str) -> list[dict]:
    """Minimal dependency-free RFC 5545 VEVENT parser for local .ics calendars."""
    events: list[dict] = []
    current: dict | None = None
    for raw_line in (ics_text or "").splitlines():
        line = raw_line.strip()
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT" and current is not None:
            if current.get("summary") or current.get("dtstart"):
                events.append(current)
            current = None
        elif current is not None and ":" in line:
            key, val = line.split(":", 1)
            base_key = key.split(";", 1)[0].upper()
            if base_key in ("SUMMARY", "DTSTART", "DTEND", "DESCRIPTION"):
                current[base_key.lower()] = val.strip()
    return events


def _parse_ics_ts(val: str) -> int:
    clean = (val or "").strip()
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%dT%H%M%S", "%Y%m%d"):
        try:
            return int(datetime.strptime(clean, fmt).timestamp())
        except ValueError:
            continue
    return 0


def get_calendar_state(ics_path: str | Path | None = None, now_ts: int | None = None) -> dict:
    """Checks local .ics calendar for active/upcoming focus/exam/deadline blocks."""
    path_str = str(ics_path or os.getenv("LOCAL_CALENDAR_ICS_PATH", "")).strip()
    if not path_str:
        return {"state": "unknown", "active_event": None, "note": "LOCAL_CALENDAR_ICS_PATH not set"}
    p = Path(path_str)
    if not p.exists():
        return {"state": "unknown", "active_event": None, "note": f"ICS file not found: {path_str}"}

    now = int(now_ts if now_ts is not None else time.time())
    busy_kws = ("exam", "deadline", "meeting", "interview", "call", "standup", "study", "focus")
    try:
        events = parse_ics_events(p.read_text(encoding="utf-8", errors="replace"))
    except OSError as exc:
        return {"state": "unknown", "active_event": None, "note": f"ICS read failed: {exc}"}

    for ev in events:
        start = _parse_ics_ts(ev.get("dtstart", ""))
        end = _parse_ics_ts(ev.get("dtend", "")) or (start + 3600 if start else 0)
        if start and start <= now <= end:
            summary = ev.get("summary", "")
            is_busy = any(kw in summary.lower() for kw in busy_kws)
            return {"state": "busy_focus" if is_busy else "event_active", "active_event": summary, "note": "ok"}
    return {"state": "free", "active_event": None, "note": "ok"}


def load_autopilot_rules(rules_path: Path = DEFAULT_RULES_PATH) -> dict:
    if rules_path.exists():
        try:
            return json.loads(rules_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"app_keywords": {}, "rules": []}


def _rule_matches(cond: dict, app_category: str, weather_bucket: str, calendar_state: str, time_of_day: str) -> bool:
    if cond.get("app_category") and cond["app_category"] != app_category:
        return False
    if cond.get("weather_bucket") and cond["weather_bucket"] != weather_bucket:
        return False
    if cond.get("calendar_state") and cond["calendar_state"] != calendar_state:
        return False
    if cond.get("time_of_day"):
        wanted = cond["time_of_day"]
        if wanted == "night" and time_of_day in ("late_night", "night"):
            return True
        if wanted == "late_night" and time_of_day in ("late_night", "night"):
            return True
        if wanted != time_of_day:
            return False
    return True


def evaluate_context_rule(
    *,
    app_category: str,
    weather_bucket: str,
    calendar_state: str,
    time_of_day: str,
    rules: dict,
) -> dict:
    """
    Evaluates ALL matching rules and ranks by:
      1. Explicit `priority` (integer; default 100 for `call_active`, else 0)
      2. Specificity (more condition keys in `when` wins ties)
      3. Declaration order in rules file
    Returns the winning recommendation plus `all_matched_rules`.
    """
    matches: list[tuple[tuple[int, int, int], dict]] = []
    for idx, rule in enumerate(rules.get("rules", [])):
        cond = rule.get("when") or {}
        if not _rule_matches(cond, app_category, weather_bucket, calendar_state, time_of_day):
            continue
        is_call = 1 if cond.get("app_category") == "call_active" else 0
        default_prio = 100 if is_call else 0
        prio = int(rule.get("priority", default_prio))
        specificity = len(cond)
        matches.append(((prio, specificity, -idx), rule))

    if not matches:
        return {
            "matched_rule": "default",
            "recommended_playlist": "On Loop · Rotation",
            "mood": "balanced",
            "action": "suggest",
            "all_matched_rules": [],
        }

    matches.sort(key=lambda pair: pair[0], reverse=True)
    winner = matches[0][1]
    all_names = [str(r.get("name", "rule")) for _, r in matches]
    return {
        "matched_rule": winner.get("name", "rule"),
        "recommended_playlist": winner.get("playlist", "On Loop · Rotation"),
        "mood": winner.get("mood", "balanced"),
        "action": winner.get("action", "suggest"),
        "all_matched_rules": all_names,
    }


def current_time_of_day(hour: int | None = None) -> str:
    h = datetime.now().hour if hour is None else int(hour)
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 17:
        return "afternoon"
    if 17 <= h < 22:
        return "evening"
    return "late_night"


def notification_key(decision: dict) -> str:
    return f"{decision.get('matched_rule', '')}|{decision.get('recommended_playlist', '')}|{decision.get('action', '')}"


def send_toast_notification(title: str, body: str) -> tuple[bool, str, str]:
    """
    Sends a Windows toast notification safely without shell-interpolating untrusted titles.
    Tries `winotify` first; falls back to built-in PowerShell WinRT toast via env vars.

    Returns:
        (ok, backend_name, detail_message)
    """
    global _toast_failure_logged
    clean_title = str(title or "Spotify Autopilot")[:120]
    clean_body = str(body or "")[:240]

    # Backend 1: winotify (optional lightweight package)
    try:
        from winotify import Notification

        toast = Notification(app_id="Spotify Agent Autopilot", title=clean_title, msg=clean_body)
        toast.show()
        return True, "winotify", "ok"
    except ImportError:
        pass
    except Exception as exc:
        if not _toast_failure_logged:
            logger.warning("winotify toast failed (%s); falling back to PowerShell WinRT.", exc)

    # Backend 2: Built-in PowerShell WinRT toast (env vars + XML escaping — zero injection)
    if sys.platform == "win32":
        ps_script = (
            "$ErrorActionPreference = 'Stop'; "
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null; "
            "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null; "
            "$t = [System.Security.SecurityElement]::Escape($env:AP_TOAST_TITLE); "
            "$b = [System.Security.SecurityElement]::Escape($env:AP_TOAST_BODY); "
            "$xmlStr = \"<toast><visual><binding template='ToastGeneric'><text>$t</text><text>$b</text></binding></visual></toast>\"; "
            "$doc = New-Object Windows.Data.Xml.Dom.XmlDocument; "
            "$doc.LoadXml($xmlStr); "
            "$toast = [Windows.UI.Notifications.ToastNotification]::new($doc); "
            "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Windows PowerShell').Show($toast)"
        )
        env = {**os.environ, "AP_TOAST_TITLE": clean_title, "AP_TOAST_BODY": clean_body}
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                env=env,
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0:
                return True, "powershell_winrt", "ok"
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[0]
            if not _toast_failure_logged:
                logger.warning("Toast notification failed (powershell_winrt): %s", err)
                _toast_failure_logged = True
            return False, "powershell_winrt", err
        except Exception as exc:
            if not _toast_failure_logged:
                logger.warning("Toast notification failed (powershell_winrt): %s", exc)
                _toast_failure_logged = True
            return False, "powershell_winrt", str(exc)

    return False, "unsupported_os", "toast notifications are only available on Windows"


def maybe_execute_playback_control(mode: str, decision: dict, db_path: str | Path = "agent_state.db") -> str:
    """
    Strictly gated playback action helper. Never runs unless mode=='control' AND
    AUTOPILOT_CONTROL_PLAYBACK=true AND Spotify cooldown is clear.
    """
    if mode != "control":
        return "suggest_only"
    allow_control = os.getenv("AUTOPILOT_CONTROL_PLAYBACK", "false").strip().lower() in ("1", "true", "yes", "on")
    if not allow_control:
        return "blocked_env_disabled"
    if decision.get("action") != "pause_if_control":
        return "no_control_action"

    from src.db import StateDB
    from src.spotify import SpotifyClient, SpotifyQuotaError

    db = StateDB(str(db_path))
    try:
        sp = SpotifyClient(db=db)
        if sp.get_cooldown_until() > int(time.time()):
            return "blocked_cooldown"
        try:
            sp._request("PUT", "/me/player/pause")
            return "paused"
        except SpotifyQuotaError:
            return "blocked_cooldown"
        except Exception as exc:
            logger.debug("Playback pause skipped: %s", exc)
            return "control_error"
    finally:
        db.close()


def _read_prev_state(state_path: Path) -> dict:
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


def run_autopilot_tick(
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    mode: str = "suggest",
    daemon_mode: bool = False,
    notify: bool = False,
    simulated: bool = False,
    window_info: dict | None = None,
    weather_bucket: str | None = None,
    calendar_info: dict | None = None,
    time_of_day_override: str | None = None,
    last_notified_key: str | None = None,
    notifier=None,
) -> dict:
    now = int(time.time())
    rules = load_autopilot_rules(rules_path)
    win = window_info if window_info is not None else get_active_window_info()
    app_cat = classify_app_category(win.get("process_name", ""), win.get("title", ""), rules=rules)

    if weather_bucket is not None:
        w_info = {"bucket": weather_bucket, "temp_c": None, "note": "simulated" if simulated else "override"}
    else:
        w_info = fetch_weather_info()

    if calendar_info is not None:
        cal = {"state": calendar_info.get("state", "unknown"), "active_event": calendar_info.get("active_event"), "note": calendar_info.get("note", "simulated" if simulated else "override")}
    else:
        cal = get_calendar_state()

    tod = time_of_day_override or current_time_of_day()
    decision = evaluate_context_rule(
        app_category=app_cat,
        weather_bucket=w_info["bucket"],
        calendar_state=cal["state"],
        time_of_day=tod,
        rules=rules,
    )
    allow_control = os.getenv("AUTOPILOT_CONTROL_PLAYBACK", "false").strip().lower() in ("1", "true", "yes", "on")

    prev_state = {} if simulated else _read_prev_state(state_path)
    prev_key = last_notified_key if last_notified_key is not None else str(prev_state.get("last_notified_key") or "")
    curr_key = notification_key(decision)
    changed = curr_key != prev_key
    last_change_at = now if changed else int(prev_state.get("last_change_at") or now)

    toast_sent = False
    new_notified_key = prev_key
    if notify and (changed or simulated):
        fn = notifier or send_toast_notification
        playlist_part = decision["recommended_playlist"] or decision["mood"]
        body = f"{decision['matched_rule']} → {playlist_part}"
        ok, _, _ = fn("Spotify Autopilot", body)
        toast_sent = bool(ok)
        if not simulated:
            new_notified_key = curr_key
    elif not simulated and not prev_key:
        new_notified_key = curr_key if notify else ""

    control_result = "simulated_skipped" if simulated else maybe_execute_playback_control(mode, decision)

    state = {
        "updated_at": now,
        "last_change_at": last_change_at,
        "mode": mode,
        "daemon_mode": bool(daemon_mode),
        "simulated": bool(simulated),
        "playback_control_allowed": allow_control,
        "control_result": control_result,
        "last_notified_key": new_notified_key,
        "toast_sent": toast_sent,
        "context": {
            "app_category": app_cat,
            "process_name": win.get("process_name", ""),
            "window_title": win.get("title", "")[:80],
            "weather_bucket": w_info["bucket"],
            "weather_temp_c": w_info.get("temp_c"),
            "weather_note": w_info.get("note", ""),
            "calendar_state": cal["state"],
            "calendar_note": cal.get("note", ""),
            "active_event": cal.get("active_event"),
            "time_of_day": tod,
        },
        "recommendation": decision,
    }

    if not simulated:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state
