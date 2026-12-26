from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.branding import (
    DISCOVERY_KEY,
    FOLDER_ACCENTS,
    FOLDER_CLEANUP_QUEUE,
    FOLDER_COLLECTIONS,
    FOLDER_MY_SOUND,
    FOLDER_PINNED,
    FOLDER_PRE_AGENT_REVIEW,
    HEAVY_ROTATION_KEY,
    INBOX_KEY,
    MIN_PLAYLIST_TRACKS_FOR_FOLDER,
    BrandSpec,
    build_consolidation_recommendations,
    format_archive_name,
    get_brand_spec,
    is_known_agent_playlist_name,
    normalize_preset,
    resolve_legacy_key,
    sync_playlist_cover,
)
from src.classifier import map_legacy_genre
from src.db import StateDB
from src.logger import get_logger
from src.spotify import SpotifyClient, SpotifyQuotaError

load_dotenv()

logger = get_logger(__name__)

BACKUPS_DIR = Path("backups")
BLUEPRINT_PATH = Path("FOLDER_BLUEPRINT.md")
OVERLAP_THRESHOLD = 0.65

_SUFFIX_RE = re.compile(
    r"\s*[\(\[](?:[^)\]]*(?:remaster|single version|album version|radio edit|live|deluxe|bonus|explicit|clean|acoustic|edit|version|mono|stereo)[^)\]]*)[\)\]]\s*",
    re.IGNORECASE,
)
_DASH_SUFFIX_RE = re.compile(
    r"\s*-\s*(?:\d{4}\s+)?(?:remaster(?:ed)?|single version|album version|radio edit|live|mono|stereo|acoustic).*$",
    re.IGNORECASE,
)
_GENERIC_NAME_RE = re.compile(r"^my playlist\s*#?\d*$", re.IGNORECASE)
_VALID_TRACK_URI_RE = re.compile(r"^spotify:track:[A-Za-z0-9]{10,}$")


def is_editable_playlist(pl: dict, current_user_id: str) -> bool:
    """Returns True only if the authenticated user owns the playlist or it is collaborative."""
    if not current_user_id:
        return True
    owner_id = (pl.get("owner_id") or "").strip()
    return owner_id == current_user_id or bool(pl.get("collaborative", False))


def extract_valid_track_uris(tracks: list[dict], playlist_name: str) -> tuple[list[str], list[str]]:
    """
    Validates tracks strictly to replaceable Spotify track URIs, skipping local files,
    blank/None IDs, episodes, or malformed URIs with a warning.
    """
    uris: list[str] = []
    ids: list[str] = []
    skipped = 0
    for track in tracks:
        if not track or track.get("is_local"):
            skipped += 1
            continue
        tid = str(track.get("id") or "").strip()
        raw_uri = str(track.get("uri") or "").strip()
        uri = raw_uri or (f"spotify:track:{tid}" if tid else "")
        if not _VALID_TRACK_URI_RE.match(uri):
            skipped += 1
            continue
        uris.append(uri)
        ids.append(tid or uri.split(":", 2)[2])
    if skipped:
        logger.warning(
            "[organizer] Skipped %d unreplaceable/non-track item(s) in '%s'.",
            skipped,
            playlist_name,
        )
    return uris, ids


def build_spotify_playlist_url(playlist_id: str) -> str:
    return f"https://open.spotify.com/playlist/{playlist_id}"


def parse_protected_playlists(raw: str | None = None) -> set[str]:
    source = raw if raw is not None else os.getenv("PROTECTED_PLAYLISTS", "")
    return {item.strip().lower() for item in source.split(",") if item.strip()}


def get_effective_protected_set(db: StateDB | None = None, raw_env: str | None = None) -> set[str]:
    """Merges .env PROTECTED_PLAYLISTS (names or IDs) with SQLite protected_playlists."""
    merged = parse_protected_playlists(raw_env)
    if db is not None:
        merged.update(db.get_protected_playlist_tokens())
    return merged


def normalize_track_signature(name: str, artists: str) -> tuple[str, str]:
    clean_title = _SUFFIX_RE.sub(" ", name or "")
    clean_title = _DASH_SUFFIX_RE.sub("", clean_title)
    clean_title = re.sub(r"[^a-z0-9]+", " ", clean_title.lower()).strip()
    primary_artist = (artists or "").split(",", 1)[0]
    clean_artist = re.sub(r"[^a-z0-9]+", " ", primary_artist.lower()).strip()
    return clean_title, clean_artist


def find_duplicates(tracks: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Separates ordered playlist tracks into (unique_tracks, exact_duplicates, near_duplicates).
    Exact duplicates match track['id']. Near-duplicates share normalized title + primary artist
    with a different track ID (flagged separately for human review — never auto-deleted).
    """
    seen_ids: set[str] = set()
    seen_sigs: dict[tuple[str, str], dict] = {}
    unique: list[dict] = []
    exact_dupes: list[dict] = []
    near_dupes: list[dict] = []

    for track in tracks:
        tid = track["id"]
        if tid in seen_ids:
            exact_dupes.append(track)
            continue
        seen_ids.add(tid)
        unique.append(track)

        sig = normalize_track_signature(track["name"], track["artists"])
        if sig[0] and sig[1]:
            if sig in seen_sigs:
                near_dupes.append({"kept": seen_sigs[sig], "candidate": track})
            else:
                seen_sigs[sig] = track

    return unique, exact_dupes, near_dupes


def sort_tracks(tracks: list[dict], mode: str, db: StateDB | None = None) -> list[dict]:
    if mode == "artist":
        return sorted(tracks, key=lambda t: (t.get("artists", "").lower(), t.get("name", "").lower()))
    if mode == "play_count" and db is not None:
        meta = {t["id"]: t for t in db.get_all_tracks()}
        return sorted(
            tracks,
            key=lambda t: (-meta.get(t["id"], {}).get("play_count", 0), t.get("name", "").lower()),
        )
    if mode == "recent" and db is not None:
        meta = {t["id"]: t for t in db.get_all_tracks()}
        return sorted(
            tracks,
            key=lambda t: (-(meta.get(t["id"], {}).get("last_played_at") or 0), t.get("name", "").lower()),
        )
    return tracks


@dataclass
class AuditReport:
    preset: str
    playlists: list[dict] = field(default_factory=list)
    exact_duplicates: dict[str, list[dict]] = field(default_factory=dict)
    near_duplicates: dict[str, list[dict]] = field(default_factory=dict)
    overlap_pairs: list[dict] = field(default_factory=list)
    generic_names: list[dict] = field(default_factory=list)
    consolidation_recs: list[dict] = field(default_factory=list)
    brand_actions: list[dict] = field(default_factory=list)
    triage_actions: list[dict] = field(default_factory=list)
    protected_skipped: list[str] = field(default_factory=list)
    read_only_skipped: list[str] = field(default_factory=list)
    covers_uploaded: int = 0
    covers_skipped_unchanged: int = 0
    covers_failed: list[dict] = field(default_factory=list)
    grouped_sections: dict[str, list[dict]] = field(default_factory=dict)
    snapshot_path: str | None = None


def create_snapshot(
    db: StateDB,
    spotify: SpotifyClient,
    playlists: list[dict],
    items_by_id: dict[str, list[dict]],
    output_dir: Path = BACKUPS_DIR,
) -> Path:
    """Writes a full JSON snapshot of affected playlists and ordered track URIs for rollback."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_path = output_dir / f"snapshot_{ts}.json"

    payload = {
        "created_at": int(time.time()),
        "playlists": [
            {
                "id": pl["id"],
                "name": pl["name"],
                "description": pl.get("description", ""),
                "public": bool(pl.get("public", False)),
                "track_uris": [t.get("uri") or f"spotify:track:{t['id']}" for t in items_by_id.get(pl["id"], [])],
                "track_ids": [t["id"] for t in items_by_id.get(pl["id"], [])],
            }
            for pl in playlists
        ],
    }
    snap_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = f"{len(payload['playlists'])} playlist(s) snapshotted"
    db.record_library_snapshot(str(snap_path), summary)
    logger.info("Saved library snapshot: %s (%s)", snap_path, summary)
    return snap_path


def restore_snapshot(spotify: SpotifyClient, snapshot_path: str | Path) -> int:
    """Restores owned/collaborative playlist metadata and track order from a snapshot JSON file."""
    path = Path(snapshot_path)
    if not path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {path}")

    current_user_id = spotify.get_current_user_id()
    live_by_id = {pl["id"]: pl for pl in spotify.get_all_playlists_detailed()}

    data = json.loads(path.read_text(encoding="utf-8"))
    restored = 0
    for pl in data.get("playlists", []):
        pl_id = pl["id"]
        live_pl = live_by_id.get(pl_id)
        if live_pl and not is_editable_playlist(live_pl, current_user_id):
            logger.info("Skipping read-only/followed playlist '%s' during restore.", pl.get("name"))
            continue
        spotify.update_playlist_details(
            pl_id,
            name=pl.get("name"),
            description=pl.get("description"),
            public=pl.get("public"),
        )
        spotify.replace_playlist_items(
            pl_id,
            track_uris=pl.get("track_uris", []),
            track_ids=pl.get("track_ids", []),
        )
        restored += 1
        logger.info("Restored playlist '%s' (%d tracks).", pl.get("name"), len(pl.get("track_uris", [])))
    return restored


def _build_audit_and_plan(
    db: StateDB,
    spotify: SpotifyClient,
    preset: str | None = None,
    min_tracks_for_folder: int = MIN_PLAYLIST_TRACKS_FOR_FOLDER,
    protected: set[str] | None = None,
    include_triage: bool = False,
) -> tuple[AuditReport, list[dict], dict[str, list[dict]]]:
    resolved_preset = normalize_preset(preset)
    protected_set = protected if protected is not None else get_effective_protected_set(db)
    current_user_id = spotify.get_current_user_id()

    playlists = spotify.get_all_playlists_detailed()
    items_by_id: dict[str, list[dict]] = {}
    id_sets: dict[str, set[str]] = {}

    report = AuditReport(preset=resolved_preset, playlists=playlists)

    for pl in playlists:
        pl_id = pl["id"]
        pl_name = pl["name"]
        is_protected = pl_id.lower() in protected_set or pl_name.lower() in protected_set
        is_editable = is_editable_playlist(pl, current_user_id)
        is_owned = (not current_user_id) or (pl.get("owner_id") or "").strip() == current_user_id
        is_followed = not is_editable or not is_owned
        if is_protected:
            report.protected_skipped.append(pl_name)
        if is_followed:
            report.read_only_skipped.append(pl_name)

        tracks = spotify.get_playlist_items_detailed(pl_id)
        items_by_id[pl_id] = tracks
        pl["track_count"] = len(tracks)

        _, exact_dupes, near_dupes = find_duplicates(tracks)
        if exact_dupes and not is_followed and not is_protected:
            report.exact_duplicates[pl_name] = exact_dupes
        if near_dupes and not is_followed and not is_protected:
            report.near_duplicates[pl_name] = near_dupes
        id_sets[pl_id] = {t["id"] for t in tracks}

        if _GENERIC_NAME_RE.match(pl_name) and not is_followed:
            report.generic_names.append(pl)

        # Match registry first, then legacy Auto:/Vibe:/preset name
        reg = db.get_registered_playlist_by_id(pl_id)
        internal_key = reg["internal_key"] if reg else resolve_legacy_key(pl_name)

        if internal_key and not is_followed and not is_protected and not pl_name.startswith("OLD — "):
            spec = get_brand_spec(internal_key, preset=resolved_preset)
            report.brand_actions.append({
                "playlist_id": pl_id,
                "internal_key": internal_key,
                "old_name": pl_name,
                "new_name": spec.display_name,
                "folder_group": spec.folder_group,
                "catalog_code": spec.catalog_code,
                "description": spec.description,
                "accent_hex": spec.accent_hex,
                "spec": spec,
                "needs_rename": pl_name != spec.display_name,
                "needs_desc": pl.get("description", "") != spec.description,
                "existing_cover_hash": reg["cover_hash"] if reg else "",
            })
        elif (
            include_triage
            and not is_followed
            and not is_protected
            and not pl_name.startswith("OLD — ")
            and not is_known_agent_playlist_name(pl_name)
            and _GENERIC_NAME_RE.match(pl_name)
            and tracks
        ):
            report.triage_actions.append({
                "playlist_id": pl_id,
                "old_name": pl_name,
                "archive_name": format_archive_name(pl_name, resolved_preset),
                "track_count": len(tracks),
            })

    # Overlap detection (Jaccard similarity >= 0.65)
    for i in range(len(playlists)):
        for j in range(i + 1, len(playlists)):
            a, b = playlists[i], playlists[j]
            set_a, set_b = id_sets[a["id"]], id_sets[b["id"]]
            union_len = len(set_a | set_b)
            if union_len == 0:
                continue
            jaccard = len(set_a & set_b) / union_len
            if jaccard >= OVERLAP_THRESHOLD:
                report.overlap_pairs.append({
                    "a": a["name"],
                    "b": b["name"],
                    "similarity": round(jaccard, 2),
                    "shared": len(set_a & set_b),
                })

    report.consolidation_recs = build_consolidation_recommendations(
        playlists,
        min_tracks=min_tracks_for_folder,
    )
    return report, playlists, items_by_id


def sort_my_sound_entries(entries: list[dict]) -> list[dict]:
    """
    Orders `01 · MY SOUND` by listening habit (not alphabetical):
    1. Core genres sorted by descending 30-day play_events, tie-broken by track count, then name.
    2. Any other non-system studio playlist (e.g., vibes if enabled).
    3. Fresh Press · Radar (discovery:radar) near the bottom.
    4. Inbox · Gathering (system:inbox) strictly last.
    """
    def _sort_key(item: dict) -> tuple[int, int, int, str]:
        key = item.get("internal_key", "")
        if key == INBOX_KEY:
            tier = 3
        elif key == DISCOVERY_KEY:
            tier = 2
        elif key.startswith("genre:"):
            tier = 0
        else:
            tier = 1
        plays = int(item.get("plays_30d", 0) or 0)
        count = int(item.get("count", 0) or 0)
        return (tier, -plays, -count, item.get("name", "").lower())

    return sorted(entries, key=_sort_key)


def build_pinned_recommendations(
    my_sound_entries: list[dict],
    heavy_rotation_entry: dict | None = None,
    max_pins: int = 4,
) -> list[dict]:
    """Returns up to 4 recommended pins for Spotify's top slots."""
    recs: list[dict] = [
        {"name": "Liked Songs", "count": None, "note": "Always pinned (Spotify native)"},
    ]
    if heavy_rotation_entry:
        recs.append({
            **heavy_rotation_entry,
            "note": "Heavy Rotation (eligible — dark ember cover)",
        })
    else:
        recs.append({
            "name": "On Loop · Rotation",
            "count": None,
            "note": "Pin once eligible (≥3 tracks with ≥3 plays/14d)",
        })

    core_genres = [e for e in my_sound_entries if e.get("internal_key", "").startswith("genre:")]
    slots_left = max(0, max_pins - len(recs))
    for entry in core_genres[:slots_left]:
        plays = int(entry.get("plays_30d", 0) or 0)
        detail = f"{plays} plays/30d" if plays > 0 else "top by track count"
        recs.append({
            "name": entry["name"],
            "count": entry.get("count"),
            "note": f"Optional pin ({detail})",
        })
    return recs[:max_pins]


def suggest_collections_subfolders(collections: list[dict]) -> dict[str, list[dict]] | None:
    """
    When `02 · COLLECTIONS` exceeds 12 playlists, returns a read-only subfolder grouping
    suggestion without modifying any playlist.
    """
    if len(collections) <= 12:
        return None
    mood_kw = ("mood", "chill", "night", "sad", "happy", "nostalg", "memory", "memories", "vibe", "love", "sleep", "focus", "gym", "drive", "rain", "summer", "winter", "throwback", "old", "retro")
    groups: dict[str, list[dict]] = {
        "Mood & Nostalgia": [],
        "Artists & Themes": [],
        "Curated / Followed": [],
    }
    for item in collections:
        name_l = item.get("name", "").lower()
        origin = item.get("origin", "")
        if any(kw in name_l for kw in mood_kw):
            groups["Mood & Nostalgia"].append(item)
        elif origin == "followed":
            groups["Curated / Followed"].append(item)
        else:
            groups["Artists & Themes"].append(item)
    return {k: v for k, v in groups.items() if v}


def format_grouped_library_table(sections: dict[str, list[dict]]) -> str:
    """Formats the strict 2-folder + review/cleanup terminal summary table."""
    lines: list[str] = []
    ordered_labels = (
        FOLDER_PINNED,
        FOLDER_MY_SOUND,
        FOLDER_COLLECTIONS,
        FOLDER_PRE_AGENT_REVIEW,
        FOLDER_CLEANUP_QUEUE,
    )
    for label in ordered_labels:
        entries = sections.get(label, [])
        lines.append(f"\n--- {label} ({len(entries)}) ---")
        if not entries:
            lines.append("  (none)")
            continue
        for idx, item in enumerate(entries, start=1):
            count_val = item.get("count")
            count_str = f"{count_val:>4} tracks" if count_val is not None else "    native "
            extras: list[str] = []
            if item.get("plays_30d"):
                extras.append(f"{item['plays_30d']} plays/30d")
            if item.get("note"):
                extras.append(str(item["note"]))
            elif item.get("origin"):
                extras.append(str(item["origin"]))
            if item.get("internal_key") == DISCOVERY_KEY:
                extras.append("exclude from taste profile")
            extra_str = f"  [{', '.join(extras)}]" if extras else ""
            lines.append(f"  {idx:>2}. {item['name']:<34} | {count_str}{extra_str}")
            if label == FOLDER_CLEANUP_QUEUE and item.get("url"):
                lines.append(f"      {item['url']}")
    return "\n".join(lines)


def write_two_folder_blueprint(
    pinned: list[dict],
    my_sound: list[dict],
    collections: list[dict],
    pre_agent_review: list[dict],
    manual_delete: list[dict],
    preset: str = "studio",
    output_path: Path = BLUEPRINT_PATH,
    consolidation_recs: list[dict] | None = None,
    min_tracks_for_folder: int = MIN_PLAYLIST_TRACKS_FOR_FOLDER,
) -> str:
    """
    Writes FOLDER_BLUEPRINT.md for Spotify's 2-Folder Layout (no folder Web API exists).
    Shared by both organizer.py and scripts/cleanup_and_fix.py.
    """
    sorted_my_sound = sort_my_sound_entries(my_sound)
    sorted_collections = sorted(collections, key=lambda x: x.get("name", "").lower())
    sorted_pre_agent = sorted(pre_agent_review, key=lambda x: x.get("name", "").lower())

    lines = [
        f"# Spotify 2-Folder Blueprint ({preset.title()} Preset)",
        "",
        "Spotify's public Web API does not expose playlist folder creation or assignment.",
        "Use this studio-grade **2-Folder Layout** (`01 · MY SOUND` + `02 · COLLECTIONS`) for a **~2-minute**",
        "Desktop setup using **`Custom order`** sorting (folders sync to Mobile automatically).",
        "",
        "```text",
        f"{FOLDER_PINNED}  [{FOLDER_ACCENTS[FOLDER_PINNED]}]  (up to 4 Spotify pins)",
    ]
    for idx, item in enumerate(pinned):
        branch = "└──" if idx == len(pinned) - 1 else "├──"
        count_part = f" ({item['count']} tracks)" if item.get("count") is not None else ""
        note_part = f" — {item['note']}" if item.get("note") else ""
        lines.append(f"  {branch} {item['name']}{count_part}{note_part}")

    lines.append(f"{FOLDER_MY_SOUND}  [{FOLDER_ACCENTS[FOLDER_MY_SOUND]}]  (dark matte #0E0F12 covers · habit-ordered)")
    if not sorted_my_sound:
        lines.append("  └── (none yet)")
    else:
        for idx, item in enumerate(sorted_my_sound):
            branch = "└──" if idx == len(sorted_my_sound) - 1 else "├──"
            plays = int(item.get("plays_30d", 0) or 0)
            play_note = f", {plays} plays/30d" if plays > 0 else ""
            extra = ""
            if item.get("internal_key") == DISCOVERY_KEY:
                extra = "  ⚠ toggle 'Exclude from your taste profile'"
            elif item.get("internal_key") == INBOX_KEY:
                extra = "  (staging tray — keep last)"
            lines.append(f"  {branch} {item['name']} ({item.get('count', 0)} tracks{play_note}){extra}")

    lines.append(f"{FOLDER_COLLECTIONS}  [{FOLDER_ACCENTS[FOLDER_COLLECTIONS]}]  (mixed covers · isolated & read-only)")
    if not sorted_collections:
        lines.append("  └── (none)")
    else:
        for idx, item in enumerate(sorted_collections):
            branch = "└──" if idx == len(sorted_collections) - 1 else "├──"
            origin_tag = f" [{item['origin']}]" if item.get("origin") else ""
            lines.append(f"  {branch} {item['name']} ({item.get('count', 0)} tracks){origin_tag}")

    lines.extend(["```", ""])

    sub_suggestions = suggest_collections_subfolders(sorted_collections)
    if sub_suggestions:
        lines.extend([
            f"## Optional `02 · COLLECTIONS` Subfolder Suggestion ({len(sorted_collections)} playlists)",
            "",
            "Because `02 · COLLECTIONS` has more than 12 playlists, consider nesting optional subfolders",
            "inside it in Spotify Desktop (no followed playlists are altered by the agent):",
            "",
        ])
        for sub_name, sub_items in sub_suggestions.items():
            lines.append(f"- **{sub_name}** ({len(sub_items)}): " + ", ".join(i["name"] for i in sub_items[:8]) + (" ..." if len(sub_items) > 8 else ""))
        lines.append("")

    lines.extend([
        "## 2-Minute Desktop Setup Checklist (Syncs to Mobile)",
        "",
        "1. Open **Spotify Desktop** → in **Your Library**, switch sort from `Recents` → **`Custom order`**.",
        "2. Use the **`Playlists` → `By You`** filter chip as a shortcut to spot owned playlists quickly.",
        f"3. Right-click **Your Library** → **Create folder** twice and name them exactly `{FOLDER_MY_SOUND}` and `{FOLDER_COLLECTIONS}`.",
        f"4. Drag the agent-managed dark-matte playlists into `{FOLDER_MY_SOUND}` in the exact habit-sorted order above (`Inbox · Gathering` strictly last).",
        f"5. Drag all followed and protected pre-agent playlists into `{FOLDER_COLLECTIONS}` so mixed artwork stays visually isolated.",
        "6. Pin up to 4 top slots (`Liked Songs`, `On Loop · Rotation` once eligible, and your top 1–2 core genres).",
        "7. If **Fresh Press · Radar** is present, open it → `...` → **Exclude from your taste profile**.",
        "",
        "## Per-Playlist View-Sort Tips",
        "",
        "- **Core genre playlists (`01 · MY SOUND`)**: sort by **`Recently added`** (newest additions appear at the top).",
        "- **`On Loop · Rotation`**: sort by **play-count / custom order**.",
        "- **`Fresh Press · Radar`**: keep default order for the curated discovery batch.",
        "- **`02 · COLLECTIONS` & pre-agent playlists**: preserve their **original custom order**.",
        "",
    ])

    if sorted_pre_agent:
        lines.extend([
            f"## {FOLDER_PRE_AGENT_REVIEW} (Outside the 2 Folders)",
            "",
            "Unprotected non-agent owned playlists left untouched (pass `--triage --apply` to archive generic `My Playlist #...` lists):",
            "",
        ])
        for item in sorted_pre_agent:
            lines.append(f"- **{item['name']}** ({item.get('count', 0)} tracks)")
        lines.append("")

    if manual_delete:
        lines.extend([
            f"## {FOLDER_CLEANUP_QUEUE} (Outside the 2 Folders)",
            "",
            "Emptied leftover agent playlists waiting for manual deletion in Spotify UI:",
            "",
        ])
        for item in manual_delete:
            url = item.get("url") or build_spotify_playlist_url(item["id"])
            lines.append(f"- **{item['name']}** ({item.get('count', 0)} tracks) — [Open in Spotify]({url}) (`{item['id']}`)")
        lines.append("")

    if consolidation_recs:
        lines.extend([
            f"## Consolidation Notes (< {min_tracks_for_folder} tracks)",
            "",
        ])
        for rec in consolidation_recs:
            lines.append(f"- **{rec['name']}** ({rec['track_count']} tracks): {rec['recommendation']}")
        lines.append("")

    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")
    return content


def generate_folder_blueprint(
    report: AuditReport,
    db: StateDB,
    output_path: Path = BLUEPRINT_PATH,
    min_tracks_for_folder: int = MIN_PLAYLIST_TRACKS_FOR_FOLDER,
) -> str:
    """Builds grouped 2-folder sections from an AuditReport and writes FOLDER_BLUEPRINT.md."""
    plays_30d = db.get_genre_play_counts_window(map_legacy_genre, window_days=30)
    brand_by_id = {b["playlist_id"]: b for b in report.brand_actions}
    read_only_names = set(report.read_only_skipped)
    protected_names = set(report.protected_skipped)

    my_sound: list[dict] = []
    collections: list[dict] = []
    pre_agent_review: list[dict] = []
    manual_delete: list[dict] = []
    hr_entry: dict | None = None

    for pl in report.playlists:
        pl_id = pl["id"]
        pl_name = pl["name"]
        count = int(pl.get("track_count", 0) or 0)

        if pl_name.startswith("OLD — "):
            manual_delete.append({
                "id": pl_id,
                "name": pl_name,
                "count": count,
                "url": build_spotify_playlist_url(pl_id),
            })
            continue

        if pl_name in read_only_names:
            collections.append({"id": pl_id, "name": pl_name, "count": count, "origin": "followed"})
            continue

        if pl_name in protected_names:
            collections.append({"id": pl_id, "name": pl_name, "count": count, "origin": "protected"})
            continue

        reg = db.get_registered_playlist_by_id(pl_id)
        if pl_id in brand_by_id:
            ba = brand_by_id[pl_id]
            ikey = ba["internal_key"]
            g_plays = plays_30d.get(ikey.split(":", 1)[1], 0) if ikey.startswith("genre:") else 0
            entry = {
                "id": pl_id,
                "internal_key": ikey,
                "name": ba["new_name"],
                "count": count,
                "plays_30d": g_plays,
            }
            if ikey == HEAVY_ROTATION_KEY:
                hr_entry = entry
            else:
                my_sound.append(entry)
        elif reg:
            ikey = reg["internal_key"]
            g_plays = plays_30d.get(ikey.split(":", 1)[1], 0) if ikey.startswith("genre:") else 0
            entry = {
                "id": pl_id,
                "internal_key": ikey,
                "name": reg["display_name"],
                "count": count,
                "plays_30d": g_plays,
            }
            if ikey == HEAVY_ROTATION_KEY:
                hr_entry = entry
            elif ikey.startswith("archive:"):
                collections.append({"id": pl_id, "name": reg["display_name"], "count": count, "origin": "archived"})
            else:
                my_sound.append(entry)
        else:
            pre_agent_review.append({"id": pl_id, "name": pl_name, "count": count, "origin": "pre-agent"})

    sorted_my_sound = sort_my_sound_entries(my_sound)
    pinned = build_pinned_recommendations(sorted_my_sound, heavy_rotation_entry=hr_entry)

    report.grouped_sections = {
        FOLDER_PINNED: pinned,
        FOLDER_MY_SOUND: sorted_my_sound,
        FOLDER_COLLECTIONS: sorted(collections, key=lambda x: x["name"].lower()),
        FOLDER_PRE_AGENT_REVIEW: sorted(pre_agent_review, key=lambda x: x["name"].lower()),
        FOLDER_CLEANUP_QUEUE: manual_delete,
    }

    return write_two_folder_blueprint(
        pinned=pinned,
        my_sound=sorted_my_sound,
        collections=report.grouped_sections[FOLDER_COLLECTIONS],
        pre_agent_review=report.grouped_sections[FOLDER_PRE_AGENT_REVIEW],
        manual_delete=manual_delete,
        preset=report.preset,
        output_path=output_path,
        consolidation_recs=report.consolidation_recs,
        min_tracks_for_folder=min_tracks_for_folder,
    )


def run_organizer(
    db: StateDB,
    spotify: SpotifyClient,
    preset: str | None = None,
    apply: bool = False,
    dedupe: bool = True,
    sync_covers: bool = True,
    force_covers: bool = False,
    include_triage: bool = False,
    sort_mode: str | None = None,
    blueprint_path: Path = BLUEPRINT_PATH,
    backups_dir: Path = BACKUPS_DIR,
    min_tracks_for_folder: int = MIN_PLAYLIST_TRACKS_FOR_FOLDER,
) -> AuditReport:
    """Runs audit + optional branding/cover/dedupe/triage pass. Dry-run by default."""
    report, playlists, items_by_id = _build_audit_and_plan(
        db=db,
        spotify=spotify,
        preset=preset,
        min_tracks_for_folder=min_tracks_for_folder,
        include_triage=include_triage,
    )

    if apply:
        snap_path = create_snapshot(db, spotify, playlists, items_by_id, output_dir=backups_dir)
        report.snapshot_path = str(snap_path)

        # 1. Rebrand playlists, register internal keys, and upload matching covers
        for action in report.brand_actions:
            pl_id = action["playlist_id"]
            if action["needs_rename"] or action["needs_desc"]:
                spotify.update_playlist_details(
                    pl_id,
                    name=action["new_name"],
                    description=action["description"],
                )
                logger.info(
                    "[organizer] Rebranded '%s' -> '%s'",
                    action["old_name"],
                    action["new_name"],
                )

            cover_hash_to_store = action["existing_cover_hash"] or None
            db.upsert_registered_playlist(
                internal_key=action["internal_key"],
                playlist_id=pl_id,
                display_name=action["new_name"],
                folder_group=action["folder_group"],
                catalog_code=action["catalog_code"],
                description=action["description"],
                accent_hex=action["accent_hex"],
                cover_hash=cover_hash_to_store,
            )

            if sync_covers:
                spec: BrandSpec = action["spec"]
                status, _, err_msg = sync_playlist_cover(
                    db=db,
                    spotify=spotify,
                    playlist_id=pl_id,
                    spec=spec,
                    preset=report.preset,
                    force=force_covers,
                )
                if status == "uploaded":
                    report.covers_uploaded += 1
                elif status == "skipped_unchanged":
                    report.covers_skipped_unchanged += 1
                else:
                    report.covers_failed.append({"name": action["new_name"], "error": err_msg or "unknown error"})

        # 2. Safe deduplication and/or track sorting via replace_playlist_items (owned/collaborative only)
        protected = get_effective_protected_set(db)
        current_user_id = spotify.get_current_user_id()
        for pl in playlists:
            pl_id = pl["id"]
            pl_name = pl["name"]
            if pl_id.lower() in protected or pl_name.lower() in protected:
                continue
            if not is_editable_playlist(pl, current_user_id):
                continue
            if current_user_id and (pl.get("owner_id") or "").strip() != current_user_id:
                continue
            tracks = items_by_id[pl_id]
            unique, exact_dupes, _ = find_duplicates(tracks)
            needs_dedupe = dedupe and len(exact_dupes) > 0
            new_tracks = unique if dedupe else list(tracks)
            needs_sort = bool(sort_mode)

            if needs_dedupe or needs_sort:
                if sort_mode:
                    new_tracks = sort_tracks(new_tracks, sort_mode, db=db)
                valid_uris, valid_ids = extract_valid_track_uris(new_tracks, pl_name)
                if new_tracks and not valid_uris:
                    logger.warning(
                        "[organizer] Skipping rebuild for '%s' (%s): no valid Spotify track URIs.",
                        pl_name,
                        pl_id,
                    )
                    continue
                try:
                    spotify.replace_playlist_items(
                        pl_id,
                        track_uris=valid_uris,
                        track_ids=valid_ids,
                    )
                    logger.info(
                        "[organizer] Rebuilt '%s': %d exact dupes removed, sort=%s.",
                        pl_name,
                        len(exact_dupes) if needs_dedupe else 0,
                        sort_mode or "unchanged",
                    )
                except requests.HTTPError as exc:
                    logger.error(
                        "[organizer] Failed to rebuild '%s' (%s): %s (continuing with remaining playlists).",
                        pl_name,
                        pl_id,
                        exc,
                    )

        # 3. Optional triage of generic playlists into private Vault archives
        if include_triage:
            for triage in report.triage_actions:
                pl_id = triage["playlist_id"]
                spotify.update_playlist_details(
                    pl_id,
                    name=triage["archive_name"],
                    description=f"Archived from '{triage['old_name']}' during library triage.",
                    public=False,
                )
                db.upsert_registered_playlist(
                    internal_key=f"archive:{pl_id}",
                    playlist_id=pl_id,
                    display_name=triage["archive_name"],
                    folder_group=FOLDER_COLLECTIONS,
                    catalog_code="02.00",
                    description=f"Archived from '{triage['old_name']}'.",
                    accent_hex=FOLDER_ACCENTS[FOLDER_COLLECTIONS],
                )
                logger.info(
                    "[organizer] Archived '%s' -> '%s' (private).",
                    triage["old_name"],
                    triage["archive_name"],
                )

    generate_folder_blueprint(
        report=report,
        db=db,
        output_path=blueprint_path,
        min_tracks_for_folder=min_tracks_for_folder,
    )
    return report
