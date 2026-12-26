from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests
from dotenv import load_dotenv

from src.branding import (
    DEFAULT_BRAND_PRESET,
    DISCOVERY_KEY,
    FOLDER_CLEANUP_QUEUE,
    FOLDER_COLLECTIONS,
    FOLDER_MY_SOUND,
    FOLDER_PINNED,
    FOLDER_PRE_AGENT_REVIEW,
    HEAVY_ROTATION_KEY,
    INBOX_KEY,
    genre_key,
    get_brand_spec,
    is_known_agent_playlist_name,
    normalize_preset,
    resolve_legacy_key,
    sync_playlist_cover,
)
from src.classifier import GenreClassifier, STANDARD_GENRES, map_legacy_genre
from src.db import StateDB
from src.logger import get_logger, setup_logging
from src.organizer import (
    build_pinned_recommendations,
    build_spotify_playlist_url,
    extract_valid_track_uris,
    format_grouped_library_table,
    get_effective_protected_set,
    is_editable_playlist,
    sort_my_sound_entries,
    write_two_folder_blueprint,
)
from src.spotify import SpotifyClient, SpotifyQuotaError

load_dotenv()

logger = get_logger("cleanup_and_fix")

BACKUPS_DIR = Path("backups")
BLUEPRINT_PATH = Path("FOLDER_BLUEPRINT.md")
MIN_TRACKS_TO_SPAWN = int(os.getenv("MIN_TRACKS_TO_SPAWN", "5"))


def _save_cleanup_snapshot(
    db: StateDB,
    owned_playlists: list[dict],
    items_by_id: dict[str, list[dict]],
    output_dir: Path = BACKUPS_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_path = output_dir / f"cleanup_{ts}.json"
    payload = {
        "created_at": int(time.time()),
        "kind": "cleanup_and_fix",
        "playlists": [
            {
                "id": pl["id"],
                "name": pl["name"],
                "description": pl.get("description", ""),
                "public": bool(pl.get("public", False)),
                "owner_id": pl.get("owner_id", ""),
                "track_uris": [t.get("uri") or f"spotify:track:{t['id']}" for t in items_by_id.get(pl["id"], [])],
                "track_ids": [t["id"] for t in items_by_id.get(pl["id"], [])],
            }
            for pl in owned_playlists
        ],
    }
    snap_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    db.record_library_snapshot(str(snap_path), f"Pre-cleanup backup: {len(owned_playlists)} owned playlist(s)")
    logger.info("Saved pre-cleanup snapshot: %s", snap_path)
    return snap_path


def _is_agent_managed(pl: dict, registry_by_id: dict[str, dict]) -> bool:
    if pl["id"] in registry_by_id:
        return True
    return is_known_agent_playlist_name(pl["name"])


def _record_cover_result(
    status: str,
    display_name: str,
    error_msg: str | None,
    counters: dict,
) -> None:
    if status == "uploaded":
        counters["uploaded"] += 1
    elif status == "skipped_unchanged":
        counters["skipped_unchanged"] += 1
    else:
        counters["failed"].append({"name": display_name, "error": error_msg or "unknown error"})


def _fallback_mark_old(
    db: StateDB,
    spotify: SpotifyClient,
    pl_id: str,
    pl_name: str,
    already_empty: bool = False,
    already_private: bool = False,
) -> str:
    """Empties a verified leftover playlist, marks it private as 'OLD — <name>', and clears registry."""
    old_name = pl_name if pl_name.startswith("OLD — ") else f"OLD — {pl_name}"
    if not already_empty:
        spotify.replace_playlist_items(pl_id, [])
    if pl_name != old_name or not already_private:
        spotify.update_playlist_details(
            pl_id,
            name=old_name,
            description="Emptied & superseded by consolidated core playlists. Safe to delete.",
            public=False,
        )
    db.delete_registered_playlist_by_id(pl_id)
    return old_name


def run_cleanup(
    db: StateDB,
    spotify: SpotifyClient,
    preset: str = DEFAULT_BRAND_PRESET,
    min_tracks_to_spawn: int = MIN_TRACKS_TO_SPAWN,
    apply: bool = False,
    unfollow_old: bool = False,
    force_covers: bool = False,
    backups_dir: Path = BACKUPS_DIR,
    blueprint_path: Path = BLUEPRINT_PATH,
    classifier: GenreClassifier | None = None,
) -> dict:
    resolved_preset = normalize_preset(preset)
    current_user_id = spotify.get_current_user_id()
    protected = get_effective_protected_set(db)

    all_playlists = spotify.get_all_playlists_detailed()
    registry_rows = db.list_registered_playlists()
    registry_by_id = {r["playlist_id"]: r for r in registry_rows}
    registry_by_key = {r["internal_key"]: r for r in registry_rows}

    owned_playlists: list[dict] = []
    followed_playlists: list[dict] = []
    protected_owned_playlists: list[dict] = []
    pre_agent_playlists: list[dict] = []
    skipped_protected: list[str] = []
    agent_playlists: list[dict] = []

    for pl in all_playlists:
        owner_id = (pl.get("owner_id") or "").strip()
        is_owned = (not current_user_id) or owner_id == current_user_id
        if not is_editable_playlist(pl, current_user_id) or not is_owned:
            followed_playlists.append(pl)
            continue
        owned_playlists.append(pl)
        if pl["id"].lower() in protected or pl["name"].lower() in protected:
            skipped_protected.append(pl["name"])
            protected_owned_playlists.append(pl)
            continue
        if _is_agent_managed(pl, registry_by_id):
            agent_playlists.append(pl)
        else:
            pre_agent_playlists.append(pl)

    # Fetch tracks for all owned playlists (for full snapshot + consolidation)
    items_by_id: dict[str, list[dict]] = {}
    for pl in owned_playlists:
        items_by_id[pl["id"]] = spotify.get_playlist_items_detailed(pl["id"])
        pl["track_count"] = len(items_by_id[pl["id"]])

    preserved_system_ids = {
        r["playlist_id"]
        for k, r in registry_by_key.items()
        if k in (HEAVY_ROTATION_KEY, DISCOVERY_KEY)
    }
    # Preserve system playlists even if their registry row is missing (matched by name)
    for pl in agent_playlists:
        if pl["name"].startswith("OLD — "):
            continue
        hint = resolve_legacy_key(pl["name"])
        if hint in (HEAVY_ROTATION_KEY, DISCOVERY_KEY):
            preserved_system_ids.add(pl["id"])

    # Collect unique valid tracks across agent-managed playlists + checked_tracks
    unique_tracks: dict[str, dict] = {}
    for t in db.get_all_tracks():
        unique_tracks[t["id"]] = {
            "id": t["id"],
            "uri": f"spotify:track:{t['id']}",
            "name": t["name"],
            "artists": t["artists"],
            "album": t.get("album", ""),
            "genre": map_legacy_genre(t.get("genre")),
        }

    genre_hints: dict[str, str] = {}
    for pl in agent_playlists:
        if pl["name"].startswith("OLD — ") or pl["id"] in preserved_system_ids:
            continue
        reg = registry_by_id.get(pl["id"])
        key_hint = reg["internal_key"] if reg else resolve_legacy_key(pl["name"])
        _, valid_ids = extract_valid_track_uris(items_by_id[pl["id"]], pl["name"])
        valid_id_set = set(valid_ids)
        for t in items_by_id[pl["id"]]:
            if t["id"] not in valid_id_set:
                continue
            if t["id"] not in unique_tracks:
                unique_tracks[t["id"]] = {
                    "id": t["id"],
                    "uri": t.get("uri") or f"spotify:track:{t['id']}",
                    "name": t["name"],
                    "artists": t["artists"],
                    "album": t.get("album", ""),
                    "genre": "",
                }
            if key_hint and key_hint.startswith("genre:"):
                genre_hints.setdefault(t["id"], map_legacy_genre(key_hint.split(":", 1)[1]))

    # Classify ONLY tracks missing from checked_tracks (and without a deterministic hint)
    missing_for_gemini = [t for t in unique_tracks.values() if not t["genre"] and t["id"] not in genre_hints]
    if missing_for_gemini and apply:
        clf = classifier or GenreClassifier()
        verdicts = clf.classify_batch(missing_for_gemini, corrections=db.get_recent_corrections(15))
        for tid, verdict in verdicts.items():
            core = map_legacy_genre(verdict.primary_genre)
            unique_tracks[tid]["genre"] = core
            db.save_track(
                track=unique_tracks[tid],
                genre=core,
                playlist_name="",
                confidence=verdict.confidence,
                reason=verdict.reason,
                added_to_playlist=True,
                vibe_tags=verdict.vibe_tags,
                mood_summary=verdict.mood_summary,
                play_count=0,
            )

    for tid, track in unique_tracks.items():
        if not track["genre"]:
            track["genre"] = genre_hints.get(tid, "Electronic & Chill")

    # Bucket tracks into core 6 genres, then apply MIN_TRACKS_TO_SPAWN threshold
    buckets: dict[str, list[dict]] = defaultdict(list)
    for track in sorted(unique_tracks.values(), key=lambda x: (x["artists"].lower(), x["name"].lower())):
        buckets[track["genre"]].append(track)

    target_buckets: dict[str, list[dict]] = {}
    inbox_tracks: list[dict] = []
    for genre in STANDARD_GENRES:
        g_tracks = buckets.get(genre, [])
        if not g_tracks:
            continue
        if len(g_tracks) >= min_tracks_to_spawn:
            target_buckets[genre_key(genre)] = g_tracks
        else:
            inbox_tracks.extend(g_tracks)

    if inbox_tracks:
        target_buckets[INBOX_KEY] = inbox_tracks

    available_agent_pls = [pl for pl in agent_playlists if pl["id"] not in preserved_system_ids]
    reused_ids: set[str] = set()
    target_assignments: dict[str, dict] = {}

    for key in target_buckets:
        spec = get_brand_spec(key, preset=resolved_preset)
        chosen_id: str | None = None
        chosen_old_name: str | None = None

        reg = registry_by_key.get(key)
        if reg and any(p["id"] == reg["playlist_id"] for p in available_agent_pls) and reg["playlist_id"] not in reused_ids:
            chosen_id = reg["playlist_id"]
            chosen_old_name = next(p["name"] for p in available_agent_pls if p["id"] == chosen_id)
        else:
            for pl in available_agent_pls:
                if pl["id"] in reused_ids or pl["name"].startswith("OLD — "):
                    continue
                if resolve_legacy_key(pl["name"]) == key:
                    chosen_id = pl["id"]
                    chosen_old_name = pl["name"]
                    break

        if chosen_id:
            reused_ids.add(chosen_id)

        target_assignments[key] = {
            "internal_key": key,
            "spec": spec,
            "playlist_id": chosen_id,
            "old_name": chosen_old_name,
            "tracks": target_buckets[key],
        }

    leftover_pls = [pl for pl in available_agent_pls if pl["id"] not in reused_ids]
    plays_30d = db.get_genre_play_counts_window(map_legacy_genre, window_days=30)

    snapshot_path: Path | None = None
    if apply:
        snapshot_path = _save_cleanup_snapshot(db, owned_playlists, items_by_id, output_dir=backups_dir)
        if not snapshot_path.exists() or snapshot_path.stat().st_size == 0:
            raise RuntimeError("Snapshot failed to write — aborting cleanup.")

    verified_destination_ids: set[str] = set()
    my_sound_entries: list[dict] = []
    heavy_rotation_entry: dict | None = None
    manual_delete_queue: list[dict] = []
    unfollowed: list[str] = []
    marked_old: list[str] = []
    unsafe_leftovers: list[str] = []
    failed_leftovers: list[str] = []
    active_registry_keys: set[str] = {
        k for k in registry_by_key if k.startswith("archive:")
    }
    cover_counters: dict = {"uploaded": 0, "skipped_unchanged": 0, "failed": []}

    def _find_system_playlist(sys_key: str) -> dict | None:
        reg = registry_by_key.get(sys_key)
        if reg:
            match = next((p for p in owned_playlists if p["id"] == reg["playlist_id"]), None)
            if match:
                return match
        for pl in agent_playlists:
            if not pl["name"].startswith("OLD — ") and resolve_legacy_key(pl["name"]) == sys_key:
                return pl
        return None

    if apply:
        # Step A: Create/reuse target core & inbox playlists, replace with deduped URIs, upload covers if needed
        for key, plan in target_assignments.items():
            spec = plan["spec"]
            tracks = plan["tracks"]
            valid_uris, valid_ids = extract_valid_track_uris(tracks, spec.display_name)
            pl_id = plan["playlist_id"]

            if pl_id:
                existing_pl = next((p for p in owned_playlists if p["id"] == pl_id), None)
                if not existing_pl or existing_pl["name"] != spec.display_name or existing_pl.get("description", "") != spec.description:
                    spotify.update_playlist_details(pl_id, name=spec.display_name, description=spec.description)
            else:
                pl_id = spotify.get_or_create_playlist(spec.display_name, description=spec.description)
                plan["playlist_id"] = pl_id

            existing_ids = [t["id"] for t in items_by_id.get(pl_id, [])]
            if existing_ids != valid_ids:
                spotify.replace_playlist_items(pl_id, valid_uris, valid_ids)
            verified_destination_ids.update(valid_ids)

            db.upsert_registered_playlist(
                internal_key=key,
                playlist_id=pl_id,
                display_name=spec.display_name,
                folder_group=spec.folder_group,
                catalog_code=spec.catalog_code,
                description=spec.description,
                accent_hex=spec.accent_hex,
            )
            active_registry_keys.add(key)

            status, _, err_msg = sync_playlist_cover(
                db=db,
                spotify=spotify,
                playlist_id=pl_id,
                spec=spec,
                preset=resolved_preset,
                force=force_covers,
            )
            _record_cover_result(status, spec.display_name, err_msg, cover_counters)

            for t in tracks:
                db.update_track_genre_and_playlist(t["id"], t["genre"], spec.display_name)

            g_plays = plays_30d.get(key.split(":", 1)[1], 0) if key.startswith("genre:") else 0
            my_sound_entries.append({
                "id": pl_id,
                "internal_key": key,
                "name": spec.display_name,
                "count": len(valid_ids),
                "plays_30d": g_plays,
            })
            logger.info("[cleanup] '%s' ready (%d tracks, id=%s).", spec.display_name, len(valid_ids), pl_id)

        # Preserve system playlists (On Loop · Rotation -> PINNED, Fresh Press · Radar -> 01 · MY SOUND)
        for sys_key in (HEAVY_ROTATION_KEY, DISCOVERY_KEY):
            sys_pl = _find_system_playlist(sys_key)
            if not sys_pl:
                continue
            spec = get_brand_spec(sys_key, preset=resolved_preset)
            if sys_pl["name"] != spec.display_name or sys_pl.get("description", "") != spec.description:
                spotify.update_playlist_details(sys_pl["id"], name=spec.display_name, description=spec.description)
            db.upsert_registered_playlist(
                internal_key=sys_key,
                playlist_id=sys_pl["id"],
                display_name=spec.display_name,
                folder_group=spec.folder_group,
                catalog_code=spec.catalog_code,
                description=spec.description,
                accent_hex=spec.accent_hex,
            )
            active_registry_keys.add(sys_key)
            status, _, err_msg = sync_playlist_cover(
                db=db,
                spotify=spotify,
                playlist_id=sys_pl["id"],
                spec=spec,
                preset=resolved_preset,
                force=force_covers,
            )
            _record_cover_result(status, spec.display_name, err_msg, cover_counters)
            sys_entry = {
                "id": sys_pl["id"],
                "internal_key": sys_key,
                "name": spec.display_name,
                "count": len(items_by_id.get(sys_pl["id"], [])),
                "plays_30d": 0,
            }
            if sys_key == HEAVY_ROTATION_KEY:
                heavy_rotation_entry = sys_entry
            else:
                my_sound_entries.append(sys_entry)

        # Prune stale legacy internal_keys (e.g., genre:Electronic & Dance, genre:Lo-Fi & Chill, vibe:*)
        pruned_count = db.prune_stale_registry_keys(active_registry_keys)
        if pruned_count:
            logger.info("[cleanup] Pruned %d stale legacy row(s) from playlist_registry.", pruned_count)

        # Step B: Verify & handle leftover playlists safely (never crash on 403/404 unfollow)
        for pl in leftover_pls:
            pl_id = pl["id"]
            pl_name = pl["name"]
            pl_url = build_spotify_playlist_url(pl_id)
            _, pl_valid_ids = extract_valid_track_uris(items_by_id.get(pl_id, []), pl_name)
            missing_ids = [tid for tid in pl_valid_ids if tid not in verified_destination_ids]
            if missing_ids:
                unsafe_leftovers.append(pl_name)
                logger.warning(
                    "[cleanup] Skipping leftover '%s' (%s) — %d track(s) not verified in destinations.",
                    pl_name,
                    pl_id,
                    len(missing_ids),
                )
                continue

            if unfollow_old:
                try:
                    spotify.unfollow_playlist(pl_id)
                    db.delete_registered_playlist_by_id(pl_id)
                    unfollowed.append(pl_name)
                    logger.info("[cleanup] Unfollowed emptied legacy playlist '%s' (%s).", pl_name, pl_id)
                    continue
                except SpotifyQuotaError:
                    raise
                except requests.HTTPError as exc:
                    status = exc.response.status_code if exc.response is not None else "unknown"
                    logger.warning(
                        "[cleanup] Unfollow failed for '%s' (id=%s) with HTTP %s — falling back to empty + 'OLD — ...'.",
                        pl_name,
                        pl_id,
                        status,
                    )
                    if status not in (403, 404):
                        failed_leftovers.append(pl_name)
                        manual_delete_queue.append({
                            "id": pl_id,
                            "name": pl_name,
                            "count": len(pl_valid_ids),
                            "url": pl_url,
                        })
                        continue

            already_empty = len(items_by_id.get(pl_id, [])) == 0
            already_private = not bool(pl.get("public", False))
            try:
                old_name = _fallback_mark_old(
                    db,
                    spotify,
                    pl_id,
                    pl_name,
                    already_empty=already_empty,
                    already_private=already_private,
                )
                marked_old.append(old_name)
                manual_delete_queue.append({
                    "id": pl_id,
                    "name": old_name,
                    "count": 0,
                    "url": pl_url,
                })
                if already_empty and already_private and pl_name == old_name:
                    logger.info("[cleanup] Already emptied & marked OLD (skipped API write): '%s' (%s).", old_name, pl_id)
                else:
                    logger.info("[cleanup] Emptied & marked private: '%s' -> '%s' (%s).", pl_name, old_name, pl_id)
            except SpotifyQuotaError:
                raise
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                logger.error(
                    "[cleanup] Could not archive/empty '%s' (id=%s): HTTP %s (continuing).",
                    pl_name,
                    pl_id,
                    status,
                )
                failed_leftovers.append(pl_name)
                manual_delete_queue.append({
                    "id": pl_id,
                    "name": pl_name,
                    "count": len(pl_valid_ids),
                    "url": pl_url,
                })
    else:
        for key, plan in target_assignments.items():
            g_plays = plays_30d.get(key.split(":", 1)[1], 0) if key.startswith("genre:") else 0
            my_sound_entries.append({
                "id": plan["playlist_id"] or "",
                "internal_key": key,
                "name": plan["spec"].display_name,
                "count": len(plan["tracks"]),
                "plays_30d": g_plays,
            })
        for sys_key in (HEAVY_ROTATION_KEY, DISCOVERY_KEY):
            sys_pl = _find_system_playlist(sys_key)
            if not sys_pl:
                continue
            spec = get_brand_spec(sys_key, preset=resolved_preset)
            sys_entry = {
                "id": sys_pl["id"],
                "internal_key": sys_key,
                "name": spec.display_name,
                "count": len(items_by_id.get(sys_pl["id"], [])),
                "plays_30d": 0,
            }
            if sys_key == HEAVY_ROTATION_KEY:
                heavy_rotation_entry = sys_entry
            else:
                my_sound_entries.append(sys_entry)
        for pl in leftover_pls:
            if pl["name"].startswith("OLD — "):
                manual_delete_queue.append({
                    "id": pl["id"],
                    "name": pl["name"],
                    "count": len(items_by_id.get(pl["id"], [])),
                    "url": build_spotify_playlist_url(pl["id"]),
                })

    sorted_my_sound = sort_my_sound_entries(my_sound_entries)
    pinned_entries = build_pinned_recommendations(sorted_my_sound, heavy_rotation_entry=heavy_rotation_entry)

    collections_entries = sorted(
        [
            {"id": p["id"], "name": p["name"], "count": p["track_count"], "origin": "followed"}
            for p in followed_playlists
        ] + [
            {"id": p["id"], "name": p["name"], "count": p["track_count"], "origin": "protected"}
            for p in protected_owned_playlists
        ],
        key=lambda x: x["name"].lower(),
    )
    pre_agent_entries = [
        {"id": p["id"], "name": p["name"], "count": p["track_count"], "origin": "pre-agent"}
        for p in sorted(pre_agent_playlists, key=lambda x: x["name"].lower())
    ]

    grouped_sections = {
        FOLDER_PINNED: pinned_entries,
        FOLDER_MY_SOUND: sorted_my_sound,
        FOLDER_COLLECTIONS: collections_entries,
        FOLDER_PRE_AGENT_REVIEW: pre_agent_entries,
        FOLDER_CLEANUP_QUEUE: manual_delete_queue,
    }

    write_two_folder_blueprint(
        pinned=pinned_entries,
        my_sound=sorted_my_sound,
        collections=collections_entries,
        pre_agent_review=pre_agent_entries,
        manual_delete=manual_delete_queue,
        preset=resolved_preset,
        output_path=blueprint_path,
    )

    return {
        "preset": resolved_preset,
        "apply": apply,
        "unfollow_old": unfollow_old,
        "snapshot_path": str(snapshot_path) if snapshot_path else None,
        "skipped_followed": [p["name"] for p in followed_playlists],
        "skipped_protected": skipped_protected,
        "pre_agent_playlists": [p["name"] for p in pre_agent_playlists],
        "agent_playlists_found": [p["name"] for p in agent_playlists],
        "target_assignments": {
            k: {
                "display_name": v["spec"].display_name,
                "old_name": v["old_name"],
                "track_count": len(v["tracks"]),
                "action": "REUSE & RENAME" if v["playlist_id"] else "CREATE",
            }
            for k, v in target_assignments.items()
        },
        "leftover_playlists": [p["name"] for p in leftover_pls],
        "unfollowed": unfollowed,
        "marked_old": marked_old,
        "unsafe_leftovers": unsafe_leftovers,
        "failed_leftovers": failed_leftovers,
        "manual_delete_queue": manual_delete_queue,
        "covers_uploaded": cover_counters["uploaded"],
        "covers_skipped_unchanged": cover_counters["skipped_unchanged"],
        "covers_failed": cover_counters["failed"],
        "grouped_sections": grouped_sections,
        "total_unique_tracks": len(unique_tracks),
        "missing_for_gemini": len(missing_for_gemini),
        "blueprint_path": str(blueprint_path),
    }


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="One-shot cleanup & 2-Folder consolidation for Spotify playlists."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Preview changes without modifying Spotify (default).")
    mode_group.add_argument("--apply", action="store_true", help="Apply changes (saves a backup snapshot first).")
    parser.add_argument(
        "--unfollow-old",
        action="store_true",
        help="With --apply, attempt to unfollow emptied leftovers (falls back to 'OLD — ...' on 403/404).",
    )
    parser.add_argument(
        "--force-covers",
        action="store_true",
        help="Re-upload covers even when cover_hash already matches.",
    )
    parser.add_argument("--preset", default=DEFAULT_BRAND_PRESET, help="Brand preset (studio/minimal/architectural).")
    parser.add_argument(
        "--min-tracks",
        type=int,
        default=MIN_TRACKS_TO_SPAWN,
        help=f"Minimum tracks required to spawn a dedicated genre playlist (default: {MIN_TRACKS_TO_SPAWN}).",
    )
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    db = StateDB(args.db)
    spotify = SpotifyClient(db=db)
    try:
        try:
            res = run_cleanup(
                db=db,
                spotify=spotify,
                preset=args.preset,
                min_tracks_to_spawn=args.min_tracks,
                apply=args.apply,
                unfollow_old=args.unfollow_old,
                force_covers=args.force_covers,
            )
        except SpotifyQuotaError as exc:
            print(f"\n[COOLDOWN] {exc}")
            return 1

        mode = "APPLY" if res["apply"] else "DRY-RUN"
        print(f"\n=== Spotify 2-Folder Cleanup ({mode} | preset={res['preset']}) ===")
        print(f"Unique tracks consolidated : {res['total_unique_tracks']}")
        print(f"Agent playlists detected   : {len(res['agent_playlists_found'])}")
        print(f"Protected kept             : {len(res['skipped_protected'])}")
        print(f"Pre-agent (review)         : {len(res['pre_agent_playlists'])}")
        print(f"Followed playlists skipped : {len(res['skipped_followed'])}")
        if res["skipped_protected"]:
            print(f"Protected names            : {', '.join(res['skipped_protected'])}")
        if res["missing_for_gemini"]:
            print(f"Needs Gemini classify      : {res['missing_for_gemini']} track(s)")
        if res["snapshot_path"]:
            print(f"Pre-cleanup snapshot       : {res['snapshot_path']}")
        if res["apply"]:
            print(
                f"Covers                     : uploaded={res['covers_uploaded']}, "
                f"skipped_unchanged={res['covers_skipped_unchanged']}, "
                f"failed={len(res['covers_failed'])}"
            )
            for fail in res["covers_failed"]:
                print(f"  [COVER FAIL] {fail['name']}: {fail['error']}")

        print("\n--- Consolidation Plan (01 · MY SOUND) ---")
        for info in res["target_assignments"].values():
            src = f" (from '{info['old_name']}')" if info["old_name"] else " (new private + cover)"
            print(f"  [{info['action']:<14}] {info['display_name']:<34} | {info['track_count']:>4} tracks{src}")

        if res["leftover_playlists"]:
            print(f"\n--- Leftover Old Agent Playlists ({len(res['leftover_playlists'])}) ---")
            for name in res["leftover_playlists"]:
                if res["apply"] and name in res["unfollowed"]:
                    status = "UNFOLLOWED"
                elif res["apply"] and any(m.endswith(name) for m in res["marked_old"]):
                    status = "EMPTIED & MARKED OLD"
                elif name in res["unsafe_leftovers"]:
                    status = "SKIPPED (unverified tracks)"
                elif name in res["failed_leftovers"]:
                    status = "FAILED (see agent.log)"
                else:
                    status = "WOULD UNFOLLOW (fallback OLD)" if res["unfollow_old"] else "WOULD EMPTY & MARK 'OLD — ...'"
                print(f"  [{status}] {name}")

        print(format_grouped_library_table(res["grouped_sections"]))

        print(f"\nGenerated {res['blueprint_path']} (2-Folder layout).")
        if not res["apply"]:
            print("Dry-run complete — zero changes made to Spotify.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
