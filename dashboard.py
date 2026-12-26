import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from main import (
    HEAVY_ROTATION_DECAY_DAYS,
    HEAVY_ROTATION_MIN_PLAYS,
    HEAVY_ROTATION_WINDOW_DAYS,
    sync_heavy_rotation,
)
from src.agent_status import (
    get_agent_status_snapshot,
    strip_dummy_drop_items,
)
from src.archaeology import compute_archaeology_report
from src.branding import (
    BRAND_PRESETS,
    DEFAULT_BRAND_PRESET,
    DISCOVERY_KEY,
    FOLDER_COLLECTIONS,
    FOLDER_MY_SOUND,
    FOLDER_PINNED,
    HEAVY_ROTATION_KEY,
    INBOX_KEY,
    genre_key,
    get_all_brand_specs,
    get_brand_spec,
    resolve_or_create_playlist,
)
from src.classifier import STANDARD_GENRES, STANDARD_VIBES, map_legacy_genre
from src.context_autopilot import DEFAULT_STATE_PATH as AUTOPILOT_STATE_PATH
from src.covers import generate_cover_image
from src.db import StateDB
from src.desktop_sync import DEFAULT_SYNC_JSON_PATH
from src.discovery import generate_fresh_press
from src.drop_radar import DEFAULT_WATCHLIST_PATH as DROPS_PATH, load_drop_watchlist_file
from src.embeddings import EmbeddingEngine
from src.group_queue import parse_playlist_file_bytes, solve_fair_group_queue
from src.logger import setup_logging
from src.lyrics import (
    DEFAULT_DIARY_DIR,
    export_lyric_diary,
    search_lyrics_keyword,
    search_lyrics_semantic,
)
from src.matchday import DEFAULT_MATCHDAY_PATH, DEFAULT_MATCHDAY_STATE_PATH, load_matchday_config
from src.organizer import build_pinned_recommendations, restore_snapshot, run_organizer, sort_my_sound_entries
from src.sentinel import (
    export_library_snapshots,
    list_graveyard,
    list_recent_diffs,
    run_sentinel_snapshot,
)
from src.spotify import SpotifyClient, SpotifyQuotaError

load_dotenv()
setup_logging()

DB_PATH = os.getenv("DB_PATH", "agent_state.db")

st.set_page_config(page_title="Spotify Agent v3 — Studio Edition", page_icon="🎛️", layout="wide")


def get_db() -> StateDB:
    return StateDB(DB_PATH, check_same_thread=False)


def format_ts(epoch_seconds: int | None) -> str:
    if not epoch_seconds:
        return "—"
    return datetime.fromtimestamp(epoch_seconds).strftime("%Y-%m-%d %H:%M")


def _render_status_metrics() -> None:
    db_local = get_db()
    try:
        snap = get_agent_status_snapshot(db_local)
    finally:
        db_local.close()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Live Tracker (main.py)", snap["badge"])
    c1.caption(snap["hint"])

    lt = snap["last_track"]
    if lt:
        label = f"{lt['name']}" + (f" — {lt['artists']}" if lt.get("artists") else "")
        c2.metric("Last Track Logged", lt["formatted_time"])
        c2.caption(label[:60])
    else:
        c2.metric("Last Track Logged", "—")
        c2.caption("No plays recorded yet")

    c3.metric("Last Log Activity", snap["last_log"])
    c3.caption("Latest entry in agent.log")

    cd = snap["cooldown"]
    if cd["active"]:
        c4.metric("Spotify Quota", "Cooldown")
        c4.caption(f"Resets {cd['reset_local']}")
    else:
        c4.metric("Spotify Quota", "Clear")
        c4.caption("No active cooldown")


if hasattr(st, "fragment"):
    @st.fragment(run_every="30s")
    def render_agent_status_banner() -> None:
        _render_status_metrics()
else:
    def render_agent_status_banner() -> None:
        _render_status_metrics()


CORE_TABS = (
    "Overview & Stats",
    "Studio & Covers",
    "Organizer & Radar",
    "Loss Sentinel",
)
EXTRA_TABS = (
    "Library & 1-Click Fix",
    "Heavy Rotation",
    "Review & Feedback",
    "Lyric Brain & Diary",
    "History Archaeology",
    "Autopilot & Matchday",
    "Group Queue",
)


def main() -> None:
    st.title("🎛️ Spotify Agent — Studio Edition")
    render_agent_status_banner()
    st.divider()

    db = get_db()

    try:
        all_tracks = db.get_all_tracks()
        total_plays = db.get_total_plays()
        correction_count = db.get_correction_count()
        hr_candidates = db.get_heavy_rotation_candidates(
            min_plays=HEAVY_ROTATION_MIN_PLAYS,
            window_days=HEAVY_ROTATION_WINDOW_DAYS,
        )
        hr_reg = db.get_registered_playlist("system:heavy_rotation")
        hr_title = hr_reg["display_name"] if hr_reg else get_brand_spec("system:heavy_rotation").display_name

        # ---------------- Tidy Sidebar ----------------
        with st.sidebar:
            st.header("Controls")
            show_extra = st.toggle("Show extra / setup tabs", value=False)
            st.caption("Reveals 7 optional tools: library editor, Heavy Rotation, reviews, lyrics, history, context & group queue.")
            if st.button("Refresh Status", width="stretch"):
                st.rerun()

            st.divider()
            st.markdown(f"**{FOLDER_MY_SOUND}**")
            genre_counts_sb = Counter(map_legacy_genre(t["genre"]) for t in all_tracks)
            for g in STANDARD_GENRES:
                cnt = genre_counts_sb.get(g, 0)
                if cnt > 0:
                    st.caption(f"{g}: **{cnt}**")
            active_pl_count = sum(1 for g in STANDARD_GENRES if genre_counts_sb.get(g, 0) >= 5)
            st.caption(f"Core playlists ≥5 tracks: **{active_pl_count}/6**")

        visible_labels = list(CORE_TABS) + (list(EXTRA_TABS) if show_extra else [])
        tab_objects = st.tabs(visible_labels)
        tab_map = dict(zip(visible_labels, tab_objects))

        # ---------------- Tab 1: Overview & Stats ----------------
        with tab_map["Overview & Stats"]:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tracks Classified", len(all_tracks))
            c2.metric("Recorded Plays", total_plays)
            c3.metric(hr_title, len(hr_candidates))
            c4.metric("Taste Corrections", correction_count)

            if not all_tracks:
                st.info("No tracks in `agent_state.db` yet. Run `python main.py` or `python main.py --sync-liked`.")
            else:
                col_g, col_v = st.columns(2)
                with col_g:
                    st.subheader("Tracks by Genre")
                    genre_counts = Counter(t["genre"] for t in all_tracks)
                    st.bar_chart(dict(genre_counts.most_common()))

                with col_v:
                    st.subheader("Tracks by Vibe Tag")
                    vibe_counts: Counter[str] = Counter()
                    for t in all_tracks:
                        for tag in t.get("vibe_tags") or []:
                            vibe_counts[tag] += 1
                    if vibe_counts:
                        st.bar_chart(dict(vibe_counts.most_common()))
                    else:
                        st.caption("No vibe tags assigned yet.")

                st.subheader("Hourly Listening Activity (Local Time)")
                hourly = db.get_hourly_play_distribution()
                if any(cnt > 0 for _, cnt in hourly):
                    st.bar_chart({f"{hr:02d}:00": cnt for hr, cnt in hourly})
                else:
                    st.caption("No time-series play events recorded yet.")

        # ---------------- Tab 2: Library & 1-Click Fix ----------------
        if "Library & 1-Click Fix" in tab_map:
          with tab_map["Library & 1-Click Fix"]:
            st.subheader("Classified Library & Few-Shot Correction")
            f1, f2, f3 = st.columns([2, 1, 1])
            search_q = f1.text_input("Search title or artist", placeholder="e.g. Arijit, Cigarettes After Sex")
            genre_options = ["All"] + sorted({t["genre"] for t in all_tracks if t["genre"]})
            genre_filter = f2.selectbox("Filter by genre", genre_options)
            review_only = f3.checkbox("Needs review (Other / < 0.70)")

            filtered = all_tracks
            if search_q.strip():
                q = search_q.strip().lower()
                filtered = [t for t in filtered if q in t["name"].lower() or q in t["artists"].lower()]
            if genre_filter != "All":
                filtered = [t for t in filtered if t["genre"] == genre_filter]
            if review_only:
                filtered = [
                    t
                    for t in filtered
                    if t["genre"] == "Other"
                    or (t["confidence"] is not None and t["confidence"] < 0.7)
                ]

            st.dataframe(
                [
                    {
                        "Track": t["name"],
                        "Artist(s)": t["artists"],
                        "Genre": t["genre"],
                        "Vibes": ", ".join(t["vibe_tags"]) if t["vibe_tags"] else "—",
                        "Conf": round(t["confidence"], 2) if t["confidence"] is not None else None,
                        "Plays": t["play_count"],
                        "Last Played": format_ts(t["last_played_at"]),
                        "Playlist": t["playlist_name"],
                    }
                    for t in filtered
                ],
                width="stretch",
                hide_index=True,
            )

            if filtered:
                st.divider()
                st.markdown("#### 1-Click Fix (uses stable `playlist_registry` + Spotify + embeddings + few-shot memory)")
                option_map = {
                    f"{t['name']} — {t['artists']} [{t['genre']}] ({t['id'][:6]})": t
                    for t in filtered
                }
                selected = option_map[st.selectbox("Select track to correct", list(option_map.keys()))]

                old_genre = selected["genre"]
                old_vibes = list(selected.get("vibe_tags") or [])
                genre_idx = list(STANDARD_GENRES).index(old_genre) if old_genre in STANDARD_GENRES else 0

                ec1, ec2 = st.columns(2)
                new_genre = ec1.selectbox("Corrected primary genre", list(STANDARD_GENRES), index=genre_idx)
                default_vibes = [v for v in old_vibes if v in STANDARD_VIBES][:2]
                new_vibes = ec2.multiselect(
                    "Corrected vibe tags (0–2 max)",
                    list(STANDARD_VIBES),
                    default=default_vibes,
                    max_selections=2,
                )

                if st.button("Save & Move on Spotify", type="primary"):
                    try:
                        spotify = SpotifyClient(db=db)
                        old_reg = db.get_registered_playlist(genre_key(old_genre))
                        old_pl_id = (
                            old_reg["playlist_id"]
                            if old_reg
                            else spotify.find_playlist_id(selected["playlist_name"])
                        )
                        new_pl_id, _, new_display_name = resolve_or_create_playlist(
                            db=db,
                            spotify=spotify,
                            internal_key=genre_key(new_genre),
                        )
                        removed, added = spotify.move_track_between_playlist_ids(
                            track=selected,
                            old_playlist_id=old_pl_id,
                            new_playlist_id=new_pl_id,
                        )

                        db.update_track_classification(
                            track_id=selected["id"],
                            genre=new_genre,
                            playlist_name=new_display_name,
                            vibe_tags=new_vibes,
                            reason=f"Manually corrected from {old_genre} via dashboard.",
                        )
                        db.record_correction(
                            track_id=selected["id"],
                            name=selected["name"],
                            artists=selected["artists"],
                            old_genre=old_genre,
                            new_genre=new_genre,
                            old_vibes=old_vibes,
                            new_vibes=new_vibes,
                        )

                        embed_msg = ""
                        try:
                            embedder = EmbeddingEngine()
                            embedder.embed_and_store_track(
                                db, {**selected, "genre": new_genre, "vibe_tags": new_vibes}
                            )
                            embed_msg = " Embedding refreshed."
                        except Exception as emb_exc:
                            embed_msg = f" (Embedding refresh skipped: {emb_exc})"

                        move_msg = "Moved between playlists." if (removed and added) else "Playlists updated."
                        st.success(f"Saved! {selected['name']} → {new_display_name} | {move_msg}{embed_msg}")
                        st.rerun()
                    except SpotifyQuotaError as exc:
                        st.warning(f"Spotify quota cooldown active: {exc}")
                    except Exception as exc:
                        st.error(f"Failed to move track on Spotify: {exc}")

        # ---------------- Tab 3: Heavy Rotation ----------------
        if "Heavy Rotation" in tab_map:
          with tab_map["Heavy Rotation"]:
            st.subheader(hr_title)
            st.caption(
                f"Rule: ≥ {HEAVY_ROTATION_MIN_PLAYS} plays in the last {HEAVY_ROTATION_WINDOW_DAYS} days; "
                f"removed after {HEAVY_ROTATION_DECAY_DAYS} idle days."
            )
            if st.button("Sync & Prune Heavy Rotation on Spotify"):
                try:
                    spotify = SpotifyClient(db=db)
                    promoted, removed = sync_heavy_rotation(db, spotify)
                    st.success(f"Sync complete: {promoted} promoted, {removed} removed.")
                except SpotifyQuotaError as exc:
                    st.warning(f"Spotify quota cooldown active: {exc}")
                except Exception as exc:
                    st.error(f"Heavy Rotation sync failed: {exc}")

            if not hr_candidates:
                st.info("No tracks currently meet the Heavy Rotation play threshold.")
            else:
                st.dataframe(
                    [
                        {
                            "Track": c["name"],
                            "Artist(s)": c["artists"],
                            "Genre": c["genre"],
                            f"Plays ({HEAVY_ROTATION_WINDOW_DAYS}d)": c["window_plays"],
                            "Total Plays": c["play_count"],
                            "Last Played": format_ts(c["last_played_at"]),
                        }
                        for c in hr_candidates
                    ],
                    width="stretch",
                    hide_index=True,
                )

        # ---------------- Tab 4: Studio & Covers ----------------
        with tab_map["Studio & Covers"]:
            st.subheader("Studio Branding, Custom Cover Art & Folder Blueprint")
            preset_idx = BRAND_PRESETS.index(DEFAULT_BRAND_PRESET) if DEFAULT_BRAND_PRESET in BRAND_PRESETS else 0
            selected_preset = st.selectbox("Brand preset", list(BRAND_PRESETS), index=preset_idx)
            specs = get_all_brand_specs(selected_preset)

            st.markdown("#### Live 640×640 Cover Art Preview")
            cols = st.columns(3)
            for idx, spec in enumerate(specs):
                jpeg_bytes, _ = generate_cover_image(spec, preset=selected_preset)
                with cols[idx % 3]:
                    st.image(
                        jpeg_bytes,
                        caption=f"{spec.display_name} · {spec.folder_group} · {spec.accent_hex}",
                        width="stretch",
                    )

            st.divider()
            st.markdown("#### 2-Folder Blueprint Preview (Habit-Ordered)")
            genre_counts = Counter(map_legacy_genre(t["genre"]) for t in all_tracks)
            plays_30d = db.get_genre_play_counts_window(map_legacy_genre, window_days=30)
            my_sound_preview = []
            hr_spec = None
            for s in specs:
                if s.internal_key == HEAVY_ROTATION_KEY:
                    hr_spec = s
                    continue
                count = (
                    genre_counts.get(s.internal_key.split(":", 1)[1], 0)
                    if s.internal_key.startswith("genre:")
                    else 0
                )
                g_plays = (
                    plays_30d.get(s.internal_key.split(":", 1)[1], 0)
                    if s.internal_key.startswith("genre:")
                    else 0
                )
                my_sound_preview.append({
                    "internal_key": s.internal_key,
                    "name": s.display_name,
                    "count": count,
                    "plays_30d": g_plays,
                    "description": s.description,
                })
            sorted_preview = sort_my_sound_entries(my_sound_preview)
            hr_entry = (
                {"name": hr_spec.display_name, "count": len(hr_candidates)}
                if hr_spec and hr_candidates
                else None
            )
            pinned_preview = build_pinned_recommendations(sorted_preview, heavy_rotation_entry=hr_entry)

            blueprint_lines = [f"{FOLDER_PINNED}  (up to 4 Spotify pins)"]
            for p_item in pinned_preview:
                blueprint_lines.append(f"  - {p_item['name']} — {p_item['note']}")
            blueprint_lines.append(f"\n{FOLDER_MY_SOUND}  (dark matte #0E0F12 covers · habit-ordered)")
            for ms in sorted_preview:
                extra = ""
                if ms["internal_key"] == DISCOVERY_KEY:
                    extra = " [toggle 'Exclude from your taste profile']"
                elif ms["internal_key"] == INBOX_KEY:
                    extra = " [staging tray — strictly last]"
                play_str = f", {ms['plays_30d']} plays/30d" if ms["plays_30d"] else ""
                blueprint_lines.append(f"  - {ms['name']} ({ms['count']} tracks{play_str}){extra}")
            blueprint_lines.append(f"\n{FOLDER_COLLECTIONS}  (mixed covers · followed & protected pre-agent playlists)")
            blueprint_lines.append("  - All followed playlists (owner != you, strictly read-only)")
            blueprint_lines.append("  - All protected owned playlists (.env + SQLite protected_playlists)")
            st.code("\n".join(blueprint_lines), language="text")
            st.caption(
                "Tip: Set Spotify Library sort to **Custom order** (use **Playlists → By You** chip), "
                "and toggle **Exclude from your taste profile** on **Fresh Press · Radar**."
            )

            st.divider()
            confirm_brand = st.checkbox(
                f"I confirm applying the '{selected_preset}' preset, uploading covers, and creating a backup snapshot."
            )
            force_covers = st.checkbox("Force re-upload covers even if hash matches")
            if st.button("Apply Branding & Upload Covers", type="primary", disabled=not confirm_brand):
                try:
                    spotify = SpotifyClient(db=db)
                    report = run_organizer(
                        db=db,
                        spotify=spotify,
                        preset=selected_preset,
                        apply=True,
                        dedupe=False,
                        sync_covers=True,
                        force_covers=force_covers,
                    )
                    st.success(
                        f"Applied '{selected_preset}' to {len(report.brand_actions)} playlist(s). "
                        f"Covers: uploaded={report.covers_uploaded}, "
                        f"skipped_unchanged={report.covers_skipped_unchanged}, "
                        f"failed={len(report.covers_failed)}. "
                        f"Snapshot: {report.snapshot_path}"
                    )
                    for fail in report.covers_failed:
                        st.warning(f"Cover failed for {fail['name']}: {fail['error']}")
                except SpotifyQuotaError as exc:
                    st.warning(f"Spotify quota cooldown active: {exc}")
                except Exception as exc:
                    st.error(f"Branding sync failed (check ugc-image-upload scope): {exc}")

        # ---------------- Tab 6: Organizer & Radar ----------------
        with tab_map["Organizer & Radar"]:
            st.subheader("Library Health Audit, Dedupe & Rollback")
            oc1, oc2 = st.columns(2)
            if oc1.button("Run Dry-Run Health Audit"):
                try:
                    spotify = SpotifyClient(db=db)
                    report = run_organizer(db=db, spotify=spotify, apply=False, sync_covers=False)
                    st.session_state["audit_report"] = report
                except SpotifyQuotaError as exc:
                    st.warning(f"Spotify quota cooldown active: {exc}")
                except Exception as exc:
                    st.error(f"Audit failed: {exc}")

            confirm_dedupe = oc2.checkbox("Confirm safe deduplication (snapshots first)")
            if oc2.button("Apply Safe Dedupe", disabled=not confirm_dedupe):
                try:
                    spotify = SpotifyClient(db=db)
                    report = run_organizer(
                        db=db, spotify=spotify, apply=True, dedupe=True, sync_covers=False
                    )
                    st.session_state["audit_report"] = report
                    st.success(f"Safe dedupe applied. Snapshot: {report.snapshot_path}")
                except SpotifyQuotaError as exc:
                    st.warning(f"Spotify quota cooldown active: {exc}")
                except Exception as exc:
                    st.error(f"Dedupe failed: {exc}")

            audit = st.session_state.get("audit_report")
            if audit is not None:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Playlists", len(audit.playlists))
                m2.metric("Exact Dupes", sum(len(v) for v in audit.exact_duplicates.values()))
                m3.metric("Near Dupes", sum(len(v) for v in audit.near_duplicates.values()))
                m4.metric("Overlap Pairs", len(audit.overlap_pairs))
                if audit.consolidation_recs:
                    st.markdown("**Sparse / Consolidation Recommendations**")
                    st.dataframe(audit.consolidation_recs, width="stretch", hide_index=True)

            snapshots = db.list_library_snapshots(limit=10)
            if snapshots:
                st.markdown("#### Snapshot Rollback")
                snap_map = {
                    f"{format_ts(s['created_at'])} — {Path(s['file_path']).name} ({s['summary']})": s["file_path"]
                    for s in snapshots
                }
                chosen_snap = st.selectbox("Select backup snapshot", list(snap_map.keys()))
                confirm_restore = st.checkbox("Confirm restoring selected snapshot to Spotify")
                if st.button("Restore Snapshot", disabled=not confirm_restore):
                    try:
                        spotify = SpotifyClient(db=db)
                        restored = restore_snapshot(spotify, snap_map[chosen_snap])
                        st.success(f"Restored {restored} playlist(s) from snapshot.")
                    except SpotifyQuotaError as exc:
                        st.warning(f"Spotify quota cooldown active: {exc}")
                    except Exception as exc:
                        st.error(f"Restore failed: {exc}")

            st.divider()
            st.subheader("Fresh Press · Radar (Taste-Safe Discovery)")
            rc1, rc2 = st.columns(2)
            radar_count = rc1.slider("Recommendations", 10, 25, 18)
            radar_dry_run = rc2.checkbox("Preview only (dry run)", value=True)
            if st.button("Generate Fresh Press · Radar", type="primary"):
                try:
                    spotify = SpotifyClient(db=db)
                    res = generate_fresh_press(
                        db=db,
                        spotify=spotify,
                        count=radar_count,
                        dry_run=radar_dry_run,
                    )
                    st.session_state["radar_result"] = res
                except SpotifyQuotaError as exc:
                    st.warning(f"Spotify quota cooldown active: {exc}")
                except Exception as exc:
                    st.error(f"Discovery failed: {exc}")

            radar_res = st.session_state.get("radar_result")
            if radar_res:
                st.caption(
                    f"Seed: {radar_res['seed_context']} | Filtered {radar_res['skipped_known']} known/liked, "
                    f"{radar_res['unresolved']} unresolved."
                )
                if radar_res["verified"]:
                    st.dataframe(
                        [
                            {
                                "Track": t["name"],
                                "Artist(s)": t["artists"],
                                "Album": t.get("album", ""),
                                "Why": t.get("reason", ""),
                            }
                            for t in radar_res["verified"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )
                    if radar_res.get("playlist_id"):
                        st.success(f"Updated '{radar_res['playlist_name']}'!")
                    st.info(radar_res["taste_profile_note"])
                else:
                    st.warning("No new unheard tracks resolved.")

        # ---------------- Tab 7: Review & Feedback (Local SQLite only) ----------------
        if "Review & Feedback" in tab_map:
          with tab_map["Review & Feedback"]:
            st.subheader("Classification Review & Active Learning (Zero Spotify Quota)")
            pending = db.get_classification_reviews(status="pending", limit=100)
            st.caption(f"{len(pending)} pending track(s) flagged by confidence gating or Last.fm tag disagreement.")
            if not pending:
                st.success("Review queue is clear!")
            else:
                for item in pending:
                    tid = item["track_id"]
                    tags = [t["tag"] for t in db.get_track_tags(tid)[:8]]
                    with st.expander(
                        f"{item['title'] or tid} — {item['artist']} | pred: {item['predicted_genre']} ({item['confidence']:.2f})"
                    ):
                        st.write(f"**Reason:** {item['reason']}")
                        st.write(f"**Last.fm tag hint:** `{item['tag_hint_genre'] or 'none'}` | **Tags:** {', '.join(tags) or 'none'}")
                        rc1, rc2, rc3 = st.columns([2, 1, 1])
                        default_idx = (
                            list(STANDARD_GENRES).index(item["predicted_genre"])
                            if item["predicted_genre"] in STANDARD_GENRES
                            else 0
                        )
                        chosen_genre = rc1.selectbox(
                            "Genre",
                            list(STANDARD_GENRES),
                            index=default_idx,
                            key=f"rev_genre_{tid}",
                        )
                        if rc2.button("Confirm", key=f"rev_ok_{tid}"):
                            db.update_classification_review_status(tid, "confirmed")
                            st.success("Confirmed locally.")
                            st.rerun()
                        if rc3.button("Relabel & Save", key=f"rev_fix_{tid}", type="primary"):
                            db.upsert_label_correction(
                                track_id=tid,
                                title=item["title"],
                                artist=item["artist"],
                                old_genre=item["predicted_genre"],
                                new_genre=chosen_genre,
                                tags_snapshot=tags,
                                notes="Corrected via Dashboard Review tab",
                            )
                            db.update_track_classification(
                                track_id=tid,
                                genre=chosen_genre,
                                playlist_name="",
                                vibe_tags=[],
                                reason=f"Manually relabeled from {item['predicted_genre']} via Review tab.",
                            )
                            db.update_classification_review_status(tid, "corrected")
                            st.success(f"Saved correction: {item['predicted_genre']} → {chosen_genre}.")
                            st.rerun()

        # ---------------- Tab 7: Loss Sentinel ----------------
        with tab_map["Loss Sentinel"]:
            st.subheader("Playlist Git-Diff & Loss-Prevention Sentinel")
            sc1, sc2 = st.columns(2)
            if sc1.button("Run Sentinel Snapshot (skip unchanged snapshot_id)"):
                try:
                    spotify = SpotifyClient(db=db)
                    res = run_sentinel_snapshot(db, spotify)
                    st.session_state["sentinel_res"] = res
                    st.success(
                        f"Scanned {res['playlists_total']} playlist(s): "
                        f"fetched={res['fetched']}, cache_hits={res['cache_hits']}, "
                        f"diffs={len(res['diff_events'])}."
                    )
                except SpotifyQuotaError as exc:
                    st.warning(f"Spotify quota cooldown active: {exc}")
                except Exception as exc:
                    st.error(f"Sentinel snapshot failed: {exc}")

            if sc2.button("Export Stored Snapshots (CSV / JSON / M3U)"):
                paths = export_library_snapshots(db, ("csv", "json", "m3u"))
                st.success(f"Exported {len(paths)} file(s) to exports/.")

            diffs = list_recent_diffs(db, limit=50)
            if diffs:
                st.markdown("#### Recent Playlist Diffs")
                st.dataframe(diffs, width="stretch", hide_index=True)

            grave_q = st.text_input("Search Graveyard Ledger", placeholder="track, artist, playlist, or ISRC", key="grave_q")
            grave = list_graveyard(db, query=grave_q)
            st.markdown(f"#### Graveyard Ledger ({len(grave)} disappeared/unplayable)")
            if grave:
                st.dataframe(grave, width="stretch", hide_index=True)
            else:
                st.caption("No disappeared or unplayable tracks logged yet.")

        # ---------------- Tab 8: Lyric Brain & Diary ----------------
        if "Lyric Brain & Diary" in tab_map:
          with tab_map["Lyric Brain & Diary"]:
            st.subheader("Whole-Library Lyric Search & Life Diary (LRCLIB)")
            synced_cnt = db.conn.execute("SELECT COUNT(*) FROM track_lyrics WHERE status = 'ok'").fetchone()[0]
            chunk_cnt = db.conn.execute("SELECT COUNT(*) FROM lyric_embeddings").fetchone()[0]
            lm1, lm2 = st.columns(2)
            lm1.metric("Tracks with Lyrics", synced_cnt)
            lm2.metric("Embedded Lyric Chunks", chunk_cnt)

            lq = st.text_input("Search lyrics by meaning or exact phrase", placeholder="e.g. rain and coming home", key="lyric_q")
            lc1, lc2 = st.columns(2)
            kw_mode = lc1.checkbox("Offline keyword mode (no Gemini call)", value=True, key="lyric_kw")
            if lc1.button("Search Lyrics", key="lyric_go") and lq.strip():
                try:
                    if kw_mode:
                        st.session_state["lyric_hits"] = search_lyrics_keyword(db, lq.strip())
                    else:
                        eng = EmbeddingEngine()
                        qv = eng.embed_text(lq.strip())
                        st.session_state["lyric_hits"] = search_lyrics_semantic(db, qv, model=eng.model, dims=eng.dims)
                except Exception as exc:
                    st.error(f"Lyric search failed: {exc}")

            if lc2.button("Export Markdown Life Diary (14d)", key="diary_go"):
                notes = export_lyric_diary(db, output_dir=DEFAULT_DIARY_DIR, days=14)
                st.success(f"Exported {len(notes)} Markdown note(s) to {DEFAULT_DIARY_DIR}/.")

            for hit in st.session_state.get("lyric_hits") or []:
                ts = f" @{hit['timestamp']}" if hit.get("timestamp") else ""
                st.markdown(f"**{hit['name']}** — {hit['artists']}{ts} *(score={hit['score']:.3f})*")
                st.caption(hit["snippet"].replace("\n", " / "))

        # ---------------- Tab 9: History Archaeology ----------------
        if "History Archaeology" in tab_map:
          with tab_map["History Archaeology"]:
            st.subheader("Lifetime Extended History Archaeology (Local Only)")
            rep = compute_archaeology_report(db)
            am1, am2, am3, am4 = st.columns(4)
            am1.metric("Valid Plays (≥30s)", f"{rep['totals']['valid_plays']:,}")
            am2.metric("Total Hours", f"{rep['totals']['total_hours']:,.1f}")
            am3.metric("Rediscovery Debt", len(rep["rediscovery_debt"]))
            am4.metric("Early Skips (<10s)", len(rep["early_skips"]))

            if rep["totals"]["rows"] == 0:
                st.info("Drop Spotify Extended Streaming History JSON into `data/extended_history/` and run `scripts/import_history.py`.")
            else:
                if rep["yearly_hours"]:
                    st.markdown("#### Hours per Year")
                    st.bar_chart(rep["yearly_hours"])
                if rep["rediscovery_debt"]:
                    st.markdown("#### Rediscovery Debt (6–24m ago ≥5 plays, 0 in last 90d)")
                    st.dataframe(rep["rediscovery_debt"], width="stretch", hide_index=True)
                if rep["burnout_curves"]:
                    st.markdown("#### Burnout & Obsession Curves")
                    st.dataframe(rep["burnout_curves"], width="stretch", hide_index=True)
                if rep["on_this_day"]:
                    st.markdown("#### On This Day")
                    st.json(rep["on_this_day"])
                if rep["early_skips"]:
                    st.markdown("#### True Early-Skip Audit (<10s)")
                    st.dataframe(rep["early_skips"], width="stretch", hide_index=True)

        # ---------------- Tab 10: Autopilot & Matchday ----------------
        if "Autopilot & Matchday" in tab_map:
          with tab_map["Autopilot & Matchday"]:
            st.subheader("Windows Autopilot, Matchday DJ, Drop Radar & Desktop Sync")
            import json as _json

            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown("#### Autopilot State")
                if AUTOPILOT_STATE_PATH.exists():
                    ap = _json.loads(AUTOPILOT_STATE_PATH.read_text(encoding="utf-8"))
                    ctx = ap.get("context") or {}
                    rec = ap.get("recommendation") or {}
                    proc_str = ctx.get("process_name") or "unknown"
                    st.write(
                        f"**App:** `{ctx.get('app_category', '—')}` (`{proc_str}`) · "
                        f"**Weather:** `{ctx.get('weather_bucket', '—')}` · "
                        f"**Suggested:** `{rec.get('recommended_playlist', '—')}`"
                    )
                    if rec.get("all_matched_rules"):
                        st.caption(f"Matched rules: {', '.join(rec['all_matched_rules'])}")
                    notes = [n for n in (ctx.get("weather_note"), ctx.get("calendar_note")) if n and n not in ("ok", "cached")]
                    if notes:
                        st.caption(" · ".join(notes))
                    with st.expander("View raw autopilot state"):
                        st.json(ap)
                else:
                    st.caption("Not running yet — start `scripts/autopilot.py --mode suggest` to enable context hints.")

                st.markdown("#### Drop Radar Watchlist")
                raw_drops = load_drop_watchlist_file(DROPS_PATH)
                clean_drops, _ = strip_dummy_drop_items(raw_drops)
                if clean_drops:
                    st.dataframe(clean_drops, width="stretch", hide_index=True)
                else:
                    st.caption("No tracked drops yet — add titles in watchlists/drops.json.")

            with cc2:
                st.markdown("#### Matchday State & Teams")
                if DEFAULT_MATCHDAY_STATE_PATH.exists():
                    md_state = _json.loads(DEFAULT_MATCHDAY_STATE_PATH.read_text(encoding="utf-8"))
                    st.write(f"**State:** `{md_state.get('state', 'idle')}` · **Playlist:** `{md_state.get('playlist') or '—'}`")
                else:
                    st.caption("No active matchday state yet.")

                md_cfg = load_matchday_config(DEFAULT_MATCHDAY_PATH)
                teams = md_cfg.get("teams") or []
                if teams:
                    st.dataframe(
                        [
                            {
                                "Team": t.get("name", ""),
                                "Pre-Match": t.get("pre_match_playlist", ""),
                                "Win": t.get("win_playlist", ""),
                                "Cooldown": t.get("cooldown_playlist", ""),
                            }
                            for t in teams
                        ],
                        width="stretch",
                        hide_index=True,
                    )
                if not (md_cfg.get("fixtures") or []):
                    st.caption("No upcoming fixtures configured yet.")
                with st.expander("Edit / view raw matchday config"):
                    st.json(md_cfg)

                st.markdown("#### Ambient Desktop Sync")
                if DEFAULT_SYNC_JSON_PATH.exists():
                    sync_data = _json.loads(DEFAULT_SYNC_JSON_PATH.read_text(encoding="utf-8"))
                    tr = sync_data.get("track") or {}
                    pal = sync_data.get("palette") or {}
                    st.write(f"**Now Playing:** {tr.get('name', 'Idle')} · **Palette:** `{pal.get('primary', '')}` / `{pal.get('accent', '')}`")
                    if sync_data.get("active_lyric"):
                        st.caption(f"*{sync_data['active_lyric']}*")
                else:
                    st.caption("No live desktop sync feed yet — updates automatically when `main.py` runs.")

        # ---------------- Tab 11: Group Queue ----------------
        if "Group Queue" in tab_map:
          with tab_map["Group Queue"]:
            st.subheader("'No-Veto' Group Queue Mediator (Zero Spotify Quota)")
            uploads = st.file_uploader(
                "Upload 2–5 exported CSV or JSON playlists",
                type=["csv", "json"],
                accept_multiple_files=True,
            )
            veto_raw = st.text_input("Veto artists or tracks (comma-separated)", placeholder="e.g. Artist X, Song Y")
            gq_limit = st.slider("Queue length", 5, 60, 25, key="gq_limit")
            if st.button("Solve Fair Group Queue", type="primary") and uploads:
                by_contrib = {}
                for uf in uploads[:5]:
                    by_contrib[Path(uf.name).stem] = parse_playlist_file_bytes(uf.name, uf.getvalue(), contributor=Path(uf.name).stem)
                vetos = [v.strip() for v in veto_raw.split(",") if v.strip()]
                gq_res = solve_fair_group_queue(by_contrib, veto_terms=vetos, limit=gq_limit)
                st.session_state["gq_res"] = gq_res

            gq_res = st.session_state.get("gq_res")
            if gq_res:
                st.json(gq_res["summary"])
                if gq_res["summary"]["picks_per_contributor"]:
                    st.bar_chart(gq_res["summary"]["picks_per_contributor"])
                st.dataframe(gq_res["queue"], width="stretch", hide_index=True)
                import csv as _csv, io as _io
                buf = _io.StringIO()
                w = _csv.writer(buf)
                w.writerow(["position", "title", "artists", "contributor", "overlap_count"])
                for idx, t in enumerate(gq_res["queue"], start=1):
                    w.writerow([idx, t.get("name", ""), t.get("artists", ""), ",".join(t.get("shared_by") or []), t.get("overlap_count", 1)])
                st.download_button("Download group_queue.csv", buf.getvalue(), file_name="group_queue.csv", mime="text/csv")
    finally:
        db.close()


if __name__ == "__main__":
    main()
