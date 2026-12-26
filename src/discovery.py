from __future__ import annotations

import os
from typing import Literal

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.branding import get_brand_spec, normalize_preset, resolve_or_create_playlist, sync_playlist_cover
from src.db import StateDB
from src.logger import get_logger
from src.spotify import SpotifyClient

load_dotenv()

logger = get_logger(__name__)

DISCOVERY_KEY = "discovery:radar"


class DiscoveryCandidate(BaseModel):
    title: str
    artist: str
    reason: str = Field(max_length=160)


class DiscoveryBatch(BaseModel):
    tracks: list[DiscoveryCandidate]


def _fetch_lastfm_similar_artists(seed_artists: list[str], api_key: str, limit: int = 5) -> list[str]:
    """Optional Last.fm enrichment when LASTFM_API_KEY is configured."""
    similar: list[str] = []
    seen = {a.lower() for a in seed_artists}
    for artist in seed_artists[:3]:
        try:
            resp = requests.get(
                "https://ws.audioscrobbler.com/2.0/",
                params={
                    "method": "artist.getsimilar",
                    "artist": artist,
                    "api_key": api_key,
                    "format": "json",
                    "limit": limit,
                },
                timeout=10,
            )
            resp.raise_for_status()
            items = (resp.json().get("similarartists") or {}).get("artist") or []
            for entry in items:
                name = entry.get("name", "").strip()
                if name and name.lower() not in seen:
                    seen.add(name.lower())
                    similar.append(name)
        except Exception as exc:
            logger.debug("Last.fm lookup failed for '%s': %s", artist, exc)
    return similar


def build_seed_context(db: StateDB) -> dict:
    """Summarizes recent Heavy Rotation artists, top genres, moods, and negative discovery signals."""
    hr = db.get_heavy_rotation_candidates(min_plays=2, window_days=30)
    seed_artists = list(dict.fromkeys(t["artists"].split(",")[0].strip() for t in hr if t.get("artists")))[:10]
    if not seed_artists:
        recent = db.get_all_tracks()[:15]
        seed_artists = list(dict.fromkeys(t["artists"].split(",")[0].strip() for t in recent if t.get("artists")))[:10]

    top_genres = db.get_top_genres(limit=5)
    top_moods = db.get_top_moods(limit=8)
    avoid_rows = db.get_discovery_tracks(status="skipped") + db.get_discovery_tracks(status="removed")
    avoid_ids = [r["track_id"] for r in avoid_rows[:20]]

    lastfm_key = os.getenv("LASTFM_API_KEY", "").strip()
    similar_artists = _fetch_lastfm_similar_artists(seed_artists, lastfm_key) if (lastfm_key and seed_artists) else []

    return {
        "seed_artists": seed_artists,
        "top_genres": top_genres,
        "top_moods": top_moods,
        "avoid_ids": avoid_ids,
        "similar_artists": similar_artists,
    }


def propose_discovery_tracks(
    seed_context: dict,
    count: int = 18,
    model: str | None = None,
) -> list[DiscoveryCandidate]:
    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
    resolved_model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    artists_str = ", ".join(seed_context.get("seed_artists") or []) or "Mixed tastes"
    genres_str = ", ".join(f"{g} ({c})" for g, c in (seed_context.get("top_genres") or [])) or "Eclectic"
    moods_str = " | ".join(seed_context.get("top_moods") or []) or "No mood notes yet"
    similar_str = ", ".join(seed_context.get("similar_artists") or [])

    similar_block = f"\nRelated artists (Last.fm signal): {similar_str}" if similar_str else ""
    avoid_block = (
        f"\nNote: Avoid overly generic billboard hits; user has skipped {len(seed_context.get('avoid_ids', []))} past picks."
        if seed_context.get("avoid_ids")
        else ""
    )

    prompt = (
        f"Recommend {count} real, officially released songs on Spotify that fit this listener's exact taste, "
        f"prioritizing fresh discoveries they likely haven't heard yet.\n\n"
        f"Recent Heavy Rotation artists: {artists_str}\n"
        f"Top genres: {genres_str}\n"
        f"Recent mood texture notes: {moods_str}"
        f"{similar_block}{avoid_block}\n\n"
        f"Return JSON with `tracks`: each containing exact `title`, primary `artist`, and a crisp 1-line `reason`."
    )

    resp = client.models.generate_content(
        model=resolved_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DiscoveryBatch,
            temperature=0.65,
        ),
    )
    if not resp.text:
        return []
    parsed = DiscoveryBatch.model_validate_json(resp.text)
    return parsed.tracks


def _load_liked_track_ids(spotify: SpotifyClient, max_pages: int = 10) -> set[str]:
    """Best-effort fetch of Liked Song IDs to exclude from Fresh Press // Radar."""
    liked: set[str] = set()
    try:
        pages = 0
        for _, tracks, _, _ in spotify.iter_saved_tracks(start_offset=0, page_size=50):
            liked.update(t["id"] for t in tracks)
            pages += 1
            if pages >= max_pages:
                break
    except Exception as exc:
        logger.debug("Skipping Liked Songs exclusion lookup (check user-library-read scope): %s", exc)
    return liked


def generate_fresh_press(
    db: StateDB,
    spotify: SpotifyClient,
    count: int = 18,
    dry_run: bool = False,
    preset: str | None = None,
    candidates: list[DiscoveryCandidate] | None = None,
    upload_cover: bool = True,
) -> dict:
    """
    Resolves candidate tracks via GET /v1/search, strictly excludes already-known tracks
    (checked_tracks, play_events, and Liked Songs), and optionally routes them into
    the branded 'Fresh Press // Radar' playlist.
    """
    seed_context = build_seed_context(db)
    summary_seed = (
        f"artists={', '.join(seed_context['seed_artists'][:5])}; "
        f"genres={', '.join(g for g, _ in seed_context['top_genres'][:3])}"
    )

    proposed = candidates if candidates is not None else propose_discovery_tracks(seed_context, count=count)
    known_ids = db.get_known_track_ids()
    liked_ids = _load_liked_track_ids(spotify)
    past_discovery_ids = {r["track_id"] for r in db.get_discovery_tracks()}
    excluded_ids = known_ids | liked_ids | past_discovery_ids

    verified: list[dict] = []
    skipped_known = 0
    unresolved = 0
    seen_new: set[str] = set()

    for cand in proposed:
        query = f"track:{cand.title} artist:{cand.artist}"
        match = spotify.search_track(query, limit=1)
        if not match:
            unresolved += 1
            continue
        if match["id"] in excluded_ids or match["id"] in seen_new:
            skipped_known += 1
            continue
        seen_new.add(match["id"])
        match["reason"] = cand.reason
        verified.append(match)

    result = {
        "seed_context": summary_seed,
        "proposed": len(proposed),
        "verified": verified,
        "skipped_known": skipped_known,
        "unresolved": unresolved,
        "playlist_id": None,
        "playlist_name": get_brand_spec(DISCOVERY_KEY, preset=preset).display_name,
        "taste_profile_note": (
            "Tip: On Spotify, open 'Fresh Press · Radar' -> '...' -> "
            "'Exclude from your taste profile' so discovery experiments stay isolated."
        ),
    }

    if dry_run or not verified:
        return result

    playlist_id, created, display_name = resolve_or_create_playlist(
        db=db,
        spotify=spotify,
        internal_key=DISCOVERY_KEY,
        preset=preset,
    )
    spotify.replace_playlist_items(
        playlist_id,
        track_uris=[t.get("uri") or f"spotify:track:{t['id']}" for t in verified],
        track_ids=[t["id"] for t in verified],
    )

    if upload_cover:
        resolved_preset = normalize_preset(preset)
        spec = get_brand_spec(DISCOVERY_KEY, preset=resolved_preset)
        sync_playlist_cover(
            db=db,
            spotify=spotify,
            playlist_id=playlist_id,
            spec=spec,
            preset=resolved_preset,
            force=created,
        )

    for track in verified:
        db.save_discovery_track(
            track_id=track["id"],
            seed_context=summary_seed,
            status="suggested",
        )

    result["playlist_id"] = playlist_id
    result["playlist_name"] = display_name
    return result
