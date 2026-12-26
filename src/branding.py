from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dotenv import load_dotenv

from src.classifier import map_legacy_genre
from src.logger import get_logger

if TYPE_CHECKING:
    from src.db import StateDB
    from src.spotify import SpotifyClient

load_dotenv()

logger = get_logger(__name__)

BRAND_PRESETS = ("studio", "minimal", "architectural")
DEFAULT_BRAND_PRESET = os.getenv("BRAND_PRESET", "studio").strip().lower()
MIN_PLAYLIST_TRACKS_FOR_FOLDER = int(os.getenv("MIN_PLAYLIST_TRACKS_FOR_FOLDER", "4"))

FOLDER_PINNED = "PINNED (Top)"
FOLDER_MY_SOUND = "01 · MY SOUND"
FOLDER_COLLECTIONS = "02 · COLLECTIONS"
FOLDER_PRE_AGENT_REVIEW = "PRE-AGENT (review)"
FOLDER_CLEANUP_QUEUE = "OLD — Cleanup Queue"

# Kept as semantic aliases so existing imports never break.
FOLDER_STUDIO = FOLDER_MY_SOUND
FOLDER_PERSONAL = FOLDER_COLLECTIONS
FOLDER_FOLLOWED = FOLDER_COLLECTIONS
FOLDER_LIBRARY = FOLDER_MY_SOUND
FOLDER_ROTATION = FOLDER_PINNED
FOLDER_SONICS = FOLDER_MY_SOUND
FOLDER_STATES = FOLDER_MY_SOUND
FOLDER_RADAR = FOLDER_MY_SOUND
FOLDER_ARCHIVE = FOLDER_COLLECTIONS

FOLDER_ORDER: tuple[str, ...] = (
    FOLDER_PINNED,
    FOLDER_MY_SOUND,
    FOLDER_COLLECTIONS,
)

FOLDER_ACCENTS: dict[str, str] = {
    FOLDER_PINNED: "#FF5A36",
    FOLDER_MY_SOUND: "#E6D5B8",
    FOLDER_COLLECTIONS: "#7C828D",
}

INBOX_KEY = "system:inbox"
HEAVY_ROTATION_KEY = "system:heavy_rotation"
DISCOVERY_KEY = "discovery:radar"

# Exact legacy preset names across v1/v2/v3 so cleanup scripts detect old agent playlists reliably.
OLD_AGENT_PLAYLIST_NAMES: frozenset[str] = frozenset({
    # v3 studio names
    "on loop",
    "warm timber",
    "velvet hours",
    "concrete verse",
    "neon pulse",
    "quiet signal",
    "unplugged room",
    "static & wire",
    "gloss & stereo",
    "blue room",
    "chamber & keys",
    "bombay tape",
    "high voltage",
    "open prairie",
    "sol & bass",
    "wide frame",
    "odd pressings",
    "02:00 am",
    "zero noise",
    "redline",
    "first light",
    "open lane",
    "fresh press // radar",
    # v3 minimal names
    "velvet",
    "concrete",
    "unplugged",
    "gloss",
    "chamber",
    "after hours",
    "fresh press",
    # v3 architectural names
    "01.1 — on loop",
    "02.01 — warm timber",
    "02.02 — velvet hours",
    "02.03 — concrete verse",
    "02.04 — neon pulse",
    "02.05 — quiet signal",
    "02.06 — unplugged room",
    "02.07 — static & wire",
    "02.08 — gloss & stereo",
    "02.09 — blue room",
    "02.10 — chamber & keys",
    "02.11 — bombay tape",
    "02.12 — high voltage",
    "02.13 — open prairie",
    "02.14 — sol & bass",
    "02.15 — wide frame",
    "02.16 — odd pressings",
    "03.01 — 02:00 am",
    "03.02 — zero noise",
    "03.03 — redline",
    "03.04 — first light",
    "03.05 — open lane",
    "04.01 — fresh press",
})


@dataclass(frozen=True)
class BrandSpec:
    internal_key: str
    display_name: str
    folder_group: str
    catalog_code: str
    description: str
    accent_hex: str
    subtitle: str
    legacy_names: tuple[str, ...] = ()


# (internal_key, folder_group, catalog_code, studio, minimal, arch, description, subtitle, accent_override, legacy_names)
_BASE_CATALOG: tuple[tuple[str, str, str, str, str, str, str, str, str | None, tuple[str, ...]], ...] = (
    (
        HEAVY_ROTATION_KEY,
        FOLDER_PINNED,
        "00.1",
        "On Loop · Rotation",
        "on loop · rotation",
        "00.1 — ON LOOP",
        "Tracks earning repeat spins right now. Pruned automatically once they cool off.",
        "HEAVY ROTATION · 14D",
        "#FF5A36",
        ("Auto: Heavy Rotation", "On Loop", "on loop", "01.1 — ON LOOP"),
    ),
    (
        DISCOVERY_KEY,
        FOLDER_MY_SOUND,
        "01.90",
        "Fresh Press · Radar",
        "fresh press · radar",
        "01.90 — FRESH PRESS",
        "Unheard picks tuned to your recent rotation and mood profile.",
        "DISCOVERY RADAR",
        "#A8FF60",
        ("Fresh Press // Radar", "Fresh Press", "Fresh Press · Radar", "fresh press", "04.01 — FRESH PRESS", "00.2 — FRESH PRESS"),
    ),
    (
        "genre:Hip-Hop & Rap",
        FOLDER_STUDIO,
        "01.01",
        "Concrete Verse · Hip-Hop",
        "concrete · hip-hop",
        "01.01 — HIP-HOP",
        "Sharp drums, lyricism, trap, drill, and low-end weight across hip-hop.",
        "HIP-HOP & RAP",
        "#E6D5B8",
        ("Auto: Hip-Hop & Rap", "Concrete Verse", "concrete", "02.03 — CONCRETE VERSE"),
    ),
    (
        "genre:R&B & Soul",
        FOLDER_STUDIO,
        "01.02",
        "Velvet Hours · R&B",
        "velvet · r&b",
        "01.02 — R&B & SOUL",
        "Silk harmonies, neo-soul grooves, alt-R&B, and late-night slow jams.",
        "R&B & SOUL",
        "#E6D5B8",
        ("Auto: R&B & Soul", "Velvet Hours", "velvet", "02.02 — VELVET HOURS"),
    ),
    (
        "genre:Pop",
        FOLDER_STUDIO,
        "01.03",
        "Gloss & Stereo · Pop",
        "gloss · pop",
        "01.03 — POP",
        "Crisp production, undeniable hooks, synth-pop, K-pop, and Latin crossover.",
        "POP",
        "#E6D5B8",
        ("Auto: Pop", "Gloss & Stereo", "gloss", "02.08 — GLOSS & STEREO", "Auto: Latin & Reggaeton", "Sol & Bass"),
    ),
    (
        "genre:Rock & Indie",
        FOLDER_STUDIO,
        "01.04",
        "Warm Timber · Rock & Indie",
        "warm timber · rock & indie",
        "01.04 — ROCK & INDIE",
        "Guitars, alt-rock, indie warmth, acoustic ballads, punk, and roots.",
        "ROCK & INDIE",
        "#E6D5B8",
        (
            "Auto: Rock & Indie",
            "Auto: Rock & Alternative",
            "Auto: Indie & Folk",
            "Auto: Acoustic & Soft",
            "Auto: Metal & Punk",
            "Auto: Country & Americana",
            "Warm Timber",
            "Static & Wire",
            "Unplugged Room",
            "High Voltage",
            "Open Prairie",
            "02.01 — WARM TIMBER",
            "02.06 — UNPLUGGED ROOM",
            "02.07 — STATIC & WIRE",
        ),
    ),
    (
        "genre:Electronic & Chill",
        FOLDER_STUDIO,
        "01.05",
        "Neon Pulse · Electronic & Chill",
        "neon pulse · electronic & chill",
        "01.05 — ELECTRONIC & CHILL",
        "Synths, house, lo-fi textures, ambient calm, jazz, classical, and scores.",
        "ELECTRONIC & CHILL",
        "#E6D5B8",
        (
            "Auto: Electronic & Chill",
            "Auto: Electronic & Dance",
            "Auto: Lo-Fi & Chill",
            "Auto: Jazz & Blues",
            "Auto: Classical & Instrumental",
            "Auto: Soundtrack & Score",
            "Auto: Other",
            "Neon Pulse",
            "Quiet Signal",
            "Blue Room",
            "Chamber & Keys",
            "Wide Frame",
            "Odd Pressings",
            "02.04 — NEON PULSE",
            "02.05 — QUIET SIGNAL",
        ),
    ),
    (
        "genre:Hindi & Desi",
        FOLDER_STUDIO,
        "01.06",
        "Bombay Tape · Desi",
        "bombay tape · desi",
        "01.06 — HINDI & DESI",
        "Bollywood classics, indie Hindi, Punjabi cuts, and South Asian favorites.",
        "HINDI & DESI",
        "#E6D5B8",
        ("Auto: Hindi & Desi", "Auto: Bollywood & Hindi", "Bombay Tape", "02.11 — BOMBAY TAPE"),
    ),
    (
        INBOX_KEY,
        FOLDER_STUDIO,
        "01.99",
        "Inbox · Gathering",
        "inbox · gathering",
        "01.99 — INBOX",
        "Holding room for emerging genres until they reach 5 tracks and earn their own playlist.",
        "THRESHOLD HOLDING",
        "#7C828D",
        ("Inbox", "Inbox · Gathering", "inbox · gathering", "00.1 — INBOX"),
    ),
)


def normalize_preset(preset: str | None = None) -> str:
    value = (preset or DEFAULT_BRAND_PRESET or "studio").strip().lower()
    return value if value in BRAND_PRESETS else "studio"


def _pick_name(studio: str, minimal: str, arch: str, preset: str) -> str:
    if preset == "minimal":
        return minimal
    if preset == "architectural":
        return arch
    return studio


def get_all_brand_specs(preset: str | None = None) -> list[BrandSpec]:
    resolved = normalize_preset(preset)
    specs: list[BrandSpec] = []
    for key, folder, code, studio, minimal, arch, desc, sub, accent_override, legacy in _BASE_CATALOG:
        all_aliases = tuple(dict.fromkeys((*legacy, studio, minimal, arch)))
        specs.append(
            BrandSpec(
                internal_key=key,
                display_name=_pick_name(studio, minimal, arch, resolved),
                folder_group=folder,
                catalog_code=code,
                description=desc,
                accent_hex=accent_override or FOLDER_ACCENTS[folder],
                subtitle=sub,
                legacy_names=all_aliases,
            )
        )
    return specs


def get_brand_spec(internal_key: str, preset: str | None = None) -> BrandSpec:
    resolved = normalize_preset(preset)
    if internal_key.startswith("genre:"):
        mapped = map_legacy_genre(internal_key.split(":", 1)[1])
        internal_key = f"genre:{mapped}"

    for spec in get_all_brand_specs(resolved):
        if spec.internal_key == internal_key:
            return spec

    if internal_key.startswith("vibe:"):
        label = internal_key.split(":", 1)[1]
        folder = FOLDER_MY_SOUND
        name = label.lower() if resolved == "minimal" else (f"01.98 — {label.upper()}" if resolved == "architectural" else label)
        return BrandSpec(internal_key, name, folder, "01.98", f"Songs matched to the {label.lower()} mood.", FOLDER_ACCENTS[folder], label.upper(), (f"Vibe: {label}",))

    label = internal_key.split(":", 1)[-1]
    return BrandSpec(
        internal_key=internal_key,
        display_name=format_archive_name(label, resolved),
        folder_group=FOLDER_COLLECTIONS,
        catalog_code="02.00",
        description=f"Archived snapshot of '{label}'.",
        accent_hex=FOLDER_ACCENTS[FOLDER_COLLECTIONS],
        subtitle="PRE-AGENT ARCHIVE",
        legacy_names=(label,),
    )


def format_archive_name(old_name: str, preset: str | None = None) -> str:
    resolved = normalize_preset(preset)
    clean = old_name.strip()
    if clean.lower().startswith(("vault — ", "vault - ", "vault: ", "old — ")):
        return clean
    if resolved == "minimal":
        return f"vault — {clean.lower()}"
    if resolved == "architectural":
        return f"02 — VAULT: {clean.upper()}"
    return f"Vault — {clean}"


def is_known_agent_playlist_name(name: str) -> bool:
    """Returns True if name matches any legacy prefix or v1/v2/v3/v4 agent preset title."""
    clean = name.strip().lower()
    if clean.startswith(("auto: ", "vibe: ", "old — ")):
        return True
    if clean in OLD_AGENT_PLAYLIST_NAMES:
        return True
    for spec in get_all_brand_specs("studio"):
        if clean in {n.strip().lower() for n in (*spec.legacy_names, spec.display_name)}:
            return True
    return False


def resolve_legacy_key(playlist_name: str) -> str | None:
    """Maps a legacy Auto:/Vibe: name or any preset display name to a current core internal_key."""
    target = playlist_name.strip().lower()
    for spec in get_all_brand_specs("studio"):
        candidates = {n.strip().lower() for n in (*spec.legacy_names, spec.display_name)}
        if target in candidates:
            return spec.internal_key
    if target.startswith("auto: "):
        genre = playlist_name.strip()[6:].strip()
        if genre.lower() == "heavy rotation":
            return HEAVY_ROTATION_KEY
        return genre_key(map_legacy_genre(genre))
    if target.startswith("vibe: "):
        vibe = playlist_name.strip()[6:].strip()
        return f"vibe:{vibe}"
    return None


def genre_key(genre: str) -> str:
    return f"genre:{map_legacy_genre(genre)}"


def vibe_key(vibe: str) -> str:
    return f"vibe:{vibe}"


def should_consolidate(
    track_count: int,
    min_tracks: int = MIN_PLAYLIST_TRACKS_FOR_FOLDER,
) -> bool:
    return track_count < min_tracks


def build_consolidation_recommendations(
    playlists: list[dict],
    min_tracks: int = MIN_PLAYLIST_TRACKS_FOR_FOLDER,
) -> list[dict]:
    recs: list[dict] = []
    for pl in playlists:
        count = int(pl.get("track_count", 0) or 0)
        if count < min_tracks:
            recs.append({
                "playlist_id": pl.get("id", ""),
                "name": pl.get("name", ""),
                "track_count": count,
                "recommendation": (
                    "Empty — archive or delete after snapshot."
                    if count == 0
                    else f"Only {count} track(s) (<{min_tracks}) — consolidate into Inbox · Gathering."
                ),
            })
    return recs


def generate_curator_description(
    playlist_name: str,
    sample_tracks: list[dict] | None = None,
) -> str:
    fallback = f"A curated sequence centered around {playlist_name}."
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return fallback
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        sample_block = ""
        if sample_tracks:
            names = [f"{t['name']} - {t['artists']}" for t in sample_tracks[:8]]
            sample_block = f"\nSample tracks: {', '.join(names)}"
        prompt = (
            f"Write ONE crisp, evocative, vinyl-liner-note-style playlist description "
            f"(max 16 words, no emojis, no quotes, never robotic) for a Spotify playlist named "
            f"'{playlist_name}'.{sample_block}"
        )
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.6),
        )
        text = (resp.text or "").strip().strip('"').strip("'")
        return text[:180] if text else fallback
    except Exception as exc:
        logger.debug("Falling back to local description for '%s': %s", playlist_name, exc)
        return fallback


def sync_playlist_cover(
    db: StateDB,
    spotify: SpotifyClient,
    playlist_id: str,
    spec: BrandSpec,
    preset: str,
    force: bool = False,
) -> tuple[str, str | None, str | None]:
    """
    Generates and uploads the 640x640 matte JPEG cover if missing or hash changed.
    Never swallows SpotifyQuotaError so quota cooldown stops immediately.

    Returns:
        (status, cover_hash, error_message)
        where status is one of: "uploaded", "skipped_unchanged", "failed".
    """
    from src.covers import compute_cover_hash, generate_and_save_cover
    from src.spotify import SpotifyQuotaError

    target_hash = compute_cover_hash(spec, preset)
    reg = db.get_registered_playlist(spec.internal_key)
    if not force and reg and reg.get("cover_hash") == target_hash:
        return "skipped_unchanged", target_hash, None

    try:
        jpeg_bytes, cover_hash, _ = generate_and_save_cover(spec, preset=preset)
        spotify.upload_playlist_cover(playlist_id, jpeg_bytes)
        db.update_registered_cover_hash(spec.internal_key, cover_hash)
        logger.info("Uploaded 640x640 matte cover for '%s'.", spec.display_name)
        return "uploaded", cover_hash, None
    except SpotifyQuotaError:
        raise
    except Exception as exc:
        err_msg = str(exc)
        logger.warning(
            "Could not upload cover for '%s' (check ugc-image-upload scope): %s",
            spec.display_name,
            err_msg,
        )
        return "failed", None, err_msg


def upload_cover_for_playlist(
    db: StateDB,
    spotify: SpotifyClient,
    playlist_id: str,
    spec: BrandSpec,
    preset: str,
    force: bool = False,
) -> str | None:
    """Generates and uploads the 640x640 matte JPEG cover if missing or hash changed."""
    _, cover_hash, _ = sync_playlist_cover(
        db=db,
        spotify=spotify,
        playlist_id=playlist_id,
        spec=spec,
        preset=preset,
        force=force,
    )
    return cover_hash


def resolve_or_create_playlist(
    db: StateDB,
    spotify: SpotifyClient,
    internal_key: str,
    preset: str | None = None,
    register_if_missing: bool = True,
    upload_cover_on_create: bool = True,
) -> tuple[str, bool, str]:
    """
    Resolves a managed playlist by stable internal_key in playlist_registry first so
    renamed editorial playlists are NEVER recreated as old 'Auto: ...' playlists.
    When creating a NEW playlist, automatically generates & uploads its 640x640 matte
    cover immediately so it never shows Spotify's default 4-square collage.

    Returns:
        (playlist_id, created_playlist, display_name)
    """
    resolved_preset = normalize_preset(preset)
    spec = get_brand_spec(internal_key, preset=resolved_preset)

    registered = db.get_registered_playlist(spec.internal_key)
    if registered and registered.get("playlist_id"):
        return registered["playlist_id"], False, registered["display_name"]

    # Check Spotify for existing branded or legacy Auto:/Vibe: playlist
    spotify.load_playlists()
    candidates = (spec.display_name, *spec.legacy_names)
    for candidate in candidates:
        existing_id = spotify.find_playlist_id(candidate)
        if existing_id:
            if register_if_missing:
                db.upsert_registered_playlist(
                    internal_key=spec.internal_key,
                    playlist_id=existing_id,
                    display_name=candidate,
                    folder_group=spec.folder_group,
                    catalog_code=spec.catalog_code,
                    description=spec.description,
                    accent_hex=spec.accent_hex,
                )
            return existing_id, False, candidate

    # Create a brand-new private playlist using the active preset name
    playlist_id = spotify.get_or_create_playlist(
        spec.display_name,
        description=spec.description,
    )
    if register_if_missing:
        db.upsert_registered_playlist(
            internal_key=spec.internal_key,
            playlist_id=playlist_id,
            display_name=spec.display_name,
            folder_group=spec.folder_group,
            catalog_code=spec.catalog_code,
            description=spec.description,
            accent_hex=spec.accent_hex,
        )

    if upload_cover_on_create:
        upload_cover_for_playlist(
            db=db,
            spotify=spotify,
            playlist_id=playlist_id,
            spec=spec,
            preset=resolved_preset,
            force=True,
        )

    return playlist_id, True, spec.display_name
