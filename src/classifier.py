import os
import time
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, model_validator

from src.logger import get_logger, setup_logging

load_dotenv()

logger = get_logger(__name__)

CONFIDENCE_GATE_THRESHOLD = float(os.getenv("CONFIDENCE_GATE_THRESHOLD", "0.65"))
PLAYLIST_PREFIX = "Auto: "
VIBE_PLAYLIST_PREFIX = "Vibe: "

STANDARD_GENRES: tuple[str, ...] = (
    "Hip-Hop & Rap",
    "R&B & Soul",
    "Pop",
    "Rock & Indie",
    "Electronic & Chill",
    "Hindi & Desi",
)

GenreName = Literal[
    "Hip-Hop & Rap",
    "R&B & Soul",
    "Pop",
    "Rock & Indie",
    "Electronic & Chill",
    "Hindi & Desi",
]

LEGACY_GENRE_MAP: dict[str, str] = {
    # Core 6 (identity)
    "Hip-Hop & Rap": "Hip-Hop & Rap",
    "R&B & Soul": "R&B & Soul",
    "Pop": "Pop",
    "Rock & Indie": "Rock & Indie",
    "Electronic & Chill": "Electronic & Chill",
    "Hindi & Desi": "Hindi & Desi",
    # Previous v1/v2/v3 genres -> 6 core buckets
    "Latin & Reggaeton": "Pop",
    "Rock & Alternative": "Rock & Indie",
    "Indie & Folk": "Rock & Indie",
    "Acoustic & Soft": "Rock & Indie",
    "Metal & Punk": "Rock & Indie",
    "Country & Americana": "Rock & Indie",
    "Electronic & Dance": "Electronic & Chill",
    "Lo-Fi & Chill": "Electronic & Chill",
    "Jazz & Blues": "Electronic & Chill",
    "Classical & Instrumental": "Electronic & Chill",
    "Soundtrack & Score": "Electronic & Chill",
    "Other": "Electronic & Chill",
    "Bollywood & Hindi": "Hindi & Desi",
}

_LEGACY_GENRE_LOOKUP: dict[str, str] = {k.lower(): v for k, v in LEGACY_GENRE_MAP.items()}


def map_legacy_genre(genre: str | None) -> str:
    """Deterministically maps any legacy v1/v2/v3 genre name into one of the 6 core genres."""
    clean = (genre or "").strip()
    if not clean:
        return "Electronic & Chill"
    if clean in _LEGACY_GENRE_LOOKUP.values():
        return clean
    mapped = _LEGACY_GENRE_LOOKUP.get(clean.lower())
    if mapped:
        return mapped
    lower = clean.lower()
    if any(k in lower for k in ("hip", "rap", "trap", "drill")):
        return "Hip-Hop & Rap"
    if any(k in lower for k in ("r&b", "rnb", "soul", "funk")):
        return "R&B & Soul"
    if any(k in lower for k in ("hindi", "bollywood", "desi", "punjabi", "tamil", "telugu")):
        return "Hindi & Desi"
    if any(k in lower for k in ("rock", "indie", "folk", "acoustic", "metal", "punk", "country", "grunge")):
        return "Rock & Indie"
    if any(k in lower for k in ("pop", "latin", "reggaeton", "k-pop")):
        return "Pop"
    return "Electronic & Chill"


STANDARD_VIBES: tuple[str, ...] = (
    "Deep Focus",
    "Gym & High Energy",
    "Late Night Chill",
    "Morning Boost",
    "Driving & Roadtrip",
)

VibeTag = Literal[
    "Deep Focus",
    "Gym & High Energy",
    "Late Night Chill",
    "Morning Boost",
    "Driving & Roadtrip",
]

GENRE_GUIDE = """
Choose exactly ONE primary_genre from these 6 core broad buckets (do NOT invent sub-genres or "Other"):
- Hip-Hop & Rap: hip-hop, rap, trap, drill, melodic rap, boom-bap, Desi hip-hop.
- R&B & Soul: contemporary R&B, neo-soul, alt-R&B, soul, funk, quiet storm, slow jams.
- Pop: pop, synth-pop, dance-pop, K-pop, Latin pop, reggaeton, mainstream crossover.
- Rock & Indie: rock, alternative, indie, folk, acoustic, ballads, punk, metal, country, Americana.
- Electronic & Chill: electronic, EDM, house, techno, synthwave, lo-fi, ambient, jazz, blues, classical, instrumental, film/game soundtracks.
- Hindi & Desi: Bollywood, Hindi playback, indie Hindi, Punjabi, regional South Asian vocal music.

If a track sits between two genres or is unusual, pick the CLOSEST of the 6 core buckets and lower `confidence`.
""".strip()

VIBE_GUIDE = """
Choose 0 to 2 vibe_tags as metadata (ONLY tags that strongly fit; return [] if none strongly apply):
- Deep Focus: Instrumental, ambient, minimal vocals, steady rhythm good for coding/studying.
- Gym & High Energy: High tempo, aggressive/punchy beats, intense workout or hype energy.
- Late Night Chill: Moody, atmospheric, slow/dreamy, introspective evening or rainy-night feel.
- Morning Boost: Bright, upbeat, feel-good, energizing start-of-day sound.
- Driving & Roadtrip: Grooving, nostalgic, sing-along or cruising tempo great for long drives.
""".strip()


def format_playlist_name(genre: str) -> str:
    return f"{PLAYLIST_PREFIX}{genre}"


def format_vibe_playlist_name(vibe: str) -> str:
    return f"{VIBE_PLAYLIST_PREFIX}{vibe}"


_TAG_GENRE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Hip-Hop & Rap", ("hip-hop", "hip hop", "rap", "trap", "drill", "boom bap", "grime")),
    ("R&B & Soul", ("r&b", "rnb", "soul", "neo-soul", "neo soul", "quiet storm", "funk")),
    ("Hindi & Desi", ("bollywood", "hindi", "desi", "punjabi", "filmi", "indian indie", "bhangra")),
    ("Rock & Indie", ("rock", "indie", "indie rock", "alt-rock", "alternative rock", "folk", "acoustic", "metal", "punk", "grunge", "shoegaze")),
    ("Electronic & Chill", ("electronic", "edm", "house", "techno", "synthwave", "lo-fi", "lofi", "ambient", "chillout", "jazz", "classical", "soundtrack", "instrumental")),
    ("Pop", ("pop", "synth-pop", "synthpop", "dance-pop", "k-pop", "kpop", "latin pop", "reggaeton", "electropop")),
)


def _normalize_tag_list(tags: list[dict] | list[str] | list[tuple] | None) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for item in (tags or []):
        if isinstance(item, dict):
            name = str(item.get("tag") or "").strip().lower()
            weight = float(item.get("weight") if item.get("weight") is not None else 0.7)
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            name = str(item[0] or "").strip().lower()
            weight = float(item[1] if item[1] is not None else 0.7)
        else:
            name = str(item).strip().lower()
            weight = 0.7
        if name:
            out.append((name, max(0.0, min(1.0, weight))))
    return out


def infer_tag_hint_genre(tags: list[dict] | list[str] | None) -> tuple[str | None, float]:
    """
    Infers a lightweight consensus core genre from Last.fm micro-tags.
    Returns (genre_or_None, confidence_0_to_1).
    """
    normalized = _normalize_tag_list(tags)
    if not normalized:
        return None, 0.0

    scores: dict[str, float] = {}
    for tag_name, weight in normalized:
        for genre, keywords in _TAG_GENRE_RULES:
            if any(kw == tag_name or kw in tag_name for kw in keywords):
                scores[genre] = scores.get(genre, 0.0) + weight

    if not scores:
        return None, 0.0

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_genre, top_score = ordered[0]
    total_score = sum(scores.values())
    dominance = top_score / max(1e-9, total_score)
    strength = min(1.0, dominance * min(1.0, top_score / 1.0))
    return top_genre, round(strength, 3)


def should_gate_to_review(
    verdict: "GenreVerdict",
    tags: list[dict] | list[str] | None = None,
    threshold: float = CONFIDENCE_GATE_THRESHOLD,
    disagreement_min_strength: float = 0.60,
) -> tuple[bool, str | None, str]:
    """
    Decides whether a track classification should be held in `Inbox · Gathering` and queued
    in `classification_review` instead of routing straight into a core genre playlist.
    """
    tag_hint, strength = infer_tag_hint_genre(tags)
    predicted = map_legacy_genre(verdict.primary_genre)
    if float(verdict.confidence) < float(threshold):
        return True, tag_hint, f"Low confidence ({verdict.confidence:.2f} < {threshold:.2f})"
    if tag_hint and strength >= disagreement_min_strength and tag_hint != predicted:
        return True, tag_hint, f"Tag consensus '{tag_hint}' (strength={strength:.2f}) disagrees with '{predicted}'"
    return False, tag_hint, ""


def retrieve_few_shot_corrections(
    db,
    track: dict,
    *,
    exclude_track_id: str | None = None,
    k: int = 8,
    tags: list[dict] | list[str] | None = None,
) -> list[dict]:
    """
    Retrieves top-k relevant examples from `label_corrections` (falling back to legacy
    `genre_corrections`). Strictly excludes `exclude_track_id` to prevent eval leakage.
    """
    rows = db.get_label_corrections(exclude_track_id=exclude_track_id, limit=100)
    if not rows:
        legacy = db.get_recent_corrections(limit=k)
        return [r for r in legacy if not exclude_track_id or r.get("track_id") != exclude_track_id][:k]

    target_tokens = set(
        f"{track.get('name', '')} {track.get('artists', '')}".lower().replace(",", " ").split()
    )
    target_tags = {t for t, _ in _normalize_tag_list(tags)}

    # Optional embedding similarity boost when matching vectors exist in SQLite
    emb_scores: dict[str, float] = {}
    try:
        import numpy as np

        from src.embeddings import DEFAULT_EMBEDDING_DIMS, DEFAULT_EMBEDDING_MODEL, decode_vector, normalize_vector

        all_emb = {
            r["track_id"]: r
            for r in db.load_embeddings(model=DEFAULT_EMBEDDING_MODEL, dims=DEFAULT_EMBEDDING_DIMS)
        }
        tid = track.get("id") or track.get("track_id")
        if tid and tid in all_emb and (not exclude_track_id or tid != exclude_track_id):
            t_vec = normalize_vector(decode_vector(all_emb[tid]["vector"], expected_dims=DEFAULT_EMBEDDING_DIMS))
            for r in rows:
                cid = r["track_id"]
                if cid in all_emb:
                    c_vec = normalize_vector(decode_vector(all_emb[cid]["vector"], expected_dims=DEFAULT_EMBEDDING_DIMS))
                    emb_scores[cid] = float(np.dot(t_vec, c_vec))
    except Exception:
        emb_scores = {}

    scored: list[tuple[float, dict]] = []
    for corr in rows:
        c_tokens = set(f"{corr.get('title', '')} {corr.get('artist', '')}".lower().replace(",", " ").split())
        c_tags = {str(t).strip().lower() for t in (corr.get("tags_snapshot") or [])}
        overlap = len(target_tokens & c_tokens) * 0.3 + len(target_tags & c_tags) * 0.4
        emb_sim = emb_scores.get(corr["track_id"], 0.0)
        score = emb_sim + overlap
        scored.append((score, {
            "track_id": corr["track_id"],
            "name": corr.get("title", ""),
            "artists": corr.get("artist", ""),
            "old_genre": corr.get("old_genre", "unknown"),
            "new_genre": corr.get("new_genre", ""),
            "new_vibes": [],
        }))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:k]]


def format_few_shot_block(corrections: list[dict] | None) -> str:
    """Formats recent human-in-the-loop genre/vibe corrections for few-shot prompting."""
    if not corrections:
        return ""
    lines = ["Few-Shot Examples (recent user corrections — follow these taste preferences closely):"]
    for corr in corrections[:15]:
        new_genre = map_legacy_genre(corr.get("new_genre"))
        old_genre = corr.get("old_genre", "unknown")
        new_vibes = corr.get("new_vibes") or []
        vibes_str = ", ".join(new_vibes) if new_vibes else "none"
        name = corr.get("name") or corr.get("title") or ""
        artists = corr.get("artists") or corr.get("artist") or ""
        lines.append(
            f'- "{name}" by {artists}: '
            f'primary_genre="{new_genre}", vibe_tags=[{vibes_str}] '
            f'(corrected from "{old_genre}")'
        )
    return "\n".join(lines)


class GenreVerdict(BaseModel):
    primary_genre: GenreName
    playlist_name: str
    vibe_tags: list[VibeTag] = Field(default_factory=list, max_length=2)
    mood_summary: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str

    @model_validator(mode="after")
    def normalize_fields(self) -> "GenreVerdict":
        self.playlist_name = format_playlist_name(self.primary_genre)
        deduped: list[VibeTag] = []
        for tag in self.vibe_tags:
            if tag not in deduped:
                deduped.append(tag)
        self.vibe_tags = deduped[:2]
        self.mood_summary = self.mood_summary.strip()
        return self


class BatchTrackVerdict(BaseModel):
    track_id: str
    verdict: GenreVerdict


class BatchGenreResponse(BaseModel):
    results: list[BatchTrackVerdict]


class GenreClassifier:
    def __init__(self, model: str | None = None, max_retries: int = 3):
        api_key = os.environ["GEMINI_API_KEY"]
        self.client = genai.Client(api_key=api_key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.max_retries = max_retries

    def _call_structured(self, prompt: str, schema: type[BaseModel]) -> str:
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.1,
                    ),
                )
                if not response.text:
                    raise ValueError("Gemini returned an empty classification response.")
                return response.text
            except genai_errors.APIError as exc:
                is_retryable = exc.code in (429, 500, 502, 503, 504)
                if not is_retryable or attempt >= self.max_retries:
                    raise
                delay = 5 * (2 ** (attempt - 1))
                logger.warning(
                    "Gemini API error (%s) on attempt %d/%d; retrying in %ds...",
                    exc.code,
                    attempt,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError("Exceeded maximum Gemini classification retries.")

    def _build_single_prompt(
        self,
        track: dict,
        corrections: list[dict] | None = None,
        tags: list[dict] | list[str] | None = None,
    ) -> str:
        few_shot = format_few_shot_block(corrections)
        few_shot_section = f"\n\n{few_shot}" if few_shot else ""
        tag_names = [t for t, _ in _normalize_tag_list(tags)][:10]
        tags_line = f"\nCommunity Tags (Last.fm): {', '.join(tag_names)}" if tag_names else ""
        return (
            f"Classify the following song into EXACTLY ONE of the 6 core genres plus optional vibe metadata.\n\n"
            f"{GENRE_GUIDE}\n\n"
            f"{VIBE_GUIDE}"
            f"{few_shot_section}\n\n"
            f"Track Title: {track['name']}\n"
            f"Artist(s): {track['artists']}\n"
            f"Album: {track.get('album', 'Unknown')}{tags_line}\n\n"
            f"Return JSON with:\n"
            f"- primary_genre: one exact value from the 6 core genres above\n"
            f'- playlist_name: formatted strictly as "Auto: <primary_genre>"\n'
            f"- vibe_tags: 0 to 2 exact values from the vibe list (empty list if none strongly fit)\n"
            f"- mood_summary: concise 1-2 sentence description of tempo, instrumentation, vocal feel, and mood\n"
            f"- confidence: float between 0.0 and 1.0 (lower if uncertain between buckets)\n"
            f"- reason: concise one-sentence justification"
        )

    def _build_batch_prompt(self, tracks: list[dict], corrections: list[dict] | None = None) -> str:
        few_shot = format_few_shot_block(corrections)
        few_shot_section = f"\n\n{few_shot}" if few_shot else ""
        track_lines = []
        for idx, t in enumerate(tracks, start=1):
            t_tags = [tg for tg, _ in _normalize_tag_list(t.get("tags"))][:6]
            tags_part = f' | tags="{", ".join(t_tags)}"' if t_tags else ""
            track_lines.append(
                f'{idx}. id="{t["id"]}" | title="{t["name"]}" | '
                f'artists="{t["artists"]}" | album="{t.get("album", "Unknown")}"{tags_part}'
            )
        tracks_block = "\n".join(track_lines)
        return (
            f"Classify EVERY song below into EXACTLY ONE of the 6 core genres plus optional vibe metadata.\n\n"
            f"{GENRE_GUIDE}\n\n"
            f"{VIBE_GUIDE}"
            f"{few_shot_section}\n\n"
            f"Tracks to classify:\n{tracks_block}\n\n"
            f"Return JSON with a `results` list containing exactly one item per input track, "
            f"preserving the exact `track_id` and populating `verdict` with primary_genre, "
            f'playlist_name ("Auto: <primary_genre>"), vibe_tags (0-2 items), '
            f"mood_summary (1-2 sentences on tempo, instrumentation, vocal feel, and mood), "
            f"confidence (0.0-1.0), and reason."
        )

    def classify(
        self,
        track: dict,
        corrections: list[dict] | None = None,
        tags: list[dict] | list[str] | None = None,
    ) -> GenreVerdict:
        prompt = self._build_single_prompt(track, corrections=corrections, tags=tags)
        raw = self._call_structured(prompt, GenreVerdict)
        return GenreVerdict.model_validate_json(raw)

    def classify_batch(
        self,
        tracks: list[dict],
        corrections: list[dict] | None = None,
        batch_size: int = 15,
    ) -> dict[str, GenreVerdict]:
        """Classifies tracks in batches of up to 15-20 with single-track fallback."""
        if not tracks:
            return {}

        size = max(1, min(20, batch_size))
        verdicts: dict[str, GenreVerdict] = {}

        for i in range(0, len(tracks), size):
            chunk = tracks[i : i + size]
            expected_ids = {t["id"] for t in chunk}
            chunk_results: dict[str, GenreVerdict] = {}

            try:
                prompt = self._build_batch_prompt(chunk, corrections=corrections)
                raw = self._call_structured(prompt, BatchGenreResponse)
                parsed = BatchGenreResponse.model_validate_json(raw)
                for entry in parsed.results:
                    if entry.track_id in expected_ids:
                        chunk_results[entry.track_id] = entry.verdict
            except (genai_errors.APIError, ValueError) as exc:
                logger.warning(
                    "Batch classification failed for %d tracks (%s); falling back to single-track calls.",
                    len(chunk),
                    exc,
                )

            verdicts.update(chunk_results)

            missing = [t for t in chunk if t["id"] not in chunk_results]
            if missing:
                logger.info(
                    "Classifying %d omitted/failed track(s) individually as fallback.",
                    len(missing),
                )
                for track in missing:
                    try:
                        verdicts[track["id"]] = self.classify(track, corrections=corrections)
                    except (genai_errors.APIError, ValueError) as exc:
                        logger.error(
                            "Single-track fallback failed for '%s - %s': %s",
                            track["name"],
                            track["artists"],
                            exc,
                        )

        return verdicts


if __name__ == "__main__":
    setup_logging()
    clf = GenreClassifier()
    samples = [
        {"id": "s1", "name": "Apocalypse", "artists": "Cigarettes After Sex", "album": "Cigarettes After Sex"},
        {"id": "s2", "name": "HUMBLE.", "artists": "Kendrick Lamar", "album": "DAMN."},
        {"id": "s3", "name": "Tum Hi Ho", "artists": "Arijit Singh", "album": "Aashiqui 2"},
    ]
    results = clf.classify_batch(samples)
    for s in samples:
        verdict = results.get(s["id"])
        if verdict:
            logger.info(
                "%s -> %s | vibes=%s | (%.2f) | %s",
                s["name"],
                verdict.primary_genre,
                verdict.vibe_tags,
                verdict.confidence,
                verdict.mood_summary,
            )
