from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.classifier import map_legacy_genre
from src.db import StateDB
from src.logger import get_logger

load_dotenv()

logger = get_logger(__name__)

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"))
DEFAULT_EMBEDDING_DIMS = int(os.getenv("EMBEDDING_DIMS", "768"))


def normalize_vector(vector: np.ndarray | list[float]) -> np.ndarray:
    """Returns an L2-normalized float32 1D NumPy vector (zeros stay zeros)."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def encode_vector(vector: np.ndarray | list[float]) -> bytes:
    """L2-normalizes and serializes a float32 vector to raw bytes for SQLite BLOB."""
    return normalize_vector(vector).tobytes()


def decode_vector(blob: bytes, expected_dims: int | None = None) -> np.ndarray:
    """Decodes raw SQLite BLOB bytes back into a float32 NumPy vector."""
    vec = np.frombuffer(blob, dtype=np.float32).copy()
    if expected_dims is not None and vec.shape[0] != expected_dims:
        raise ValueError(f"Expected vector dims {expected_dims}, got {vec.shape[0]}")
    return vec


def vector_to_bytes(vector: np.ndarray | list[float]) -> bytes:
    return encode_vector(vector)


def bytes_to_vector(blob: bytes, expected_dims: int | None = None) -> np.ndarray:
    return decode_vector(blob, expected_dims=expected_dims)


def compute_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def build_embedding_text(track: dict, tags: list[dict] | list[str] | None = None) -> str:
    """Builds the structured text representation used for track vector embeddings."""
    vibes = track.get("vibe_tags") or []
    if isinstance(vibes, str):
        try:
            vibes = json.loads(vibes)
        except ValueError:
            vibes = [vibes] if vibes else []
    vibes_str = ", ".join(str(v) for v in vibes) if vibes else "none"

    tag_names: list[str] = []
    for item in (tags or []):
        if isinstance(item, dict):
            name = str(item.get("tag") or "").strip()
        elif isinstance(item, (tuple, list)) and item:
            name = str(item[0]).strip()
        else:
            name = str(item).strip()
        if name and name.lower() not in {t.lower() for t in tag_names}:
            tag_names.append(name)
    tags_str = ", ".join(tag_names[:10]) if tag_names else "none"

    genre = map_legacy_genre(track.get("genre")) if track.get("genre") else "Unknown"
    album = track.get("album") or "Unknown"
    mood = track.get("mood_summary") or track.get("reason") or "Unknown"
    return (
        f"{track['name']} by {track['artists']} "
        f"(Album: {album}) | "
        f"Genre: {genre} | "
        f"Tags: {tags_str} | "
        f"Vibes: {vibes_str} | "
        f"Mood: {mood}"
    )


def load_matching_embeddings(
    db: StateDB,
    model: str = DEFAULT_EMBEDDING_MODEL,
    dims: int = DEFAULT_EMBEDDING_DIMS,
) -> tuple[list[str], np.ndarray, int]:
    """
    Loads ONLY embeddings matching the exact (model, dims) pair.
    Never silently mixes incompatible vector spaces.
    """
    all_rows = db.load_embeddings()
    track_ids: list[str] = []
    vectors: list[np.ndarray] = []
    skipped = 0

    for row in all_rows:
        if row["model"] != model or int(row["dims"]) != int(dims):
            skipped += 1
            continue
        try:
            vec = normalize_vector(decode_vector(row["vector"], expected_dims=dims))
        except ValueError:
            skipped += 1
            continue
        track_ids.append(row["track_id"])
        vectors.append(vec)

    if skipped:
        logger.warning(
            "Skipped %d embedding(s) whose (model, dims) did not match (%s, %d).",
            skipped,
            model,
            dims,
        )

    if not vectors:
        return [], np.empty((0, dims), dtype=np.float32), skipped
    return track_ids, np.vstack(vectors).astype(np.float32), skipped


def cosine_similarity_search(
    query_vector: np.ndarray,
    matrix: np.ndarray,
    track_ids: list[str],
    limit: int = 25,
    min_score: float = 0.0,
) -> list[tuple[str, float]]:
    """Ranks track_ids against query_vector using local NumPy cosine similarity."""
    if matrix.size == 0 or not track_ids or limit <= 0:
        return []

    query = normalize_vector(query_vector)
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] != len(track_ids) or mat.shape[1] != query.shape[0]:
        raise ValueError(
            f"Shape mismatch: matrix={mat.shape}, query={query.shape}, track_ids={len(track_ids)}"
        )

    if float(np.linalg.norm(query)) == 0.0:
        return []

    row_norms = np.linalg.norm(mat, axis=1)
    valid_mask = row_norms > 0.0
    scores = np.full(mat.shape[0], -1.0, dtype=np.float32)
    scores[valid_mask] = (mat[valid_mask] @ query) / row_norms[valid_mask]

    matching_indices = np.where(scores >= min_score)[0]
    if matching_indices.size == 0:
        return []

    ordered = matching_indices[np.argsort(scores[matching_indices])[::-1][:limit]]
    return [(track_ids[int(idx)], float(scores[int(idx)])) for idx in ordered]


class EmbeddingEngine:
    """Minimal reusable Gemini embedding client storing L2-normalized float32 vectors in SQLite."""

    def __init__(
        self,
        model: str | None = None,
        dims: int | None = None,
        api_key: str | None = None,
        max_retries: int = 3,
    ):
        self.model = model or os.getenv("EMBEDDING_MODEL", os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
        self.dims = int(dims if dims is not None else os.getenv("EMBEDDING_DIMS", str(DEFAULT_EMBEDDING_DIMS)))
        self.max_retries = max_retries
        resolved_key = api_key or os.environ["GEMINI_API_KEY"]
        self.client = genai.Client(api_key=resolved_key)

    def _embed_raw(self, contents: str | list[str]) -> list[np.ndarray]:
        config = types.EmbedContentConfig(output_dimensionality=self.dims)
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                embeddings = response.embeddings or []
                return [np.asarray(e.values, dtype=np.float32) for e in embeddings]
            except genai_errors.APIError as exc:
                is_retryable = exc.code in (429, 500, 502, 503, 504)
                if not is_retryable or attempt >= self.max_retries:
                    raise
                delay = 5 * (2 ** (attempt - 1))
                logger.warning(
                    "Gemini embedding error (%s) on attempt %d/%d; retrying in %ds...",
                    exc.code,
                    attempt,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError("Exceeded maximum Gemini embedding retries.")

    def embed_text(self, text: str) -> np.ndarray:
        vectors = self._embed_raw(text)
        if not vectors:
            raise ValueError("Gemini returned an empty embedding response.")
        return normalize_vector(vectors[0])

    def embed_texts_batch(self, texts: list[str], batch_size: int = 32) -> list[np.ndarray | None]:
        if not texts:
            return []
        results: list[np.ndarray | None] = [None] * len(texts)
        step = max(1, min(100, batch_size))

        for start in range(0, len(texts), step):
            chunk = texts[start : start + step]
            try:
                vectors = self._embed_raw(chunk)
                if len(vectors) == len(chunk):
                    for offset, vec in enumerate(vectors):
                        results[start + offset] = normalize_vector(vec)
                    continue
                logger.warning(
                    "Batch embedding count mismatch (%d vs %d); falling back per item.",
                    len(vectors),
                    len(chunk),
                )
            except (genai_errors.APIError, ValueError) as exc:
                logger.warning("Batch embedding failed (%s); falling back per item.", exc)

            for offset, text in enumerate(chunk):
                try:
                    results[start + offset] = self.embed_text(text)
                except (genai_errors.APIError, ValueError) as exc:
                    logger.error("Single-item embedding failed: %s", exc)
        return results

    def embed_and_store_track(self, db: StateDB, track: dict, force: bool = False) -> np.ndarray:
        tags = db.get_track_tags(track["id"])
        text = build_embedding_text(track, tags=tags)
        t_hash = compute_text_hash(text)
        if not force:
            existing_rows = [
                r for r in db.load_embeddings(model=self.model, dims=self.dims)
                if r["track_id"] == track["id"] and r["text_hash"] == t_hash
            ]
            if existing_rows:
                return decode_vector(existing_rows[0]["vector"], expected_dims=self.dims)
        vec = normalize_vector(self.embed_text(text))
        db.save_embedding(
            track_id=track["id"],
            model=self.model,
            vector_bytes=encode_vector(vec),
            dims=int(vec.shape[0]),
            text_hash=t_hash,
        )
        return vec
