from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.organizer import normalize_track_signature

DEFAULT_EXPORTS_DIR = Path("exports")


def parse_playlist_file_bytes(filename: str, raw_bytes: bytes, contributor: str = "") -> list[dict]:
    """Parses a CSV or JSON exported playlist into normalized track dicts."""
    owner = contributor or Path(filename).stem
    text = raw_bytes.decode("utf-8", errors="replace")
    lower = filename.lower()
    tracks: list[dict] = []

    if lower.endswith(".json"):
        data = json.loads(text)
        if isinstance(data, dict):
            rows = data.get("tracks") or data.get("items") or []
            if not rows and isinstance(data.get("playlists"), list) and data["playlists"]:
                rows = data["playlists"][0].get("items") or []
        else:
            rows = data if isinstance(data, list) else []
        for r in rows:
            if not isinstance(r, dict):
                continue
            title = str(r.get("name") or r.get("title") or "").strip()
            artists = str(r.get("artists") or r.get("artist") or "").strip()
            if not title:
                continue
            tracks.append({
                "id": str(r.get("id") or r.get("track_id") or "").strip(),
                "uri": str(r.get("uri") or r.get("track_uri") or "").strip(),
                "name": title,
                "artists": artists,
                "contributor": owner,
            })
    else:
        reader = csv.DictReader(io.StringIO(text))
        for r in reader:
            title = str(r.get("title") or r.get("name") or r.get("Track Name") or r.get("Track") or "").strip()
            artists = str(r.get("artists") or r.get("artist") or r.get("Artist Name(s)") or r.get("Artist") or "").strip()
            if not title:
                continue
            tracks.append({
                "id": str(r.get("track_id") or r.get("id") or r.get("Spotify ID") or "").strip(),
                "uri": str(r.get("track_uri") or r.get("uri") or r.get("Track URI") or "").strip(),
                "name": title,
                "artists": artists,
                "contributor": owner,
            })
    return tracks


def solve_fair_group_queue(
    playlists_by_contributor: dict[str, list[dict]],
    *,
    veto_terms: list[str] | None = None,
    limit: int = 30,
) -> dict:
    """
    Deterministic 'No-Veto' Group Queue fairness solver:
      1. Strictly strips any track whose title or artist matches a veto term.
      2. Ranks shared/overlapping tracks highest.
      3. Interleaves unique picks round-robin across contributors for equal share.
      4. Enforces artist-spacing cooldown (avoids back-to-back same primary artist where possible).
    """
    vetos = [v.strip().lower() for v in (veto_terms or []) if v.strip()]
    vetoed_count = 0

    sig_contributors: dict[tuple[str, str], set[str]] = defaultdict(set)
    sig_track: dict[tuple[str, str], dict] = {}
    queues: dict[str, list[tuple[tuple[str, str], dict]]] = {}

    for contributor, tracks in playlists_by_contributor.items():
        seen_local: set[tuple[str, str]] = set()
        queues[contributor] = []
        for tr in tracks:
            t_name = str(tr.get("name") or "").strip()
            t_art = str(tr.get("artists") or "").strip()
            if not t_name:
                continue
            hay = f"{t_name} {t_art}".lower()
            if any(v in hay for v in vetos):
                vetoed_count += 1
                continue
            sig = normalize_track_signature(t_name, t_art)
            if not sig[0]:
                sig = (t_name.lower(), t_art.lower())
            if sig in seen_local:
                continue
            seen_local.add(sig)
            sig_contributors[sig].add(contributor)
            sig_track.setdefault(sig, {**tr, "contributor": contributor})
            queues[contributor].append((sig, {**tr, "contributor": contributor}))

    # Shared tracks first (descending contributor overlap)
    shared_sigs = [s for s, owners in sig_contributors.items() if len(owners) >= 2]
    shared_sigs.sort(key=lambda s: (-len(sig_contributors[s]), sig_track[s]["name"].lower()))

    candidates: list[dict] = []
    used_sigs: set[tuple[str, str]] = set()
    for s in shared_sigs:
        owners = sorted(sig_contributors[s])
        candidates.append({
            **sig_track[s],
            "shared_by": owners,
            "overlap_count": len(owners),
            "contributor": "shared",
        })
        used_sigs.add(s)

    # Round-robin unique picks across contributors
    contributors = list(queues.keys())
    ptrs = {c: 0 for c in contributors}
    while len(candidates) < limit * 2:
        progressed = False
        for c in contributors:
            q = queues[c]
            while ptrs[c] < len(q) and q[ptrs[c]][0] in used_sigs:
                ptrs[c] += 1
            if ptrs[c] < len(q):
                sig, tr = q[ptrs[c]]
                ptrs[c] += 1
                used_sigs.add(sig)
                candidates.append({**tr, "shared_by": [c], "overlap_count": 1, "contributor": c})
                progressed = True
        if not progressed:
            break

    # Artist-spacing cooldown pass
    ordered: list[dict] = []
    pool = list(candidates)
    while pool and len(ordered) < limit:
        last_artist = (
            ordered[-1]["artists"].split(",", 1)[0].strip().lower()
            if ordered and ordered[-1].get("artists")
            else ""
        )
        pick_idx = 0
        if last_artist:
            for idx, item in enumerate(pool):
                art = item.get("artists", "").split(",", 1)[0].strip().lower()
                if art != last_artist:
                    pick_idx = idx
                    break
        ordered.append(pool.pop(pick_idx))

    picks_per_contributor: Counter[str] = Counter()
    overlap_total = 0
    for item in ordered:
        if item["overlap_count"] >= 2:
            overlap_total += 1
        for owner in item["shared_by"]:
            picks_per_contributor[owner] += 1

    return {
        "queue": ordered,
        "summary": {
            "total_tracks": len(ordered),
            "overlap_tracks": overlap_total,
            "vetoed_removed": vetoed_count,
            "picks_per_contributor": dict(picks_per_contributor),
        },
    }


def export_group_queue(
    result: dict,
    output_dir: Path = DEFAULT_EXPORTS_DIR,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "group_queue.csv"
    m3u_path = output_dir / "group_queue.m3u"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["position", "title", "artists", "contributor", "overlap_count", "track_id", "uri"])
        for idx, t in enumerate(result["queue"], start=1):
            w.writerow([
                idx,
                t.get("name", ""),
                t.get("artists", ""),
                ",".join(t.get("shared_by") or []),
                t.get("overlap_count", 1),
                t.get("id", ""),
                t.get("uri", ""),
            ])

    lines = ["#EXTM3U", "#PLAYLIST:Group Queue (Fair Mix)"]
    for t in result["queue"]:
        lines.append(f"#EXTINF:-1,{t.get('artists', '')} - {t.get('name', '')}")
        lines.append(t.get("uri") or (f"spotify:track:{t['id']}" if t.get("id") else f"{t.get('artists', '')} - {t.get('name', '')}"))
    m3u_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, m3u_path
