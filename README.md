# Spotify Agent v3 — Studio Edition

A modular Python agent that monitors your Spotify playback, classifies tracks along **two axes** (primary genre + vibe tags) with Google Gemini structured outputs and few-shot taste learning, manages **On Loop** (Heavy Rotation), batch-syncs **Liked Songs**, generates **minimalist 640×640 vinyl-sleeve cover art**, safely audits/deduplicates your library with snapshot rollbacks, discovers unheard tracks in **Fresh Press // Radar**, and ships with a 6-tab **Streamlit Studio Dashboard**.

## Architecture

```text
spotify_agent/
├── main.py                         # Live loop, On Loop, --sync-liked (registry-aware)
├── dashboard.py                    # 6-tab Streamlit UI (Studio, Organizer, Radar, Semantic)
├── src/
│   ├── auth.py                     # Spotify OAuth 2.0 (includes user-library-read + ugc-image-upload)
│   ├── spotify.py                  # Spotify Web API client + cover upload + safe item replace
│   ├── db.py                       # SQLite store + playlist_registry + discovery + snapshots
│   ├── branding.py                 # Brand presets (studio / minimal / architectural) + resolver
│   ├── covers.py                   # Pillow 640x640 sRGB JPEG cover generator (<256 KB base64)
│   ├── organizer.py                # Health audit, dedupe, snapshots/rollback, FOLDER_BLUEPRINT.md
│   ├── discovery.py                # Taste-safe Fresh Press // Radar recommender
│   ├── classifier.py               # Dual-axis Genre+Vibe Gemini classifier + batch + few-shot
│   ├── embeddings.py               # Minimal Gemini embedding helper (gemini-embedding-001, 768 dims)
│   ├── logger.py                   # Console + rotating UTF-8 file logging (agent.log)
│   └── taste.py                    # Skip detection & EMA taste drift (kept optional)
├── scripts/
│   ├── cleanup_and_fix.py          # Consolidation & 2-folder cleanup with 403 fallback
│   ├── organize_spotify.py         # Dry-run/apply rebrand, covers, dedupe, triage & restore
│   ├── discover.py                 # Generate Fresh Press · Radar recommendations
│   ├── eval_classifier.py          # Offline golden eval harness (kept optional)
│   ├── inspect_db.py               # CLI stats & low-confidence classification reviewer
│   └── register_windows_task.ps1   # Silent Windows Task Scheduler registration
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
└── .dockerignore
```

## Upgrading From v1/v2 (`ugc-image-upload` Scope)

v3 adds the **`ugc-image-upload`** scope (required for uploading custom playlist cover art via `PUT /playlists/{id}/images`) alongside **`user-library-read`**. Re-authorize once:

```powershell
Remove-Item tokens.json
.venv\Scripts\python.exe -m src.auth
```

On Linux/macOS:
```bash
rm tokens.json && python -m src.auth
```

Existing v1/v2 `agent_state.db` databases are migrated **in place** automatically on startup, preserving all classified tracks, play events, embeddings, and corrections.

## Stable Playlist Registry

v3 introduces the `playlist_registry` SQLite table mapping stable internal keys (e.g., `genre:R&B & Soul`, `vibe:Late Night Chill`, `system:heavy_rotation`, `discovery:radar`) to Spotify `playlist_id`s. Once playlists are rebranded to editorial names like **Velvet Hours**, **02:00 AM**, or **On Loop**, the live agent continues routing tracks into them seamlessly and will **never** recreate old `Auto: ...` playlists.

## Local Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Fill in SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, and GEMINI_API_KEY
python main.py
```

## v3 Workflows

### 1. Rebrand, Generate Covers & Audit Library (Dry-Run First!)
```bash
python scripts/organize_spotify.py --dry-run
# Review preview + generated FOLDER_BLUEPRINT.md, then apply with automatic snapshot backup:
python scripts/organize_spotify.py --apply --preset studio
# Force re-uploading covers or sort tracks:
python scripts/organize_spotify.py --apply --force-covers --sort-tracks recent
# Optional rollback from any snapshot:
python scripts/organize_spotify.py --restore backups/snapshot_YYYYMMDD_HHMMSS.json
```

### 2. ~2-Minute Spotify Desktop / Mobile 2-Folder Setup
Because Spotify's Web API does not expose playlist folder creation:
1. Run `python scripts/organize_spotify.py --dry-run` to generate `FOLDER_BLUEPRINT.md`.
2. Open **Spotify Desktop** → set Library sort to **`Custom order`** → right-click **Your Library** → **Create folder**.
3. Create **2 folders**: `01 · MY SOUND` (agent-managed matte covers, habit-ordered, `Inbox · Gathering` last) and `02 · COLLECTIONS` (followed & protected playlists).
4. Pin up to 4 top slots (`Liked Songs`, `On Loop · Rotation`, top core genres).
5. On **Fresh Press · Radar**, toggle `...` → **Exclude from your taste profile** if you want experiments isolated.

### 3. Taste-Safe Discovery (`Fresh Press // Radar`)
```bash
python scripts/discover.py --dry-run
python scripts/discover.py --count 18
```
Optional: set `LASTFM_API_KEY` in `.env` for extra similar-artist seeds.

### 4. Live Agent, Liked Sync & Heavy Rotation
```bash
python main.py
python main.py --sync-liked
python main.py --sync-heavy-rotation
```

### 5. Studio Web Dashboard (6 Tabs)
```bash
streamlit run dashboard.py
```
Tabs: **Overview & Stats**, **Library & 1-Click Fix**, **Heavy Rotation**, **Studio & Covers**, **Organizer & Radar**, and **Review & Feedback**.

## Silent Windows Startup & Docker

- **Windows Task Scheduler:** `.\scripts\register_windows_task.ps1`
- **Docker:** Mount `-v "$(pwd)/data:/data"` with `tokens.json` inside `./data/` (logs rotate automatically in `agent.log`, max 2 MB, 3 backups).
