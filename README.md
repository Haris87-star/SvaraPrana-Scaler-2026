# SvaraPrana (स्वरप्राण)

**Multilingual Voice-First Medication Adherence & Caregiver Coordination Assistant**  
Built for the **Scaler × Wispr Flow Hackathon 2026 — Healthcare Access** by **Harish Hari**.

> **Development History & Attribution:** Originally prototyped as an acoustic eldercare bridge concept and upgraded on branch `feat/scaler-wispr-2026-upgrade` for **Scaler × Wispr Flow Hackathon 2026 (Round 2 Phase 1)** into a CPU-compatible Dockerized companion with persistent SQLite storage, 5-language support (**Kannada, Tamil, Telugu, Hindi, English**), explicit confirmation safety invariants, zero paid API expenditure, and modular offline speech interfaces.

---

## Language Scope (Five Languages Only)

- **Kannada (`kn` / `kn-IN`)**
- **Tamil (`ta` / `ta-IN`)**
- **Telugu (`te` / `te-IN`)**
- **Hindi (`hi` / `hi-IN`)**
- **English (`en` / `en-IN`)**

---

## Round 2 Phase 1 Architecture & Code Lineage

### Pre-Existing Repository Modules Preserved
- **Backend & Core APIs (`server.py`, `main.py`, `storage/db.py`, `voice/intent_nlu.py`)**: FastAPI endpoints, SQLite schema/persistence, 5-language intent classifier & localized elder prompts, consent enforcement (`403`), DPDP telemetry erasure (`DELETE /api/patients/{id}/data`).
- **Acoustic DSP & Modular Telephony (`dsp/`, `telephony/gateway.py`)**: RAM-only acoustic signal metrics, Bayesian clarification trigger, simulated 108/GPS boundaries, optional Twilio/Exotel webhook interface (deferred past Phase 1).
- **Web Portal (`index.html`, `public/index.html`, `build_index.py`)**: Responsive high-contrast elder/caregiver portal.
- **Flutter & Android Client (`lib/`, `android/`)**: Preserved untouched by Round 2 web/Docker scope unless separately built.

### Newly Added / Fixed in Round 2 Phase 1
- **Backend Bug Fixes & Safety Hardening (`storage/db.py`, `server.py`, `voice/intent_nlu.py`)**:
  - Fixed `add_medication()` `TypeError` when `tablets_remaining` is omitted (`None`).
  - Migrated `medications` uniqueness constraint to a partial unique index (`WHERE active = 1`) so soft-deleted medications can be re-added cleanly without SQLite `IntegrityError`.
  - Fixed same-day adherence transitions (`SKIPPED_OR_PENDING` / `UNCERTAIN_NEEDS_FOLLOWUP` -> `TAKEN_CONFIRMED` and undo restorations) to update `tablets_remaining` consistently.
  - Enforced strict explicit confirmation (`taken_today=True` and stock deduction occur **only** on `TAKEN_CONFIRMED`; hesitant or ambiguous turns trigger clarification without marking taken).
  - Added non-diagnostic dosage-change safety guardrail (`MEDICAL_ADVICE_REQUESTED`) and validated request slots/statuses.
  - Added `SVARAPRANA_PUBLIC_DEPLOY` / `SVARAPRANA_API_AUTH_TOKEN` middleware gating patient PII/write endpoints when publicly deployed, while keeping the local/Docker main screen 100% secret-free.
- **Modular Offline Voice Interfaces (`voice/providers.py`)**:
  - Added `BaseSTTProvider`, `BaseTTSProvider`, and `VoiceProviderRouter` staging `Systran/faster-whisper-small` (`MIT`, `faster-whisper-base` CPU fallback), `ai4bharat/vits_rasa_13` (`CC-BY-4.0`, `kn`/`ta`/`te`), and `hexgrad/Kokoro-82M` (`Apache-2.0`, `en`/`hi` pending Phase 2 audit) plus matching-locale native fallback (never silently substituting English).
  - Disabled paid Sarvam AI by default (`SVARAPRANA_SARVAM_ENABLED=false`) and excluded unofficial `edge-tts`.
- **Docker Compose Integration (`Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.env.example`)**:
  - CPU-only `python:3.12-slim` image excluding Flutter/Android APKs (`~4 GB` build context bloat removed), persistent `./data:/app/data` SQLite storage, configurable `./model_cache:/app/model_cache` volume, `HEALTHCHECK`, and host port **`8010`** (avoiding port `8000` conflict).

---

## Exact Commands to Start & Verify

### Option 1: One-Command Docker Compose (CPU-Only, Secret-Free, Port `8010`)

```bash
docker compose up --build -d
```

- **Application URL**: `http://127.0.0.1:8010`
- **Health Endpoint**: `http://127.0.0.1:8010/api/system/health`
- **API Docs**: `http://127.0.0.1:8010/docs`
- Override host port if needed via `SVARAPRANA_PORT=8020 docker compose up --build -d`.

### Option 2: Local Python Backend

```bash
pip install -r requirements.txt
python build_index.py
python server.py
```

Open `http://127.0.0.1:8010`.

### Automated Tests & Syntax Checks

```bash
pytest -v
python verify_all.py
python build_index.py
docker compose config
```

---

## Phase 1 Limitations & Phase 2 Roadmap

- **Voice Engine Placeholders**: In Phase 1, large model weights (`Faster-Whisper Small`, `VITS Rasa 13`, `Kokoro-82M`) are **not** downloaded or executed yet. Live speech audio synthesis and server-side offline STT activate in Phase 2. Until then, `/api/tts/synthesize` returns structured `503 OFFLINE_TTS_PHASE_2_PENDING`, falling back strictly to matching-locale OS/browser voices when installed (never silently falling back to English).
- **No Fake Audio or Transcripts**: Unrecognized/silent inputs never synthesize fake confirmations.
- **Third-Party Notices**: See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for dependency licenses and Phase 2 model attribution requirements (`CC-BY-4.0`, `Apache-2.0`, `MIT`, and Kokoro G2P copyleft audit notes).
