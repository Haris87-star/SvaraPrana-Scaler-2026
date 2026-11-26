# SvaraPrana (स्वरप्राण)

**Multilingual Voice-First Medication Adherence & Caregiver Coordination Assistant**  
Built for the **Scaler × Wispr Flow Hackathon 2026 — Healthcare Access** by **Harish Hari**.

> **Development History & Attribution:** Originally prototyped as an acoustic eldercare bridge concept and upgraded on branch `feat/scaler-wispr-2026-upgrade` for **Scaler × Wispr Flow Hackathon 2026 (Round 2 Phase 1 & Phase 2)** into a CPU-compatible Dockerized voice-first companion with persistent SQLite storage, 5-language offline speech recognition & speech synthesis (**Kannada, Tamil, Telugu, Hindi, English**), explicit confirmation safety invariants, and zero paid API expenditure.

---

## Language Scope (Five Languages Only)

- **Kannada (`kn` / `kn-IN`)** — STT: `Systran/faster-whisper-small` (`MIT`) · TTS: `AI4Bharat VITS Rasa 13` ONNX (`CC-BY-4.0`, `KAN_F sid=8`)
- **Tamil (`ta` / `ta-IN`)** — STT: `Systran/faster-whisper-small` (`MIT`) · TTS: `AI4Bharat VITS Rasa 13` ONNX (`CC-BY-4.0`, `TAM_F sid=18`)
- **Telugu (`te` / `te-IN`)** — STT: `Systran/faster-whisper-small` (`MIT`) · TTS: `AI4Bharat VITS Rasa 13` ONNX (`CC-BY-4.0`, `TEL_F sid=19`)
- **Hindi (`hi` / `hi-IN`)** — STT: `Systran/faster-whisper-small` (`MIT`) · TTS: `Kokoro-82M` Quantized ONNX (`Apache-2.0`, `hf_alpha`) with zero-GPL Devanagari-to-IPA frontend
- **English (`en` / `en-IN`)** — STT: `Systran/faster-whisper-small` (`MIT`) · TTS: `Kokoro-82M` Quantized ONNX (`Apache-2.0`, `af_heart`) with `misaki==0.7.4` JSON lexicons (`Apache-2.0`)

---

## Round 2 Phase 2 Voice Architecture

- **Zero Paid APIs & Secret-Free Startup**: Main UI (`/`), health check (`/api/system/health`), and SQLite dashboard load immediately without API keys or automatic model downloads. Paid Sarvam AI remains disabled (`SVARAPRANA_SARVAM_ENABLED=false`) and unofficial `edge-tts` is excluded.
- **Explicit Model Cache Setup (`scripts/setup_models.py`)**: Models download explicitly into gitignored `./model_cache/` (`SVARAPRANA_MODEL_CACHE_DIR`):
  ```bash
  python scripts/setup_models.py
  ```
  Verify cache without network access:
  ```bash
  python scripts/setup_models.py --verify-only
  ```
- **Lazily Loaded Offline Voice Engines (`voice/local_stt.py`, `voice/offline_tts.py`, `voice/text_frontend.py`)**:
  - **Multi-Format Audio Decode (`dsp/acoustic_features.py`)**: Decodes browser `MediaRecorder` WebM/Opus, Ogg/Opus, MP3/M4A, WAV, and raw PCM16 via bundled PyAV (`av`, BSD-3-Clause) with strict 30-second / 10 MB caps and RAM zeroing (`zero_audio_buffer`).
  - **Honest Whisper STT (`voice/local_stt.py`)**: CPU `INT8` by default (optional CUDA via `SVARAPRANA_STT_DEVICE=cuda`), Silero VAD silence rejection (`SILENCE_DETECTED`), calibrated confidence from segment log-probabilities, never fabricating transcripts.
  - **Offline Multilingual TTS (`voice/offline_tts.py`)**: Elderly-paced 24 kHz synthesis encoded as `MP3` (`libmp3lame` via PyAV) or `WAV`, bounded concurrency (`Semaphore(1)`), non-personalized RAM cache only (`is_personalized=True` never cached), and matching-locale OS fallback only (`silent_english_fallback=False`) if models are uncached (`503 OFFLINE_TTS_MODEL_NOT_CACHED`).
- **Safety & Privacy Invariants (`storage/db.py`, `voice/intent_nlu.py`)**:
  - `taken_today=True` and stock deduction execute **only** upon explicit confirmation (`TAKEN_CONFIRMED`); silence, hesitations, refusals, and non-diagnostic dosage questions (`MEDICAL_ADVICE_REQUESTED`) never mark medication taken.
  - Peak memory measured locally with all three models warm: **~881 MB active / ~1192 MB peak** on Windows host (`1.37 GiB` inside Linux Docker cgroup, configured with `mem_limit: 2048m` inside 4 GB WSL2 headroom).

---

## Exact Commands to Start & Verify

### Option 1: One-Command Docker Compose (CPU-Only, Secret-Free, Port `8010`)

```bash
# 1. Optional one-time host model setup for full offline voice (stored in ./model_cache):
python scripts/setup_models.py

# 2. Build & start container:
docker compose up --build -d
```

- **Application URL**: `http://127.0.0.1:8010`
- **Health Endpoint**: `http://127.0.0.1:8010/api/system/health`
- **API Docs**: `http://127.0.0.1:8010/docs`
- Override host port if needed via `SVARAPRANA_PORT=8020 docker compose up --build -d`.

### Option 2: Local Python Backend

```bash
pip install -r requirements.txt
python scripts/setup_models.py
python build_index.py
python server.py
```

Open `http://127.0.0.1:8010`.

### Automated Tests & Syntax Checks

```bash
pytest -v
python verify_all.py
python build_index.py
flutter test
docker compose config -q
```

---

## Third-Party Notices & Known Limitations

- **Notices**: See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for dependency licenses and mandatory `CC-BY-4.0` (`AI4Bharat VITS Rasa 13`, Ashwin Sankar et al. 2024), `Apache-2.0` (`Kokoro-82M`), and `MIT` (`Faster-Whisper`) attributions.
- **ASR Script Behavior**: `faster-whisper-small` may transcribe Kannada or Telugu speech phonetically in Devanagari script; `voice/intent_nlu.py` explicitly covers native script, Romanized, and phonetic Devanagari variants, though live human listening QA is recommended for accent tuning before production rollout.
