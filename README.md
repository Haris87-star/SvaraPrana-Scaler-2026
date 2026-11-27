# SvaraPrana (स्वरप्राण) — Care that listens.

**Quiet Luxury Multilingual Voice-First Medication Adherence & Caregiver Coordination Companion**  
Built for the **Scaler × Wispr Flow Hackathon 2026 — Healthcare Access** by **Harish Hari**.

> **Development History & Attribution:** Originally prototyped as an acoustic eldercare bridge concept and upgraded on branch `feat/scaler-wispr-2026-upgrade` for **Scaler × Wispr Flow Hackathon 2026 (Round 2 Phases 1–6.1)** into a standalone CPU-compatible Dockerized voice-first companion with persistent SQLite storage, 5-language offline speech recognition & conversational speech synthesis (**Kannada, Tamil, Telugu, Hindi, English**), context-aware multi-turn safety state machines, Quiet Luxury accessible web/Flutter interfaces, and zero paid API expenditure. Competition eligibility clarifications regarding pre-existing code reuse remain tracked honestly in submissions.

---

## Standalone Runtime Architecture vs. Development Tooling

- **100% Standalone Runtime Voice Pipeline**: SvaraPrana runs completely standalone **without Wispr Flow, external dictation software, browser cloud speech recognition (`SpeechRecognition` / `webkitSpeechRecognition`), or third-party microphone helpers**:
  - **Capture**: Browser WebRTC `navigator.mediaDevices.getUserMedia` + `MediaRecorder` (`audio/webm;codecs=opus`) uploads captured microphone audio directly to `POST /api/voice/session/{session_id}/turn`.
  - **Transcription & NLU**: FastAPI decodes compressed audio in-memory via PyAV, checks acoustic signal quality (`dsp/acoustic_features.py`), and transcribes offline using local multilingual `Systran/faster-whisper-small` (`CPU INT8`, `task="transcribe"`, `beam_size=5`, no paid APIs) followed by deterministic 5-language clinical safety NLU (`voice/intent_nlu.py`).
  - **Audible Response**: `POST /api/tts/synthesize` generates offline `AI4Bharat VITS Rasa 13` (`kn`, `ta`, `te`) and quantized `Kokoro-82M` (`hi`, `en`) audio and plays it directly through browser `HTMLAudioElement`.
- **Wispr Flow Documentation (Development Only)**: References to **Scaler × Wispr Flow Hackathon 2026** reflect the competition name. Any use of Wispr Flow or developer productivity tools during software development is strictly separate from SvaraPrana's runtime code; standalone runtime acceptance testing is performed with Wispr Flow completely closed.

---

## Language Scope & Voice Configuration (Five Languages Only)

| Language | Code | Offline STT (`MIT`) | Offline TTS Engine & Speaker | Weight License |
| --- | --- | --- | --- | --- |
| **Kannada** | `kn` (`kn-IN`) | `Systran/faster-whisper-small` (CPU `INT8`) | `AI4Bharat VITS Rasa 13` · `KAN_F (sid=8, CONV)` | `CC-BY-4.0` |
| **Tamil** | `ta` (`ta-IN`) | `Systran/faster-whisper-small` (CPU `INT8`) | `AI4Bharat VITS Rasa 13` · `TAM_F (sid=18, CONV)` | `CC-BY-4.0` |
| **Telugu** | `te` (`te-IN`) | `Systran/faster-whisper-small` (CPU `INT8`) | `AI4Bharat VITS Rasa 13` · `TEL_F (sid=19, CONV)` | `CC-BY-4.0` |
| **Hindi** | `hi` (`hi-IN`) | `Systran/faster-whisper-small` (CPU `INT8`) | `Kokoro-82M` Quantized · `hf_beta` | `Apache-2.0` |
| **English** | `en` (`en-IN`) | `Systran/faster-whisper-small` (CPU `INT8`) | `Kokoro-82M` Quantized · `af_bella` | `Apache-2.0` |

---

## Round 2 Phase 3 Enhancements (Human-Like Prosody & Stateful Conversation Intelligence)

### 1. Speech Quality, Text Normalization & Postprocessing (`voice/text_frontend.py`, `voice/offline_tts.py`)
- **Conversational Styles & Warm Speakers**: Switched Dravidian VITS synthesis from `ALEXA (id=0)` to conversational **`CONV (id=4)`**, Hindi to **`hf_beta`**, and English to **`af_bella`** (`A-`), avoiding choppy sentence-by-sentence digital splices via natural comma breath phrasing (`split_tts_sentences`, soft cosine crossfades).
- **Language-Specific Normalization**: Expands Indian/English dosages (`500 mg`, `2.5 mg`), regional clock times (`08:00 AM`), abbreviations (`BP`, `Dr.`, `tab`), native compound numerals (`0..999` across Kannada, Tamil, Telugu, Hindi, English), and localized phonetic spellings of common medicines without silent English substitution.
- **Stress-Aware Zero-GPL Phonetics**: Enhanced Hindi Devanagari-to-IPA conversion with final `र्C` schwa-deletion fixes (`दर्ज -> ˈdəɾʤ`), weight-sensitive primary stress (`ˈ`), and spoken English `a.m.`/`p.m.` distinctions using `misaki==0.7.4` Apache-2.0 lexicons cleanly (zero `GPL-3.0` `phonemizer`/`espeakng-loader`).
- **Studio Loudness & Clipping Pipeline (`postprocess_waveform`, `1.4–4.5 ms`)**:
  - Gentle `75 Hz` high-pass filter, outer silence trim (`~1050 ms -> ~95 ms` on Kokoro), speech-gated active RMS normalization bringing all 5 languages into `-20.94 to -19.68 dBFS` (down from `-25.92..-15.63 dBFS`), soft-knee peak limiting above `0.78` (`0` clipped samples), and single-waveform dual WAV/MP3 export eliminating WAV-vs-MP3 duration drift (`max delta 1.034s -> 0.000s`).
  - Before/after manual listening QA samples saved in gitignored `scratch/phase3_voice_qa/before/` and `scratch/phase3_voice_qa/after/`.

### 2. Stateful Contextual Conversation Engine & Healthcare Safety (`voice/intent_nlu.py`, `storage/db.py`, `server.py`)
- **Session State Isolation & Expiration**: Tracks `patient_id`, `language`, `active_medication`, `pending_question`, `pending_confirmation`, `clarification_attempts`, `expires_at_epoch`, `confirmed_adherence_state`, and `recent_audio_hashes` per SQLite session, preventing cross-patient leaks, duplicate replay deductions, and stale post-expiry confirmations.
- **Multi-Turn & Respectful Native Variants**: Handles intake confirmation, refusal, uncertainty (`"I think I took it"`, `"ನನಗೆ ನೆನಪಿಲ್ಲ"`, `"நினைவில்லை"`, `"గుర్తులేదు"`, `"शायद मैंने ली होगी"`), medication identity/time questions (`"Which tablet?"`, `"What time?"`), mid-session corrections (atomically restoring stock on `"I made a mistake"`), language switching, repeat requests, and manual keypad fallback (`1` / `2` / `0` / `9`).
- **Confidence & Medical Boundaries**: Low-confidence or cross-script phonetic STT turns require explicit confirmation (`PENDING_CONFIRMATION`) rather than deducting tablets automatically. Dosage changes, missed-dose doubling, and diagnostic questions trigger `MEDICAL_ADVICE_REQUESTED` referrals cleanly without diagnosing.
- **Caregiver Dashboard Integration (`index.html`, `public/index.html`)**: Explicitly distinguishes `Confirmed taken`, `Reported not taken`, `Uncertain`, `Pending confirmation`, `Unable to complete check-in`, and `Not yet checked in` with recorded timestamps, live medication context banner, and mic lockout while assistant audio plays.

---

## Round 2 Phase 4 Enhancements (Acoustic Intelligence, Adaptive Listening & Patient Safety)

### 1. Real-Time Audio Quality, Adaptive Silero VAD & Conservative Preprocessing (`dsp/acoustic_features.py`, `voice/local_stt.py`)
- **Explainable Signal Quality Gate (`assess_audio_quality`)**: Inspects RMS energy (`dBFS`), clipping ratio, Silero voiced duration, trailing-edge cutoffs, and speech-vs-non-speech SNR (`continuous_speech_percentile_fallback` documented when non-speech frames are sparse). Flags `EMPTY_AUDIO`, `UNSUPPORTED_OR_CORRUPTED`, `SILENCE`, `LOW_VOLUME`, `INSUFFICIENT_SPEECH_DURATION`, `EXCESSIVE_CLIPPING`, `EXCESSIVE_BACKGROUND_NOISE`, `TRUNCATED_SPEECH`, and `TOO_LONG` with native feedback in all 5 languages (`kn`, `ta`, `te`, `hi`, `en`).
- **Elder-Paced Silero VAD (`run_adaptive_silero_vad`)**: Uses existing Faster-Whisper Silero VAD with `min_silence_duration_ms=1400`, `speech_pad_ms=320`, and adaptive speech probability threshold (`0.35–0.58`) so natural breathing or thinking pauses inside a sentence are retained instead of clipped mid-phrase.
- **Conservative DSP Normalization**: Single-pass audio decode (`decode_audio_payload`) removes DC offset, applies a `75 Hz` high-pass rumble filter, and gently scales very quiet audio while leaving optional spectral denoising disabled by default based on empirical 50-clip 5-language QA benchmarks (`scratch/phase4_audio_qa/`) showing spectral attenuation distorts soft regional consonants without improving intent accuracy.
- **Strict Non-Clinical Signal Discipline**: Acoustic measurements (`HNR`, `dBFS`, `pause_duration_ms`, `vocal_clarity_score`) serve exclusively to evaluate microphone readability and response pacing (`response_latency_ms`). Jitter and low clarity scores are never used to diagnose disease, infer deception, or trigger emergency escalation.

### 2. Barge-In Cancellation, Atomic Confirmation Gates & 6-State Caregiver Follow-Up (`voice/intent_nlu.py`, `storage/db.py`, `server.py`)
- **Hard Barge-In & Request Deduplication**: In-flight turns carry `request_id` and `AbortController` / sequence tokens across Web and Flutter clients plus per-session `threading.RLock` serialization in `DatabaseManager.get_session_lock()`, discarding superseded requests cleanly (`cancelled=True`) and preventing concurrent double deductions.
- **Zero Premature Stock Deduction**: Phonetic cross-script matches, low ASR confidence proxy turns, single vague particles, and degraded audio quality (`LOW_VOLUME`, `EXCESSIVE_CLIPPING`, `EXCESSIVE_BACKGROUND_NOISE`, `TRUNCATED_SPEECH`) are safely held at `PENDING_CONFIRMATION` until explicitly confirmed; repeated failures transition to `UNABLE_TO_COMPLETE` without modifying blister-pack counts.
- **Honest Emergency Boundary**: Emergency escalation triggers strictly on explicit speech or DTMF `9`, logs alerts with honest offline delivery state (`caregiver_notified=False`), and states explicitly in all 5 languages that SvaraPrana cannot directly dispatch `108` emergency services.
- **Smart Listening Indicators & 6-State Follow-Up Intelligence**: Web (`index.html` / `public/index.html`) and Flutter (`lib/main.dart`) display live event-driven listening indicators and the 6-state Caregiver Follow-Up card (`Confirmed taken`, `Reported not taken`, `Uncertain`, `Pending confirmation`, `Unable to complete check-in`, `Not yet checked in`).
- **Volatile RAM Hygiene**: Raw audio buffers are zeroed immediately (`zero_audio_buffer` / Float32 zeroing in Web Audio), and raw audio payloads, transcripts, and credentials are never logged.

---

## Round 2 Phase 5 & 5.1 Enhancements (Signature Edition — Quiet Luxury Healthcare Experience)

### 1. Quiet Luxury Color Tokens & Local Typography (`index.html`, `lib/theme/svaraprana_theme.dart`, `assets/fonts/`)
- **Hospitality-Caliber Palette**: Deep Forest (`#173C34`) navigation rail and voice medallion, Warm Ivory (`#F7F4ED`) canvas, Porcelain (`#FFFCF7`) editorial cards with hairline borders, Champagne Gold (`#B99A60`) decorative dividers/rings, Soft Sage (`#DCE5D8`) verified accents, Charcoal (`#222824`) readable copy, and Muted Terracotta (`#AD5145`) alerts paired with explicit text and icons (`WCAG 2.2 AA`).
- **100% Locally Bundled SIL OFL-1.1 Fonts (Zero External CDN Requests)**:
  - Web WOFF2 (`assets/fonts/`): `Cormorant Garamond` (500, 600), `Playfair Display` (500, 600), `Manrope` (400–700), `Noto Sans` + native `Noto Sans Kannada`, `Noto Sans Tamil`, `Noto Sans Telugu`, and `Noto Sans Devanagari` synced into `public/assets/fonts/` by `build_index.py`. Headings automatically switch to Noto Sans for regional scripts to prevent ragged serif fallback.
  - Flutter TTF (`pubspec.yaml`, `assets/fonts/`): `CormorantGaramond.ttf`, `PlayfairDisplay.ttf`, `Manrope-Medium.ttf`.
  - License compliance documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### 2. Phase 5.1 Composition, Voice UX & Privacy Polish (`index.html`, `storage/db.py`, `lib/main.dart`)
- **Custom SVG Emblem**: Deep Forest & Champagne Gold breath-vessel + acoustic cadence mark (`assets/icons/svaraprana-mark.svg`, `icon-192.svg`, `icon-512.svg`, `icon-192.png`, `icon-512.png`, `app-logo.png`, `favicon.png`), synchronized across `manifest.json`, `public/manifest.webmanifest`, and FastAPI (`/favicon.png`).
- **Home Composition (~60% / ~40%)**: Dominant Deep Forest `"I'm here to listen."` Voice Companion hero paired with a clean daily medication timeline, compact next scheduled dose, contextual follow-up notice (shown only when needed), and visible spoken language selector.
- **Signature Voice Companion**: Single context-aware primary control (`Begin check-in`, `Speak now`, `Listening`, `Processing`, `Speaking`, `Continue conversation`, `Try again`), prominent current medication question, accessible `Yes, I took it.` / `No, not yet.` / `I'm not sure.` confirmation box, human-readable **SvaraPrana** / **You** journal labels, zero raw session IDs or internal tags, and a collapsible **System information** drawer for technical metrics.
- **Structured Medication Schedule & Actionable Caregiver Workspace**: Medicines grouped cleanly by Morning/Afternoon/Evening with separated time/instruction/stock/check-in tiles, illustrative pharmacy reference estimates, safe secondary management drawer with deletion confirmation, and a caregiver timeline replacing static tiles while retaining all 6 backend adherence states (`"No unresolved check-ins"` when empty).
- **Locale-Aware Timestamps, 5-Language UI & Privacy Hygiene**: Human timestamps (`Today, 7:18 AM`), complete 5-language translations (`kn`, `ta`, `te`, `hi`, `en`) including schedule labels and footer notes, fictional masked demo contacts with disabled accidental dial triggers, and concrete non-overstated local processing notices (*"Voice processing runs locally on the application server. Recordings are not retained by default."*).
- **Verified Runtime & Visual QA**: `1.311 GiB / 2 GiB` (`65.53%`) Docker memory with both Faster-Whisper Small INT8 STT and VITS Rasa 13 + Kokoro-82M TTS loaded; 15 desktop (`1440×900`, `1366×768`), tablet (`768×1024`), mobile (`390×844`, `360×800`), confirmation, and 5-language screenshots inspected in gitignored `scratch/phase5_1_visual_qa/` with zero console errors or horizontal overflow.

---

## Round 2 Phase 6 (Integration, Reliability, Performance & APK Readiness)

### 1. Speech Engine & Memory Optimization (`voice/local_stt.py`, `voice/offline_tts.py`, `dsp/acoustic_features.py`)
- **Single-Pass Resampling & VAD Slicing**: Compressed browser audio (`WebM`/`Opus`) is resampled directly to `16 kHz` once inside PyAV (`decode_audio_payload(..., target_sr=16000)`), and `LocalFasterWhisperSTT` reuses already-computed `silero_vad` speech segments (`beam_size=2, best_of=1`) instead of executing a second Silero pass inside `model.transcribe()`.
- **Bounded Memory Footprint (`enable_cpu_mem_arena=False`)**: Disabling unbounded ONNX CPU arena growth across variable-length TTS prompts kept 35-session stress-test Python RSS nearly flat (`825.85 MB -> 829.27 MB`, `+3.42 MB` delta vs `+620 MB` prior arena growth) and reduced loaded 3-model Docker Compose peak RAM from `1.311 GiB` down to **`1.104 GiB` (`1130.5 MiB / 2048 MiB`, `55.22%`)** with `6.99s` container startup to healthy.
- **Measured CPU Latency Summary (Windows Host, Unloaded)**:
  - **VITS Rasa 13 Warm Synthesis (`kn`/`ta`/`te`)**: `420.9–482.2 ms` (`~0.42–0.48s`; `23–25 KB` MP3)
  - **Kokoro-82M Warm Synthesis (`hi`/`en`, bounded-RAM ORT)**: `1124.3–1363.1 ms` (`~1.12–1.36s`)
  - **Faster-Whisper Small INT8 Warm STT (`kn`/`ta`/`te`/`hi`/`en`)**: `1219.6–1532.4 ms` (`~1.22–1.53s`)
  - **Generic Non-Personalized Cache Hit**: `3.15 ms` (enforced privacy: `patient_id` / `session_id` always forces `is_personalized=True` with `0` personalized cache entries).
  - **35-Session Sequential E2E Stress Test**: `0` failures, `p50 = 3.51s`, `p95 = 7.63s`, single atomic stock deduction (`30 -> 29`).

### 2. Conversation Reliability, UX & Security Hardening (`voice/intent_nlu.py`, `server.py`, `index.html`, `docker-compose.yml`)
- **Smooth Multi-Medication Context & Undo**: Both voice and keypad (`1`) confirmations advance smoothly across scheduled medicines to `Completed` while retaining `last_confirmed_medication_id` so `"Correct this entry"` (in Voice Companion or Daily Schedule) and verbal undo phrases revert the right dose and restore blister-pack stock atomically.
- **Single-Flight Debounced Voice Trigger**: Home medallion, Voice Companion medallion, and primary action button share `acquireVoiceActionSlot()` (`420ms` cooldown + async `isStartingSession` / `isSubmittingTurn` lock) preventing duplicate session starts or turns from rapid double-clicks.
- **Phase 5.1 UX Clarifications Across All 5 Languages (`kn`, `ta`, `te`, `hi`, `en`)**: Updated homepage copy to *"Your medicine is marked as taken only when you confirm."*, removed redundant `Latest check-in` pills from Care Updates, and clearly separated **live browser/app microphone voice check-in** from **planned keypad-phone (PSTN) calling** until external telephony credentials are configured.
- **Payload Caps & Container Timezone**: Added strict pre-decode upload size limits (`14.5M` base64 chars / `1.44M` samples) across DSP/STT/voice routes, forced patient privacy even if `is_personalized=false` is passed with patient/session context, and set `TZ=Asia/Kolkata` in `docker-compose.yml`.

### 3. Flutter & Android Integration (`lib/services/care_api_service.dart`, `MainActivity.kt`, `AndroidManifest.xml`)
- Aligned default API base URL to `:8010` (`10.0.2.2:8010` on Android emulator, `127.0.0.1:8010` on desktop, plus `--dart-define=SVARAPRANA_API_URL=...`), updated Android `MediaPlayer` callbacks to `local_offline_tts`, and enabled `android:usesCleartextTraffic="true"` for local LAN testing.
- Verified APK compilation with JDK 17 (`--android-skip-build-dependency-validation`): debug APK (`149,311,061` bytes) and debug-signed release APK (`50,719,673` bytes / `48.4 MB`). Live physical Android device/emulator runtime test remains pending (no handset attached).

---

## Exact Commands to Start & Verify

### Option 1: One-Command Docker Compose (CPU-Only, Secret-Free, Port `8010`)

```bash
# 1. One-time model setup (~672 MB stored in gitignored ./model_cache):
python scripts/setup_models.py

# 2. Build & start container (2048 MB memory limit inside 4 GB WSL headroom):
docker compose up --build -d
```

- **Web Portal**: `http://127.0.0.1:8010`
- **Health Check**: `http://127.0.0.1:8010/api/system/health`
- **Manual Voice QA Listening**: Compare matching files in `scratch/phase3_voice_qa/before/<lang>_<scenario>.wav` and `scratch/phase3_voice_qa/after/<lang>_<scenario>.wav`, then test live microphone recording via `Start Check-In` -> wait for prompt playback -> `Speak / Retry Mic` -> `Finish & Send`.

### Option 2: Local Python Backend

```bash
pip install -r requirements.txt
python scripts/setup_models.py
python build_index.py
python server.py
```

### Automated Tests & Syntax Checks

```bash
python build_index.py
python -m pytest -v
python verify_all.py
flutter analyze --no-fatal-infos
flutter test
docker compose config -q
```

### Android APK Build Verification (Local LAN Prototype)

```bash
# Requires JDK 17 on PATH / JAVA_HOME (uses Android debug signing key in build.gradle)
flutter build apk --debug --android-skip-build-dependency-validation
flutter build apk --release --android-skip-build-dependency-validation
```

- **Physical Device Installation**: Run `adb install -r build/app/outputs/flutter-apk/app-debug.apk`, start the backend (`python server.py` on port `8010`), and enter `http://<PC-LAN-IP>:8010` in SvaraPrana Settings on the phone (or `http://10.0.2.2:8010` automatically on an Android emulator).

---

## Known Limitations & Third-Party Notices

- **Voice Naturalness Scope**: Although speaker selection, stress marking, loudness uniformity, and breath phrasing substantially reduce mechanical clipping and pauses, neural light ONNX weights (`vits_rasa_13`, quantized `Kokoro-82M`) remain distinguishable from human studio recordings in formal multi-sentence prosody; final subjective approval relies on human listening review.
- **Cross-Script ASR Variability**: `faster-whisper-small` may transcribe Kannada or Telugu speech in phonetic Devanagari or Latin script; SvaraPrana protects stock integrity with explicit confirmation gating for low-confidence or phonetic-only matches.
- **Third-Party Notices**: See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for all runtime licenses and mandatory `CC-BY-4.0` (`AI4Bharat VITS Rasa 13`, Ashwin Sankar et al. 2024), `Apache-2.0` (`Kokoro-82M`), and `MIT` (`Faster-Whisper`) attributions.
