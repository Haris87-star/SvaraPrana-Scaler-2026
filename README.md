<p align="left">
  <img src="assets/icons/svaraprana-mark.svg" alt="SvaraPrana Voice of Care emblem" width="64" height="64" />
</p>

# SvaraPrana (स्वरप्राण) — *Care that listens.*

> **Every voice matters. Every life matters.**

**Multilingual Voice-First Medication Adherence & Caregiver Coordination Companion**  
Submitted for **Scaler × Wispr Flow Hackathon 2026 — Healthcare Access** by **Harish Hari**.

> **Prior Work & Contribution Disclosure:** SvaraPrana originated as an earlier prototype repository (`Saarthix Hackathon-Svaaraprana`, untouched at `5df8dbe`) prior to this hackathon, and was substantially upgraded in `SvaraPrana-Scaler-2026` on branch `feat/scaler-wispr-2026-upgrade` into a CPU-only Dockerized 5-language voice companion (IndicConformer + Faster-Whisper STT, VITS Rasa 13 + Kokoro-82M offline TTS, timezone-aware SQLite adherence/safety engine, physical microphone capture/diagnostic hardening, accessible Quiet Luxury web UI, and Flutter Android/desktop companion app). The participant reports that competition organizers permit reuse of previously used projects and repositories; official competition eligibility remains subject to final organizer confirmation. For publication repository hygiene, historical binary artifacts (`*.apk`, `*.db`) were cleanly filtered from publication history using `git-filter-repo` while preserving all genuine source-code commits, authorship, and timestamps intact.

---

## 1. Problem Statement & Target Users

### The Problem
Many elderly parents living independently or in semi-independent households struggle with everyday digital health tools for three connected reasons:
1. **Usability & Accessibility Friction**: Dense English touch interfaces, tiny buttons, and complex multi-screen navigation alienate seniors with low vision, tremors, or regional-language preference.
2. **Dignity & Surveillance Resistance**: Cameras and always-on monitoring hardware often feel intrusive and get unplugged or avoided.
3. **Unreliable Self-Reporting**: Seniors frequently tell distant family members *"Yes, I took it"* to avoid causing worry, while families lack clear, structured visibility into uncertain responses, skipped doses, or running-low blister packs.

### Target Users
- **Primary Users (Seniors / Elders)**: Older adults preferring spoken conversations in **Kannada (`kn`)**, **Tamil (`ta`)**, **Telugu (`te`)**, **Hindi (`hi`)**, or **Indian English (`en`)** with forgiving pacing and unambiguous confirmation controls.
- **Secondary Users (Family Caregivers)**: Adult children and family coordinators needing a calm summary of verified confirmations, uncertain check-ins, overdue windows, refill timing, and emergency contact readiness in their own screen language (independent of the elder's spoken language).

---

## 2. Standalone Voice-First Solution & Brand Identity

SvaraPrana runs **100% standalone on local CPU hardware with zero paid APIs, zero Wispr Flow runtime dependency, zero external dictation tools, and zero browser cloud `SpeechRecognition` APIs.**

| Language | Code | ASR Engine (`model_cache/`) | Offline TTS Engine & Voice | License (Code / Weights) |
| --- | --- | --- | --- | --- |
| **Kannada** | `kn` (`kn-IN`) | `AI4Bharat IndicConformer KN` (`INT8 ONNX`, CTC) | `AI4Bharat VITS Rasa 13` · `KAN_F (sid=8, CONV)` | `MIT` / `CC-BY-4.0` |
| **Tamil** | `ta` (`ta-IN`) | `Systran/faster-whisper-small` (`CPU INT8`, `beam=5`) | `AI4Bharat VITS Rasa 13` · `TAM_F (sid=18, CONV)` | `MIT` / `CC-BY-4.0` |
| **Telugu** | `te` (`te-IN`) | `AI4Bharat IndicConformer TE` (`INT8 ONNX`, CTC) | `AI4Bharat VITS Rasa 13` · `TEL_F (sid=19, CONV)` | `MIT` / `CC-BY-4.0` |
| **Hindi** | `hi` (`hi-IN`) | `Systran/faster-whisper-small` (`CPU INT8`, `beam=5`) | `Kokoro-82M` Quantized (`hf_beta`) | `MIT` / `Apache-2.0` |
| **English** | `en` (`en-IN`) | `Systran/faster-whisper-small` (`CPU INT8`, `beam=5`) | `Kokoro-82M` Quantized (`af_bella`) | `MIT` / `Apache-2.0` |

### Voice of Care Visual Identity
SvaraPrana uses a unified minimalist **Voice of Care** emblem — a champagne-gold heart outline (`#D8B77A` / `#B99A60`) enclosing a centered warm-ivory five-bar voice waveform (`#FFFCF7`) set on deep forest green (`#173C34`) — deployed consistently across:
- **Web & PWA**: [`assets/icons/svaraprana-mark.svg`](assets/icons/svaraprana-mark.svg), [`favicon.png`](favicon.png), [`manifest.json`](manifest.json), [`public/manifest.webmanifest`](public/manifest.webmanifest), Apple touch icon (`180x180`), standard & maskable `192`/`512` PNG icons, and [`service-worker.js`](service-worker.js) (`svaraprana-v7.2.0`).
- **Android Adaptive Icons & Splash**: `mipmap-anydpi-v26` adaptive icons + themed monochrome layer (`ic_launcher_foreground.xml`, `ic_launcher_background.xml`, `ic_launcher_monochrome.xml`), legacy squircle/round PNG mipmaps (`mdpi`–`xxxhdpi`), and `#173C34` launch branding (`launch_background.xml` + `splash_logo.png`).
- **Flutter UI**: Embedded AppBar brand mark (`assets/icons/icon-192.png` declared in [`pubspec.yaml`](pubspec.yaml)).

### Time-Aware Medication Scheduling & Core Check-In Workflow
1. **Authoritative Local Time & Disjoint Routine Windows (`storage/scheduler.py`)**: All daily schedules evaluate in the patient's configured IANA timezone (defaulting to **`Asia/Kolkata`**, never raw UTC clock hours) across strictly disjoint routine windows (`Morning 05:00–11:59`, `Afternoon 12:00–16:29`, `Evening 16:30–20:59`, `Night 21:00–23:59`).
2. **Bounded Dose Check-In Windows (`30 min` early / `60 min` post-grace)**: Each medication's check-in window is computed from its configured scheduled time (`[scheduled - 30m, scheduled + 60m]`, e.g., `08:00` Telmisartan is `due` in `07:30–09:00` and transitions cleanly to `overdue` at `09:01`). Completing a morning routine sets `routine_completed=True` and announces only the next scheduled dose time without automatically triggering Afternoon or Night questions.
3. **Capture, Barge-In & Adaptive Listening**: Tapping the **Voice Medallion** or **Speak now** aborts active TTS playback, opens `navigator.mediaDevices.getUserMedia`, captures WebM/Opus + parallel Float32 WAV fallback, honors instant manual stop, and triggers automatic silence detection (`1400 ms` web post-speech hold; `1200 ms` native Android speech pause window) while preserving slow/elderly speech pauses (`>= 500 ms` sustained speech gating).
4. **In-Memory Verification & Stock Integrity**: Audio decodes in RAM via PyAV (`16 kHz`), passes single-pass Silero VAD + acoustic quality checks, runs STT + 5-language safety NLU, and overwrites volatile audio buffers in-place (`zero_audio_buffer`, `checksum == 0`). Only explicit confirmation (`CONFIRM_TAKEN` or keypad `1`) deducts tablet stock atomically (`UPDATE ... WHERE id=?`). Uncertain phrases, wrong-medication mentions, or noisy/silent captures hold at `PENDING_CONFIRMATION`; `"Sorry, I made a mistake"` atomically restores occurrence stock.

---

## 3. Technical Architecture

```
+-----------------------------------------------------------------------------------+
|                        Browser UI (index.html) / Flutter App                      |
|  - WebRTC getUserMedia + MediaRecorder (Opus) + parallel PCM WAV safety backup    |
|  - Synchronized AudioContext + Barge-In Mutex + Persistent HTTP Keep-Alive Pool   |
|  - Inline Base64 TTS + Progressive Continuation + Local Hardware Mic Diagnostics  |
|  - Independent Elder Spoken Language (5 langs) & Caregiver Dashboard Language     |
+-----------------------------------------+-----------------------------------------+
                                          | HTTPS / HTTP (:8010), Bearer Auth if public
                                          v
+-----------------------------------------------------------------------------------+
|                       FastAPI Application Server (server.py)                      |
|  - Request-ID deduplication & per-session RLock serialization (storage/db.py)     |
|  - Authoritative Local-Timezone Disjoint Scheduler (storage/scheduler.py)         |
|  - In-memory PyAV decode + Adaptive Silero VAD + RMS/SNR/HNR (dsp/acoustic_*.py)  |
|  - Zero-after-extract RAM scrubbing (checksum == 0 verified, zero disk audio)     |
+------------------------+------------------------------------+---------------------+
                         |                                    |
        +----------------v----------------+   +---------------v---------------+
        |  Hybrid Local STT Router        |   |   Local Offline TTS Router    |
        |  (voice/local_stt.py)           |   |   (voice/offline_tts.py)      |
        |  - kn, te -> IndicConformer     |   |   - kn, ta, te -> VITS Rasa   |
        |    INT8 ONNX (NeMo 80-mel CTC)  |   |     13 ONNX (24 kHz CONV)     |
        |  - ta, hi, en -> Faster-Whisper |   |   - hi, en -> Kokoro-82M      |
        |    Small INT8 (single Silero)   |   |     Quantized + misaki IPA    |
        +----------------+----------------+   |   - RAM cache for generic UI  |
                         |                    +---------------+---------------+
                         v                                    |
        +-----------------------------------------------------+---------------------+
        |          5-Language Safety NLU & 6-State Tracker (voice/intent_nlu.py)    |
        |  States: CONFIRMED_TAKEN | REPORTED_NOT_TAKEN | UNCERTAIN |               |
        |          PENDING_CONFIRMATION | UNABLE_TO_COMPLETE | NOT_YET_CHECKED_IN   |
        +-------------------------------------+-------------------------------------+
                                              |
                                              v
        +---------------------------------------------------------------------------+
        |          SQLite Persistence & Safety Modules (storage/db.py)              |
        |  - Atomic stock deductions & undo + Idempotency keys + Blister reconcile  |
        |  - Consent flags, DPDP deletion, Masked demo contacts, Simulated 108 drill|
        +---------------------------------------------------------------------------+
```

---

## 4. System Requirements, Setup & Docker Deployments

### System Requirements
- **CPU / GPU**: CPU-only compatible (`x86_64` / ARM64); **no GPU required**.
- **Memory**: `>= 2 GiB` container allocation (`mem_limit: 2048m` in private Compose; `3072m` in demo Compose; `>= 4 GB` host RAM recommended).
- **Disk Space**: `~935 MB` (`934.99 MB`) for verified `model_cache/` + `~6.6 MB` tracked source/fonts.
- **Software**: Docker & Docker Compose v2 **or** Python `3.12+`; Chrome/Edge/Firefox; microphone hardware; optional Flutter SDK (`>= 3.7.0`), JDK 17/21, AGP `9.3.1`, Gradle `9.5.0`, and Kotlin `2.4.20`.

### Secret-Free Startup
SvaraPrana runs **100% offline out of the box with zero external secrets or cloud accounts required**. No OpenAI, Anthropic, Twilio, Exotel, or Sarvam API keys are required. All STT and TTS neural models run strictly on local CPU via ONNX Runtime and CTranslate2.

### First-Run Model Download
Before first offline execution, download the verified 5-language ONNX/CTranslate2 model weights (`~935 MB` total):
```bash
python scripts/setup_models.py                 # Downloads & verifies SHA-256 checksums into ./model_cache
python scripts/setup_models.py --verify-only   # Confirms all 5 models are valid and ready
```

### One-Command Docker Startup

**Option A: Private Deployment (Standard Port 8010)**
```bash
docker compose up --build
```
- **Web Interface**: `http://localhost:8010`
- **Swagger API Docs**: `http://localhost:8010/docs`
- **Health Check**: `http://localhost:8010/api/system/health`

**Option B: Secure Anonymous Public Judge Demo (Port 8012)**
```bash
docker compose -f docker-compose.judge-demo.yml up --build
```
- **Demo Web Interface**: `http://localhost:8012` (or public reverse-proxy domain)
- **Features**: Isolated per-visitor SQLite database, cryptographically random sessions, rate limits, allowlisted routes, and 20-visitor capacity cap with automatic session expiration.
- **Model Cache Seeding**: Reuses `./model_cache` read-only mount to initialize `./model_cache-demo` without re-downloading.

### Environment Variable Reference

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SVARAPRANA_JUDGE_DEMO` | `false` | Enables secure anonymous visitor isolation, ephemeral DBs, and allowlist. |
| `SVARAPRANA_DEMO_MAX_ACTIVE_VISITORS` | `20` | Maximum simultaneous active judge demo visitor sessions. |
| `SVARAPRANA_DEMO_IDLE_EXPIRY_SEC` | `1200` | Inactivity expiry before visitor session cleanup (20 minutes). |
| `SVARAPRANA_STT_THREADS` | `2` | CPU thread count for Faster-Whisper and IndicConformer inference. |
| `SVARAPRANA_ORT_THREADS` | `2` | ONNX Runtime intra-op thread count for VITS Rasa 13 and Kokoro. |
| `SVARAPRANA_TRUSTED_PROXIES` | `127.0.0.1,::1` | Comma-separated list of trusted upstream reverse-proxy IPs (e.g. Caddy/Docker gateway). |
| `SVARAPRANA_ALLOWED_ORIGINS` | `http://localhost:8010` | CORS permitted origins for browser state-changing requests. |
| `SVARAPRANA_DB_PATH` | `/app/data/svarapraana.db` | Primary persistent SQLite database path for private deployment. |
| `SVARAPRANA_MODEL_CACHE_DIR` | `/app/model_cache` | Writable directory storing downloaded speech model weights. |
| `SVARAPRANA_MODEL_CACHE_SEED_DIR` | *None* | Optional read-only seed cache to copy weights from on startup. |
| `SVARAPRANA_SARVAM_ENABLED` | `false` | Cloud API fallback toggle (disabled by default for 100% offline autonomy). |

### Deterministic Demo Reset
Restores Amma Savithri's 3 baseline medications (`8 / 14 / 18` tablets) and clears adherence logs cleanly:
```bash
docker exec svaraprana-backend python scripts/reset_demo.py   # or locally: python scripts/reset_demo.py
```

### Android APK Security & Build Configuration (Flutter Client)
- **Debug Builds** (`src/debug/res/xml/network_security_config.xml`) permit local LAN HTTP (`cleartextTrafficPermitted="true"`) for development and `adb reverse` testing.
- **Release Builds** (`src/main/res/xml/network_security_config.xml`) enforce **HTTPS-only** (`cleartextTrafficPermitted="false"`).
- Verified build commands using AGP `9.3.1` / Gradle `9.5.0`:

```bash
flutter analyze --no-fatal-infos
flutter test
flutter build apk --debug --dart-define=SVARAPRANA_API_URL=http://<YOUR_PC_LAN_IP>:8010
flutter build apk --release --dart-define=SVARAPRANA_API_URL=https://<YOUR_HTTPS_HOST>
adb install -r build/app/outputs/flutter-apk/app-debug.apk
```

---

## 5. Verification Commands & Latest Verified Results

```bash
python build_index.py                          # Syncs public/ & validates JS syntax via Node
python scripts/setup_models.py --verify-only   # Confirms all 5 local models pass SHA-256 checks
python -m pytest tests/ -v                     # 115-test complete backend, scheduler, safety & security suite
python verify_all.py                           # 7-stage DSP, NLU, escalation, FastAPI & judge demo check
docker compose -f docker-compose.yml config    # Validates private Compose YAML
docker compose -f docker-compose.judge-demo.yml config  # Validates judge demo Compose YAML
flutter analyze --no-fatal-infos               # Static Dart analysis
flutter test                                   # 20 Flutter widget, scheduling & authentication security tests
```

### Verified Test Results Summary
- **Backend Test Suite (`pytest tests/`)**: **113 passed, 2 skipped, 0 failed** across 115 test cases (covering timezone math, pairwise disjoint routine windows, blister-pack velocity reconciliation, atomic stock deduction, and 5-language voice turn evaluation).
- **Judge Demo Security Suite (`pytest tests/test_judge_demo_security.py`)**: **33/33 passed (100%)** (verifying stateless route exemptions, 100 cookie-free health checks at full capacity, 20-visitor isolation, localized HTML 429 capacity fallback, untrusted proxy header rejection, expired DB deletion, and cross-visitor overview isolation).
- **System Verification (`verify_all.py`)**: **7/7 stages passed with 0 errors**.
- **Flutter Client Suite (`flutter test`)**: **20/20 passed** (verifying quiet luxury theme tokens, zero RenderFlex overflow across phone/tablet widths, independent caregiver language selection, and origin-isolated authentication security).
- **Web Asset & PWA Parity**: Byte-for-byte synchronization verified between `index.html` and `public/index.html` with zero syntax warnings.

---

## 6. Known Limitations, Honest Prior Work & Safety Boundaries

1. **Demonstrator Prototype Notice (Non-Clinical)**: SvaraPrana is a software engineering demonstration created for the Scaler × Wispr Flow Hackathon 2026. **It is NOT an approved medical device, certified clinical decision support system, or emergency response utility.** It does NOT diagnose medical conditions, prescribe medication dosages, or detect psychological deception.
2. **CPU-Only Whisper Turnaround**: On a 2 vCPU machine without AVX-512 or GPU acceleration, `Systran/faster-whisper-small` (`beam_size=5`) + neural TTS (`ta`, `hi`, `en`) exhibits higher turnaround latency than cloud GPUs (`~2.8–5.5 s` median turn).
3. **Greedy CTC Decoding (`kn`, `te`)**: IndicConformer INT8 ONNX decodes via greedy CTC without an external KenLM language model; heavy ambient background noise can reduce transcription confidence (safely held at `PENDING_CONFIRMATION`).
4. **PSTN Telephony Simulated**: `/api/telephony/call` operates in `VOICE_DEMO_MODE` for browser and app microphone simulation; production PSTN calls require valid Twilio or Exotel credentials.
5. **Simulated Emergency Dispatch**: The `108` emergency drill records an audit event tagged `SIMULATED_ONLY` and **never dials actual emergency services**.
6. **Prior Work & Hygiene Disclosure**: SvaraPrana originated as an earlier prototype (`Saarthix Hackathon-Svaaraprana`) and was rewritten and expanded for this competition with 5 local offline neural models, atomic SQLite adherence, PWA/Flutter cross-platform clients, and secure judge demonstration isolation. Organizers permit iteration on prior projects; final eligibility remains subject to organizer rules. Historical binaries (`*.apk`, `*.db`) were cleanly filtered from git history.

---

## 7. Third-Party Licenses & Wispr Flow Disclosure
- **Model & Dependency Attribution**: Upstream and quantized ONNX/CTranslate2 repositories (`OpenVoiceOS/ai4bharat-indicconformer-{kn,te}-onnx` MIT, `Systran/faster-whisper-small` MIT / `openai/whisper-small` Apache-2.0, `MatiasLin/sherpa-onnx-vits-rasa-13` & `ai4bharat/vits_rasa_13` CC-BY-4.0, `onnx-community/Kokoro-82M-v1.0-ONNX` & `hexgrad/Kokoro-82M` Apache-2.0, `Silero VAD` MIT, `SIL OFL-1.1` bundled fonts, custom SVG/PNG assets) are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Wispr Flow Development Usage vs. Standalone Runtime**: References to **Scaler × Wispr Flow Hackathon 2026** identify the hackathon track. Any Wispr Flow usage occurred strictly during developer authoring/documentation and is **never** required or called by SvaraPrana at runtime.
