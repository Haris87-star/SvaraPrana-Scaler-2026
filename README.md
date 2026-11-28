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

## 4. System Requirements, Setup & Android Builds

### System Requirements
- **CPU / GPU**: CPU-only compatible (`x86_64` / ARM64); **no GPU required**.
- **Memory**: `>= 2 GiB` container allocation (`mem_limit: 2048m` verified in Docker Compose; `>= 4 GB` host RAM recommended).
- **Disk Space**: `~935 MB` (`934.99 MB`) for verified `model_cache/` + `~6.6 MB` tracked source/fonts (plus Docker layers / local Android build caches when compiling APKs).
- **Software**: Docker & Docker Compose v2 **or** Python `3.12+`; Chrome/Edge/Firefox; microphone hardware; optional Flutter SDK (`>= 3.7.0`), JDK 17/21, AGP `9.3.1`, Gradle `9.5.0`, and Kotlin `2.4.20`.

### Quick Start with Docker Compose
```bash
cp .env.example .env                     # Optional; defaults work with zero secrets
python scripts/setup_models.py --verify-only   # If ./model_cache is already populated (~935 MB)
docker compose up --build
```

- **Web Application**: `http://localhost:8010` (or QA replica `http://127.0.0.1:8011` when launched via `-p svaraprana-phase7-qa`)
- **API & Swagger Docs**: `http://localhost:8010/docs`
- **System & Model Health**: `http://localhost:8010/api/system/health` · `/api/models/status`
- **Deterministic Demo Reset** (restores Amma Savithri's 3 medications at `8 / 14 / 18` tablets and clears test session logs cleanly):
  ```bash
  docker exec svaraprana-backend python scripts/reset_demo.py   # or locally: python scripts/reset_demo.py
  ```

### Android APK Security & Build Configuration (Flutter Client)
- **Debug Builds** (`src/debug/res/xml/network_security_config.xml`) permit local LAN HTTP (`cleartextTrafficPermitted="true"`) for development and `adb reverse` testing.
- **Release Builds** (`src/main/res/xml/network_security_config.xml`) enforce **HTTPS-only** (`cleartextTrafficPermitted="false"`).
- Verified build commands using AGP `9.3.1` / Gradle `9.5.0` (**without** `--android-skip-build-dependency-validation`):

```bash
flutter analyze --no-fatal-infos
flutter test
flutter build apk --debug --dart-define=SVARAPRANA_API_URL=http://<YOUR_PC_LAN_IP>:8010
flutter build apk --release --dart-define=SVARAPRANA_API_URL=https://<YOUR_HTTPS_HOST>
adb install -r build/app/outputs/flutter-apk/app-debug.apk
```

*Note: Phase 7.2 adaptive launcher icons and deep-forest splash branding are staged cleanly in source (`android/app/src/main/res/`, `lib/main.dart`, `pubspec.yaml`) for the single final Phase 7.3 APK build; physical Android re-acceptance on the rebuilt Phase 7.3 APK will be completed after that build.*

---

## 5. Verification Commands & Latest Observed Results

```bash
python build_index.py                          # Syncs public/ & validates JS syntax via Node
python scripts/setup_models.py --verify-only   # Confirms all 5 local models pass SHA-256 checks
python -m pytest -v                            # 84-test backend, scheduler, 5-lang safety & API suite
python verify_all.py                           # 6-stage DSP, NLU, escalation, FastAPI & asset check
ruff check --select E9,F server.py voice storage dsp scripts tests verify_all.py build_index.py
python -W error::SyntaxWarning -m compileall -q server.py voice storage dsp scripts tests verify_all.py build_index.py
docker compose config -q                       # Validates Compose YAML schema
flutter analyze --no-fatal-infos               # Static Dart analysis (only pre-existing Material import infos)
flutter test                                   # 8 Flutter widget, scheduling/overflow & API tests
```

### Measured Highlights & Responsive Verification
- **5-Language Safety & Scheduling Matrix (`pytest`)**: Covers uncertain/negative/wrong-medication/unrelated-chatter gating, concurrent double-decrement prevention, atomic `CORRECT_PREVIOUS` stock reversal, timezone conversion (`UTC -> Asia/Kolkata`), midnight rollover, pairwise-disjoint routine windows, `30m early / 60m post-grace` boundary classification (`07:30–09:00` due, `09:01+` overdue), and no premature Afternoon/Night questioning after Morning completion.
- **Responsive Web Layout Audit (Headless Chrome CDP)**: Verified across **`320, 360, 390, 412, 430, 768, 1280 px`**, all **5 workspace tabs**, all **5 languages** (`kn, ta, te, hi, en`), open disclosure panels, and **`1.35x` root font scaling** with **`0` overflowing DOM elements**.
- **Phase 7 Docker CPU Benchmarks (`2 vCPU / 2048 MiB`)**:
  - Cold startup UI ready in **`9.7 s`** (`~453.3 s` full download + SHA-256 verify + prewarm); cached restart ready & prewarmed in **`18.43 s`**.
  - Peak RSS during concurrency saturation stress: **`1.888 GiB / 2.000 GiB`** (steady state `1.48–1.51 GiB`, zero OOM kills); `7/8` concurrent requests completed, `1/8` cleanly returned `HTTP 503 VOICE_ENGINE_BUSY`.
  - Phase 7 CPU-only 5-language median E2E turnaround (`25/25 CONFIRM_TAKEN`): **`te` `2786 ms`**, **`kn` `3729 ms`**, **`ta` `4646 ms`**, **`hi` `5580 ms`**, **`en` `7582 ms`** (followed in Phase 7.1 by reduced desktop/Android endpointing hold, pooled HTTP keep-alive, and single-roundtrip inline base64 TTS delivery).

---

## 6. Known Limitations & Safety Boundaries
1. **CPU-Only Whisper Turnaround**: On 2 CPU vCPUs, `Systran/faster-whisper-small` (`beam_size=5`) + multi-sentence neural TTS (`ta`, `hi`, `en`) remains noticeably slower than GPU inference, especially on long spoken replies.
2. **Greedy CTC Decoding (`kn`, `te`)**: IndicConformer INT8 ONNX decodes without an external statistical/KenLM language model; heavy ambient noise can lower transcription precision (safely held at `PENDING_CONFIRMATION`).
3. **PSTN Calling Is Planned (Not Active)**: `telephony/gateway.py` and `/api/telephony/call` operate in `VOICE_DEMO_MODE` for browser/app microphone interaction until Twilio/Exotel credentials and an HTTPS webhook (`PUBLIC_BASE_URL`) are provisioned.
4. **Non-Clinical Signal Boundaries**: Acoustic metrics (`F0`, `RMS dBFS`, `SNR`, `HNR`, pause cadence) assess voice signal clarity only and **never** diagnose medical conditions or detect deception; the `108` emergency action logs simulated drills only (`SIMULATED_ONLY`) and never dials real emergency services.

---

## 7. Third-Party Licenses & Wispr Flow Disclosure
- **Model & Dependency Attribution**: Upstream and quantized ONNX/CTranslate2 repositories (`OpenVoiceOS/ai4bharat-indicconformer-{kn,te}-onnx` MIT, `Systran/faster-whisper-small` MIT / `openai/whisper-small` Apache-2.0, `MatiasLin/sherpa-onnx-vits-rasa-13` & `ai4bharat/vits_rasa_13` CC-BY-4.0, `onnx-community/Kokoro-82M-v1.0-ONNX` & `hexgrad/Kokoro-82M` Apache-2.0, `Silero VAD` MIT, `SIL OFL-1.1` bundled fonts, custom SVG/PNG assets) are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Wispr Flow Development Usage vs. Standalone Runtime**: References to **Scaler × Wispr Flow Hackathon 2026** identify the hackathon track. Any Wispr Flow usage occurred strictly during developer authoring/documentation and is **never** required or called by SvaraPrana at runtime.
