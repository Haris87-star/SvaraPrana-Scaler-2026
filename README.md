# SvaraPrana (स्वरप्राण) — *Care that listens.*

**Multilingual Voice-First Medication Adherence & Caregiver Coordination Companion**  
Submitted for **Scaler × Wispr Flow Hackathon 2026 — Healthcare Access** by **Harish Hari**.

> **Prior Work & Contribution Disclosure:** SvaraPrana originated as an earlier prototype repository prior to this hackathon, and was substantially upgraded on branch `feat/scaler-wispr-2026-upgrade` during **Scaler × Wispr Flow Hackathon 2026** into a standalone CPU-only Dockerized 5-language voice companion (IndicConformer + Faster-Whisper STT, VITS Rasa 13 + Kokoro-82M offline TTS, SQLite stateful adherence/safety engine, physical microphone capture/diagnostic hardening, accessible Quiet Luxury web UI, and Flutter companion app). Genuine Git history and timestamps have been preserved intact; official competition eligibility regarding prior code reuse remains subject to organizer confirmation.

---

## 1. Problem Statement & Target Users

### The Problem
Many elderly parents living independently or in semi-independent households struggle with everyday digital health tools for three connected reasons:
1. **Usability & Accessibility Friction**: Dense English touch interfaces, tiny buttons, and complex multi-screen navigation alienate seniors with low vision, tremors, or regional-language preference.
2. **Dignity & Surveillance Resistance**: Cameras and always-on monitoring hardware often feel intrusive and get unplugged or avoided.
3. **Unreliable Self-Reporting**: Seniors frequently tell distant family members *"Yes, I took it"* to avoid causing worry, while families lack clear, structured visibility into uncertain responses, skipped doses, or running-low blister packs.

### Target Users
- **Primary Users (Seniors / Elders)**: Older adults preferring spoken conversations in **Kannada (`kn`)**, **Tamil (`ta`)**, **Telugu (`te`)**, **Hindi (`hi`)**, or **Indian English (`en`)** with forgiving pacing and large, unambiguous confirmation options.
- **Secondary Users (Family Caregivers)**: Adult children and family coordinators needing a calm summary of verified confirmations, uncertain check-ins, refill timing, and emergency contact readiness in their own interface language (independent of the elder's spoken language).

---

## 2. Standalone Voice-First Solution & Five Supported Languages

SvaraPrana runs **100% standalone on local CPU hardware with zero paid APIs, zero Wispr Flow runtime dependency, zero external dictation tools, and zero browser cloud `SpeechRecognition` APIs.**

| Language | Code | ASR Engine (`model_cache/`) | Offline TTS Engine & Voice | License (Code / Weights) |
| --- | --- | --- | --- | --- |
| **Kannada** | `kn` (`kn-IN`) | `AI4Bharat IndicConformer KN` (`INT8 ONNX`, CTC) | `AI4Bharat VITS Rasa 13` · `KAN_F (sid=8, CONV)` | `MIT` / `CC-BY-4.0` |
| **Tamil** | `ta` (`ta-IN`) | `Systran/faster-whisper-small` (`CPU INT8`, `beam=5`) | `AI4Bharat VITS Rasa 13` · `TAM_F (sid=18, CONV)` | `MIT` / `CC-BY-4.0` |
| **Telugu** | `te` (`te-IN`) | `AI4Bharat IndicConformer TE` (`INT8 ONNX`, CTC) | `AI4Bharat VITS Rasa 13` · `TEL_F (sid=19, CONV)` | `MIT` / `CC-BY-4.0` |
| **Hindi** | `hi` (`hi-IN`) | `Systran/faster-whisper-small` (`CPU INT8`, `beam=5`) | `Kokoro-82M` Quantized (`hf_beta`) | `MIT` / `Apache-2.0` |
| **English** | `en` (`en-IN`) | `Systran/faster-whisper-small` (`CPU INT8`, `beam=5`) | `Kokoro-82M` Quantized (`af_bella`) | `MIT` / `Apache-2.0` |

### Core Medication Check-In Workflow
1. **Begin Check-In**: User taps **Begin check-in** (or Home medallion); `POST /api/voice/session/start` opens a stateful SQLite session for the active medicine and speaks the localized prompt via `POST /api/tts/synthesize`.
2. **Capture & Barge-In**: Tapping the **Voice Medallion** or **Speak now** aborts active/synthesizing TTS (preventing audio feedback loops), initializes `AudioContext` inside the user click gesture, opens `navigator.mediaDevices.getUserMedia`, starts `MediaRecorder` (`audio/webm;codecs=opus` with multi-MIME retry and parallel muted `Float32` PCM WAV safety buffer), and renders live `sqrt(rms)` VU feedback.
3. **Adaptive Listening & Manual Control**: Manual tap-to-stop works immediately at any time (bypassing debounce); automatic trailing-silence endpointing only engages after genuine sustained speech (`>= 500 ms` above calibrated noise floor followed by `2800 ms` silence).
4. **In-Memory Verification & NLU**: `POST /api/voice/session/{id}/turn` decodes audio via PyAV at `16 kHz`, assesses signal quality (`SILENCE`, `LOW_VOLUME`, `CLIPPING`, `NOISE`, `TRUNCATED_SPEECH`) via adaptive Silero VAD, routes `kn`/`te` to **IndicConformer** or `ta`/`hi`/`en` to **Faster-Whisper Small**, extracts pacing/clarity metrics, and immediately zeroes the audio buffer in RAM.
5. **Explicit Confirmation & Stock Integrity**: Only explicit confirmation commits `TAKEN_CONFIRMED` and decrements tablet count atomically (`UPDATE ... WHERE id=?`), advancing cleanly to the next due dose. Uncertain phrases, cross-script phonetic matches, or degraded audio remain safely at `PENDING_CONFIRMATION` without changing tablet counts, and `"Sorry, I made a mistake"` atomically restores stock.

---

## 3. Technical Architecture

```
+-----------------------------------------------------------------------------------+
|                        Browser UI (index.html) / Flutter App                      |
|  - WebRTC getUserMedia + MediaRecorder (Opus) + parallel PCM WAV safety backup    |
|  - Synchronized AudioContext + Barge-In Mutex + 11-Tile Hardware Mic Diagnostics  |
|  - Local-only "Test Microphone" playback + Isolated Read-Only Voice Diagnostic    |
|  - Independent Elder Spoken Language (5 langs) & Caregiver Dashboard Language     |
+-----------------------------------------+-----------------------------------------+
                                          | HTTPS / HTTP (:8010), Bearer Auth if public
                                          v
+-----------------------------------------------------------------------------------+
|                       FastAPI Application Server (server.py)                      |
|  - Request-ID deduplication & per-session RLock serialization (storage/db.py)     |
|  - In-memory PyAV decode + Adaptive Silero VAD + RMS/SNR/HNR (dsp/acoustic_*.py)  |
|  - Zero-after-extract RAM scrubbing (checksum == 0 verified, zero disk audio)     |
+------------------------+------------------------------------+---------------------+
                         |                                    |
        +----------------v----------------+   +---------------v---------------+
        |  Hybrid Local STT Router        |   |   Local Offline TTS Router    |
        |  (voice/local_stt.py)           |   |   (voice/offline_tts.py)      |
        |  - kn, te -> IndicConformer     |   |   - kn, ta, te -> VITS Rasa   |
        |    INT8 ONNX (pure NumPy NeMo   |   |     13 ONNX (24 kHz CONV)     |
        |    80-mel + CTC greedy decode)  |   |   - hi, en -> Kokoro-82M      |
        |  - ta, hi, en -> Faster-Whisper |   |     Quantized + misaki IPA    |
        |    Small INT8 (single Silero)   |   |   - High-pass, RMS -20 dBFS,  |
        +----------------+----------------+   |     soft limiter & cache      |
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

### Key Subsystems
- **IndicConformer Kannada & Telugu ASR ([`voice/indicconformer_stt.py`](voice/indicconformer_stt.py))**: Pure `numpy` + `onnxruntime` inference implementing NeMo Slaney 80-mel log-energy spectrograms (verified within `1.117e-8` float32 delta against `nemo80`) and cgroup-aware CTC greedy decoding (`exp(mean_token_logprob)` confidence calibration). Produces strictly native Kannada/Telugu script, eliminating Whisper's Telugu-to-Devanagari and Kannada repetition defects.
- **Faster-Whisper Small Tamil, Hindi & English ASR ([`voice/local_stt.py`](voice/local_stt.py))**: Runs CTranslate2 CPU `INT8` (`beam_size=5`), reusing pre-sliced Silero VAD segments (`_slice_vad_segments_16k`) to avoid running Silero VAD twice.
- **Offline Multi-Language TTS ([`voice/offline_tts.py`](voice/offline_tts.py), [`voice/text_frontend.py`](voice/text_frontend.py))**: Cgroup-aware ONNX Runtime threading with `enable_cpu_mem_arena=False` (preventing arena RSS bloat inside `2048m` containers), rule-based Indic number/dosage/time verbalization, pure-Python Devanagari-to-IPA + Apache-2.0 `misaki==0.7.4` English lexicon, and RMS-leveled dual WAV/MP3 output. Non-personalized prompts hit RAM cache (`< 0.1 ms`); patient-tied responses never cache across sessions.
- **Contextual Intelligence, Safety Gates & Caregiver Dashboard ([`voice/intent_nlu.py`](voice/intent_nlu.py), [`dsp/escalation_matrix.py`](dsp/escalation_matrix.py), [`index.html`](index.html))**: Maintains isolated session context, hesitation cadence follow-ups (strictly non-diagnostic — never infers medical disease or deception), 6-state caregiver adherence timeline, blister-pack refill checks, simulated 108 drill boundary, and DPDP data deletion (`DELETE /api/patients/{patient_id}/data`).
- **Privacy Architecture**: Raw microphone audio exists strictly in volatile RAM and is overwritten in-place (`zero_audio_buffer` + Float32 zeroing in Web Audio) with zero disk audio writes. Public exposure (`SVARAPRANA_PUBLIC_DEPLOY=true`) enforces Bearer authentication (`SVARAPRANA_API_AUTH_TOKEN`), while `localhost` runs secret-free out of the box.

---

## 4. System Requirements & Setup

### System Requirements
- **CPU / GPU**: CPU-only compatible (`x86_64` / ARM64); **no GPU required**.
- **Memory**: `>= 2 GiB` container allocation (`mem_limit: 2048m` verified in Docker Compose; `>= 4 GB` host RAM recommended).
- **Disk Space**: `~1.0 GB` for cached models (`model_cache/`) + repository (~`7 MB` source/fonts without models) + Docker image layers.
- **Software**: Docker & Docker Compose v2 **or** Python `3.12+` (with `pip`); Chrome/Edge/Firefox for web UI; microphone hardware for live browser voice check-ins; optional Flutter SDK (`>= 3.7.0`) + JDK 17 for mobile/desktop compilation.

### Step 1: Clone & Configure Environment (Optional)
No secrets or paid API keys are needed to run SvaraPrana locally. `.env.example` documents optional port, cache path, and public deployment auth flags:

```bash
cp .env.example .env   # Optional; default values work without any .env file
```

### Step 2: Model Cache Setup (~935 MB, Automatic on First Boot or Manual Pre-Seed)
SvaraPrana uses 5 open speech models into gitignored `./model_cache/` with pinned byte sizes and SHA-256 digests (`voice/model_registry.py`). Once cached, **all ASR and TTS inference runs offline with zero internet access required**:

- **Automatic Docker First-Boot Initialization (Default)**: When running `docker compose up --build` (`SVARAPRANA_AUTO_INIT_MODELS=true`), `voice/model_initializer.py` verifies or downloads & SHA-256 checks all 5 models in the background while keeping the UI accessible immediately (`GET /api/models/status`, retry via `POST /api/models/retry-init` or the UI banner).
- **Manual CLI Pre-Seed or Verification**:
```bash
pip install -r requirements.txt
python scripts/setup_models.py               # Download + SHA-256 verify into ./model_cache/
python scripts/setup_models.py --verify-only # Offline SHA-256 audit without downloading
```

Breakdown of artifacts verified by `python scripts/setup_models.py --verify-only`:
- `Systran/faster-whisper-small`: `463.69 MB` (`MIT`)
- `OpenVoiceOS/ai4bharat-indicconformer-kn-onnx`: `131.30 MB` (`MIT`)
- `OpenVoiceOS/ai4bharat-indicconformer-te-onnx`: `131.30 MB` (`MIT`)
- `MatiasLin/sherpa-onnx-vits-rasa-13`: `117.63 MB` (`CC-BY-4.0`)
- `onnx-community/Kokoro-82M-v1.0-ONNX` (quantized): `91.07 MB` (`Apache-2.0`)
- **Total**: **`934.99 MB`**

> **Graceful Behavior Without Models:** If model files are uncached or `SVARAPRANA_AUTO_INIT_MODELS=false`, the application starts safely (`HTTP 200`, UI loads with zero secrets or crashes), reports `"status": "OPERATIONAL"` with `stt.ready: false` / `tts.ready: false` in `/api/system/health`, displays initialization/retry controls in the UI, and never fakes voice output.

### Step 3: Start with One Command (Docker Compose)

```bash
docker compose up --build
```

- **Web Application**: `http://localhost:8010`
- **API & Swagger Docs**: `http://localhost:8010/docs`
- **System & Model Health**: `http://localhost:8010/api/system/health` · `/api/models/status`
- **Startup Timing (Verified in Phase 7 QA)**:
  - **Cold startup (fresh empty cache)**: UI ready in **`~9.7 s`**; background download + SHA-256 verify + prewarm completes in **`~453.3 s` (`~7.5 min`)**.
  - **Cached restart (populated `./model_cache`)**: Ready and prewarmed in **`~18.4 s`**.
- **Resource & Concurrency Protection**: Runs with `mem_limit: 2048m`, `cpus: 2.0`, timezone `Asia/Kolkata`, and `BoundedInferenceCoordinator` (`SVARAPRANA_MAX_CONCURRENT_INFERENCE=1`, `SVARAPRANA_MAX_INFERENCE_QUEUE=6`) returning localized `HTTP 503 VOICE_ENGINE_BUSY` when saturated.
- **Deterministic Demo Reset** (restores baseline medications at `8 / 14 / 18` tablets and clears test session logs cleanly):
  ```bash
  docker exec svaraprana-backend python scripts/reset_demo.py   # or locally: python scripts/reset_demo.py
  ```
- Stop cleanly with `docker compose down`.

### Alternative: Run Backend Directly in Python

```bash
pip install -r requirements.txt
python scripts/setup_models.py        # Once (skip if ./model_cache already populated)
python build_index.py                 # Validates JS syntax & syncs public/index.html
python server.py                      # Serves web UI + API on port 8010
```

### Android APK Build & Installation (Optional Flutter Client)
The Flutter companion defaults cleanly to `http://10.0.2.2:8010` (Android emulator) or `http://127.0.0.1:8010` (desktop), and supports configuring the backend URL in **Settings → Backend API Base URL** or via `--dart-define`:

- **Network Security Hardening**:
  - **Release APK** (`build/app/outputs/flutter-apk/app-release.apk`, **`48.37 MB`**) enforces `cleartextTrafficPermitted="false"` via [`android/app/src/main/res/xml/network_security_config.xml`](android/app/src/main/res/xml/network_security_config.xml) and requires an `https://` backend URL for production/public use.
  - **Debug APK** (`build/app/outputs/flutter-apk/app-debug.apk`, **`142.39 MB`**) uses [`android/app/src/debug/res/xml/network_security_config.xml`](android/app/src/debug/res/xml/network_security_config.xml) (`cleartextTrafficPermitted="true"`) for local LAN HTTP or `adb reverse` testing.

```bash
flutter analyze --no-fatal-infos
flutter test
flutter build apk --debug --dart-define=SVARAPRANA_API_URL=http://<YOUR_PC_LAN_IP>:8010
flutter build apk --release --dart-define=SVARAPRANA_API_URL=https://<YOUR_HTTPS_HOST> --android-skip-build-dependency-validation
adb install -r build/app/outputs/flutter-apk/app-debug.apk
```

*Note: Automated Flutter widget/API tests (`6/6`), `flutter analyze`, and both debug (`142.39 MB`) and release (`48.37 MB`) APK builds are verified; live runtime testing on a physical Android handset remains pending owner acceptance.*

---

## 5. Verification & Testing Commands

```bash
python build_index.py                          # Validates embedded JS syntax & syncs public/
python scripts/setup_models.py --verify-only   # Confirms all 5 local models pass SHA-256 checks
python -m pytest -v                            # Full 77-test backend, 5-lang safety & concurrency suite
python verify_all.py                           # 6-stage DSP, NLU, escalation, FastAPI & asset check
python scripts/reset_demo.py                   # Deterministic safe demo baseline reset (8 / 14 / 18 tabs)
flutter analyze --no-fatal-infos               # Static Dart analysis (0 errors)
flutter test                                   # 6 Flutter widget & service tests
docker compose config -q                       # Validates Compose config
```

---

## 6. Actual Measured Performance (Docker CPU `2 vCPU / 2048 MiB`)

### Loaded Container Footprint (`2048m` Limit)
- **Cold startup (fresh empty cache)**: UI ready in **`9.7 s`**, background model init + prewarm in **`453.3 s`**.
- **Cached restart (`./model_cache` populated)**: Prewarmed & ready in **`18.43 s`**.
- **Docker Peak RSS (Phase 7 5-lang QA + concurrency stress)**: **`1.888 GiB / 2.000 GiB`** (steady-state `1.48–1.51 GiB`, zero OOM kills).
- **Concurrency Saturation Test**: `7/8` concurrent requests completed cleanly; `1/8` cleanly returned `HTTP 503 VOICE_ENGINE_BUSY`.

### Measured 5-Language End-to-End Latencies (Docker CPU-Only)
- **Phase 7 5-Language Median E2E Latency (5 rounds × 5 languages = 25/25 `CONFIRM_TAKEN`)**:

| Language | Code | STT Engine | TTS Engine | Phase 7 Median E2E Latency |
| --- | --- | --- | --- | --- |
| **Telugu** | `te` | `IndicConformer TE` | `VITS Rasa 13` | **`2786 ms`** |
| **Kannada** | `kn` | `IndicConformer KN` | `VITS Rasa 13` | **`3729 ms`** |
| **Tamil** | `ta` | `Faster-Whisper Small` | `VITS Rasa 13` | **`4646 ms`** |
| **Hindi** | `hi` | `Faster-Whisper Small` | `Kokoro-82M` | **`5580 ms`** |
| **English** | `en` | `Faster-Whisper Small` | `Kokoro-82M` | **`7582 ms`** |

- **Stage Benchmarks (`Phase 6.2` identical engines)**:
  - **Kannada (`kn`)**: IndicConformer STT `380.3 ms`, VITS first synthesis `1550.2 ms` (`0.04 ms` generic cache hit), post-recording total `2141.9 ms`.
  - **Telugu (`te`)**: IndicConformer STT `727.0 ms`, VITS first synthesis `1410.3 ms` (`0.04 ms` cache hit), post-recording total `2359.8 ms`.
  - **Tamil (`ta`)**: Faster-Whisper Small STT `3503.9 ms`, VITS first synthesis `1450.8 ms`, post-recording total `5152.8 ms`.
  - **Hindi (`hi`)**: Faster-Whisper Small STT `3574.8 ms`, Kokoro first synthesis `2697.2 ms`, post-recording total `6493.3 ms`.
  - **English (`en`)**: Faster-Whisper Small STT `2534.9 ms`, Kokoro first synthesis `2154.6 ms`, post-recording total `4927.7 ms`.
- **Headless Chrome E2E (`Phase 6.3` post-fix verification)**:
  - Manual recording stop UI transition: **`0.4–2.2 ms`** across all 5 languages.
  - Real `Intel Smart Sound Technology` mic local **Test Microphone** probe (`no fake flags`): `AudioContext=running`, `MediaRecorder=recording`, `10865 B` in `661 ms` (`0` backend uploads).
  - Real browser permission/hardware checks verified: live **Kannada, Tamil, Telugu, Hindi, English** physical microphone recognition, audible responses, and medication confirmation personally confirmed by the project owner with Wispr Flow closed.

---

## 7. Known Limitations
1. **CPU Latency on Tamil, Hindi & English**: Warm `faster-whisper-small` (`beam_size=5`) on 2 CPU vCPUs takes `~1.5–3.6 s` for STT, and multi-sentence personalized TTS responses take `~1.4–5.9 s`, so full conversational turnaround for `ta`/`hi`/`en` exceeds `< 3 s` on CPU-only deployments.
2. **Greedy CTC Decoding (`kn`, `te`)**: IndicConformer INT8 ONNX decodes without an external statistical/KenLM language model; heavy background noise or strong domain-specific vocabulary variation can reduce accuracy (mitigated by `PENDING_CONFIRMATION` gating).
3. **PSTN Calling Is Planned (Not Active)**: `telephony/gateway.py` and `/api/telephony/call` operate in `VOICE_DEMO_MODE` for browser/app microphone interaction unless external Twilio or Exotel credentials and a public HTTPS webhook (`PUBLIC_BASE_URL`) are provisioned.
4. **Non-Clinical Signal Boundaries**: Acoustic metrics (`F0`, `RMS dBFS`, `SNR`, `HNR`, pause latency) are heuristic audio clarity/pacing checks only and **never** diagnose medical conditions, infer truthfulness, or replace clinical evaluation; the `108` emergency button logs simulated drills only and never contacts real ambulance services.
5. **Physical Android Handset Verification**: Flutter APK compilation and widget tests pass cleanly; end-to-end validation on a physical Android phone over LAN remains pending.

---

## 8. Third-Party Licenses & Wispr Flow Usage Disclosure
- **Model & Dependency Attribution**: Full license verification across upstream and ONNX/CTranslate2 converted repositories (`OpenVoiceOS/ai4bharat-indicconformer-{kn,te}-onnx` MIT, `Systran/faster-whisper-small` MIT / `openai/whisper-small` Apache-2.0, `MatiasLin/sherpa-onnx-vits-rasa-13` & `ai4bharat/vits_rasa_13` CC-BY-4.0, `onnx-community/Kokoro-82M-v1.0-ONNX` & `hexgrad/Kokoro-82M` Apache-2.0, `Silero VAD` MIT, `SIL OFL-1.1` bundled fonts) is documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Wispr Flow Development Usage vs. Standalone Runtime**: References to **Scaler × Wispr Flow Hackathon 2026** denote the event track. Any Wispr Flow dictation usage occurred strictly during developer workflows/documentation authoring and is **not** part of SvaraPrana's runtime code; standalone voice capture, transcription, NLU, and spoken replies operate independently with Wispr Flow completely closed.
