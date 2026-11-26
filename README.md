# SvaraPrana (स्वरप्राण)

**Multilingual Voice-First Eldercare Companion & Caregiver Coordination Platform**  
Built for the **Scaler × Wispr Flow Hackathon 2026** by **Harish Hari**.

> **Development History & Attribution:** Originally prototyped as an acoustic eldercare bridge concept and substantially upgraded in this repository for the **Scaler × Wispr Flow Hackathon 2026** into a stateful voice-first companion backed by SQLite persistence, signal-quality-gated DSP, honest PSTN telephony abstractions, and DPDP Act 2023 privacy controls.

---

## Core Architecture

- **Python FastAPI Backend (`server.py`, `main.py`)**
  - **Voice Conversation Engine & Multilingual NLU (`voice/intent_nlu.py`)**: Stateful multi-turn session orchestration supporting **Kannada (`kn`)**, **Tamil (`ta`)**, **Telugu (`te`)**, **Hindi (`hi`)**, and **English (`en`)**, including Romanized code-mixed utterances, negation-first parsing, explicit emergency phrase routing, hesitation/clarification prompts, silent/empty retry recovery, DTMF keypad fallbacks (`1`/`2`/`0`/`9`), and optional OpenAI Whisper STT (`OPENAI_API_KEY`).
  - **Measured Acoustic Intelligence (`dsp/`)**:
    - `dsp/acoustic_features.py`: Analyzes real captured PCM/float audio in volatile RAM (VAD, F0 pitch median & standard deviation, RMS energy, pause duration, SNR, and signal-quality-gated jitter/shimmer/HNR). Silences/noisy frames return `N/A` (`None`) instead of synthetic guesses, and the raw NumPy buffer is zeroed (`fill(0.0)`) immediately after feature extraction.
    - `dsp/bayesian_latency.py`: Evaluates response latency + vocal hesitation solely to trigger **gentle clarification or caregiver follow-up** (`CLEAR_RESPONSE`, `CLARIFICATION_SUGGESTED`, `HESITATION_GENTLE_FOLLOWUP`). Does **not** claim deception detection, clinical diagnosis, or medical emergency prediction.
    - `dsp/escalation_matrix.py`: Tiered caregiver alert logic with explicit `ambulance_dispatch_mode: "SIMULATED_ONLY"` and non-fabricated location handling.
    - `dsp/pharmacy_reconciliation.py`: Jan Aushadhi vs. retail MRP savings and blister-pack depletion reconciliation.
  - **Modular Telephony Gateway (`telephony/gateway.py`)**: Routes live inbound/outbound calls via **Twilio** or **Exotel** when credentials exist; otherwise activates **Genuine Microphone Voice Demo Mode** (`VOICE_DEMO_MODE`) without pretending cellular `ACTION_CALL` can stream call audio on standard Android.
  - **Persistent SQLite Storage (`storage/db.py`)**: Patients, consent flags, medication schedules, duplicate-safe adherence logs (`idempotency_key`), reminders, caregiver-approved Jan Aushadhi refills, care circle contacts, escalation events, voice sessions, and audit trails.
- **Accessible Web Client (`index.html`, synced to `public/index.html`)**
  - Warm neutral healthcare interface (`#F7F5F0` canvas, `#3D6B59` sage green accents) with Web Speech API STT + SpeechSynthesis TTS (including barge-in cancellation on mic start), WebAudio volatile buffer capture, browser geolocation permission handling, and DPDP telemetry deletion.
- **Flutter & Native Android Client (`lib/`, `android/`)**
  - Material 3 healthcare UI (`lib/theme/svaraprana_theme.dart`, `lib/main.dart`, `lib/services/care_api_service.dart`, `lib/services/native_bridge.dart`) integrated with `MainActivity.kt` runtime mic/location permissions, native `SpeechRecognizer`, `TextToSpeech` with barge-in, volatile `AudioRecord` PCM capture, and honest phone dialer links.

---

## Required External Credentials & Demo Mode Behavior

All core voice, DSP, adherence, reminder, refill, and privacy features run locally with **zero paid API keys**:

| Capability | Env Variables Required | Behavior When Unconfigured |
| --- | --- | --- |
| Live PSTN Inbound/Outbound Calls (Twilio) | `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, `PUBLIC_BASE_URL` | Runs in `VOICE_DEMO_MODE` using genuine microphone capture & spoken TTS replies |
| Live PSTN Calls (Exotel India) | `EXOTEL_SID`, `EXOTEL_API_KEY`, `EXOTEL_API_TOKEN`, `EXOTEL_FROM_NUMBER`, `PUBLIC_BASE_URL` | Runs in `VOICE_DEMO_MODE` |
| Server-Side Cloud Whisper STT | `OPENAI_API_KEY` | Uses browser Web Speech API / native Android `SpeechRecognizer` / typed or DTMF fallback |

See [`.env.example`](.env.example) for configuration defaults (`SVARAPRANA_DB_PATH`, `SVARAPRANA_ALLOWED_ORIGINS`, `PORT`).

---

## Exact Commands to Run the Application

### 1. Python Backend & Web App

```bash
pip install -r requirements.txt
python build_index.py
python server.py
```

Open `http://127.0.0.1:8000` in Chrome or Edge (Web Speech API works best in Chromium browsers). API documentation is served at `http://127.0.0.1:8000/docs`.

### 2. Verification & Tests

```bash
pytest -v
python verify_all.py
flutter analyze lib test
flutter test
```

### 3. Flutter Mobile / Desktop App

```bash
flutter pub get
flutter run
```

*(When running on the Android emulator, the Flutter client automatically defaults its API base URL to `http://10.0.2.2:8000` and lets you edit the server URL under **Care & Safety** for physical devices.)*

---

## Docker & Hackathon Deployment

1. Copy `.env.example` to `.env` and set any optional keys (leave blank for local microphone demo mode).
2. Start the container with persistent SQLite volume storage:

```bash
docker compose up --build -d
```

Or build and run the image directly:

```bash
docker build -t svaraprana:2026 .
docker run -d -p 8000:8000 -v $(pwd)/data:/app/data --name svaraprana svaraprana:2026
```

Verify container health at `http://localhost:8000/api/system/health`.
