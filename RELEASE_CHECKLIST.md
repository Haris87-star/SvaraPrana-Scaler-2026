# SvaraPrana (स्वरप्राण) — Phase 7 Release & Submission Checklist

**Project:** SvaraPrana (`SvaraPrana-Scaler-2026`)  
**Branch:** `feat/scaler-wispr-2026-upgrade`  
**Track:** Scaler × Wispr Flow Hackathon 2026 — Healthcare Access  
**License:** Eclipse Public License v2.0 (`EPL-2.0`, see [`LICENSE`](LICENSE)) + [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## 1. Repository & Clean Replica Hygiene

- [x] Standalone replica isolated at `SvaraPrana-Scaler-2026` (original `Saarthix Hackathon-Svaaraprana` untouched at `5df8dbe`).
- [x] Genuine Git history preserved intact; prior-work disclosure included in [`README.md`](README.md).
- [x] No pretrained model weights (`model_cache/`), local SQLite DBs (`data/`, `*.db*`), `.env`, build artifacts (`build/`, `*.apk`), or QA screenshots (`qa_artifacts/`) committed to Git or bundled into Docker build context (`.gitignore` & `.dockerignore` verified).
- [x] Zero paid API keys or secrets required for startup (`SVARAPRANA_SARVAM_ENABLED=false`, `SVARAPRANA_PUBLIC_DEPLOY=false` locally).

## 2. Offline Speech Model Cache & Idempotent Initialization

- [x] All 5 approved open speech models (`934.99 MB`) pinned by exact byte size and SHA-256 digest in [`voice/model_registry.py`](voice/model_registry.py).
- [x] Offline verification passes via `python scripts/setup_models.py --verify-only`:
  - `Systran/faster-whisper-small` (`463.69 MB`, MIT)
  - `OpenVoiceOS/ai4bharat-indicconformer-kn-onnx` (`131.30 MB`, MIT)
  - `OpenVoiceOS/ai4bharat-indicconformer-te-onnx` (`131.30 MB`, MIT)
  - `MatiasLin/sherpa-onnx-vits-rasa-13` (`117.63 MB`, CC-BY-4.0)
  - `onnx-community/Kokoro-82M-v1.0-ONNX` (`91.07 MB`, Apache-2.0)
- [x] Idempotent background model initializer (`voice/model_initializer.py`) keeps web UI responsive during cold startup (`~9.7 s` UI ready; `~453.3 s` full download + prewarm) and exposes `GET /api/models/status`, `POST /api/models/retry-init`, and UI retry banner.
- [x] Cached Docker restart verified (`~18.4 s` ready & prewarmed without network download).
- [x] Zero Wispr Flow runtime dependency; zero `edge-tts`, GPL `phonemizer`/`espeakng-loader`, or LGPL `num2words`.

## 3. Multilingual Medication Safety & Privacy Controls

- [x] Full 5-language (`kn`, `ta`, `te`, `hi`, `en`) 12-scenario medication safety matrix verified (`77/77` pytest assertions pass):
  - Uncertain, negative, forgotten, ambiguous (including double negatives & Tamil `நினைக்கிறேன்` uncertainty), wrong-medication, unrelated chatter, and dosage-advice utterances **never** trigger `CONFIRM_TAKEN` or deduct tablet stock.
  - Explicit confirmation deducts tablet stock once atomically and advances cleanly to the next due medication.
  - Duplicate request IDs, audio hash replays, and same-day repeat confirmations never deduct twice.
  - `CORRECT_PREVIOUS` targets the confirmed medication (filtering non-taken active context medications) and restores `tablets_remaining` and caregiver dashboard status atomically.
  - Expired TTL sessions and cancelled mic turns (`cancelled=True`) keep stock untouched.
- [x] Zero-disk audio policy: raw audio is decoded and processed strictly in RAM and overwritten in-place (`zero_audio_buffer`, `checksum == 0`).
- [x] Caregiver follow-up states (`CONFIRMED_TAKEN`, `REPORTED_NOT_TAKEN`, `UNCERTAIN`, `PENDING_CONFIRMATION`, `UNABLE_TO_COMPLETE`, `NOT_YET_CHECKED_IN`), DPDP deletion (`DELETE /api/patients/{id}/data`), and simulated `108` drill boundary (`SIMULATED_ONLY`, never fabricates GPS) verified.

## 4. Docker Resource Limits, Concurrency & Demo Reset

- [x] [`docker-compose.yml`](docker-compose.yml) enforces `mem_limit: 2048m`, `cpus: 2.0`, `TZ=Asia/Kolkata`, healthcheck, and `SVARAPRANA_AUTO_INIT_MODELS=true`.
- [x] [`voice/concurrency.py`](voice/concurrency.py) bounds heavy STT/TTS inference (`SVARAPRANA_MAX_CONCURRENT_INFERENCE=1`, `SVARAPRANA_MAX_INFERENCE_QUEUE=6`) and returns localized `HTTP 503 VOICE_ENGINE_BUSY` on saturation.
- [x] Peak Docker RSS verified at `1.888 GiB / 2.000 GiB` (no OOM kills).
- [x] Deterministic demo reset utility [`scripts/reset_demo.py`](scripts/reset_demo.py) restores Amma Savithri's 3 medications (`8 / 14 / 18` tablets) safely.

## 5. Security Hardening & Android Client Posture

- [x] Public deployment auth guard (`SVARAPRANA_PUBLIC_DEPLOY=true` + Bearer token `SVARAPRANA_API_AUTH_TOKEN`), optional Twilio signature verification (`SVARAPRANA_ENFORCE_TWILIO_SIGNATURE`), and payload size caps (`audio_base64 <= 14.5M chars`) verified.
- [x] Android release network security config ([`android/app/src/main/res/xml/network_security_config.xml`](android/app/src/main/res/xml/network_security_config.xml)) sets `cleartextTrafficPermitted="false"` (`app-release.apk`: `48.37 MB`, HTTPS-only).
- [x] Android debug network security config ([`android/app/src/debug/res/xml/network_security_config.xml`](android/app/src/debug/res/xml/network_security_config.xml)) permits local LAN HTTP QA (`app-debug.apk`: `142.39 MB`).
- [x] `flutter analyze --no-fatal-infos` (0 errors) and `flutter test` (`6/6` passed).

## 6. Pending Owner Gate Before Public Push / Submission

- [ ] Owner physical browser acceptance check across all 5 languages (`kn`, `ta`, `te`, `hi`, `en`) on the live replica instance.
- [ ] Owner physical Android handset acceptance check using `app-debug.apk` over local LAN HTTP / `adb reverse` (and HTTPS check if testing `app-release.apk`).
- [ ] Owner confirmation of competition prior-work eligibility, privacy/DPDP, and third-party license disclosures before pushing `feat/scaler-wispr-2026-upgrade` to GitHub (`origin`) or deploying publicly.
