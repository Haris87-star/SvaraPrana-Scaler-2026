# SvaraPrana (स्वरप्राण) — Phase 7 Release & Submission Checklist

**Project:** SvaraPrana (`SvaraPrana-Scaler-2026`) · *"Every voice matters. Every life matters."*  
**Branch:** `feat/scaler-wispr-2026-upgrade`  
**Track:** Scaler × Wispr Flow Hackathon 2026 — Healthcare Access  
**License:** Eclipse Public License v2.0 (`EPL-2.0`, see [`LICENSE`](LICENSE)) + [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## 1. Repository & Clean Replica Hygiene

- [x] Standalone replica isolated at `SvaraPrana-Scaler-2026` (original `Saarthix Hackathon-Svaaraprana` untouched at `5df8dbe`).
- [x] Genuine Git history preserved intact without rewriting; prior-work disclosure included in [`README.md`](README.md).
- [x] Current `HEAD` excludes pretrained weights (`model_cache/`), local SQLite DBs (`data/`, `*.db*`), `.env`, build artifacts (`build/`, `*.apk`), and QA screenshots (`qa_artifacts/`) via `.gitignore` & `.dockerignore`.
- [x] Zero paid API keys or secrets required for startup (`SVARAPRANA_SARVAM_ENABLED=false`, `SVARAPRANA_PUBLIC_DEPLOY=false` locally).
- [x] **Git History Publication Hygiene**: Historical binary artifacts (`*.apk`, `*.db`) cleanly removed from all publication refs via `git-filter-repo` in `SvaraPrana-Scaler-Publication`. Pack size reduced by >90% (`44.5 MB` -> `4.35 MB`) with zero reachable APK or database blobs. Genuine source development commits, authorship, and dates preserved.
- [x] **Privacy & Secret Scan Audit**: Complete Phase 8.1 read-only secret scan across all 33 commits verified zero hardcoded credentials, zero private keys, and zero personal data records. SQLite and APK blob carving confirmed zero residual personal or auth data.
- [ ] **Competition Eligibility & Public Push Gate (Pending Final Owner Sign-off)**: Participant reports organizer permission for prior-project reuse. Final confirmation with hackathon organizers and owner sign-off on public GitHub push (`origin`) or public deployment.

## 2. Offline Speech Model Cache & Idempotent Initialization

- [x] All 5 approved open speech models (`934.99 MB`) pinned by exact byte size and SHA-256 digest in [`voice/model_registry.py`](voice/model_registry.py).
- [x] Offline verification passes via `python scripts/setup_models.py --verify-only`:
  - `Systran/faster-whisper-small` (`463.69 MB`, MIT)
  - `OpenVoiceOS/ai4bharat-indicconformer-kn-onnx` (`131.30 MB`, MIT)
  - `OpenVoiceOS/ai4bharat-indicconformer-te-onnx` (`131.30 MB`, MIT)
  - `MatiasLin/sherpa-onnx-vits-rasa-13` (`117.63 MB`, CC-BY-4.0)
  - `onnx-community/Kokoro-82M-v1.0-ONNX` (`91.07 MB`, Apache-2.0)
- [x] Idempotent background model initializer (`voice/model_initializer.py`) keeps UI responsive during cold startup (`~9.7 s` UI ready; `~453.3 s` full download + prewarm) and cached Docker restart (`~18.43 s`).
- [x] Zero Wispr Flow runtime dependency; zero `edge-tts`, GPL `phonemizer`/`espeakng-loader`, or LGPL `num2words`.

## 3. Multilingual Medication Safety, Time-Aware Scheduling & Privacy

- [x] Full `84`-test backend integration, time-aware scheduling, and 5-language safety suite verified:
  - Authoritative patient-timezone evaluation (`Asia/Kolkata` default), pairwise-disjoint routine windows (`Morning 05:00–11:59`, `Afternoon 12:00–16:29`, `Evening 16:30–20:59`, `Night 21:00–23:59`), and strict `30m early / 60m post-grace` per-dose check-in bounds (`08:00` due in `07:30–09:00`, `overdue` at `09:01+`).
  - Uncertain, negative, forgotten, ambiguous, wrong-medication, unrelated-chatter, and dosage-advice utterances never trigger `CONFIRM_TAKEN` or deduct tablet stock.
  - Concurrent duplicate prevention, `CORRECT_PREVIOUS` atomic stock reversal, zero-disk RAM audio zeroing (`checksum == 0`), DPDP deletion (`DELETE /api/patients/{id}/data`), and simulated `108` drill boundary (`SIMULATED_ONLY`).

## 4. Brand Identity, Responsive Polish & Android Posture

- [x] **Voice of Care** brand emblem (`#173C34` / `#D8B77A` / `#FFFCF7`) unified across SVG master, PWA icons, `service-worker.js` (`svaraprana-v7.2.0`), Android adaptive + splash drawables, `web/`, and Flutter UI (`assets/icons/`).
- [x] Zero DOM element clipping or horizontal overflow verified via Chrome CDP across `320–1280 px`, all 5 workspace tabs, all 5 languages, open disclosures, and `1.35x` font scaling.
- [x] [`docker-compose.yml`](docker-compose.yml) enforces `mem_limit: 2048m`, `cpus: 2.0`, `TZ=Asia/Kolkata`, and `BoundedInferenceCoordinator` (`HTTP 503 VOICE_ENGINE_BUSY` saturation guard, peak `1.888 GiB / 2.000 GiB` RSS).
- [x] Android release network security config sets `cleartextTrafficPermitted="false"` (HTTPS-only), debug permits LAN HTTP testing, and Gradle `9.5.0` / AGP `9.3.1` / Kotlin `2.4.20` build cleanly without dependency validation bypass.
- [x] `flutter analyze --no-fatal-infos` (0 errors) and `flutter test` (`8/8` passed).

## 5. Verified Release Builds & Physical Acceptance Gates

- [x] Single final Phase 7.3 Android Debug & Release APK build bundling Phase 7.2 adaptive icons, `#173C34` launch splash, AppBar brand mark, and cleartext policies (`build/app/outputs/flutter-apk/app-debug.apk` SHA-256 `2d5757b5...`, `app-release.apk` SHA-256 `c2a121f7...`).
- [x] Owner physical Android handset & browser acceptance verification successfully completed across all 11 acceptance test scenarios (launcher icon/splash, AppBar emblem, connectivity, 5-language TTS playback, mic capture/barge-in, CONFIRM_TAKEN stock decrement, duplicate dose prevention, UNCERTAIN_RESPONSE handling, time-aware routine scoping, and responsive schedule/dialog layouts).
- [ ] **Publication & Eligibility Gate (Pending Owner Sign-off)**: Owner review and sign-off on prior-work eligibility confirmation with hackathon organizers, historical Git pack review (pre-cleanup historical APK/sample DB blobs), privacy/DPDP posture, and third-party license disclosures before pushing `feat/scaler-wispr-2026-upgrade` to GitHub (`origin`) or deploying publicly.
