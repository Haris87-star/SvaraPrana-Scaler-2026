# Third-Party Notices, License Verification & Attribution

SvaraPrana source code is licensed under the **Eclipse Public License v2.0 (`EPL-2.0`)** (see [`LICENSE`](LICENSE)). Third-party libraries, bundled fonts, and dynamically downloaded AI model weights remain governed by their respective upstream licenses below.

> **Redistribution Policy:** Pretrained AI model weights are **not** bundled in this Git repository (`model_cache/` is excluded via `.gitignore` and `.dockerignore`). Running `python scripts/setup_models.py` explicitly fetches only redistributable permissive/attribution weights directly from Hugging Face onto the user's machine under each upstream author's license terms.

---

## 1. Speech Models (Verified Upstream & Converted Provenance)

Verified against Hugging Face Hub API metadata (`2026-11-27`) across both upstream source repositories and converted runtime ONNX / CTranslate2 artifacts:

| Component | Converted Artifact (Runtime) | Converted License | Upstream Provenance | Upstream License | Upstream Gate | Size (`setup_models.py`) | Redistribution & Attribution Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Kannada ASR** | `OpenVoiceOS/ai4bharat-indicconformer-kn-onnx` (`model.int8.onnx`) | **MIT** | `ai4bharat/indicconformer_stt_kn_hybrid_ctc_rnnt_large` | **MIT** | `auto` (un-gated ONNX mirror) | `131.30 MB` | Pure NumPy + `onnxruntime` CTC decoding (`voice/indicconformer_stt.py`). Preserve AI4Bharat & OpenVoiceOS MIT copyright/permission notices. |
| **Telugu ASR** | `OpenVoiceOS/ai4bharat-indicconformer-te-onnx` (`model.int8.onnx`) | **MIT** | `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large` | **MIT** | `auto` (un-gated ONNX mirror) | `131.30 MB` | Pure NumPy + `onnxruntime` CTC decoding (`voice/indicconformer_stt.py`). Preserve AI4Bharat & OpenVoiceOS MIT copyright/permission notices. |
| **Multilingual ASR** (`ta`, `hi`, `en` + fallback) | `Systran/faster-whisper-small` (`INT8` CTranslate2) | **MIT** | `openai/whisper-small` | **Apache-2.0** (earlier OpenAI Whisper MIT) | `False` | `463.69 MB` | Preserve OpenAI Whisper & Systran MIT/Apache-2.0 copyright notices. Optional smaller `base` profile supported via `SVARAPRANA_WHISPER_MODEL=base`. |
| **Voice Activity Detection** | Bundled `faster_whisper.vad` (ONNX) | **MIT** | `snakers4/silero-vad` | **MIT** | `False` | Bundled in `faster-whisper` | Adapted inside `faster_whisper/vad.py` under MIT License. |
| **Indic TTS** (`kn`, `ta`, `te`) | `MatiasLin/sherpa-onnx-vits-rasa-13` | **CC-BY-4.0** | `ai4bharat/vits_rasa_13` | **CC-BY-4.0** | `auto` (un-gated ONNX mirror) | `117.63 MB` | **Mandatory Attribution:** *Ashwin Sankar et al., "VITS TTS for Indian Languages", AI4Bharat (2024).* Synthesized at 24 kHz with gentle elder pacing and post-processing; CC-BY-4.0 requires author credit and indication of changes/adaptation. |
| **Hindi & English TTS** (`hi`, `en`) | `onnx-community/Kokoro-82M-v1.0-ONNX` (`quantized`) | **Apache-2.0** | `hexgrad/Kokoro-82M` | **Apache-2.0** | `False` | `91.07 MB` | Preserve Apache-2.0 notices for `hexgrad` and `onnx-community`. Paired with pure-Python zero-GPL phoneme frontends in `voice/text_frontend.py`. |

- **Total Verified One-Time Model Download**: `934.99 MB` (`~0.93 GB`) into gitignored `./model_cache/`.
- **Optional Paid/Cloud Services (Disabled by Default)**: Sarvam AI integration (`voice/sarvam_tts.py`) is strictly disabled by default (`SVARAPRANA_SARVAM_ENABLED=false`) so zero paid API keys are needed or invoked.
- **Excluded Incompatible Packages**: Unofficial `edge-tts` is excluded from architecture and dependencies; GPL-licensed `phonemizer`, `espeakng-loader`, `eSpeak-NG`, and LGPL `num2words` are excluded in favor of pure-Python rule-based normalization and `misaki==0.7.4` lexicon tables.

---

## 2. Text Normalization, Phonemization & Python Runtime (`requirements.txt`)

Verified installed package metadata in build/runtime environment:

| Package | Version | Verified License | Role |
| --- | --- | --- | --- |
| `fastapi` | `0.141.1` | MIT | HTTP API & lifespan server |
| `uvicorn[standard]` | `0.52.4` | BSD-3-Clause | ASGI server |
| `pydantic` | `2.13.5` | MIT | Schema & payload validation |
| `python-multipart` | `0.0.32` | Apache-2.0 | Form / webhook parsing |
| `numpy` | `2.5.3` | BSD-3-Clause / 0BSD / MIT / Zlib / CC0-1.0 | DSP buffers, mel filterbank, waveform post-processing |
| `scipy` | `1.18.1` | BSD-3-Clause | Resampling, filtering, autocorrelation |
| `httpx` | `0.28.1` | BSD-3-Clause | TestClient & HTTP utilities |
| `python-dotenv` | `1.2.4` | BSD-3-Clause | Optional `.env` loading |
| `PyYAML` | `6.0.3` | MIT | Config validation |
| `pytest` | `9.2.0` | MIT | Automated test suite |
| `faster-whisper` | `1.2.1` | MIT | Whisper inference & Silero VAD |
| `ctranslate2` | `4.9.1` | MIT | INT8 CPU Whisper runtime |
| `onnxruntime` | `1.32.0` | MIT | IndicConformer, VITS, Kokoro inference |
| `av` (PyAV) | `19.0.2` | BSD-3-Clause | In-memory WebM/Opus/WAV audio decoding (bundles LGPL/Apache-compatible shared FFmpeg builds; zero GPL subprocess tools invoked) |
| `tokenizers` | `0.23.3` | Apache-2.0 | Tokenizer utilities |
| `huggingface-hub` | `1.30.0` | Apache-2.0 | Explicit model setup downloads (`scripts/setup_models.py`) |
| `misaki` | `0.7.4` | Apache-2.0 | English pronunciation lexicon JSON tables (used directly without GPL `espeakng-loader`) |
| `addict` | `2.4.0` | MIT (`upstream repository license`; unlisted in PyPI metadata) | Nested dict helper required by `misaki` |
| `regex` | `2026.11.25` | Apache-2.0 / CNRI-Python | Text normalization regex engine |

---

## 3. Mobile / Flutter Dependencies (`pubspec.yaml`)

- **Flutter & Dart SDK** — BSD-3-Clause License (`flutter` framework & engine)
- **`flutter_lints`** (`^5.0.0`) — BSD-3-Clause License (`dev_dependencies`)
- Custom HTTP transport & UI components use Dart standard library (`dart:io`, `dart:convert`) with zero external pub packages.

---

## 4. Bundled Typography & Visual Assets (`assets/fonts/`, `assets/icons/`)

All fonts are bundled locally inside `assets/fonts/` and synchronized into `public/assets/fonts/` by `build_index.py`, eliminating external font CDN requests at runtime. Full per-package license texts are retained verbatim alongside the fonts in `assets/fonts/*-LICENSE.txt`.

| Font Family | Source / Author | License | Bundled Files |
| --- | --- | --- | --- |
| **Cormorant Garamond** | Catharsis Fonts / Christian Thalmann | **SIL OFL-1.1** | `CormorantGaramond.ttf`, `cormorant-garamond-latin-{500,600}-normal.woff2`, `cormorant-garamond-LICENSE.txt` |
| **Playfair Display** | Claus Eggers Sørensen | **SIL OFL-1.1** | `PlayfairDisplay.ttf`, `playfair-display-latin-{500,600}-normal.woff2`, `playfair-display-LICENSE.txt` |
| **Manrope** | Mikhail Sharanda | **SIL OFL-1.1** | `Manrope-Medium.ttf`, `manrope-latin-{400,500,600,700}-normal.woff2`, `manrope-LICENSE.txt` |
| **Noto Sans** | Google Fonts / The Noto Project Authors | **SIL OFL-1.1** | `noto-sans-latin-{400,600}-normal.woff2`, `noto-sans-LICENSE.txt` |
| **Noto Sans Kannada** | Google Fonts / The Noto Project Authors | **SIL OFL-1.1** | `noto-sans-kannada-kannada-{400,600}-normal.woff2`, `noto-sans-kannada-LICENSE.txt` |
| **Noto Sans Tamil** | Google Fonts / The Noto Project Authors | **SIL OFL-1.1** | `noto-sans-tamil-tamil-{400,600}-normal.woff2`, `noto-sans-tamil-LICENSE.txt` |
| **Noto Sans Telugu** | Google Fonts / The Noto Project Authors | **SIL OFL-1.1** | `noto-sans-telugu-telugu-{400,600}-normal.woff2`, `noto-sans-telugu-LICENSE.txt` |
| **Noto Sans Devanagari** | Google Fonts / The Noto Project Authors | **SIL OFL-1.1** | `noto-sans-devanagari-devanagari-{400,600}-normal.woff2`, `noto-sans-devanagari-LICENSE.txt` |

Custom application SVG/PNG icons in `assets/icons/` (`svaraprana-mark.svg`, `icon-192.png`, `icon-192-maskable.png`, `icon-512.png`, `icon-512-maskable.png`, `apple-touch-icon.png`, `favicon-32.png`, `app-logo.png`, `favicon.png`) are original "Voice of Care" visual assets authored for SvaraPrana under [`LICENSE`](LICENSE).
