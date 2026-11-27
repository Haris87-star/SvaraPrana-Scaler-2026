# Third-Party Notices & Model Attribution

## Runtime Dependencies (`requirements.txt`)

- **FastAPI** — MIT License
- **python-multipart** — Apache-2.0 License
- **Uvicorn** — BSD-3-Clause License
- **NumPy** — BSD-3-Clause License
- **SciPy** — BSD-3-Clause License
- **Pydantic** — MIT License
- **HTTPX** — BSD-3-Clause License
- **python-dotenv** — BSD-3-Clause License
- **PyYAML** — MIT License
- **Pytest** — MIT License
- **faster-whisper** — MIT License
- **ctranslate2** — MIT License
- **onnxruntime** — MIT License
- **PyAV (`av`)** — BSD-3-Clause License (bundles FFmpeg libraries under LGPL/Apache-compatible shared builds; zero GPL subprocess binaries)
- **tokenizers** — Apache-2.0 License
- **huggingface-hub** — Apache-2.0 License
- **misaki (`0.7.4`)** — Apache-2.0 License (English lexicon JSON tables used directly without GPL `phonemizer`/`espeakng-loader`)
- **addict** — MIT License
- **regex** — Apache-2.0 License

## Active Phase 2 Offline Speech Models (`model_cache/` via `scripts/setup_models.py`)

| Component | Target Languages | Runtime License | Model Weight License | Mandatory Attribution & Notes |
| --- | --- | --- | --- | --- |
| **Systran/faster-whisper-small** (optional `faster-whisper-base`) | `kn`, `ta`, `te`, `hi`, `en` | MIT (`faster-whisper`, `CTranslate2`) | **MIT** (OpenAI Whisper weights) | Preserve MIT notices. Runs CPU `INT8` by default or optional CUDA (`SVARAPRANA_STT_DEVICE=cuda`). |
| **AI4Bharat VITS Rasa 13** (`ai4bharat/vits_rasa_13` / `MatiasLin/sherpa-onnx-vits-rasa-13`) | `kn`, `ta`, `te` | MIT (`onnxruntime` & exporter) | **CC-BY-4.0** | Mandatory Attribution: *Ashwin Sankar et al., "VITS TTS for Indian Languages", AI4Bharat (2024)*. Output synthesized at 24 kHz with gentle elder pacing. Does not include `hi` or `en`. |
| **Kokoro-82M** (`hexgrad/Kokoro-82M` / `onnx-community/Kokoro-82M-v1.0-ONNX`) | `en`, `hi` | Apache-2.0 / MIT (`onnxruntime`) | **Apache-2.0** | Preserve Apache-2.0 notices. Uses pure-Python zero-GPL phoneme frontends (`misaki==0.7.4` Apache-2.0 lexicons + rule-based English/Devanagari-to-IPA in `voice/text_frontend.py`) avoiding `phonemizer`/`espeakng-loader` (`GPL-3.0`). |
| **Native Device / Browser TTS Fallback** | Matching OS locale only | Platform OS / Browser License | Platform OS License | Used strictly when offline model weights are uncached/unavailable, matching regional BCP-47 locale only (never silent English fallback). |

## Excluded / Disabled Services

- **Sarvam AI**: Disabled by default (`SVARAPRANA_SARVAM_ENABLED=false`) to guarantee zero paid API expenditure.
- **Unofficial `edge-tts`**: Excluded from runtime dependencies and architecture due to Microsoft consumer service-term restrictions.
- **GPL `phonemizer` / `espeakng-loader` / `eSpeak-NG` & LGPL `num2words`**: Excluded from runtime dependencies in favor of pure-Python `voice/text_frontend.py` + `misaki==0.7.4` JSON lexicons.

## Bundled Frontend Typography (`assets/fonts/`, Offline SIL OFL-1.1)

All web typography assets are bundled locally in `assets/fonts/` (and synchronized into `public/assets/fonts/` via `build_index.py`) so no external font CDN requests occur at runtime. Full per-package license texts are retained alongside the `.woff2` font files in `assets/fonts/*-LICENSE.txt`.

| Font Family | Package / Source | License | Usage |
| --- | --- | --- | --- |
| **Cormorant Garamond** (`500`, `600`) | `@fontsource/cormorant-garamond` (Christian Thalmann / Catharsis Fonts) | **SIL OFL-1.1** | Brand wordmark ("SvaraPrana") |
| **Playfair Display** (`500`, `600`) | `@fontsource/playfair-display` (Claus Eggers Sørensen) | **SIL OFL-1.1** | Selected English editorial headings |
| **Manrope** (`400`, `500`, `600`, `700`) | `@fontsource/manrope` (Mikhail Sharanda) | **SIL OFL-1.1** | Readable English UI & body typography |
| **Noto Sans** (`400`, `600`) | `@fontsource/noto-sans` (Google Fonts) | **SIL OFL-1.1** | Pan-Latin fallback & numerals |
| **Noto Sans Kannada** (`400`, `600`) | `@fontsource/noto-sans-kannada` (Google Fonts) | **SIL OFL-1.1** | Native Kannada (`kn`) headings & copy |
| **Noto Sans Tamil** (`400`, `600`) | `@fontsource/noto-sans-tamil` (Google Fonts) | **SIL OFL-1.1** | Native Tamil (`ta`) headings & copy |
| **Noto Sans Telugu** (`400`, `600`) | `@fontsource/noto-sans-telugu` (Google Fonts) | **SIL OFL-1.1** | Native Telugu (`te`) headings & copy |
| **Noto Sans Devanagari** (`400`, `600`) | `@fontsource/noto-sans-devanagari` (Google Fonts) | **SIL OFL-1.1** | Native Hindi (`hi`) headings & copy |
