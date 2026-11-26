# Third-Party Notices & Model Attribution

## Runtime Dependencies (`requirements.txt`)

- **FastAPI** — MIT License
- **Uvicorn** — BSD-3-Clause License
- **NumPy** — BSD-3-Clause License
- **SciPy** — BSD-3-Clause License
- **Pydantic** — MIT License
- **HTTPX** — BSD-3-Clause License
- **python-dotenv** — BSD-3-Clause License
- **PyYAML** — MIT License
- **Pytest** — MIT License

## Staged Phase 2 Offline Speech Engines (Not Installed or Downloaded in Phase 1)

| Component | Target Languages | Code License | Model Weight License | Mandatory Attribution & Notes |
| --- | --- | --- | --- | --- |
| **Systran/faster-whisper-small** & **faster-whisper-base** | `kn`, `ta`, `te`, `hi`, `en` | MIT (`faster-whisper`, `CTranslate2`) | MIT (OpenAI Whisper weights) | Preserve MIT notices. Runs CPU `INT8` fallback or CUDA 12 / cuDNN 9. |
| **AI4Bharat VITS Rasa 13** (`ai4bharat/vits_rasa_13` / ONNX) | `kn`, `ta`, `te` | Apache-2.0 (`onnxruntime` / `sherpa-onnx`), MIT (exporter) | **CC-BY-4.0** | Cite: *Ashwin Sankar, VITS TTS for Indian Languages (AI4Bharat, 2024)*. Indicate any modifications. Does not include `hi` or `en`. |
| **Kokoro-82M** (`hexgrad/Kokoro-82M`) | `en`, `hi` *(pending Phase 2 quality & G2P audit)* | Apache-2.0 | Apache-2.0 | Preserve Apache-2.0 notices. Transitive G2P wrappers (`phonemizer`, `espeakng-loader`) carry GPL-3.0 constraints to resolve before Phase 2 bundling. |
| **Native Device / Browser TTS** | Matching OS locale only | Platform OS / Browser License | Platform OS License | Never substitutes English for regional Indian languages. |

## Excluded / Disabled Services

- **Sarvam AI**: Disabled (`SVARAPRANA_SARVAM_ENABLED=false`) to guarantee zero paid API expenditure.
- **Unofficial `edge-tts`**: Excluded from runtime architecture due to Microsoft consumer service-term restrictions.
