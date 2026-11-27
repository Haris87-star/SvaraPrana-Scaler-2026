"""
SvaraPrana (स्वरप्राण) - Offline Speech Model Cache Registry
Defines verified local model cache layout, licensing attribution metadata,
and strict read-only availability checks without triggering network downloads.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_model_cache_dir(cache_dir: Optional[str | Path] = None) -> Path:
    """Returns configured model cache directory without creating remote downloads."""
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.getenv("SVARAPRANA_MODEL_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return PROJECT_ROOT / "model_cache"


def get_whisper_model_size() -> str:
    size = os.getenv("SVARAPRANA_WHISPER_MODEL", "small").strip().lower()
    return size if size in {"small", "base"} else "small"


def get_kokoro_variant() -> str:
    variant = os.getenv("SVARAPRANA_KOKORO_VARIANT", "quantized").strip().lower()
    return variant if variant in {"quantized", "fp32", "fp16"} else "quantized"


@dataclass(frozen=True)
class ModelArtifactSpec:
    model_id: str
    repo_id: str
    license_name: str
    license_url: str
    attribution: str
    rel_dir: str
    required_files: Dict[str, int]  # relative path -> minimum expected byte size
    languages: tuple[str, ...]


def get_stt_spec(whisper_size: Optional[str] = None) -> ModelArtifactSpec:
    size = whisper_size or get_whisper_model_size()
    if size == "base":
        return ModelArtifactSpec(
            model_id="faster-whisper-base",
            repo_id="Systran/faster-whisper-base",
            license_name="MIT",
            license_url="https://huggingface.co/Systran/faster-whisper-base",
            attribution="OpenAI Whisper Base converted for CTranslate2 by Systran (MIT License)",
            rel_dir="whisper/base",
            required_files={
                "config.json": 500,
                "model.bin": 100_000_000,
                "tokenizer.json": 500_000,
                "vocabulary.txt": 100_000,
            },
            languages=("kn", "ta", "te", "hi", "en"),
        )
    return ModelArtifactSpec(
        model_id="faster-whisper-small",
        repo_id="Systran/faster-whisper-small",
        license_name="MIT",
        license_url="https://huggingface.co/Systran/faster-whisper-small",
        attribution="OpenAI Whisper Small converted for CTranslate2 by Systran (MIT License)",
        rel_dir="whisper/small",
        required_files={
            "config.json": 500,
            "model.bin": 400_000_000,
            "tokenizer.json": 500_000,
            "vocabulary.txt": 100_000,
        },
        languages=("kn", "ta", "te", "hi", "en"),
    )


def get_vits_rasa_spec() -> ModelArtifactSpec:
    return ModelArtifactSpec(
        model_id="ai4bharat-vits-rasa-13-onnx",
        repo_id="MatiasLin/sherpa-onnx-vits-rasa-13",
        license_name="CC-BY-4.0",
        license_url="https://huggingface.co/ai4bharat/vits_rasa_13",
        attribution=(
            "AI4Bharat Rasa VITS 13 (ai4bharat/vits_rasa_13, Ashwin Sankar et al., 2024, CC-BY-4.0); "
            "ONNX export by MatiasLin/sherpa-onnx-vits-rasa-13"
        ),
        rel_dir="tts/vits_rasa_13",
        required_files={
            "model.onnx": 100_000_000,
            "tokens.txt": 1_000,
        },
        languages=("kn", "ta", "te"),
    )


def get_kokoro_spec(variant: Optional[str] = None) -> ModelArtifactSpec:
    chosen = variant or get_kokoro_variant()
    onnx_map = {
        "quantized": ("onnx/model_quantized.onnx", 70_000_000),
        "fp16": ("onnx/model_fp16.onnx", 140_000_000),
        "fp32": ("onnx/model.onnx", 300_000_000),
    }
    onnx_file, onnx_min = onnx_map.get(chosen, onnx_map["quantized"])
    return ModelArtifactSpec(
        model_id=f"kokoro-82m-{chosen}-onnx",
        repo_id="onnx-community/Kokoro-82M-v1.0-ONNX",
        license_name="Apache-2.0",
        license_url="https://huggingface.co/hexgrad/Kokoro-82M",
        attribution="Kokoro-82M v1.0 by hexgrad (Apache-2.0) and ONNX export by onnx-community",
        rel_dir="tts/kokoro_82m",
        required_files={
            "config.json": 10,
            "tokenizer.json": 500,
            onnx_file: onnx_min,
            "voices/af_heart.bin": 100_000,
            "voices/af_bella.bin": 100_000,
            "voices/bf_emma.bin": 100_000,
            "voices/hf_alpha.bin": 100_000,
            "voices/hf_beta.bin": 100_000,
            "voices/hm_omega.bin": 100_000,
        },
        languages=("en", "hi"),
    )


def get_indicconformer_spec(language: str) -> ModelArtifactSpec:
    """Returns MIT ONNX INT8 IndicConformer artifact spec derived from AI4Bharat Hybrid CTC-RNNT models."""
    lang = (language or "kn").strip().lower().split("-")[0]
    if lang == "te":
        return ModelArtifactSpec(
            model_id="ai4bharat-indicconformer-te-int8-onnx",
            repo_id="OpenVoiceOS/ai4bharat-indicconformer-te-onnx",
            license_name="MIT",
            license_url="https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-te-onnx",
            attribution=(
                "AI4Bharat IndicConformer Telugu Hybrid CTC-RNNT Large "
                "(ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large, MIT License); "
                "INT8 ONNX export by OpenVoiceOS/ai4bharat-indicconformer-te-onnx"
            ),
            rel_dir="indicconformer/te",
            required_files={
                "config.json": 40,
                "vocab.txt": 500,
                "model.int8.onnx": 100_000_000,
            },
            languages=("te",),
        )
    return ModelArtifactSpec(
        model_id="ai4bharat-indicconformer-kn-int8-onnx",
        repo_id="OpenVoiceOS/ai4bharat-indicconformer-kn-onnx",
        license_name="MIT",
        license_url="https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-kn-onnx",
        attribution=(
            "AI4Bharat IndicConformer Kannada Hybrid CTC-RNNT Large "
            "(ai4bharat/indicconformer_stt_kn_hybrid_ctc_rnnt_large, MIT License); "
            "INT8 ONNX export by OpenVoiceOS/ai4bharat-indicconformer-kn-onnx"
        ),
        rel_dir="indicconformer/kn",
        required_files={
            "config.json": 40,
            "vocab.txt": 500,
            "model.int8.onnx": 100_000_000,
        },
        languages=("kn",),
    )


def verify_spec_cached(spec: ModelArtifactSpec, cache_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Checks locally cached artifacts strictly by path and minimum byte size."""
    root = get_model_cache_dir(cache_dir)
    model_dir = root / spec.rel_dir
    missing: List[str] = []
    invalid: List[str] = []
    total_bytes = 0

    for rel_file, min_size in spec.required_files.items():
        fp = model_dir / rel_file
        if not fp.is_file():
            missing.append(rel_file)
            continue
        size = fp.stat().st_size
        total_bytes += size
        if size < min_size:
            invalid.append(f"{rel_file} ({size} < {min_size} bytes)")

    return {
        "model_id": spec.model_id,
        "repo_id": spec.repo_id,
        "license": spec.license_name,
        "languages": list(spec.languages),
        "path": str(model_dir),
        "cached": len(missing) == 0 and len(invalid) == 0,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "missing_files": missing,
        "invalid_files": invalid,
    }


def inspect_all_models(cache_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Inspects STT + regional IndicConformer + TTS cache readiness without network downloads."""
    root = get_model_cache_dir(cache_dir)
    stt = verify_spec_cached(get_stt_spec(), root)
    ic_kn = verify_spec_cached(get_indicconformer_spec("kn"), root)
    ic_te = verify_spec_cached(get_indicconformer_spec("te"), root)
    vits = verify_spec_cached(get_vits_rasa_spec(), root)
    kokoro = verify_spec_cached(get_kokoro_spec(), root)

    lang_tts_ready = {
        "kn": bool(vits["cached"]),
        "ta": bool(vits["cached"]),
        "te": bool(vits["cached"]),
        "hi": bool(kokoro["cached"]),
        "en": bool(kokoro["cached"]),
    }
    return {
        "cache_dir": str(root),
        "stt": stt,
        "stt_regional": {
            "kn": ic_kn,
            "te": ic_te,
        },
        "tts": {
            "vits_rasa_13": vits,
            "kokoro_82m": kokoro,
            "languages_ready": lang_tts_ready,
            "all_languages_ready": all(lang_tts_ready.values()),
        },
        "setup_command": "python scripts/setup_models.py",
    }
