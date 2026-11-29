"""
SvaraPrana (स्वरप्राण) - Offline Speech Model Cache Registry
Defines verified local model cache layout, licensing attribution metadata,
and strict read-only availability checks without triggering network downloads.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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


def sha256_file(path: Path) -> str:
    """Computes lowercase hex SHA-256 digest of a local file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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
    pinned_files: Dict[str, Tuple[int, str]] = field(default_factory=dict)  # rel path -> (exact_bytes, sha256)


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
        pinned_files={
            "config.json": (2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
            "model.bin": (483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
            "tokenizer.json": (2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            "vocabulary.txt": (459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
        },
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
        pinned_files={
            "model.onnx": (123338635, "4473f8d0b6f738196c1626bbf337cda99b34749b638bb7234c4cb8e1992bf804"),
            "tokens.txt": (9556, "32ad56b2533484ccd61f8c783cc32b1f90ae06e65469476548c2f832eb6d3a9c"),
        },
    )


def get_kokoro_spec(variant: Optional[str] = None) -> ModelArtifactSpec:
    chosen = variant or get_kokoro_variant()
    onnx_map = {
        "quantized": ("onnx/model_quantized.onnx", 70_000_000, 92361116, "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478"),
        "fp16": ("onnx/model_fp16.onnx", 140_000_000, 163234740, "ba4527a874b42b21e35f468c10d326fdff3c7fc8cac1f85e9eb6c0dfc35c334a"),
        "fp32": ("onnx/model.onnx", 300_000_000, 325532232, "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb"),
    }
    onnx_file, onnx_min, onnx_bytes, onnx_sha = onnx_map.get(chosen, onnx_map["quantized"])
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
        pinned_files={
            "config.json": (44, "df34b4f930b23447cd4dc410fabfb42eb3f24e803e6c3f97d618fb359380a36f"),
            "tokenizer.json": (3497, "77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34"),
            onnx_file: (onnx_bytes, onnx_sha),
            "voices/af_heart.bin": (522240, "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b"),
            "voices/af_bella.bin": (522240, "f69d836209b78eb8c66e75e3cda491e26ea838a3674257e9d4e5703cbaf55c8b"),
            "voices/bf_emma.bin": (522240, "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73"),
            "voices/hf_alpha.bin": (522240, "040be6a4425411cc01fda5fd06693c76bfa78572632852bc8cda9c99232ffb56"),
            "voices/hf_beta.bin": (522240, "cd83ae0bb9b2e4e4fb92b4973bd8d1822ca0036d3c498bf4fc89aa8e33917cc7"),
            "voices/hm_omega.bin": (522240, "b02d9222d9ed00ce26b302173a862c2c93f96cc40b5c422b8d14910b9ff34137"),
        },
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
            pinned_files={
                "config.json": (119, "4bfb1d53736f8b675b784d6ece61f5b8e7ae73ca2c0ed4c232e9135ac44ab909"),
                "vocab.txt": (2706, "dc0b7bbb9eca8d3c8aebf1eb86e3144c90d692b4008cf5a32d46437b942b23ac"),
                "model.int8.onnx": (137677313, "d615acecbfcffca3fa04ed8bc62284ba30cf48f90f537d4d0040b1b0e75f0b1c"),
            },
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
        pinned_files={
            "config.json": (119, "4bfb1d53736f8b675b784d6ece61f5b8e7ae73ca2c0ed4c232e9135ac44ab909"),
            "vocab.txt": (2814, "824b76f9295353912cc416dbf3c85d111ab397a2813108c7c171e9d75233b4cf"),
            "model.int8.onnx": (137677313, "40f8b318a22bb2f1ba943bb7d897369776707b98b746821e914420aa82619813"),
        },
    )


def get_approved_model_specs(
    whisper_size: Optional[str] = None,
    kokoro_variant: Optional[str] = None,
    include_stt: bool = True,
    include_tts: bool = True,
) -> List[ModelArtifactSpec]:
    """Returns the authoritative list of approved offline speech models."""
    specs: List[ModelArtifactSpec] = []
    if include_stt:
        specs.append(get_stt_spec(whisper_size))
        specs.append(get_indicconformer_spec("kn"))
        specs.append(get_indicconformer_spec("te"))
    if include_tts:
        specs.append(get_vits_rasa_spec())
        specs.append(get_kokoro_spec(kokoro_variant))
    return specs


def verify_spec_cached(
    spec: ModelArtifactSpec,
    cache_dir: Optional[str | Path] = None,
    *,
    verify_checksums: bool = False,
) -> Dict[str, Any]:
    """Checks locally cached artifacts strictly by size and (when requested) pinned SHA-256."""
    root = get_model_cache_dir(cache_dir)
    model_dir = root / spec.rel_dir
    missing: List[str] = []
    invalid: List[str] = []
    total_bytes = 0
    checksums_ok = True if spec.pinned_files else False

    for rel_file, min_size in spec.required_files.items():
        fp = model_dir / rel_file
        if not fp.is_file():
            missing.append(rel_file)
            checksums_ok = False
            continue
        size = fp.stat().st_size
        total_bytes += size
        pinned = spec.pinned_files.get(rel_file)
        if pinned is not None:
            exp_bytes, exp_sha = pinned
            if size != exp_bytes:
                invalid.append(f"{rel_file} ({size} != pinned {exp_bytes} bytes)")
                checksums_ok = False
                continue
            if verify_checksums:
                actual_sha = sha256_file(fp)
                if actual_sha != exp_sha:
                    invalid.append(f"{rel_file} (sha256 mismatch)")
                    checksums_ok = False
        elif size < min_size:
            invalid.append(f"{rel_file} ({size} < {min_size} bytes)")
            checksums_ok = False

    return {
        "model_id": spec.model_id,
        "repo_id": spec.repo_id,
        "license": spec.license_name,
        "languages": list(spec.languages),
        "path": str(model_dir),
        "cached": len(missing) == 0 and len(invalid) == 0,
        "checksum_verified": bool(verify_checksums and checksums_ok and len(missing) == 0 and len(invalid) == 0),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "missing_files": missing,
        "invalid_files": invalid,
    }


def download_and_verify_spec(
    spec: ModelArtifactSpec,
    cache_dir: Optional[str | Path] = None,
    *,
    force: bool = False,
    retries: int = 3,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Idempotently downloads one approved model spec and verifies pinned sizes + SHA-256 digests.
    Never redownloads already-verified local files; cleans corrupt partial files and retries cleanly.
    """
    from huggingface_hub import hf_hub_download

    emit = log_fn or print
    root = get_model_cache_dir(cache_dir)
    target_dir = root / spec.rel_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    current = verify_spec_cached(spec, root, verify_checksums=True)
    if current["cached"] and not force:
        emit(f"[OK] {spec.model_id} verified in cache ({current['total_mb']} MB, sha256 OK)")
        return current

    emit(f"[DOWNLOAD] {spec.model_id} <- {spec.repo_id} ({spec.license_name}) into {target_dir}")
    for rel_file, min_size in spec.required_files.items():
        dst = target_dir / rel_file
        pinned = spec.pinned_files.get(rel_file)

        # Support reusing existing cached model files from seed directory before network download
        if not force and not dst.is_file():
            seed_env = os.getenv("SVARAPRANA_MODEL_CACHE_SEED_DIR", "").strip()
            seed_candidates: List[Path] = []
            if seed_env:
                seed_candidates.append(Path(seed_env))
            for fallback in [Path("/app/model_cache-seed"), Path("/app/model_cache"), PROJECT_ROOT / "model_cache"]:
                if fallback.is_dir() and fallback.resolve() != root.resolve() and fallback not in seed_candidates:
                    seed_candidates.append(fallback)

            for s_dir in seed_candidates:
                s_file = s_dir / spec.rel_dir / rel_file
                if s_file.is_file():
                    valid_seed = False
                    if pinned is not None:
                        exp_bytes, exp_sha = pinned
                        if s_file.stat().st_size == exp_bytes and sha256_file(s_file) == exp_sha:
                            valid_seed = True
                    elif s_file.stat().st_size >= min_size:
                        valid_seed = True

                    if valid_seed:
                        emit(f"  [seed] Reusing cached {rel_file} from {s_dir}")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(s_file, dst)
                        break

        if not force and dst.is_file():
            if pinned is not None:
                exp_bytes, exp_sha = pinned
                if dst.stat().st_size == exp_bytes and sha256_file(dst) == exp_sha:
                    emit(f"  [skip] {rel_file} verified")
                    continue
                emit(f"  [repair] {rel_file} failed pinned checksum/size verification; removing partial file")
                dst.unlink(missing_ok=True)
            elif dst.stat().st_size >= min_size:
                emit(f"  [skip] {rel_file} already present")
                continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        last_err: Optional[Exception] = None
        for attempt in range(1, max(1, retries) + 1):
            try:
                emit(f"  [fetch] {rel_file} (attempt {attempt}/{max(1, retries)}) ...")
                hf_hub_download(
                    repo_id=spec.repo_id,
                    filename=rel_file,
                    local_dir=str(target_dir),
                    force_download=force or attempt > 1,
                )
                if not dst.is_file():
                    raise RuntimeError(f"Downloaded file missing at {dst}")
                if pinned is not None:
                    exp_bytes, exp_sha = pinned
                    actual_bytes = dst.stat().st_size
                    if actual_bytes != exp_bytes:
                        raise RuntimeError(f"Size mismatch for {rel_file}: {actual_bytes} != {exp_bytes}")
                    actual_sha = sha256_file(dst)
                    if actual_sha != exp_sha:
                        raise RuntimeError(f"SHA-256 mismatch for {rel_file}: {actual_sha} != {exp_sha}")
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                dst.unlink(missing_ok=True)
                if attempt < max(1, retries):
                    time.sleep(min(8.0, 1.5 * attempt))
        if last_err is not None:
            raise RuntimeError(f"Failed downloading {spec.model_id}/{rel_file}: {last_err}") from last_err

    verified = verify_spec_cached(spec, root, verify_checksums=True)
    if not verified["cached"]:
        raise RuntimeError(
            f"Verification failed for {spec.model_id}: "
            f"missing={verified['missing_files']} invalid={verified['invalid_files']}"
        )

    checksums: Dict[str, Any] = {}
    for rel_file in spec.required_files:
        fp = target_dir / rel_file
        checksums[rel_file] = {
            "bytes": fp.stat().st_size,
            "sha256": spec.pinned_files[rel_file][1] if rel_file in spec.pinned_files else sha256_file(fp),
        }
    verified["files"] = checksums
    emit(f"[VERIFIED] {spec.model_id}: {verified['total_mb']} MB ready (sha256 OK)")
    return verified


def inspect_all_models(
    cache_dir: Optional[str | Path] = None,
    *,
    verify_checksums: bool = False,
) -> Dict[str, Any]:
    """Inspects STT + regional IndicConformer + TTS cache readiness without network downloads."""
    root = get_model_cache_dir(cache_dir)
    stt = verify_spec_cached(get_stt_spec(), root, verify_checksums=verify_checksums)
    ic_kn = verify_spec_cached(get_indicconformer_spec("kn"), root, verify_checksums=verify_checksums)
    ic_te = verify_spec_cached(get_indicconformer_spec("te"), root, verify_checksums=verify_checksums)
    vits = verify_spec_cached(get_vits_rasa_spec(), root, verify_checksums=verify_checksums)
    kokoro = verify_spec_cached(get_kokoro_spec(), root, verify_checksums=verify_checksums)

    lang_tts_ready = {
        "kn": bool(vits["cached"]),
        "ta": bool(vits["cached"]),
        "te": bool(vits["cached"]),
        "hi": bool(kokoro["cached"]),
        "en": bool(kokoro["cached"]),
    }
    return {
        "cache_dir": str(root),
        "checksums_verified": bool(verify_checksums),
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
