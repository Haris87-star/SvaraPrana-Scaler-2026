"""
SvaraPrana (स्वरप्राण) - Offline Speech Model Setup & Verification CLI
Explicitly downloads and verifies Faster-Whisper, AI4Bharat VITS Rasa 13 (ONNX),
and Kokoro-82M (ONNX) into SVARAPRANA_MODEL_CACHE_DIR (default: ./model_cache).

This script is intentionally separate from runtime startup (`server.py`) so the
main application always starts immediately without automatic network model downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.model_registry import (
    ModelArtifactSpec,
    get_indicconformer_spec,
    get_kokoro_spec,
    get_kokoro_variant,
    get_model_cache_dir,
    get_stt_spec,
    get_vits_rasa_spec,
    get_whisper_model_size,
    inspect_all_models,
    verify_spec_cached,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_spec(spec: ModelArtifactSpec, cache_dir: Path, force: bool = False) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    target_dir = cache_dir / spec.rel_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    current = verify_spec_cached(spec, cache_dir)
    if current["cached"] and not force:
        print(f"[OK] {spec.model_id} already cached ({current['total_mb']} MB) at {target_dir}")
        return current

    print(f"[DOWNLOAD] {spec.model_id} <- {spec.repo_id} ({spec.license_name}) into {target_dir}")
    for rel_file in spec.required_files:
        dst = target_dir / rel_file
        if dst.is_file() and dst.stat().st_size >= spec.required_files[rel_file] and not force:
            print(f"  [skip] {rel_file} already present")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [fetch] {rel_file} ...")
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=rel_file,
            local_dir=str(target_dir),
            force_download=force,
        )

    verified = verify_spec_cached(spec, cache_dir)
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
            "sha256": _sha256_file(fp),
        }
    verified["files"] = checksums
    print(f"[VERIFIED] {spec.model_id}: {verified['total_mb']} MB ready")
    return verified


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify SvaraPrana offline voice models.")
    parser.add_argument("--cache-dir", default=None, help="Target cache directory (default: ./model_cache)")
    parser.add_argument(
        "--whisper-model",
        default=get_whisper_model_size(),
        choices=["small", "base"],
        help="Faster-Whisper size (default: small)",
    )
    parser.add_argument(
        "--kokoro-variant",
        default=get_kokoro_variant(),
        choices=["quantized", "fp32", "fp16"],
        help="Kokoro ONNX variant (default: quantized)",
    )
    parser.add_argument("--verify-only", action="store_true", help="Inspect cached models without downloading.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if cached files pass checks.")
    parser.add_argument("--skip-stt", action="store_true", help="Skip Faster-Whisper STT download.")
    parser.add_argument("--skip-tts", action="store_true", help="Skip VITS/Kokoro TTS download.")
    args = parser.parse_args(argv)

    os.environ["SVARAPRANA_WHISPER_MODEL"] = args.whisper_model
    os.environ["SVARAPRANA_KOKORO_VARIANT"] = args.kokoro_variant
    cache_dir = get_model_cache_dir(args.cache_dir)

    if args.verify_only:
        summary = inspect_all_models(cache_dir)
        print(json.dumps(summary, indent=2))
        all_ok = summary["stt"]["cached"] and summary["tts"]["all_languages_ready"]
        return 0 if all_ok else 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    specs: List[ModelArtifactSpec] = []
    if not args.skip_stt:
        specs.append(get_stt_spec(args.whisper_model))
        specs.append(get_indicconformer_spec("kn"))
        specs.append(get_indicconformer_spec("te"))
    if not args.skip_tts:
        specs.append(get_vits_rasa_spec())
        specs.append(get_kokoro_spec(args.kokoro_variant))

    manifest: Dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cache_dir": str(cache_dir),
        "whisper_model": args.whisper_model,
        "kokoro_variant": args.kokoro_variant,
        "models": {},
    }
    for spec in specs:
        manifest["models"][spec.model_id] = _download_spec(spec, cache_dir, force=args.force)

    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved verified model manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
