"""
SvaraPrana (स्वरप्राण) - Offline Speech Model Setup & Verification CLI
Explicitly downloads and verifies Faster-Whisper, AI4Bharat IndicConformer ONNX,
AI4Bharat VITS Rasa 13 ONNX, and Kokoro-82M Quantized ONNX with pinned SHA-256 digests
into SVARAPRANA_MODEL_CACHE_DIR (default: ./model_cache).

Can also be triggered automatically and idempotently on first container boot
via voice/model_initializer.py (`SVARAPRANA_AUTO_INIT_MODELS=true`).
"""

from __future__ import annotations

import argparse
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
    download_and_verify_spec,
    get_approved_model_specs,
    get_kokoro_variant,
    get_model_cache_dir,
    get_whisper_model_size,
    inspect_all_models,
)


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
    parser.add_argument("--verify-only", action="store_true", help="Inspect cached models & verify pinned SHA-256 without downloading.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if cached files pass checks.")
    parser.add_argument("--skip-stt", action="store_true", help="Skip Faster-Whisper / IndicConformer STT download.")
    parser.add_argument("--skip-tts", action="store_true", help="Skip VITS / Kokoro TTS download.")
    args = parser.parse_args(argv)

    os.environ["SVARAPRANA_WHISPER_MODEL"] = args.whisper_model
    os.environ["SVARAPRANA_KOKORO_VARIANT"] = args.kokoro_variant
    cache_dir = get_model_cache_dir(args.cache_dir)

    if args.verify_only:
        summary = inspect_all_models(cache_dir, verify_checksums=True)
        print(json.dumps(summary, indent=2))
        all_ok = (
            summary["stt"]["cached"]
            and summary["stt"]["checksum_verified"]
            and summary["stt_regional"]["kn"]["cached"]
            and summary["stt_regional"]["kn"]["checksum_verified"]
            and summary["stt_regional"]["te"]["cached"]
            and summary["stt_regional"]["te"]["checksum_verified"]
            and summary["tts"]["all_languages_ready"]
            and summary["tts"]["vits_rasa_13"]["checksum_verified"]
            and summary["tts"]["kokoro_82m"]["checksum_verified"]
        )
        return 0 if all_ok else 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    specs = get_approved_model_specs(
        whisper_size=args.whisper_model,
        kokoro_variant=args.kokoro_variant,
        include_stt=not args.skip_stt,
        include_tts=not args.skip_tts,
    )

    manifest: Dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cache_dir": str(cache_dir),
        "whisper_model": args.whisper_model,
        "kokoro_variant": args.kokoro_variant,
        "models": {},
    }
    for spec in specs:
        manifest["models"][spec.model_id] = download_and_verify_spec(
            spec,
            cache_dir,
            force=args.force,
            retries=3,
        )

    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved verified model manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
