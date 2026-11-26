"""
SvaraPrana (स्वरप्राण) - Local Offline Multilingual STT Provider (Faster-Whisper)
Supports Kannada (kn), Tamil (ta), Telugu (te), Hindi (hi), and English (en)
without paid APIs or automatic network downloads at request time.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from dsp.acoustic_features import decode_audio_bytes, zero_audio_buffer
from voice.model_registry import get_model_cache_dir, get_stt_spec, verify_spec_cached
from voice.providers import BaseSTTProvider, SUPPORTED_VOICE_LANGUAGES, normalize_language_code

WHISPER_SAMPLE_RATE = 16000
MIN_SPEECH_DURATION_SEC = 0.12
MIN_RMS_ENERGY = 1e-4

_DLL_INIT_LOCK = threading.Lock()
_DLL_DIRS_REGISTERED: List[Any] = []


def _register_windows_cuda_dlls() -> None:
    """Adds PyTorch's bundled CUDA/cuDNN DLL directory on Windows when available."""
    if os.name != "nt":
        return
    with _DLL_INIT_LOCK:
        if _DLL_DIRS_REGISTERED:
            return
        candidates = [
            Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib",
            Path(sys.base_prefix) / "Lib" / "site-packages" / "torch" / "lib",
        ]
        for path in candidates:
            if path.is_dir():
                try:
                    handle = os.add_dll_directory(str(path))
                    _DLL_DIRS_REGISTERED.append(handle)
                except OSError:
                    pass


def _resample_to_16k(audio: np.ndarray, source_sr: int) -> np.ndarray:
    if len(audio) == 0 or source_sr == WHISPER_SAMPLE_RATE:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(source_sr, WHISPER_SAMPLE_RATE)
    up = WHISPER_SAMPLE_RATE // gcd
    down = source_sr // gcd
    resampled = signal.resample_poly(audio, up, down).astype(np.float32)
    return np.clip(resampled, -1.0, 1.0)


class LocalFasterWhisperSTT(BaseSTTProvider):
    """Thread-safe, lazily loaded Faster-Whisper Small/Base STT provider."""

    name = "faster_whisper"

    def __init__(self, cache_dir: Optional[str | Path] = None) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._model_lock = threading.Lock()
        self._infer_semaphore = threading.Semaphore(1)
        self._model: Any = None
        self._loaded_model_dir: Optional[str] = None
        self._active_device: str = "unloaded"
        self._active_compute_type: str = "unloaded"
        self._load_time_ms: Optional[float] = None
        self._last_error: Optional[str] = None

    def _effective_cache_dir(self) -> Path:
        return get_model_cache_dir(self._cache_dir)

    def get_status(self) -> Dict[str, Any]:
        spec = get_stt_spec()
        cache_info = verify_spec_cached(spec, self._effective_cache_dir())
        return {
            "provider": self.name,
            "model": spec.model_id,
            "license": spec.license_name,
            "ready": bool(cache_info["cached"]),
            "available": bool(cache_info["cached"]),
            "weights_downloaded": bool(cache_info["cached"]),
            "model_cached": bool(cache_info["cached"]),
            "model_loaded": self._model is not None,
            "device": self._active_device,
            "compute_type": self._active_compute_type,
            "load_time_ms": self._load_time_ms,
            "cache_dir": cache_info["path"],
            "missing_files": cache_info["missing_files"],
            "languages": list(SUPPORTED_VOICE_LANGUAGES),
            "last_error": self._last_error,
        }

    def _resolve_device_candidates(self) -> List[Tuple[str, str]]:
        req_dev = os.getenv("SVARAPRANA_STT_DEVICE", "auto").strip().lower()
        req_cmp = os.getenv("SVARAPRANA_STT_COMPUTE_TYPE", "auto").strip().lower()
        if req_dev == "cpu":
            return [("cpu", "int8" if req_cmp == "auto" else req_cmp)]

        if req_dev == "cuda":
            _register_windows_cuda_dlls()
            try:
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0:
                    cmp = "float16" if req_cmp == "auto" else req_cmp
                    return [("cuda", cmp), ("cpu", "int8")]
            except Exception:
                pass
            return [("cpu", "int8")]

        # Auto defaults to predictable CPU INT8 unless running on non-Windows with verified CUDA
        if os.name != "nt":
            try:
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0:
                    return [("cuda", "float16" if req_cmp == "auto" else req_cmp), ("cpu", "int8")]
            except Exception:
                pass
        return [("cpu", "int8" if req_cmp == "auto" else req_cmp)]

    def _get_or_load_model(self) -> Any:
        spec = get_stt_spec()
        cache_info = verify_spec_cached(spec, self._effective_cache_dir())
        if not cache_info["cached"]:
            raise FileNotFoundError(
                f"STT model '{spec.model_id}' not found in {cache_info['path']}. "
                "Run `python scripts/setup_models.py` first."
            )

        target_dir = cache_info["path"]
        with self._model_lock:
            if self._model is not None and self._loaded_model_dir == target_dir:
                return self._model

            from faster_whisper import WhisperModel

            t0 = time.perf_counter()
            last_exc: Optional[Exception] = None
            for device, compute_type in self._resolve_device_candidates():
                try:
                    kwargs: Dict[str, Any] = {
                        "device": device,
                        "compute_type": compute_type,
                        "local_files_only": True,
                    }
                    if device == "cpu":
                        kwargs["cpu_threads"] = min(4, max(1, os.cpu_count() or 2))
                        kwargs["num_workers"] = 1
                    model = WhisperModel(target_dir, **kwargs)
                    self._model = model
                    self._loaded_model_dir = target_dir
                    self._active_device = device
                    self._active_compute_type = compute_type
                    self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._last_error = None
                    return model
                except Exception as exc:
                    last_exc = exc
            self._last_error = str(last_exc) if last_exc else "Failed to initialize WhisperModel"
            raise RuntimeError(self._last_error)

    def unload(self) -> None:
        """Releases cached Whisper weights cleanly under memory pressure."""
        with self._model_lock:
            self._model = None
            self._loaded_model_dir = None
            self._active_device = "unloaded"
            self._active_compute_type = "unloaded"

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str = "kn",
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        spec = get_stt_spec()
        if not audio_bytes:
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "EMPTY_AUDIO",
                "error": "No audio bytes provided.",
            }

        req_lang = normalize_language_code(language) if language and language != "auto" else None
        decoded_buf: Optional[np.ndarray] = None
        audio_16k: Optional[np.ndarray] = None
        t_start = time.perf_counter()

        try:
            decoded_buf, decoded_sr = decode_audio_bytes(audio_bytes, sample_rate=sample_rate)
            if len(decoded_buf) == 0:
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "transcript": None,
                    "error_code": "EMPTY_AUDIO",
                    "error": "Decoded audio buffer is empty.",
                }

            duration_sec = len(decoded_buf) / float(decoded_sr)
            if duration_sec < MIN_SPEECH_DURATION_SEC:
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "transcript": "",
                    "duration_sec": round(duration_sec, 3),
                    "error_code": "AUDIO_TOO_SHORT",
                    "error": "Audio shorter than minimum speech duration.",
                }

            rms = float(np.sqrt(np.mean(np.square(decoded_buf))))
            if rms < MIN_RMS_ENERGY:
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "transcript": "",
                    "duration_sec": round(duration_sec, 3),
                    "error_code": "SILENCE_DETECTED",
                    "error": "Silence detected; no recognizable speech energy.",
                }

            audio_16k = _resample_to_16k(decoded_buf, decoded_sr)
            model = self._get_or_load_model()

            with self._infer_semaphore:
                try:
                    segments_iter, info = model.transcribe(
                        audio_16k,
                        language=req_lang,
                        task="transcribe",
                        beam_size=3,
                        best_of=2,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        repetition_penalty=1.15,
                        no_repeat_ngram_size=3,
                        compression_ratio_threshold=2.2,
                        vad_filter=True,
                        vad_parameters={
                            "min_silence_duration_ms": 400,
                            "speech_pad_ms": 200,
                        },
                    )
                    segments = list(segments_iter)
                except Exception as cuda_err:
                    # Handle missing runtime CUDA kernels cleanly once by falling back to CPU INT8
                    if self._active_device == "cuda":
                        self.unload()
                        prev_env = os.environ.get("SVARAPRANA_STT_DEVICE")
                        os.environ["SVARAPRANA_STT_DEVICE"] = "cpu"
                        try:
                            model = self._get_or_load_model()
                            segments_iter, info = model.transcribe(
                                audio_16k,
                                language=req_lang,
                                task="transcribe",
                                beam_size=3,
                                best_of=2,
                                temperature=0.0,
                                condition_on_previous_text=False,
                                repetition_penalty=1.15,
                                no_repeat_ngram_size=3,
                                compression_ratio_threshold=2.2,
                                vad_filter=True,
                            )
                            segments = list(segments_iter)
                        finally:
                            if prev_env is None:
                                os.environ.pop("SVARAPRANA_STT_DEVICE", None)
                            else:
                                os.environ["SVARAPRANA_STT_DEVICE"] = prev_env
                    else:
                        raise cuda_err

            kept_texts: List[str] = []
            confs: List[float] = []
            for seg in segments:
                txt = (getattr(seg, "text", "") or "").strip()
                if not txt:
                    continue
                no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                avg_lp = float(getattr(seg, "avg_logprob", -1.0) or -1.0)
                comp_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
                if no_speech >= 0.80 and avg_lp < -1.2:
                    continue
                if comp_ratio > 2.8 and avg_lp < -1.0:
                    continue
                kept_texts.append(txt)
                # Honest calibrated score from Faster-Whisper avg_logprob + no_speech_prob
                prob_score = math.exp(max(-4.0, min(0.0, avg_lp)))
                seg_conf = max(0.05, min(0.99, prob_score * (1.0 - 0.5 * no_speech)))
                confs.append(seg_conf)

            transcript = " ".join(kept_texts).strip()
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            detected_lang = getattr(info, "language", req_lang or "kn")
            lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

            if not transcript:
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "transcript": "",
                    "confidence": 0.0,
                    "detected_language": detected_lang,
                    "language_probability": round(lang_prob, 4),
                    "duration_sec": round(duration_sec, 3),
                    "inference_ms": elapsed_ms,
                    "device": self._active_device,
                    "error_code": "NO_SPEECH_RECOGNIZED",
                    "error": "No clear speech segments recognized after VAD filtering.",
                }

            mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
            return {
                "transcribed": True,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": transcript,
                "confidence": mean_conf,
                "detected_language": detected_lang,
                "language_probability": round(lang_prob, 4),
                "duration_sec": round(duration_sec, 3),
                "inference_ms": elapsed_ms,
                "device": self._active_device,
                "compute_type": self._active_compute_type,
                "error": None,
            }
        except FileNotFoundError as exc:
            self._last_error = str(exc)
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "STT_MODEL_NOT_CACHED",
                "error": str(exc),
            }
        except ValueError as exc:
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "INVALID_AUDIO",
                "error": str(exc),
            }
        except Exception as exc:
            self._last_error = str(exc)
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "STT_INFERENCE_FAILED",
                "error": str(exc),
            }
        finally:
            if decoded_buf is not None:
                zero_audio_buffer(decoded_buf)
            if audio_16k is not None and audio_16k is not decoded_buf:
                zero_audio_buffer(audio_16k)
