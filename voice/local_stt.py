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

from dsp.acoustic_features import (
    assess_audio_quality,
    decode_audio_bytes,
    prepare_audio_for_stt,
    zero_audio_buffer,
)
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


def _effective_stt_threads() -> int:
    """Chooses CPU thread count respecting both sched_affinity and Docker cgroups v2 quota."""
    env_val = os.getenv("SVARAPRANA_STT_THREADS", "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return min(8, int(env_val))
    avail = os.cpu_count() or 2
    try:
        if hasattr(os, "sched_getaffinity"):
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                avail = aff
    except Exception:
        pass
    try:
        cpu_max_path = Path("/sys/fs/cgroup/cpu.max")
        if cpu_max_path.is_file():
            parts = cpu_max_path.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max" and parts[1].isdigit() and int(parts[1]) > 0:
                cgroup_cpus = max(1, int(math.ceil(int(parts[0]) / float(int(parts[1])))))
                avail = min(avail, cgroup_cpus)
    except Exception:
        pass
    return min(4, max(1, avail))


def _slice_vad_segments_16k(audio_16k: np.ndarray, vad_segments: List[Dict[str, Any]]) -> np.ndarray:
    """Extracts pre-validated voiced windows (with brief 120ms internal breath gaps) for single-pass Whisper."""
    if not vad_segments or len(audio_16k) == 0:
        return audio_16k
    n_len = len(audio_16k)
    chunks: List[np.ndarray] = []
    gap = np.zeros(int(0.12 * WHISPER_SAMPLE_RATE), dtype=np.float32)
    prev_end = -1
    for seg in vad_segments:
        s_idx = max(0, int(seg.get("start_sample", 0)))
        e_idx = min(n_len, int(seg.get("end_sample", n_len)))
        if e_idx <= s_idx:
            continue
        if prev_end >= 0 and s_idx <= prev_end:
            chunks.append(audio_16k[prev_end:e_idx])
        else:
            if chunks:
                chunks.append(gap)
            chunks.append(audio_16k[s_idx:e_idx])
        prev_end = max(prev_end, e_idx)
    if not chunks:
        return audio_16k
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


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
            "multilingual": not spec.model_id.endswith(".en"),
            "task": "transcribe",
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
                        kwargs["cpu_threads"] = _effective_stt_threads()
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

    def prewarm(self) -> Dict[str, Any]:
        """Preloads locally cached Faster-Whisper weights into the singleton without downloading."""
        spec = get_stt_spec()
        cache_info = verify_spec_cached(spec, self._effective_cache_dir())
        if not cache_info["cached"]:
            return {"prewarmed": False, "reason": "weights_not_cached"}
        self._get_or_load_model()
        return {"prewarmed": True, "device": self._active_device, "load_time_ms": self._load_time_ms}

    def unload(self) -> None:
        """Releases cached Whisper weights cleanly under memory pressure."""
        with self._model_lock:
            self._model = None
            self._loaded_model_dir = None
            self._active_device = "unloaded"
            self._active_compute_type = "unloaded"

    def transcribe(
        self,
        audio_bytes: bytes = b"",
        *,
        language: str = "kn",
        sample_rate: int = 16000,
        audio_array: Optional[np.ndarray] = None,
        enable_gentle_denoising: bool = False,
        quality_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        spec = get_stt_spec()
        if not audio_bytes and (audio_array is None or len(audio_array) == 0):
            q_empty = assess_audio_quality(None, sample_rate, language=language)
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "EMPTY_AUDIO",
                "error": q_empty["retry_reason"],
                "audio_quality": q_empty,
            }

        req_lang = normalize_language_code(language) if language and language != "auto" else None
        decoded_buf: Optional[np.ndarray] = None
        audio_16k: Optional[np.ndarray] = None
        t_start = time.perf_counter()

        try:
            if audio_array is not None:
                decoded_buf = np.asarray(audio_array, dtype=np.float32).copy()
                decoded_sr = int(sample_rate)
            else:
                decoded_buf, decoded_sr = decode_audio_bytes(
                    audio_bytes,
                    sample_rate=sample_rate,
                    target_sr=WHISPER_SAMPLE_RATE,
                )

            quality = quality_report or assess_audio_quality(
                decoded_buf,
                decoded_sr,
                language=req_lang or language,
            )
            duration_sec = float(quality.get("duration_sec", 0.0))

            if quality.get("primary_issue") == "SILENCE":
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "transcript": "",
                    "duration_sec": duration_sec,
                    "error_code": "SILENCE_DETECTED",
                    "error": quality.get("retry_reason") or "Silence detected.",
                    "audio_quality": quality,
                }

            model = self._get_or_load_model()

            if not quality.get("acceptable_for_stt", False):
                primary = quality.get("primary_issue", "SILENCE")
                err_map = {
                    "SILENCE": "SILENCE_DETECTED",
                    "INSUFFICIENT_SPEECH_DURATION": "AUDIO_TOO_SHORT",
                    "EMPTY_AUDIO": "EMPTY_AUDIO",
                    "UNSUPPORTED_OR_CORRUPTED": "INVALID_AUDIO",
                    "TOO_LONG": "AUDIO_TOO_LONG",
                }
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "transcript": "",
                    "duration_sec": duration_sec,
                    "error_code": err_map.get(primary, primary),
                    "error": quality.get("retry_reason") or "Audio quality insufficient for speech recognition.",
                    "audio_quality": quality,
                }

            audio_16k, prep_info = prepare_audio_for_stt(
                decoded_buf,
                decoded_sr,
                quality_report=quality,
                enable_conservative_gain=True,
                enable_gentle_denoising=enable_gentle_denoising,
            )
            vad_thresh = float(quality.get("vad_threshold_used", 0.45))
            vad_params = {
                "threshold": vad_thresh,
                "neg_threshold": max(0.15, round(vad_thresh - 0.15, 2)),
                "min_speech_duration_ms": 120,
                "min_silence_duration_ms": 1400,
                "speech_pad_ms": 320,
                "max_speech_duration_s": 28.0,
            }

            # Phase 6.1 accuracy & stability: primary pass uses pure deterministic beam_size=5 at temperature=0.0
            # (zero repetition_penalty/no_repeat_ngram_size so multi-byte Indic UTF-8 BPE tokens stay intact,
            # duration-scaled max_new_tokens fits generous Indic speech rate without 448-step runaway stalls).
            max_tokens_for_clip = min(192, max(64, int(duration_sec * 30.0) + 32))
            transcribe_kwargs: Dict[str, Any] = {
                "language": req_lang,
                "task": "transcribe",
                "beam_size": 5,
                "best_of": 1,
                "temperature": 0.0,
                "condition_on_previous_text": False,
                "compression_ratio_threshold": 2.4,
                "max_new_tokens": max_tokens_for_clip,
                "vad_filter": True,
                "vad_parameters": vad_params,
            }

            with self._infer_semaphore:
                t_stt0 = time.perf_counter()
                try:
                    segments_iter, info = model.transcribe(audio_16k, **transcribe_kwargs)
                    segments = list(segments_iter)
                except Exception as cuda_err:
                    if self._active_device == "cuda":
                        self.unload()
                        prev_env = os.environ.get("SVARAPRANA_STT_DEVICE")
                        os.environ["SVARAPRANA_STT_DEVICE"] = "cpu"
                        try:
                            model = self._get_or_load_model()
                            segments_iter, info = model.transcribe(audio_16k, **transcribe_kwargs)
                            segments = list(segments_iter)
                        finally:
                            if prev_env is None:
                                os.environ.pop("SVARAPRANA_STT_DEVICE", None)
                            else:
                                os.environ["SVARAPRANA_STT_DEVICE"] = prev_env
                    else:
                        raise cuda_err

                def _filter_segments(segs: List[Any]) -> Tuple[List[str], List[float], bool]:
                    texts: List[str] = []
                    scores: List[float] = []
                    saw_loop = False
                    for seg in segs:
                        txt = (getattr(seg, "text", "") or "").strip()
                        if not txt:
                            continue
                        no_sp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                        avg_lp = float(getattr(seg, "avg_logprob", -1.0) or -1.0)
                        comp_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
                        alnum_chars = [ch for ch in txt if ch.isalnum()]
                        is_degenerate = (comp_ratio >= 2.6 and (len(set(txt.replace(" ", ""))) <= 8 or len(alnum_chars) < 3))
                        if is_degenerate or comp_ratio >= 3.0 or (comp_ratio > 2.8 and avg_lp < -1.0):
                            saw_loop = True
                            continue
                        if no_sp >= 0.80 and avg_lp < -1.2:
                            continue
                        texts.append(txt)
                        prob_score = math.exp(max(-4.0, min(0.0, avg_lp)))
                        scores.append(max(0.05, min(0.99, prob_score * (1.0 - 0.5 * no_sp))))
                    return texts, scores, saw_loop

                kept_texts, confs, saw_loop = _filter_segments(segments)

                # Edge recovery: if Silero VAD confirmed voiced speech yet internal VAD filtered or primary hit a token loop,
                # recover cleanly without stalling or hallucinating.
                if not kept_texts and float(quality.get("voiced_duration_sec", 0.0)) >= 0.20:
                    retry_kwargs = dict(transcribe_kwargs)
                    retry_kwargs["vad_filter"] = False
                    retry_kwargs.pop("vad_parameters", None)
                    if saw_loop or segments:
                        retry_kwargs["beam_size"] = 2
                        retry_kwargs["temperature"] = 0.25
                        retry_kwargs["repetition_penalty"] = 1.05
                        retry_kwargs["no_repeat_ngram_size"] = 6
                    segments_iter, info = model.transcribe(audio_16k, **retry_kwargs)
                    segments = list(segments_iter)
                    kept_texts, confs, _ = _filter_segments(segments)

                stt_ms = round((time.perf_counter() - t_stt0) * 1000.0, 2)

            transcript = " ".join(kept_texts).strip()
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            detected_lang = getattr(info, "language", req_lang or "kn")
            lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

            if not transcript:
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "multilingual": not spec.model_id.endswith(".en"),
                    "task": "transcribe",
                    "requested_language": req_lang or "auto",
                    "transcript": "",
                    "confidence": 0.0,
                    "confidence_source": "whisper_avg_logprob_no_speech_proxy",
                    "detected_language": detected_lang,
                    "language_probability": round(lang_prob, 4),
                    "duration_sec": duration_sec,
                    "inference_ms": elapsed_ms,
                    "stt_ms": stt_ms,
                    "device": self._active_device,
                    "error_code": "NO_SPEECH_RECOGNIZED",
                    "error": "No clear speech segments recognized after adaptive VAD filtering.",
                    "audio_quality": quality,
                    "preprocess_info": prep_info,
                }

            mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
            return {
                "transcribed": True,
                "provider": self.name,
                "model": spec.model_id,
                "multilingual": not spec.model_id.endswith(".en"),
                "task": "transcribe",
                "requested_language": req_lang or "auto",
                "transcript": transcript,
                "confidence": mean_conf,
                "confidence_source": "whisper_avg_logprob_no_speech_proxy",
                "detected_language": detected_lang,
                "language_probability": round(lang_prob, 4),
                "duration_sec": duration_sec,
                "inference_ms": elapsed_ms,
                "stt_ms": stt_ms,
                "latency_ms": stt_ms,
                "device": self._active_device,
                "compute_type": self._active_compute_type,
                "audio_quality": quality,
                "preprocess_info": prep_info,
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
            q_err = assess_audio_quality(None, sample_rate, language=req_lang or language, decode_error=str(exc))
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "AUDIO_TOO_LONG" if q_err["primary_issue"] == "TOO_LONG" else "INVALID_AUDIO",
                "error": str(exc),
                "audio_quality": q_err,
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
