"""
SvaraPrana (स्वरप्राण) - Regional Offline IndicConformer ONNX STT Engine (Phase 6.2)
Specialized non-autoregressive CTC speech recognition for Kannada (kn) and Telugu (te)
using MIT-licensed INT8 ONNX exports of AI4Bharat IndicConformer Hybrid CTC-RNNT models.

Design guarantees:
- Pure NumPy + ONNX Runtime (zero PyTorch/NeMo/paid API dependency; CPU-only Docker safe)
- Exact NeMo 80-mel Slaney filterbank preprocessing matching official exports
- Native Kannada/Telugu script CTC decoding (never falls back to Devanagari or repetition loops)
- Immediate volatile audio buffer zeroing on exit
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dsp.acoustic_features import (
    assess_audio_quality,
    decode_audio_bytes,
    prepare_audio_for_stt,
    zero_audio_buffer,
)
from voice.model_registry import get_indicconformer_spec, get_model_cache_dir, verify_spec_cached
from voice.providers import normalize_language_code

WHISPER_SAMPLE_RATE = 16000
_N_FFT = 512
_WIN_LENGTH = 400
_HOP_LENGTH = 160
_PREEMPH = 0.97
_LOG_ZERO_GUARD = float(2**-24)
_DECODE_SPACE_PATTERN = re.compile(r"\A\s|\s\B|(\s)\b")


def _effective_ic_threads() -> int:
    """Selects CPU intra-op thread count respecting Docker cgroups v2 CPU quota."""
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


def _build_nemo80_mel_filterbank() -> np.ndarray:
    """Computes NeMo-exact 80-bin Slaney area-normalized mel filterbank [257, 80] in float32."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(hz: float) -> float:
        if hz >= min_log_hz:
            return min_log_mel + math.log(max(hz, 1e-12) / min_log_hz) / logstep
        return hz / f_sp

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return np.where(mel >= min_log_mel, min_log_hz * np.exp(logstep * (mel - min_log_mel)), f_sp * mel)

    m_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), 82, dtype=np.float64)
    f_pts = _mel_to_hz(m_pts)
    fft_freqs = np.linspace(0.0, 8000.0, _N_FFT // 2 + 1, dtype=np.float64)
    fb = np.zeros((_N_FFT // 2 + 1, 80), dtype=np.float32)
    for m in range(1, 81):
        fl, fc, fr = float(f_pts[m - 1]), float(f_pts[m]), float(f_pts[m + 1])
        up = (fft_freqs - fl) / max(fc - fl, 1e-12)
        dn = (fr - fft_freqs) / max(fr - fc, 1e-12)
        fb[:, m - 1] = (np.maximum(0.0, np.minimum(up, dn)) * (2.0 / max(fr - fl, 1e-12))).astype(np.float32)
    return fb


_NEMO80_FBANKS = _build_nemo80_mel_filterbank()
_NEMO80_WINDOW = np.pad(
    np.hanning(_WIN_LENGTH).astype(np.float32),
    ((_N_FFT - _WIN_LENGTH) // 2, (_N_FFT - _WIN_LENGTH) // 2),
)


def _extract_nemo80_features(audio_16k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Converts 1D float32 16 kHz waveform into normalized [1, 80, T] log-mel tensor."""
    wav = np.asarray(audio_16k, dtype=np.float32).reshape(1, -1)
    wav_len = np.array([wav.shape[1]], dtype=np.int64)
    if wav.shape[1] < _HOP_LENGTH * 2:
        pad_min = (_HOP_LENGTH * 2) - wav.shape[1]
        wav = np.pad(wav, ((0, 0), (0, pad_min)))
        wav_len = np.array([wav.shape[1]], dtype=np.int64)

    wav = wav - _PREEMPH * np.pad(wav, ((0, 0), (1, 0)))[:, :-1]
    padded = np.pad(wav, ((0, 0), (_N_FFT // 2, _N_FFT // 2)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, _N_FFT, axis=1)[:, ::_HOP_LENGTH]
    frames = frames * _NEMO80_WINDOW
    spectrum = np.abs(np.fft.rfft(frames, _N_FFT)).astype(np.float32) ** 2
    mel_spec = np.matmul(spectrum, _NEMO80_FBANKS)
    log_mel = np.log(mel_spec + _LOG_ZERO_GUARD)

    feat_lens = np.maximum(2, wav_len // _HOP_LENGTH)
    mask = np.arange(log_mel.shape[1])[None, :, None] < feat_lens[:, None, None]
    mean = np.divide(np.where(mask, log_mel, 0.0).sum(axis=1, keepdims=True), feat_lens[:, None, None], dtype=np.float32)
    var = np.divide(
        np.where(mask, (log_mel - mean) ** 2, 0.0).sum(axis=1, keepdims=True),
        np.maximum(1, feat_lens[:, None, None] - 1),
        dtype=np.float32,
    )
    feats = np.where(mask, (log_mel - mean) / (np.sqrt(var) + 1e-5), 0.0).astype(np.float32)
    return feats.transpose(0, 2, 1), feat_lens


def _slice_voiced_for_conformer(audio_16k: np.ndarray, vad_segments: List[Dict[str, Any]]) -> np.ndarray:
    """Trims outer dead silence cleanly while preserving internal breath gaps."""
    if not vad_segments or len(audio_16k) == 0:
        return audio_16k
    n_len = len(audio_16k)
    chunks: List[np.ndarray] = []
    gap = np.zeros(int(0.10 * WHISPER_SAMPLE_RATE), dtype=np.float32)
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


class LocalIndicConformerSTT:
    """Thread-safe offline IndicConformer INT8 ONNX recognizer for Kannada (kn) and Telugu (te)."""

    name = "indicconformer_onnx"
    supported_languages = ("kn", "te")

    def __init__(self, cache_dir: Optional[str | Path] = None) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._load_lock = threading.Lock()
        self._infer_semaphore = threading.Semaphore(1)
        self._engines: Dict[str, Tuple[Any, Dict[int, str], int, int, str]] = {}
        self._load_times_ms: Dict[str, float] = {}
        self._last_errors: Dict[str, str] = {}

    def _effective_cache_dir(self) -> Path:
        return get_model_cache_dir(self._cache_dir)

    def is_language_cached(self, language: str) -> bool:
        code = normalize_language_code(language, default="kn")
        if code not in self.supported_languages:
            return False
        spec = get_indicconformer_spec(code)
        return bool(verify_spec_cached(spec, self._effective_cache_dir())["cached"])

    def get_status(self) -> Dict[str, Any]:
        root = self._effective_cache_dir()
        langs_info: Dict[str, Any] = {}
        for code in self.supported_languages:
            spec = get_indicconformer_spec(code)
            v = verify_spec_cached(spec, root)
            loaded = code in self._engines and self._engines[code][4] == v["path"]
            langs_info[code] = {
                "model": spec.model_id,
                "repo_id": spec.repo_id,
                "license": spec.license_name,
                "cached": bool(v["cached"]),
                "loaded": loaded,
                "total_mb": v["total_mb"],
                "load_time_ms": self._load_times_ms.get(code),
                "last_error": self._last_errors.get(code),
            }
        return {
            "provider": self.name,
            "languages": langs_info,
            "ready_languages": [c for c, d in langs_info.items() if d["cached"]],
        }

    def _get_or_load(self, lang: str) -> Tuple[Any, Dict[int, str], int, int]:
        spec = get_indicconformer_spec(lang)
        info = verify_spec_cached(spec, self._effective_cache_dir())
        if not info["cached"]:
            raise FileNotFoundError(
                f"Regional ASR '{spec.model_id}' not cached in {info['path']}. Run `python scripts/setup_models.py`."
            )
        target_dir = info["path"]
        with self._load_lock:
            existing = self._engines.get(lang)
            if existing is not None and existing[4] == target_dir:
                return existing[:4]

            import onnxruntime as ort

            t0 = time.perf_counter()
            model_dir = Path(target_dir)
            cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            subsampling = int(cfg.get("subsampling_factor", 4))
            vocab: Dict[int, str] = {}
            with (model_dir / "vocab.txt").open("r", encoding="utf-8") as f:
                for row in f:
                    line = row.rstrip("\r\n")
                    if not line:
                        continue
                    tok, idx_str = line.rsplit(" ", 1)
                    vocab[int(idx_str)] = tok.replace("\u2581", " ")
            blank_idx = next((idx for idx, tok in vocab.items() if tok == "<blk>"), len(vocab) - 1)

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = _effective_ic_threads()
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_mem_pattern = False
            opts.enable_cpu_mem_arena = False

            sess = ort.InferenceSession(
                str(model_dir / "model.int8.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._engines[lang] = (sess, vocab, blank_idx, subsampling, target_dir)
            self._load_times_ms[lang] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._last_errors.pop(lang, None)
            return sess, vocab, blank_idx, subsampling

    def prewarm(self, languages: Tuple[str, ...] = ("kn", "te")) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for code in languages:
            if code not in self.supported_languages:
                continue
            if not self.is_language_cached(code):
                out[code] = {"prewarmed": False, "reason": "weights_not_cached"}
                continue
            try:
                self._get_or_load(code)
                out[code] = {"prewarmed": True, "load_time_ms": self._load_times_ms.get(code)}
            except Exception as exc:
                self._last_errors[code] = str(exc)
                out[code] = {"prewarmed": False, "error": str(exc)}
        return out

    def unload(self) -> None:
        with self._load_lock:
            self._engines.clear()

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
        req_lang = normalize_language_code(language, default="kn")
        spec = get_indicconformer_spec(req_lang)
        if req_lang not in self.supported_languages:
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "UNSUPPORTED_REGIONAL_LANGUAGE",
                "error": f"IndicConformer regional route only supports {self.supported_languages}",
            }

        if not audio_bytes and (audio_array is None or len(audio_array) == 0):
            q_empty = assess_audio_quality(None, sample_rate, language=req_lang)
            return {
                "transcribed": False,
                "provider": self.name,
                "model": spec.model_id,
                "transcript": None,
                "error_code": "EMPTY_AUDIO",
                "error": q_empty["retry_reason"],
                "audio_quality": q_empty,
            }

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

            quality = quality_report or assess_audio_quality(decoded_buf, decoded_sr, language=req_lang)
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

            sess, vocab, blank_idx, subsampling = self._get_or_load(req_lang)
            audio_16k, prep_info = prepare_audio_for_stt(
                decoded_buf,
                decoded_sr,
                quality_report=quality,
                enable_conservative_gain=True,
                enable_gentle_denoising=enable_gentle_denoising,
            )

            vad_segs = quality.get("vad_segments") or []
            infer_wav = _slice_voiced_for_conformer(audio_16k, vad_segs) if vad_segs else audio_16k

            with self._infer_semaphore:
                t_stt0 = time.perf_counter()
                feats, feat_lens = _extract_nemo80_features(infer_wav)
                (logprobs,) = sess.run(["logprobs"], {"audio_signal": feats, "length": feat_lens})
                out_len = int((int(feat_lens[0]) - 1) // subsampling + 1)
                out_len = min(out_len, logprobs.shape[1])

                lp_seq = logprobs[0, :out_len, :]
                tok_ids = lp_seq.argmax(axis=-1)
                non_blank = tok_ids != blank_idx
                # CTC collapse: keep transitions after blanks or different token IDs
                prev_diff = np.diff(tok_ids, prepend=blank_idx) != 0
                emit_mask = non_blank & prev_diff
                emitted_indices = np.flatnonzero(emit_mask)

                # Sum logprobs across contiguous repeated token emissions per NeMo/onnx_asr CTC scoring
                nonblank_lp = np.where(non_blank, np.take_along_axis(lp_seq, tok_ids[:, None], axis=-1).squeeze(-1), 0.0)
                if len(emitted_indices) > 0:
                    token_lps = np.add.reduceat(nonblank_lp, emitted_indices)
                    tokens = [vocab.get(int(tok_ids[i]), "") for i in emitted_indices if int(tok_ids[i]) in vocab]
                    raw_text = "".join(tokens)
                    transcript = re.sub(_DECODE_SPACE_PATTERN, lambda m: " " if m.group(1) else "", raw_text).strip()
                    mean_lp = float(np.mean(token_lps))
                    conf = round(max(0.05, min(0.99, math.exp(max(-6.0, min(0.0, mean_lp))))), 4)
                else:
                    transcript = ""
                    conf = 0.0
                stt_ms = round((time.perf_counter() - t_stt0) * 1000.0, 2)

            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            if not transcript:
                return {
                    "transcribed": False,
                    "provider": self.name,
                    "model": spec.model_id,
                    "multilingual": True,
                    "task": "transcribe",
                    "architecture": "ctc-asr",
                    "requested_language": req_lang,
                    "transcript": "",
                    "confidence": 0.0,
                    "confidence_source": "indicconformer_ctc_logprob",
                    "detected_language": req_lang,
                    "language_probability": 0.0,
                    "duration_sec": duration_sec,
                    "inference_ms": elapsed_ms,
                    "stt_ms": stt_ms,
                    "latency_ms": stt_ms,
                    "device": "cpu",
                    "compute_type": "int8",
                    "cross_script_fallback": False,
                    "error_code": "NO_SPEECH_RECOGNIZED",
                    "error": "No clear speech recognized in audio.",
                    "audio_quality": quality,
                    "preprocess_info": prep_info,
                }

            return {
                "transcribed": True,
                "provider": self.name,
                "model": spec.model_id,
                "multilingual": True,
                "task": "transcribe",
                "architecture": "ctc-asr",
                "requested_language": req_lang,
                "transcript": transcript,
                "confidence": conf,
                "confidence_source": "indicconformer_ctc_logprob",
                "detected_language": req_lang,
                "language_probability": 1.0,
                "duration_sec": duration_sec,
                "inference_ms": elapsed_ms,
                "stt_ms": stt_ms,
                "latency_ms": stt_ms,
                "device": "cpu",
                "compute_type": "int8",
                "audio_quality": quality,
                "preprocess_info": prep_info,
                "cross_script_fallback": False,
                "error": None,
            }
        except Exception as exc:
            self._last_errors[req_lang] = str(exc)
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
