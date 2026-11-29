"""
SvaraPrana (स्वरप्राण) - Local Offline Multilingual TTS Engine (Phase 3 Enhanced)
Synthesizes calm, consistent, elderly-friendly speech strictly in:
- Kannada (kn-IN), Tamil (ta-IN), Telugu (te-IN) via AI4Bharat VITS Rasa 13 ONNX (CC-BY-4.0, CONV style)
- Hindi (hi-IN), English (en-IN) via Kokoro-82M Quantized ONNX + stress-aware zero-GPL G2P (Apache-2.0)

Phase 3 enhancements:
- Conversational VITS style (emotion_id=4 CONN/CONV) and warm Kokoro speaker selection (af_bella, hf_beta)
- Language-specific calibrated speaking rates and cohesive breath phrasing (avoiding mid-turn chop)
- Speech-gated consistent RMS loudness normalization (-18.5 dBFS), gentle 75Hz HPF, silence trimming,
  soft-knee peak limiting (zero clipping), smooth fades, and single-waveform WAV/MP3 dual encoding.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import threading
import time
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from voice.model_registry import (
    get_kokoro_spec,
    get_model_cache_dir,
    get_vits_rasa_spec,
    inspect_all_models,
    verify_spec_cached,
)
from voice.providers import BaseTTSProvider, PHASE_2_TTS_CANDIDATES, normalize_language_code
from voice.text_frontend import (
    english_to_kokoro_ipa,
    hindi_to_kokoro_ipa,
    normalize_medication_text,
    split_tts_sentences,
)

TTS_SAMPLE_RATE = 24000
MAX_TTS_CHARS = 900
MAX_GENERIC_CACHE_ITEMS = 64
TARGET_SPEECH_RMS_DBFS = -18.5

_UNAVAILABLE_NOTICES: Dict[str, str] = {
    "kn": "ಸ್ಥಳೀಯ ಕನ್ನಡ ಧ್ವನಿ ಮಾದರಿ ಕ್ಯಾಶ್ ಆಗಿಲ್ಲ. ದಯವಿಟ್ಟು setup_models ಚಲಾಯಿಸಿ ಅಥವಾ ಸಾಧನದ ಕನ್ನಡ ಧ್ವನಿ ಬಳಸಿ.",
    "ta": "உள்ளூர் தமிழ் குரல் மாதிரி சேமிக்கப்படவில்லை. setup_models இயக்கவும் அல்லது தமிழ் குரலைப் பயன்படுத்தவும்.",
    "te": "స్థానిక తెలుగు వాయిస్ మోడల్ క్యాష్ కాలేదు. దಯచేసి setup_models రన్ చేయండి లేదా తెలుగు వాయిస్ ఉపయోగండి.",
    "hi": "स्थानीय हिंदी वॉइस मॉडल कैश नहीं है। कृपया setup_models चलाएं या डिवाइस की हिंदी आवाज़ का उपयोग करें।",
    "en": "Local offline TTS model weights are not cached yet. Run `python scripts/setup_models.py` or use device voice.",
}

# Audited speaker & style selection per language
# emotion_id=4 corresponds to AI4Bharat Rasa VITS "CONV" conversational style (warmer than ALEXA=0)
_VITS_VOICE_MAP: Dict[str, Dict[str, Any]] = {
    "kn": {"speaker_id": 8, "speaker_label": "KAN_F (sid=8, CONV)", "emotion_id": 4, "base_length_scale": 1.04},
    "ta": {"speaker_id": 18, "speaker_label": "TAM_F (sid=18, CONV)", "emotion_id": 4, "base_length_scale": 1.04},
    "te": {"speaker_id": 19, "speaker_label": "TEL_F (sid=19, CONV)", "emotion_id": 4, "base_length_scale": 1.05},
}

# af_bella (Grade A- warm female voice) & hf_beta (clear conversational Hindi female voice)
_KOKORO_VOICE_MAP: Dict[str, Dict[str, Any]] = {
    "hi": {"voice": "hf_beta", "label": "hf_beta", "base_speed": 0.96},
    "en": {"voice": "af_bella", "label": "af_bella", "base_speed": 0.95},
}

_HPF_SOS = signal.butter(2, 75.0, btype="highpass", fs=TTS_SAMPLE_RATE, output="sos")


def _effective_ort_threads() -> int:
    """Returns ONNX Runtime CPU thread count respecting sched_affinity and Docker cgroups v2 quota."""
    env_val = os.getenv("SVARAPRANA_ORT_THREADS", "").strip()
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


def _build_ort_session_options(ort: Any) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _effective_ort_threads()
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Keep variable-length TTS allocations bounded under strict container memory limits
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    return opts


class OfflineTTSError(Exception):
    """Structured TTS failure preserving native-fallback & zero-English-fallback guarantees."""

    def __init__(
        self,
        *,
        error_code: str,
        message: str,
        language: str,
        http_status: int = 503,
        allow_native_fallback: bool = True,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.language = normalize_language_code(language)
        self.http_status = http_status
        self.allow_native_fallback = allow_native_fallback

    def to_payload(self) -> Dict[str, Any]:
        info = PHASE_2_TTS_CANDIDATES.get(self.language, PHASE_2_TTS_CANDIDATES["en"])
        return {
            "ok": False,
            "provider": "local_offline_tts",
            "error_code": self.error_code,
            "message": self.message,
            "language": self.language,
            "language_code": info["bcp47"],
            "allow_native_fallback": self.allow_native_fallback,
            "silent_english_fallback": False,
            "localized_notice": _UNAVAILABLE_NOTICES.get(self.language, _UNAVAILABLE_NOTICES["en"]),
        }


def _encode_pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    pcm16 = (np.clip(samples, -0.999, 0.999) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _encode_pcm_to_mp3_or_wav(
    samples: np.ndarray,
    requested_codec: str = "mp3",
    sample_rate: int = TTS_SAMPLE_RATE,
) -> Tuple[bytes, str, str]:
    """Encodes float32 mono waveform into MP3 via bundled PyAV/libmp3lame or lossless WAV."""
    pref = (requested_codec or "mp3").strip().lower()
    if pref == "wav":
        return _encode_pcm_to_wav_bytes(samples, sample_rate), "wav", "audio/wav"

    try:
        import av

        pcm16 = (np.clip(samples, -0.999, 0.999) * 32767.0).astype(np.int16).reshape(1, -1)
        buf = io.BytesIO()
        with av.open(buf, mode="w", format="mp3") as container:
            stream = container.add_stream("libmp3lame", rate=sample_rate)
            stream.layout = "mono"
            stream.bit_rate = 96000
            frame = av.AudioFrame.from_ndarray(pcm16, format="s16", layout="mono")
            frame.sample_rate = sample_rate
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)
        mp3_bytes = buf.getvalue()
        if len(mp3_bytes) >= 128:
            return mp3_bytes, "mp3", "audio/mpeg"
    except Exception:
        pass

    return _encode_pcm_to_wav_bytes(samples, sample_rate), "wav", "audio/wav"


def postprocess_waveform(
    samples: np.ndarray,
    sample_rate: int = TTS_SAMPLE_RATE,
    target_dbfs: float = TARGET_SPEECH_RMS_DBFS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Lightweight, transparent speech postprocessing:
    1) NaN/DC removal and gentle 75 Hz sub-bass high-pass filter
    2) Leading/trailing excessive silence trimming (keeping natural 35ms lead, 70ms tail cushion)
    3) Speech-gated conservative constant-gain RMS loudness normalization (~-18.5 dBFS)
    4) Smooth soft-knee peak limiting strictly above 0.78 (ceiling 0.89, zero clipping)
    5) Gentle raised-cosine boundary fades (18ms in / 35ms out)
    """
    t0 = time.perf_counter()
    if len(samples) == 0:
        return samples.astype(np.float32), {"postprocess_ms": 0.0, "clipped_samples": 0}

    raw = np.nan_to_num(samples.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raw = raw - float(np.mean(raw))
    raw_rms = float(np.sqrt(np.mean(np.square(raw))))
    raw_dbfs = round(20.0 * float(np.log10(max(raw_rms, 1e-6))), 2)
    raw_peak = round(float(np.max(np.abs(raw))), 4)

    # Gentle sub-bass cleanup preserving voice warmth above 75 Hz
    wav = signal.sosfiltfilt(_HPF_SOS, raw).astype(np.float32) if len(raw) > 64 else raw.copy()

    # Trim dead silence only at outer boundaries (internal speech pauses untouched)
    env_thresh = max(0.004, float(np.max(np.abs(wav))) * 0.012)
    active_idx = np.where(np.abs(wav) >= env_thresh)[0]
    lead_keep = int(0.035 * sample_rate)
    trail_keep = int(0.070 * sample_rate)
    trimmed_lead_ms = 0.0
    trimmed_trail_ms = 0.0
    if len(active_idx) > 0:
        start_i = max(0, int(active_idx[0]) - lead_keep)
        end_i = min(len(wav), int(active_idx[-1]) + 1 + trail_keep)
        trimmed_lead_ms = round((start_i / float(sample_rate)) * 1000.0, 1)
        trimmed_trail_ms = round(((len(wav) - end_i) / float(sample_rate)) * 1000.0, 1)
        wav = wav[start_i:end_i]

    # Measure active speech RMS (ignoring silent pauses so gentle pauses do not skew loudness)
    speech_frames = wav[np.abs(wav) >= 0.012]
    active_rms = float(np.sqrt(np.mean(np.square(speech_frames)))) if len(speech_frames) >= 100 else float(np.sqrt(np.mean(np.square(wav))))
    target_linear = 10.0 ** (target_dbfs / 20.0)
    if active_rms > 1e-5:
        gain = min(3.8, max(0.45, target_linear / active_rms))
        wav = wav * np.float32(gain)

    # Soft-knee limiter above 0.78 -> ceiling 0.89 (zero digital clipping, preserves natural dynamics)
    knee = 0.78
    ceiling = 0.89
    over = np.abs(wav) > knee
    if np.any(over):
        headroom = ceiling - knee
        mag = np.abs(wav[over])
        limited = knee + headroom * np.tanh((mag - knee) / headroom)
        wav[over] = np.sign(wav[over]) * limited

    # Smooth boundary fades to prevent onset/offset clicks
    fade_in = min(int(0.018 * sample_rate), len(wav) // 10)
    fade_out = min(int(0.035 * sample_rate), len(wav) // 8)
    if fade_in > 4:
        t_in = np.linspace(0.0, np.pi * 0.5, fade_in, dtype=np.float32)
        wav[:fade_in] *= np.sin(t_in) ** 2
    if fade_out > 4:
        t_out = np.linspace(0.0, np.pi * 0.5, fade_out, dtype=np.float32)
        wav[-fade_out:] *= np.cos(t_out) ** 2

    wav = np.clip(wav, -0.95, 0.95).astype(np.float32)
    final_rms = float(np.sqrt(np.mean(np.square(wav)))) if len(wav) else 0.0
    final_dbfs = round(20.0 * float(np.log10(max(final_rms, 1e-6))), 2)
    final_peak = round(float(np.max(np.abs(wav))), 4) if len(wav) else 0.0
    clipped = int(np.sum(np.abs(wav) >= 0.999))

    return wav, {
        "before_dbfs": raw_dbfs,
        "after_dbfs": final_dbfs,
        "before_peak": raw_peak,
        "after_peak": final_peak,
        "clipped_samples": clipped,
        "trimmed_lead_ms": trimmed_lead_ms,
        "trimmed_trail_ms": trimmed_trail_ms,
        "postprocess_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _smooth_join_chunks(chunks: List[np.ndarray], sample_rate: int = TTS_SAMPLE_RATE, pause_sec: float = 0.20) -> np.ndarray:
    """Joins multi-sentence audio chunks with tiny edge tapers and natural breath pause."""
    if len(chunks) == 1:
        return chunks[0]
    pause = np.zeros(int(pause_sec * sample_rate), dtype=np.float32)
    fade = min(int(0.015 * sample_rate), 360)
    joined: List[np.ndarray] = []
    for idx, ch in enumerate(chunks):
        c = ch.copy()
        if len(c) > fade * 3:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            c[:fade] *= ramp
            c[-fade:] *= ramp[::-1]
        joined.append(c)
        if idx + 1 < len(chunks):
            joined.append(pause)
    return np.concatenate(joined)


class LocalOfflineTTS(BaseTTSProvider):
    """Thread-safe lazily loaded offline TTS router for kn/ta/te (VITS Rasa 13) + hi/en (Kokoro-82M)."""

    name = "local_offline_tts"

    def __init__(self, cache_dir: Optional[str | Path] = None) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._load_lock = threading.Lock()
        self._infer_semaphore = threading.Semaphore(1)

        self._vits_sess: Any = None
        self._vits_tokens: Optional[Dict[str, int]] = None
        self._vits_load_ms: Optional[float] = None

        self._kokoro_sess: Any = None
        self._kokoro_vocab: Optional[Dict[str, int]] = None
        self._kokoro_voices: Dict[str, np.ndarray] = {}
        self._kokoro_load_ms: Optional[float] = None

        self._generic_cache: "OrderedDict[Tuple[str, str, float, str], Tuple[bytes, str, str, str, str, float, Dict[str, Any]]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0

    def _effective_cache_dir(self) -> Path:
        return get_model_cache_dir(self._cache_dir)

    def _maybe_evict_other_engine(self, keep: str) -> None:
        max_engines = os.getenv("SVARAPRANA_MAX_LOADED_TTS", "2").strip()
        if max_engines != "1":
            return
        if keep == "vits" and self._kokoro_sess is not None:
            self._kokoro_sess = None
            self._kokoro_voices.clear()
        elif keep == "kokoro" and self._vits_sess is not None:
            self._vits_sess = None

    def unload(self) -> None:
        with self._load_lock:
            self._vits_sess = None
            self._vits_tokens = None
            self._kokoro_sess = None
            self._kokoro_vocab = None
            self._kokoro_voices.clear()

    def get_status(self) -> Dict[str, Any]:
        inv = inspect_all_models(self._effective_cache_dir())
        vits_ok = bool(inv["tts"]["vits_rasa_13"]["cached"])
        kokoro_ok = bool(inv["tts"]["kokoro_82m"]["cached"])
        return {
            "provider": self.name,
            "mode": "local_offline",
            "ready": bool(inv["tts"]["all_languages_ready"]),
            "partial_ready": bool(vits_ok or kokoro_ok),
            "sarvam_enabled": False,
            "sarvam_configured": False,
            "edge_tts_excluded": True,
            "paid_apis_enabled": False,
            "weights_downloaded": bool(vits_ok or kokoro_ok),
            "model_cache_dir": inv["cache_dir"],
            "model": "AI4Bharat VITS Rasa 13 + Kokoro-82M",
            "speakers": {
                "kn": _VITS_VOICE_MAP["kn"]["speaker_label"],
                "ta": _VITS_VOICE_MAP["ta"]["speaker_label"],
                "te": _VITS_VOICE_MAP["te"]["speaker_label"],
                "hi": _KOKORO_VOICE_MAP["hi"]["label"],
                "en": _KOKORO_VOICE_MAP["en"]["label"],
            },
            "engines": {
                "vits_rasa_13": {
                    **inv["tts"]["vits_rasa_13"],
                    "loaded": self._vits_sess is not None,
                    "load_time_ms": self._vits_load_ms,
                },
                "kokoro_82m": {
                    **inv["tts"]["kokoro_82m"],
                    "loaded": self._kokoro_sess is not None,
                    "load_time_ms": self._kokoro_load_ms,
                },
            },
            "languages_ready": inv["tts"]["languages_ready"],
            "supported_languages": PHASE_2_TTS_CANDIDATES,
            "privacy_policy": {
                "personalized_audio_persisted": False,
                "consent_required_for_patient_speech": True,
                "silent_english_fallback_disabled": True,
            },
            "generic_cache": {
                "items": len(self._generic_cache),
                "max_items": MAX_GENERIC_CACHE_ITEMS,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "personalized_entries": 0,
            },
        }

    def prewarm(self, languages: Tuple[str, ...] = ("kn", "en")) -> Dict[str, Any]:
        """Preloads locally cached VITS/Kokoro ONNX sessions cleanly without downloading."""
        warmed: Dict[str, Any] = {}
        for lang in languages:
            code = normalize_language_code(lang)
            try:
                if code in _VITS_VOICE_MAP:
                    self._get_vits_engine(code)
                    warmed[code] = {"ready": True, "load_time_ms": self._vits_load_ms}
                else:
                    self._get_kokoro_engine(code)
                    warmed[code] = {"ready": True, "load_time_ms": self._kokoro_load_ms}
            except OfflineTTSError as exc:
                warmed[code] = {"ready": False, "error": exc.error_code}
        # Eagerly warm PyAV / libmp3lame encoder so first TTS request doesn't pay import/codec init overhead
        try:
            _encode_pcm_to_mp3_or_wav(np.zeros(240, dtype=np.float32), "mp3", TTS_SAMPLE_RATE)
        except Exception:
            pass
        return warmed

    def _get_vits_engine(self, language: str) -> Tuple[Any, Dict[str, int]]:
        spec = get_vits_rasa_spec()
        info = verify_spec_cached(spec, self._effective_cache_dir())
        if not info["cached"]:
            raise OfflineTTSError(
                error_code="OFFLINE_TTS_MODEL_NOT_CACHED",
                message=_UNAVAILABLE_NOTICES.get(language, _UNAVAILABLE_NOTICES["en"]),
                language=language,
                http_status=503,
                allow_native_fallback=True,
            )

        with self._load_lock:
            self._maybe_evict_other_engine(keep="vits")
            if self._vits_sess is not None and self._vits_tokens is not None:
                return self._vits_sess, self._vits_tokens

            import onnxruntime as ort

            t0 = time.perf_counter()
            model_dir = Path(info["path"])
            opts = _build_ort_session_options(ort)
            sess = ort.InferenceSession(
                str(model_dir / "model.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            tok_map: Dict[str, int] = {}
            with (model_dir / "tokens.txt").open("r", encoding="utf-8") as f:
                for line in f:
                    row = line.rstrip("\r\n")
                    if not row:
                        continue
                    ch, tid = row.rsplit(" ", 1)
                    tok_map[ch] = int(tid)
            self._vits_sess = sess
            self._vits_tokens = tok_map
            self._vits_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return sess, tok_map

    def _get_kokoro_engine(self, language: str) -> Tuple[Any, Dict[str, int], np.ndarray]:
        spec = get_kokoro_spec()
        info = verify_spec_cached(spec, self._effective_cache_dir())
        if not info["cached"]:
            raise OfflineTTSError(
                error_code="OFFLINE_TTS_MODEL_NOT_CACHED",
                message=_UNAVAILABLE_NOTICES.get(language, _UNAVAILABLE_NOTICES["en"]),
                language=language,
                http_status=503,
                allow_native_fallback=True,
            )

        voice_cfg = _KOKORO_VOICE_MAP[language]
        voice_key = voice_cfg["voice"]
        with self._load_lock:
            self._maybe_evict_other_engine(keep="kokoro")
            model_dir = Path(info["path"])
            if self._kokoro_sess is None or self._kokoro_vocab is None:
                import onnxruntime as ort

                t0 = time.perf_counter()
                onnx_rel = next(k for k in spec.required_files if k.endswith(".onnx"))
                opts = _build_ort_session_options(ort)
                self._kokoro_sess = ort.InferenceSession(
                    str(model_dir / onnx_rel),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
                self._kokoro_vocab = tok_json["model"]["vocab"]
                self._kokoro_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if voice_key not in self._kokoro_voices:
                v_arr = np.fromfile(str(model_dir / f"voices/{voice_key}.bin"), dtype=np.float32)
                self._kokoro_voices[voice_key] = v_arr.reshape(-1, 256)

            return self._kokoro_sess, self._kokoro_vocab, self._kokoro_voices[voice_key]

    def _synth_vits_waveform(self, text: str, lang: str, pace: float) -> Tuple[np.ndarray, str, str]:
        sess, tok_map = self._get_vits_engine(lang)
        cfg = _VITS_VOICE_MAP[lang]
        sid = int(cfg["speaker_id"])
        emo = int(cfg["emotion_id"])
        base_ls = float(cfg["base_length_scale"])
        # Relative speed adjustment centered around elder default 0.92
        length_scale = float(np.clip(base_ls * (0.92 / max(0.75, min(1.15, pace))), 0.85, 1.30))

        norm = normalize_medication_text(text, lang)
        chunks = split_tts_sentences(norm, max_chars=230)
        pieces: List[np.ndarray] = []

        for chunk in chunks:
            # Convert internal sentence punctuation into natural comma breath pauses within one cohesive VITS contour,
            # while stripping trailing sentence-ending punctuation that triggers VITS end noise.
            clean_chunk = chunk.rstrip(".!?। ").strip()
            clean_chunk = re.sub(r"[.!?।]\s*", ", ", clean_chunk)
            clean_chunk = re.sub(r",\s*,+", ", ", clean_chunk).strip(", ")
            if not clean_chunk:
                continue
            ids: List[int] = []
            for ch in clean_chunk:
                if ch in tok_map:
                    ids.append(0)
                    ids.append(tok_map[ch])
            if not ids:
                continue
            ids.append(0)
            y = sess.run(
                None,
                {
                    "x": np.array([ids], dtype=np.int64),
                    "x_length": np.array([len(ids)], dtype=np.int64),
                    "noise_scale": np.array(0.55, dtype=np.float32),
                    "length_scale": np.array(length_scale, dtype=np.float32),
                    "noise_scale_w": np.array(0.62, dtype=np.float32),
                    "sid": np.array([sid], dtype=np.int64),
                    "emotion_id": np.array([emo], dtype=np.int64),
                },
            )[0]
            pieces.append(y.squeeze().astype(np.float32))

        if not pieces:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_PHONEME_TOKENS",
                message=f"No synthesizable characters mapped for language '{lang}'.",
                language=lang,
                http_status=422,
                allow_native_fallback=True,
            )
        return _smooth_join_chunks(pieces, TTS_SAMPLE_RATE, pause_sec=0.22), "ai4bharat/vits_rasa_13", cfg["speaker_label"]

    def _synth_kokoro_waveform(self, text: str, lang: str, pace: float) -> Tuple[np.ndarray, str, str]:
        sess, vocab, voice_table = self._get_kokoro_engine(lang)
        cfg = _KOKORO_VOICE_MAP[lang]
        base_speed = float(cfg["base_speed"])
        speed = float(np.clip(base_speed * (max(0.75, min(1.15, pace)) / 0.92), 0.78, 1.15))

        norm = normalize_medication_text(text, lang)
        chunks = split_tts_sentences(norm, max_chars=240)
        pieces: List[np.ndarray] = []

        for chunk in chunks:
            ipa = hindi_to_kokoro_ipa(chunk, vocab) if lang == "hi" else english_to_kokoro_ipa(chunk, vocab)
            token_ids = [vocab[ch] for ch in ipa if ch in vocab][:508]
            if not token_ids:
                continue
            input_ids = np.array([[0, *token_ids, 0]], dtype=np.int64)
            ref_idx = min(len(token_ids), len(voice_table) - 1)
            style_vec = voice_table[ref_idx].reshape(1, 256).astype(np.float32)
            y = sess.run(
                None,
                {
                    "input_ids": input_ids,
                    "style": style_vec,
                    "speed": np.array([speed], dtype=np.float32),
                },
            )[0]
            pieces.append(y.squeeze().astype(np.float32))

        if not pieces:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_PHONEME_TOKENS",
                message=f"No synthesizable phonemes mapped for language '{lang}'.",
                language=lang,
                http_status=422,
                allow_native_fallback=True,
            )
        return _smooth_join_chunks(pieces, TTS_SAMPLE_RATE, pause_sec=0.22), "hexgrad/Kokoro-82M", cfg["label"]

    def synthesize_waveform(
        self,
        *,
        text: str,
        language: str,
        pace: float = 0.92,
    ) -> Dict[str, Any]:
        """Synthesizes ONE postprocessed float32 mono waveform once without redundant multi-codec encoding."""
        lang = normalize_language_code(language)
        clean_text = (text or "").strip()
        if not clean_text:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_TEXT",
                message="TTS text cannot be empty.",
                language=lang,
                http_status=400,
                allow_native_fallback=False,
            )
        if len(clean_text) > MAX_TTS_CHARS:
            clean_text = clean_text[:MAX_TTS_CHARS].rsplit(" ", 1)[0]

        rounded_pace = round(float(max(0.75, min(1.15, pace))), 2)
        t0 = time.perf_counter()
        with self._infer_semaphore:
            if lang in _VITS_VOICE_MAP:
                raw_wav, model_name, speaker_label = self._synth_vits_waveform(clean_text, lang, rounded_pace)
            else:
                raw_wav, model_name, speaker_label = self._synth_kokoro_waveform(clean_text, lang, rounded_pace)

        wav, audio_metrics = postprocess_waveform(raw_wav, TTS_SAMPLE_RATE)
        dur_sec = round(len(wav) / float(TTS_SAMPLE_RATE), 3)
        if len(wav) < 120 or float(np.sqrt(np.mean(np.square(wav)))) < 1e-4:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_WAVEFORM",
                message=f"Offline synthesizer produced silent waveform for '{lang}'.",
                language=lang,
                http_status=500,
                allow_native_fallback=True,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "language": lang,
            "model": model_name,
            "speaker": speaker_label,
            "pace": rounded_pace,
            "duration_sec": dur_sec,
            "inference_ms": elapsed_ms,
            "audio_metrics": audio_metrics,
            "wav": wav,
        }

    def synthesize_waveform_dual(
        self,
        *,
        text: str,
        language: str,
        pace: float = 0.92,
    ) -> Dict[str, Any]:
        """Synthesizes ONE postprocessed waveform and exports both WAV and MP3 from identical audio."""
        synth = self.synthesize_waveform(text=text, language=language, pace=pace)
        wav = synth.pop("wav")
        t_enc = time.perf_counter()
        wav_bytes = _encode_pcm_to_wav_bytes(wav, TTS_SAMPLE_RATE)
        mp3_bytes, mp3_codec, mp3_mime = _encode_pcm_to_mp3_or_wav(wav, "mp3", TTS_SAMPLE_RATE)
        synth["inference_ms"] = round(float(synth["inference_ms"]) + (time.perf_counter() - t_enc) * 1000.0, 2)
        return {
            **synth,
            "wav_bytes": wav_bytes,
            "mp3_bytes": mp3_bytes,
            "mp3_codec": mp3_codec,
            "mp3_mime": mp3_mime,
        }

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        pace: float = 0.92,
        codec: str = "mp3",
        is_personalized: bool = True,
    ) -> Dict[str, Any]:
        lang = normalize_language_code(language)
        clean_text = (text or "").strip()
        if not clean_text:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_TEXT",
                message="TTS text cannot be empty.",
                language=lang,
                http_status=400,
                allow_native_fallback=False,
            )

        rounded_pace = round(float(max(0.75, min(1.15, pace))), 2)
        pref_codec = "wav" if str(codec).strip().lower() == "wav" else "mp3"
        # Privacy safety: never cache personalized patient prompts or long dynamic messages
        cacheable_generic = (is_personalized is False) and len(clean_text) <= 220
        cache_key = (lang, clean_text, rounded_pace, pref_codec)

        if cacheable_generic:
            with self._cache_lock:
                hit = self._generic_cache.get(cache_key)
                if hit is not None:
                    self._generic_cache.move_to_end(cache_key)
                    self._cache_hits += 1
                    raw_bytes, actual_codec, mime_type, model_name, speaker_label, dur_sec, audio_metrics = hit
                    return {
                        "ok": True,
                        "provider": self.name,
                        "model": model_name,
                        "speaker": speaker_label,
                        "language": lang,
                        "language_code": PHASE_2_TTS_CANDIDATES[lang]["bcp47"],
                        "codec": actual_codec,
                        "mime_type": mime_type,
                        "sample_rate": TTS_SAMPLE_RATE,
                        "pace": rounded_pace,
                        "duration_sec": dur_sec,
                        "audio_metrics": audio_metrics,
                        "cached": True,
                        "personalized_cached": False,
                        "allow_native_fallback": True,
                        "silent_english_fallback": False,
                        "audio_bytes": len(raw_bytes),
                        "audio_base64": base64.b64encode(raw_bytes).decode("ascii"),
                    }
                self._cache_misses += 1

        bcp47 = PHASE_2_TTS_CANDIDATES[lang]["bcp47"]
        synth = self.synthesize_waveform(text=clean_text, language=lang, pace=rounded_pace)
        wav = synth.pop("wav")
        t_enc = time.perf_counter()
        audio_bytes, actual_codec, mime_type = _encode_pcm_to_mp3_or_wav(wav, pref_codec, TTS_SAMPLE_RATE)
        total_ms = round(float(synth["inference_ms"]) + (time.perf_counter() - t_enc) * 1000.0, 2)

        if cacheable_generic:
            with self._cache_lock:
                self._generic_cache[cache_key] = (
                    audio_bytes,
                    actual_codec,
                    mime_type,
                    synth["model"],
                    synth["speaker"],
                    synth["duration_sec"],
                    synth["audio_metrics"],
                )
                self._generic_cache.move_to_end(cache_key)
                while len(self._generic_cache) > MAX_GENERIC_CACHE_ITEMS:
                    self._generic_cache.popitem(last=False)

        return {
            "ok": True,
            "provider": self.name,
            "model": synth["model"],
            "speaker": synth["speaker"],
            "language": lang,
            "language_code": bcp47,
            "codec": actual_codec,
            "mime_type": mime_type,
            "sample_rate": TTS_SAMPLE_RATE,
            "pace": synth["pace"],
            "duration_sec": synth["duration_sec"],
            "inference_ms": total_ms,
            "audio_metrics": synth["audio_metrics"],
            "cached": False,
            "personalized_cached": False,
            "allow_native_fallback": True,
            "silent_english_fallback": False,
            "audio_bytes": len(audio_bytes),
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
        }
