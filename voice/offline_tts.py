"""
SvaraPrana (स्वरप्राण) - Local Offline Multilingual TTS Engine
Synthesizes elderly-friendly speech strictly in:
- Kannada (kn-IN), Tamil (ta-IN), Telugu (te-IN) via AI4Bharat VITS Rasa 13 ONNX (CC-BY-4.0)
- Hindi (hi-IN), English (en-IN) via Kokoro-82M Quantized ONNX + zero-GPL G2P (Apache-2.0)

Zero paid APIs, zero Edge TTS, zero mandatory startup downloads, and never silently
falls back to English for regional languages.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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

_UNAVAILABLE_NOTICES: Dict[str, str] = {
    "kn": "ಸ್ಥಳೀಯ ಕನ್ನಡ ಧ್ವನಿ ಮಾದರಿ ಕ್ಯಾಶ್ ಆಗಿಲ್ಲ. ದಯವಿಟ್ಟು setup_models ಚಲಾಯಿಸಿ ಅಥವಾ ಸಾಧನದ ಕನ್ನಡ ಧ್ವನಿ ಬಳಸಿ.",
    "ta": "உள்ளூர் தமிழ் குரல் மாதிரி சேமிக்கப்படவில்லை. setup_models இயக்கவும் அல்லது தமிழ் குரலைப் பயன்படுத்தவும்.",
    "te": "స్థానిక తెలుగు వాయిస్ మోడల్ క్యాష్ కాలేదు. దಯచేసి setup_models రన్ చేయండి లేదా తెలుగు వాయిస్ ఉపయోగించండి.",
    "hi": "स्थानीय हिंदी वॉइस मॉडल कैश नहीं है। कृपया setup_models चलाएं या डिवाइस की हिंदी आवाज़ का उपयोग करें।",
    "en": "Local offline TTS model weights are not cached yet. Run `python scripts/setup_models.py` or use device voice.",
}

# Verified speaker metadata for ai4bharat/vits_rasa_13 (CC-BY-4.0) and Kokoro-82M (Apache-2.0)
_VITS_VOICE_MAP: Dict[str, Dict[str, Any]] = {
    "kn": {"speaker_id": 8, "speaker_label": "KAN_F (sid=8)", "emotion_id": 0},
    "ta": {"speaker_id": 18, "speaker_label": "TAM_F (sid=18)", "emotion_id": 0},
    "te": {"speaker_id": 19, "speaker_label": "TEL_F (sid=19)", "emotion_id": 0},
}

_KOKORO_VOICE_MAP: Dict[str, Dict[str, str]] = {
    "hi": {"voice": "hf_alpha", "label": "hf_alpha"},
    "en": {"voice": "af_heart", "label": "af_heart"},
}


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
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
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

        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).reshape(1, -1)
        buf = io.BytesIO()
        with av.open(buf, mode="w", format="mp3") as container:
            stream = container.add_stream("libmp3lame", rate=sample_rate)
            stream.layout = "mono"
            stream.bit_rate = 64000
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


def _postprocess_waveform(samples: np.ndarray, sample_rate: int = TTS_SAMPLE_RATE) -> np.ndarray:
    """Safely removes DC offset, limits peak amplitude, and adds smooth edge fades."""
    if len(samples) == 0:
        return samples
    wav = np.nan_to_num(samples.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    wav = wav - float(np.mean(wav))
    peak = float(np.max(np.abs(wav)))
    if peak > 0.0:
        target = 0.92
        wav = wav * (target / max(peak, target)) if peak > target else wav
        if peak < 0.15:
            wav = wav * min(4.0, 0.70 / peak)
    fade_len = min(int(0.025 * sample_rate), len(wav) // 8)
    if fade_len > 4:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        wav[:fade_len] *= ramp
        wav[-fade_len:] *= ramp[::-1]
    return np.clip(wav, -1.0, 1.0)


class LocalOfflineTTS(BaseTTSProvider):
    """Thread-safe lazily loaded offline TTS router for kn/ta/te (VITS Rasa 13) + hi/en (Kokoro-82M)."""

    name = "local_offline_tts"

    def __init__(self, cache_dir: Optional[str | Path] = None) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._load_lock = threading.Lock()
        self._infer_semaphore = threading.Semaphore(1)

        # Lazy VITS state
        self._vits_sess: Any = None
        self._vits_tokens: Optional[Dict[str, int]] = None
        self._vits_load_ms: Optional[float] = None

        # Lazy Kokoro state
        self._kokoro_sess: Any = None
        self._kokoro_vocab: Optional[Dict[str, int]] = None
        self._kokoro_voices: Dict[str, np.ndarray] = {}
        self._kokoro_load_ms: Optional[float] = None

        # Volatile RAM cache ONLY for non-personalized generic prompts
        self._generic_cache: "OrderedDict[Tuple[str, str, float, str], Tuple[bytes, str, str, str, str, float]]" = OrderedDict()
        self._cache_lock = threading.Lock()

    def _effective_cache_dir(self) -> Path:
        return get_model_cache_dir(self._cache_dir)

    def _maybe_evict_other_engine(self, keep: str) -> None:
        """Optionally unloads idle ONNX engine when SVARAPRANA_MAX_LOADED_TTS=1 on constrained RAM."""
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
        }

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
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
            opts.inter_op_num_threads = 1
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
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
                opts.inter_op_num_threads = 1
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
        length_scale = float(np.clip(1.0 / max(0.75, min(1.15, pace)), 0.85, 1.35))

        norm = normalize_medication_text(text, lang)
        chunks = split_tts_sentences(norm, max_chars=210)
        pieces: List[np.ndarray] = []
        pause = np.zeros(int(0.16 * TTS_SAMPLE_RATE), dtype=np.float32)

        for idx, chunk in enumerate(chunks):
            # Strip sentence-ending ASCII/danda punctuation per sherpa-onnx VITS guidance to prevent tail noise
            clean_chunk = chunk.rstrip(".!?। ").strip()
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
                    "noise_scale": np.array(0.667, dtype=np.float32),
                    "length_scale": np.array(length_scale, dtype=np.float32),
                    "noise_scale_w": np.array(0.8, dtype=np.float32),
                    "sid": np.array([sid], dtype=np.int64),
                    "emotion_id": np.array([emo], dtype=np.int64),
                },
            )[0]
            pieces.append(y.squeeze().astype(np.float32))
            if idx + 1 < len(chunks):
                pieces.append(pause)

        if not pieces:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_PHONEME_TOKENS",
                message=f"No synthesizable characters mapped for language '{lang}'.",
                language=lang,
                http_status=422,
                allow_native_fallback=True,
            )
        return np.concatenate(pieces), "ai4bharat/vits_rasa_13", cfg["speaker_label"]

    def _synth_kokoro_waveform(self, text: str, lang: str, pace: float) -> Tuple[np.ndarray, str, str]:
        sess, vocab, voice_table = self._get_kokoro_engine(lang)
        cfg = _KOKORO_VOICE_MAP[lang]
        speed = float(np.clip(pace, 0.75, 1.15))

        norm = normalize_medication_text(text, lang)
        chunks = split_tts_sentences(norm, max_chars=220)
        pieces: List[np.ndarray] = []
        pause = np.zeros(int(0.18 * TTS_SAMPLE_RATE), dtype=np.float32)

        for idx, chunk in enumerate(chunks):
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
            if idx + 1 < len(chunks):
                pieces.append(pause)

        if not pieces:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_PHONEME_TOKENS",
                message=f"No synthesizable phonemes mapped for language '{lang}'.",
                language=lang,
                http_status=422,
                allow_native_fallback=True,
            )
        return np.concatenate(pieces), "hexgrad/Kokoro-82M", cfg["label"]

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
        if len(clean_text) > MAX_TTS_CHARS:
            clean_text = clean_text[:MAX_TTS_CHARS].rsplit(" ", 1)[0]

        rounded_pace = round(float(max(0.75, min(1.15, pace))), 2)
        pref_codec = "wav" if str(codec).strip().lower() == "wav" else "mp3"
        bcp47 = PHASE_2_TTS_CANDIDATES[lang]["bcp47"]

        cache_key = (lang, clean_text, rounded_pace, pref_codec)
        if not is_personalized:
            with self._cache_lock:
                hit = self._generic_cache.get(cache_key)
                if hit is not None:
                    self._generic_cache.move_to_end(cache_key)
                    raw_bytes, actual_codec, mime_type, model_name, speaker_label, dur_sec = hit
                    return {
                        "ok": True,
                        "provider": self.name,
                        "model": model_name,
                        "speaker": speaker_label,
                        "language": lang,
                        "language_code": bcp47,
                        "codec": actual_codec,
                        "mime_type": mime_type,
                        "sample_rate": TTS_SAMPLE_RATE,
                        "pace": rounded_pace,
                        "duration_sec": dur_sec,
                        "cached": True,
                        "personalized_cached": False,
                        "allow_native_fallback": True,
                        "silent_english_fallback": False,
                        "audio_bytes": len(raw_bytes),
                        "audio_base64": base64.b64encode(raw_bytes).decode("ascii"),
                    }

        t0 = time.perf_counter()
        with self._infer_semaphore:
            if lang in _VITS_VOICE_MAP:
                wav, model_name, speaker_label = self._synth_vits_waveform(clean_text, lang, rounded_pace)
            else:
                wav, model_name, speaker_label = self._synth_kokoro_waveform(clean_text, lang, rounded_pace)

        wav = _postprocess_waveform(wav, TTS_SAMPLE_RATE)
        dur_sec = round(len(wav) / float(TTS_SAMPLE_RATE), 3)
        if len(wav) < 120 or float(np.sqrt(np.mean(np.square(wav)))) < 1e-4:
            raise OfflineTTSError(
                error_code="TTS_EMPTY_WAVEFORM",
                message=f"Offline synthesizer produced silent waveform for '{lang}'.",
                language=lang,
                http_status=500,
                allow_native_fallback=True,
            )

        audio_bytes, actual_codec, mime_type = _encode_pcm_to_mp3_or_wav(wav, pref_codec, TTS_SAMPLE_RATE)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not is_personalized:
            with self._cache_lock:
                self._generic_cache[cache_key] = (audio_bytes, actual_codec, mime_type, model_name, speaker_label, dur_sec)
                self._generic_cache.move_to_end(cache_key)
                while len(self._generic_cache) > MAX_GENERIC_CACHE_ITEMS:
                    self._generic_cache.popitem(last=False)

        return {
            "ok": True,
            "provider": self.name,
            "model": model_name,
            "speaker": speaker_label,
            "language": lang,
            "language_code": bcp47,
            "codec": actual_codec,
            "mime_type": mime_type,
            "sample_rate": TTS_SAMPLE_RATE,
            "pace": rounded_pace,
            "duration_sec": dur_sec,
            "inference_ms": elapsed_ms,
            "cached": False,
            "personalized_cached": False,
            "allow_native_fallback": True,
            "silent_english_fallback": False,
            "audio_bytes": len(audio_bytes),
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
        }
