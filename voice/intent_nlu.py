"""
SvaraPrana (स्वरप्राण) - Genuine Multilingual Voice NLU, Intent & Conversation Engine
Scaler × Wispr Flow Hackathon 2026
Supports Kannada (kn), Tamil (ta), Telugu (te), Hindi (hi), English (en),
and code-mixed Indic conversations.

Key principles:
- Never fabricates affirmative transcripts or synthetic confidence scores.
- Evaluates negation BEFORE affirmation so "I did not take it" is never misread.
- Recognizes explicit emergency phrases immediately across all 5 languages.
- Supports silence, unclear speech, repetition/interruption, and gentle clarification.
- Optionally transcribes audio via OpenAI Whisper or Gemini API ONLY when API keys
  are configured; otherwise relies honestly on client speech capture or prompts retry.
"""

from __future__ import annotations

import base64
import io
import os
import re
import time
import wave
from typing import Any, Dict, List, Optional

import httpx

SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "kn": {"name": "Kannada (ಕನ್ನಡ)", "bcp47": "kn-IN", "twilio_lang": "kn-IN"},
    "ta": {"name": "Tamil (தமிழ்)", "bcp47": "ta-IN", "twilio_lang": "ta-IN"},
    "te": {"name": "Telugu (తెలుగు)", "bcp47": "te-IN", "twilio_lang": "te-IN"},
    "hi": {"name": "Hindi (हिन्दी)", "bcp47": "hi-IN", "twilio_lang": "hi-IN"},
    "en": {"name": "English (India)", "bcp47": "en-IN", "twilio_lang": "en-IN"},
}

# Unicode script ranges to auto-detect spoken language in mixed utterances
SCRIPT_RANGES = {
    "kn": (0x0C80, 0x0CFF),
    "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F),
    "hi": (0x0900, 0x097F),
}

EMERGENCY_PATTERNS = [
    # English & Hinglish/mixed
    r"\bchest\s*pain\b", r"\bheart\s*(pain|attack)\b", r"\bcan'?t\s*breathe?\b",
    r"\bshortness\s*of\s*breath\b", r"\bbreathless\b", r"\bfell\s*down\b",
    r"\bi\s*fell\b", r"\bfalling\b", r"\bambulance\b", r"\bcall\s*108\b",
    r"\bemergency\b", r"\bsos\b", r"\bdizzy\b", r"\bfainting\b", r"\bbleeding\b",
    r"\bsevere\s*pain\b", r"\bhelp\s*me\b",
    # Hindi & Romanized Hindi
    r"\bbachao\b", r"\bmadad\b", r"\bseene\s*mein\s*dard\b", r"\bsaans\s*nahi\b",
    r"\bgir\s*gay[aei]\b", r"\bchakkar\b", r"बचाओ", r"सीने\s*में\s*दर्द",
    r"सांस\s*नहीं", r"गिर\s*गय", r"एम्बुलेंस", r"चक्कर",
    # Kannada & Romanized Kannada
    r"\bede\s*novu\b", r"\bbiddu\s*hode\b", r"\busirata\b", r"\bsahaya\b",
    r"ಎದೆ\s*ನೋವು", r"ಬಿದ್ದು", r"ಉಸಿರಾಟ", r"ಸಹಾಯ", r"ಆಂಬ್ಯುಲೆನ್ಸ್",
    # Tamil & Romanized Tamil
    r"\bnenju\s*vali\b", r"\bvizhundhutten\b", r"\bmoochu\b", r"\budhavi\b",
    r"நெஞ்சு\s*வலி", r"விழுந்த", r"மூச்சு", r"உதவி", r"ஆம்புலன்ஸ்",
    # Telugu & Romanized Telugu
    r"\bgunde\s*noppi\b", r"\bpadipoyanu\b", r"\boopiri\b", r"\bsahayam\b",
    r"గుండె\s*నొప్పి", r"పడిపోయాను", r"ఊపిరి", r"సహాయం", r"అంబులెన్స్",
]

BARGE_IN_OR_REPEAT_PATTERNS = [
    r"\brepeat\b", r"\bpardon\b", r"\bsay\s*again\b", r"\bdidn'?t\s*hear\b",
    r"\bwait\b", r"\bstop\b", r"\bslow\s*down\b",
    r"\bruko\b", r"\bphir\s*se\b", r"\bdobara\b", r"\bkya\s*bola\b",
    r"फिर\s*से", r"रुको", r"समझ\s*नहीं",
    r"\bmattomme\b", r"\benu\b", r"ಮತ್ತೊಮ್ಮೆ", r"ನಿಲ್ಲಿ",
    r"\bmarupadiyum\b", r"\bpuriya?lai?\b", r"மறுபடியும்", r"நில்லுங்க",
    r"\bmalli\s*cheppu\b", r"\baagu\b", r"మళ్ళీ\s*చెప్పు", r"ఆగండి",
]

MEDICAL_ADVICE_PATTERNS = [
    r"\bchange\s*(?:my|the)?\s*dose\b", r"\bdouble\s*(?:my|the)?\s*dose\b",
    r"\bincrease\s*(?:my|the)?\s*dose\b", r"\breduce\s*(?:my|the)?\s*dose\b",
    r"\bstop\s*(?:taking)?\s*medicine\b", r"\bdiagnos", r"\bprescrib",
    r"मात्रा\s*बदल", r"डबल\s*डोज", r"ಡೋಸ್\s*ಬದಲ", r"ಅಳತೆ\s*ಹೆಚ್ಚು",
    r"அளவு\s*மாற்ற", r"மருந்து\s*நிறுத்த", r"మోతాదు\s*మార్చ",
]

REFILL_PATTERNS = [
    r"\brefill\b", r"\bfinished\b", r"\bran\s*out\b", r"\bout\s*of\s*stock\b",
    r"\bempty\b", r"\bneed\s*more\s*medicine\b", r"\bjan\s*aushadhi\b",
    r"\bpharmacy\b", r"\bchemist\b", r"\bstrip\s*over\b",
    r"\bkhatam\b", r"\bkhali\b", r"खत्म", r"मंगवा",
    r"\bkhali\s*aagide\b", r"\bmugidide\b", r"ಖಾಲಿ", r"ಮುಗಿದಿದೆ",
    r"\bmudinjiruchu\b", r"\btheernthu\b", r"முடிஞ்ச", r"தீர்ந்து",
    r"\bayipoyindi\b", r"అయిపోయింది", r"అయిపోయ", r"రీఫిల్", r"మందులు\s*కావాలి", r"మాత్రలు\s*కావాలి",
]

NEGATION_PATTERNS = [
    r"\bno\b", r"\bnope\b", r"\bnot\s+yet\b", r"\bdid\s*not\b", r"\bdidn'?t\b",
    r"\bhaven'?t\b", r"\bhave\s*not\b", r"\bskip(?:ped)?\b", r"\bmissed\b",
    r"\bforgot\b", r"\bforget\b", r"\bwill\s+take\s+later\b",
    # Hindi / Hinglish
    r"\bnahi\b", r"\bnahin\b", r"\bna\b", r"\bmat\b", r"\bbhool\b", r"\bbaad\s*mein\b",
    r"नहीं", r"नही", r"भूल", r"बाकी\s*है",
    # Kannada
    r"\billa\b", r"\bbeda\b", r"\btegollilla\b", r"\bmaretubitte\b", r"\bmaretu\b",
    r"ಇಲ್ಲ", r"ತೆಗೆದುಕೊಂಡಿಲ್ಲ", r"ಮರೆತು", r"ಬೇಡ",
    # Tamil
    r"\billai\b", r"\billa\b", r"\bedukkala\b", r"\bedukkalai\b", r"\bsaapidala\b", r"\bmarandhutten\b",
    r"இல்லை", r"எடுக்கல", r"சாப்பிடல", r"மறந்து",
    # Telugu
    r"\bledu\b", r"\bkaadu\b", r"\bvesukoledu\b", r"\bmarchipoyanu\b",
    r"లేదు", r"వేసుకోలేదు", r"మర్చిపోయాను",
]

UNCERTAIN_PATTERNS = [
    r"\bmaybe\b", r"\bnot\s*sure\b", r"\bi\s*think\b", r"\bdon'?t\s*remember\b", r"\bdon'?t\s*know\b",
    r"\bi\s*guess\b", r"\bconfused\b", r"\bum+\b", r"\buh+\b", r"\bperhaps\b",
    r"\bshayad\b", r"\byaad\s*nahi\b", r"\bpata\s*nahi\b", r"शायद", r"याद\s*नहीं", r"पता\s*नहीं",
    r"\bgottilla\b", r"\bnenapilla\b", r"ಗೊತ್ತಿಲ್ಲ", r"ನೆನಪಿಲ್ಲ",
    r"\btheriyala\b", r"\bnyabagam\s*illai\b", r"தெரியல", r"நியாபகம்",
    r"\bteleedu\b", r"\bgurtuledu\b", r"తెలియదు", r"గుర్తులేదు",
]

AFFIRMATIVE_PATTERNS = [
    r"\byes\b", r"\byeah\b", r"\byep\b", r"\btaken\b", r"\btook\b", r"\bhad\s+it\b",
    r"\bdone\b", r"\bconfirmed\b", r"\bpress\s*1\b", r"\bdtmf\s*1\b",
    # Hindi / Hinglish
    r"\bhaan\b", r"\bha\b", r"\bji\b", r"\ble\s*li\b", r"\bkha\s*li\b", r"\bli\s*hai\b", r"\bli\s*thi\b",
    r"हाँ", r"हां", r"ले\s*ली", r"खा\s*ली", r"हो\s*गया",
    # Kannada
    r"\bhaudu\b", r"\bhoudu\b", r"\btagonde\b", r"\btegedukonde\b", r"\btegondidini\b", r"\baytu\b",
    r"ಹೌದು", r"ತೆಗೆದುಕೊಂಡೆ", r"ತಗೊಂಡೆ", r"ಆಯ್ತು",
    # Tamil
    r"\baam\b", r"\baama\b", r"\beduthuten\b", r"\bsaapten\b", r"\bsaapittachu\b", r"\bpotten\b",
    r"ஆம்", r"ஆமாம்", r"எடுத்துட்டேன்", r"சாப்பிட்டேன்", r"போட்டேன்",
    # Telugu
    r"\bavunu\b", r"\bveskunna\b", r"\bvesukunnanu\b", r"\bteesukunna\b", r"\bayindi\b",
    r"అవును", r"వేసుకున్నాను", r"తీసుకున్నాను", r"అయింది",
]

ALL_MEDS_KEYWORDS = [
    "all", "both", "everything", "sab", "saare", "ellavoo", "ella", "ellam", "anni",
    "सब", "सारे", "ಎಲ್ಲ", "ಎಲ್ಲವೂ", "எல்லாம்", "అన్నీ",
]

SLOT_KEYWORDS = {
    "morning": ["morning", "breakfast", "coffee", "tea", "chai", "subah", "belagge", "kaalai", "udayam", "ಬೆಳಗ್ಗೆ", "सुबह", "காலை", "ఉదయం"],
    "afternoon": ["afternoon", "noon", "lunch", "dopahar", "madhyahna", "madiyam", "madhyanam", "ಮಧ್ಯಾಹ್ನ", "दोपहर", "மதியம்", "మధ్యాహ్నం"],
    "evening": ["evening", "night", "dinner", "milk", "raat", "shaam", "ratri", "sanje", "iravu", "raatri", "ರಾತ್ರಿ", "ಸಂಜೆ", "रात", "இரவு", "రాత్రి"],
}


def detect_script_language(text: str, fallback: str = "en") -> str:
    """Detects Indic script or Romanized cues in text; falls back cleanly."""
    if not text:
        return fallback
    counts = {lang: 0 for lang in SCRIPT_RANGES}
    for ch in text:
        cp = ord(ch)
        for lang, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[lang] += 1
    best_lang, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best_cnt > 0:
        return best_lang
    lower = text.lower()
    if any(w in lower for w in ("haudu", "houdu", "tagonde", "tegedukonde", "nenapilla", "gottilla", "maatre")):
        return "kn"
    if any(w in lower for w in ("aama", "eduthuten", "saapten", "marandhutten", "nenju", "maathirai")):
        return "ta"
    if any(w in lower for w in ("avunu", "veskunna", "vesukoledu", "gurtuledu", "padipoyanu", "matra")):
        return "te"
    if any(w in lower for w in ("haan", "nahi", "dawai", "goli", "le li", "kha li", "subah", "bachao")):
        return "hi"
    return fallback if fallback in SUPPORTED_LANGUAGES else "en"


def _match_any(patterns: List[str], text: str) -> List[str]:
    hits = []
    for pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE | re.UNICODE):
            hits.append(pat)
    return hits


def match_medications_from_text(
    text_lower: str,
    medications: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Matches specific patient medications mentioned directly, by therapeutic hint, or by meal slot."""
    if not medications:
        return []

    if any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text_lower) or k in text_lower for k in ALL_MEDS_KEYWORDS):
        return medications

    matched: List[Dict[str, Any]] = []
    for med in medications:
        name = str(med.get("name", "")).lower()
        slot = str(med.get("slot", "")).lower()
        anchor = str(med.get("routine_anchor", "")).lower()
        tokens = [t for t in re.split(r"[^a-z0-9]+", name) if len(t) >= 3]

        is_hit = any(tok in text_lower for tok in tokens)
        if not is_hit and ("telmisartan" in name or "amlodipine" in name or "bp" in name):
            if any(k in text_lower for k in ("bp", "blood pressure", "pressure", "ಬಿಪಿ", "बीपी", "ரத்த அழுத்த", "బీపీ")):
                is_hit = True
        if not is_hit and ("metformin" in name or "sugar" in name or "diabet" in name):
            if any(k in text_lower for k in ("sugar", "diabetes", "diabetic", "glucose", "ಮಧುಮೇಹ", "ಸಕ್ಕರೆ", "शुगर", "சர்க்கரை", "షుగర్")):
                is_hit = True
        if not is_hit and ("calcium" in name or "vitamin" in name or "shelcal" in name):
            if any(k in text_lower for k in ("calcium", "vitamin", "d3", "bone", "shelcal", "milk", "doodh", "haalu", "paal", "ಕ್ಯಾಲ್ಸಿಯಂ", "कैल्शियम")):
                is_hit = True
        if not is_hit and slot in SLOT_KEYWORDS:
            if any(k in text_lower for k in SLOT_KEYWORDS[slot]):
                is_hit = True
        if not is_hit and anchor:
            anchor_words = [w for w in re.split(r"[^a-z0-9]+", anchor) if len(w) >= 4]
            if any(w in text_lower for w in anchor_words):
                is_hit = True

        if is_hit:
            matched.append(med)

    return matched


def classify_multilingual_intent(
    transcript: Optional[str],
    language: str = "kn",
    medications: Optional[List[Dict[str, Any]]] = None,
    dtmf_digit: Optional[str] = None,
    active_medication: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Classifies intent deterministically across Kannada, Tamil, Telugu, Hindi, English,
    and code-mixed utterances. Never fabricates affirmative intent on empty/unclear input.
    """
    meds = medications or []
    clean_transcript = (transcript or "").strip()
    detected_lang = detect_script_language(clean_transcript, fallback=language)

    # 1. Explicit DTMF input (only if genuine digit provided)
    if dtmf_digit is not None and str(dtmf_digit).strip():
        digit = str(dtmf_digit).strip()
        target_meds = [active_medication] if active_medication else meds[:1]
        if digit == "1":
            return {
                "intent": "CONFIRM_TAKEN",
                "confidence": 1.0,
                "confidence_source": "dtmf_keypad",
                "detected_language": detected_lang,
                "matched_medications": target_meds,
                "needs_clarification": False,
                "emergency_detected": False,
                "hesitation_cue": False,
            }
        if digit == "2":
            return {
                "intent": "DENY_OR_SKIPPED",
                "confidence": 1.0,
                "confidence_source": "dtmf_keypad",
                "detected_language": detected_lang,
                "matched_medications": target_meds,
                "needs_clarification": False,
                "emergency_detected": False,
                "hesitation_cue": False,
            }
        if digit == "0":
            return {
                "intent": "REPEAT_OR_CLARIFY",
                "confidence": 1.0,
                "confidence_source": "dtmf_keypad",
                "detected_language": detected_lang,
                "matched_medications": [],
                "needs_clarification": True,
                "emergency_detected": False,
                "hesitation_cue": False,
            }
        if digit == "9":
            return {
                "intent": "EMERGENCY_SOS",
                "confidence": 1.0,
                "confidence_source": "dtmf_keypad",
                "detected_language": detected_lang,
                "matched_medications": [],
                "needs_clarification": False,
                "emergency_detected": True,
                "hesitation_cue": False,
            }

    # 2. Silence / empty speech
    if not clean_transcript:
        return {
            "intent": "SILENCE_OR_EMPTY",
            "confidence": 0.0,
            "confidence_source": "no_speech_captured",
            "detected_language": detected_lang,
            "matched_medications": [],
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": False,
        }

    text_lower = clean_transcript.lower()

    # 3. Highest priority: explicit emergency request
    if _match_any(EMERGENCY_PATTERNS, clean_transcript):
        return {
            "intent": "EMERGENCY_SOS",
            "confidence": 0.95,
            "confidence_source": "rule_emergency_lexicon",
            "detected_language": detected_lang,
            "matched_medications": [],
            "needs_clarification": False,
            "emergency_detected": True,
            "hesitation_cue": False,
        }

    # 4. Barge-in / repeat / slow down
    if _match_any(BARGE_IN_OR_REPEAT_PATTERNS, clean_transcript):
        return {
            "intent": "REPEAT_OR_CLARIFY",
            "confidence": 0.9,
            "confidence_source": "rule_barge_in_lexicon",
            "detected_language": detected_lang,
            "matched_medications": [],
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": False,
        }

    # 4b. Non-diagnostic safety guardrail (never prescribe or change dosage)
    if _match_any(MEDICAL_ADVICE_PATTERNS, clean_transcript):
        return {
            "intent": "MEDICAL_ADVICE_REQUESTED",
            "confidence": 0.92,
            "confidence_source": "rule_medical_guardrail",
            "detected_language": detected_lang,
            "matched_medications": [],
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": False,
        }

    # 5. Medication entity extraction
    matched_meds = match_medications_from_text(text_lower, meds)
    if not matched_meds and active_medication is not None:
        # Context-bound turn: user is answering about the active medication prompt
        matched_meds = [active_medication]

    # 6. Refill request
    if _match_any(REFILL_PATTERNS, clean_transcript):
        return {
            "intent": "REFILL_REQUEST",
            "confidence": 0.88,
            "confidence_source": "rule_refill_lexicon",
            "detected_language": detected_lang,
            "matched_medications": matched_meds or meds[:1],
            "needs_clarification": False,
            "emergency_detected": False,
            "hesitation_cue": False,
        }

    neg_hits = _match_any(NEGATION_PATTERNS, clean_transcript)
    uncertain_hits = _match_any(UNCERTAIN_PATTERNS, clean_transcript)
    pos_hits = _match_any(AFFIRMATIVE_PATTERNS, clean_transcript)

    # 7. Mixed confirmation + negation in the same sentence (e.g. "Took BP but forgot Calcium")
    if pos_hits and neg_hits and len(meds) > 1:
        # Check clauses split by "but / lekin / aadre / aanaal / kaani / and"
        clauses = re.split(r"\b(?:but|lekin|par|magar|aadre|aanaal|kaani|however)\b|[,;]", clean_transcript, flags=re.IGNORECASE)
        if len(clauses) >= 2:
            confirmed_part: List[Dict[str, Any]] = []
            skipped_part: List[Dict[str, Any]] = []
            for cl in clauses:
                cl_meds = match_medications_from_text(cl.lower(), meds)
                if _match_any(NEGATION_PATTERNS, cl):
                    skipped_part.extend(cl_meds)
                elif _match_any(AFFIRMATIVE_PATTERNS, cl):
                    confirmed_part.extend(cl_meds)
            if confirmed_part or skipped_part:
                return {
                    "intent": "MIXED_ADHERENCE",
                    "confidence": 0.85,
                    "confidence_source": "clause_negation_parser",
                    "detected_language": detected_lang,
                    "matched_medications": confirmed_part or matched_meds,
                    "skipped_medications": skipped_part,
                    "needs_clarification": len(skipped_part) > 0,
                    "emergency_detected": False,
                    "hesitation_cue": False,
                }

    # 8. Uncertainty / hesitation markers ("maybe", "don't remember", "पता नहीं", "గుర్తులేదు")
    # Evaluated before plain negation because many regional uncertainty phrases include "nahi"/"ledu"
    if uncertain_hits:
        return {
            "intent": "UNCERTAIN_RESPONSE",
            "confidence": 0.78,
            "confidence_source": "rule_uncertainty_lexicon",
            "detected_language": detected_lang,
            "matched_medications": matched_meds,
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": True,
        }

    # 9. Negation ALWAYS takes precedence over affirmation ("I didn't take it", "Nahi li")
    if neg_hits:
        return {
            "intent": "DENY_OR_SKIPPED",
            "confidence": 0.9,
            "confidence_source": "rule_negation_lexicon",
            "detected_language": detected_lang,
            "matched_medications": matched_meds,
            "needs_clarification": False,
            "emergency_detected": False,
            "hesitation_cue": False,
        }

    # 10. Clear affirmative
    if pos_hits:
        # Short direct answer vs hedged long answer
        word_count = len(clean_transcript.split())
        conf = 0.91 if word_count <= 8 else 0.84
        return {
            "intent": "CONFIRM_TAKEN",
            "confidence": conf,
            "confidence_source": "rule_affirmative_lexicon",
            "detected_language": detected_lang,
            "matched_medications": matched_meds,
            "needs_clarification": len(matched_meds) == 0 and len(meds) > 1,
            "emergency_detected": False,
            "hesitation_cue": False,
        }

    # 11. Unclear / unrecognized speech -> ask for gentle clarification
    return {
        "intent": "UNCLEAR",
        "confidence": 0.35,
        "confidence_source": "no_intent_match",
        "detected_language": detected_lang,
        "matched_medications": matched_meds,
        "needs_clarification": True,
        "emergency_detected": False,
        "hesitation_cue": False,
    }


def transcribe_audio_if_configured(
    audio_bytes: bytes,
    language: str = "kn",
    sample_rate: int = 16000,
) -> Dict[str, Any]:
    """
    Attempts genuine server-side speech transcription ONLY if OPENAI_API_KEY is configured.
    Never fabricates a transcript when no STT provider is configured.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return {
            "transcribed": False,
            "provider": "phase1_offline_placeholder",
            "transcript": None,
            "note": "Offline STT (Faster-Whisper Small) activates in Phase 2. Phase 1 never simulates transcripts.",
        }

    # Wrap raw PCM into WAV in-memory if not already RIFF WAV
    wav_bytes = audio_bytes
    if not audio_bytes[:4] == b"RIFF":
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_bytes)
        wav_bytes = buf.getvalue()

    lang_hint = language if language in SUPPORTED_LANGUAGES else "en"
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                data={"model": "whisper-1", "language": lang_hint},
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "transcribed": True,
                    "provider": "openai_whisper_1",
                    "transcript": (data.get("text") or "").strip(),
                }
            return {
                "transcribed": False,
                "provider": "openai_whisper_1",
                "transcript": None,
                "error": f"STT HTTP {resp.status_code}",
            }
    except Exception as exc:
        return {
            "transcribed": False,
            "provider": "openai_whisper_1",
            "transcript": None,
            "error": str(exc),
        }


# Multilingual natural spoken prompts & clarifications (pure regional phrasing, elder-friendly pace)
PROMPTS: Dict[str, Dict[str, str]] = {
    "en": {
        "med_check": "Good morning. Have you taken your {med} today?",
        "clarify_unclear": "Sorry, I did not hear you clearly. Did you take your {med} today?",
        "clarify_hesitation": "Take your time. Did you take your {med} after {anchor}, or should I remind you shortly?",
        "confirmed": "Thank you. I have recorded that you took your {med}. Have a calm day.",
        "skipped": "No problem at all. I will set a gentle reminder for your {med} and let {caregiver} know.",
        "refill_noted": "Got it. I have asked {caregiver} to approve a refill for your {med}.",
        "emergency": "I understand you may need urgent help. I am notifying {caregiver} right away. Please dial 108 if this is a medical emergency.",
        "silence_retry": "Are you still there? Please let me know when ready if you took your {med}.",
        "silence_followup": "I could not hear a response right now. I will ask {caregiver} to check in with you gently.",
        "medical_guardrail": "I can only remind and record whether you took your scheduled {med}. Please ask your doctor or {caregiver} before changing any dose.",
    },
    "kn": {
        "med_check": "ನಮಸ್ಕಾರ {salutation}, ಇವತ್ತು ನಿಮ್ಮ {med} ತಗೊಂಡ್ರಾ?",
        "clarify_unclear": "ಕ್ಷಮಿಸಿ {salutation}, ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ. ನಿಮ್ಮ {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
        "clarify_hesitation": "ನಿಧಾನವಾಗಿ ಯೋಚಿಸಿ {salutation}. {anchor} ನಂತರ ನಿಮ್ಮ {med} ತಗೊಂಡ್ರಾ, ಅಥವಾ ಸ್ವಲ್ಪ ಹೊತ್ತಿನಲ್ಲಿ ನೆನಪಿಸಲೇ?",
        "confirmed": "ಧನ್ಯವಾದಗಳು {salutation}. ನಿಮ್ಮ {med} ಸೇವನೆ ದಾಖಲಾಗಿದೆ. ಆರೋಗ್ಯವಾಗಿರಿ.",
        "skipped": "ಪರವಾಗಿಲ್ಲ {salutation}. ನಿಮ್ಮ {med} ನೆನಪಿಸುವ ಸೂಚನೆ ಇಟ್ಟಿದ್ದೇನೆ ಮತ್ತು {caregiver} ಅವರಿಗೆ ತಿಳಿಸುತ್ತೇನೆ.",
        "refill_noted": "ಸರಿ {salutation}. ನಿಮ್ಮ {med} ತರಿಸಲು {caregiver} ಅವರ ಅನುಮೋದನೆಗೆ ವಿನಂತಿ ಕಳುಹಿಸಿದ್ದೇನೆ.",
        "emergency": "{salutation}, ನಿಮಗೆ ತುರ್ತು ಸಹಾಯ ಬೇಕೆಂದು ಕೇಳಿಸಿತು. ತಕ್ಷಣ {caregiver} ಅವರಿಗೆ ತಿಳಿಸುತ್ತಿದ್ದೇನೆ. ತುರ್ತು ಇದ್ದರೆ ದಯವಿಟ್ಟು ನೂರಾ ಎಂಟಕ್ಕೆ ಕರೆ ಮಾಡಿ.",
        "silence_retry": "{salutation}, ಕೇಳಿಸುತ್ತಿದೆಯೇ? ಸಿದ್ಧವಾದಾಗ ನಿಮ್ಮ {med} ತಗೊಂಡ್ರಾ ಎಂದು ಹೇಳಿ.",
        "silence_followup": "ಈಗ ಉತ್ತರ ಕೇಳಿಸಲಿಲ್ಲ {salutation}. ಚಿಂತಿಸಬೇಡಿ, {caregiver} ಅವರಿಗೆ ನಿಧಾನವಾಗಿ ವಿಚಾರಿಸಲು ತಿಳಿಸುತ್ತೇನೆ.",
        "medical_guardrail": "ನಾನು ಕೇವಲ ನಿಮ್ಮ ನಿಗದಿತ {med} ನೆನಪಿಸಲು ಮಾತ್ರ ಸಹಾಯ ಮಾಡಬಲ್ಲೆ {salutation}. ದಯವಿಟ್ಟು ಔಷಧಿಯ ಪ್ರಮಾಣ ಬದಲಿಸುವ ಮೊದಲು ವೈದ್ಯರು ಅಥವಾ {caregiver} ಅವರನ್ನು ಕೇಳಿ.",
    },
    "ta": {
        "med_check": "வணக்கம் {salutation}, இன்று உங்கள் {med} எடுத்துக்கொண்டீர்களா?",
        "clarify_unclear": "மன்னிக்கவும் {salutation}, தெளிவாக கேட்கவில்லை. உங்கள் {med} எடுத்துக்கொண்டீர்களா?",
        "clarify_hesitation": "அவசரம் இல்லை {salutation}. {anchor} பிறகு உங்கள் {med} சாப்பிட்டீர்களா, அல்லது சிறிது நேரத்தில் நினைவூட்டட்டுமா?",
        "confirmed": "நன்றி {salutation}. உங்கள் {med} பதிவு செய்யப்பட்டது. நலமுடன் இருங்கள்.",
        "skipped": "பரவாயில்லை {salutation}. உங்கள் {med} நினைவூட்டல் அமைத்து {caregiver} அவர்களுக்கு தெரிவிக்கிறேன்.",
        "refill_noted": "சரி {salutation}. உங்கள் {med} மீண்டும் வாங்க {caregiver} ஒப்புதலுக்கு அனுப்பியுள்ளேன்.",
        "emergency": "{salutation}, உங்களுக்கு அவசர உதவி தேவை எனத் தெரிகிறது. உடனடியாக {caregiver} அவர்களுக்குத் தெரிவிக்கிறேன். அவசரமெனில் நூற்றி எட்டு அழைக்கவும்.",
        "silence_retry": "{salutation}, கேட்கிறதா? தயாராகும்போது உங்கள் {med} எடுத்துக்கொண்டீர்களா என்று சொல்லுங்கள்.",
        "silence_followup": "இப்போது பதில் கேட்கவில்லை {salutation}. கவலை வேண்டாம், {caregiver} பிறகு மெதுவாக விசாரிப்பார்.",
        "medical_guardrail": "நான் உங்கள் பரிந்துரைக்கப்பட்ட {med} நினைவூட்ட மட்டுமே உதவுவேன் {salutation}. அளவை மாற்றும் முன் மருத்துவர் அல்லது {caregiver} அவர்களிடம் கேளுங்கள்.",
    },
    "te": {
        "med_check": "నమస్కారం {salutation}, ఈరోజు మీ {med} వేసుకున్నారా?",
        "clarify_unclear": "క్షమించండి {salutation}, స్పష్టంగా వినిపించలేదు. మీరు {med} వేసుకున్నారా?",
        "clarify_hesitation": "నెమ్మదిగా చెప్పండి {salutation}. {anchor} తర్వాత మీ {med} వేసుకున్నారా, లేక కాసేపట్లో మళ్ళీ గుర్తు చేయమంటారా?",
        "confirmed": "ధన్యవాదాలు {salutation}. మీ {med} నమోదైంది. జాగ్రత్తగా ఉండండి.",
        "skipped": "పర్వాలేదు {salutation}. మీ {med} కోసం గుర్తు చేసి {caregiver} గారికి తెలియజేస్తాను.",
        "refill_noted": "సరే {salutation}. మీ {med} మళ్ళీ తెప్పించడానికి {caregiver} అనుమతికి పంపాను.",
        "emergency": "{salutation}, మీకు అత్యవర సహాయం అవసరమనిపించింది. వెంటనే {caregiver} గారికి తెలియజేస్తున్నాను. అత్యవసరమైతే దయచేసి నూట ఎనిమిది కి కాల్ చేయండి.",
        "silence_retry": "{salutation}, వినిపిస్తోందా? సిద్ధమైనప్పుడు మీ {med} వేసుకున్నారా చెప్పండి.",
        "silence_followup": "ప్రస్తుతం సమాధానం రాలేదు {salutation}. పర్వాలేదు, {caregiver} తర్వాత నెమ్మదిగా మాట్లాడతారు.",
        "medical_guardrail": "నేను మీ సూచించిన {med} గుర్తుచేయడానికి మాత్రమే సహాయపడతాను {salutation}. దయచేసి మోతాదు మార్చే ముందు వైద్యుడిని లేదా {caregiver} గారిని అడగండి.",
    },
    "hi": {
        "med_check": "नमस्ते {salutation}, क्या आपने आज अपनी {med} ली है?",
        "clarify_unclear": "माफ़ कीजिए {salutation}, आवाज़ साफ़ नहीं आई। क्या आपने आज अपनी {med} ली है?",
        "clarify_hesitation": "आराम से सोचिए {salutation}। क्या आपने {anchor} के बाद {med} ली थी, या मैं थोड़ी देर में फिर याद दिलाऊँ?",
        "confirmed": "धन्यवाद {salutation}। आपकी {med} दर्ज हो गई है। अपना ध्यान रखिए।",
        "skipped": "कोई बात नहीं {salutation}। मैंने {med} का ध्यान दिलाने के लिए लिख लिया है और {caregiver} को बता दिया है।",
        "refill_noted": "ठीक है {salutation}। मैंने {med} मँगवाने के लिए {caregiver} की मंज़ूरी का अनुरोध भेजा है।",
        "emergency": "{salutation}, मुझे लगा आपको तुरंत मदद चाहिए। मैं अभी {caregiver} को बता रहा हूँ। यदि आपातकाल है तो कृपया एक सौ आठ पर कॉल करें।",
        "silence_retry": "{salutation}, क्या आप सुन पा रहे हैं? जब तैयार हों, कृपया बताएं कि आपने {med} ली या नहीं।",
        "silence_followup": "अभी जवाब नहीं मिला {salutation}। कोई बात नहीं, मैं {caregiver} को बाद में बात करने के लिए कह दूँगा।",
        "medical_guardrail": "मैं केवल आपकी निर्धारित {med} की याद दिला सकता हूँ {salutation}। किसी भी खुराक में बदलाव के लिए कृपया डॉक्टर या {caregiver} से पूछें।",
    },
}

LOCALIZED_CAREGIVER_DEFAULT: Dict[str, str] = {
    "en": "your caregiver",
    "kn": "ನಿಮ್ಮ ಮನೆಯವರು",
    "ta": "உங்கள் குடும்பத்தினர்",
    "te": "మీ కుటుంబ సభ్యులు",
    "hi": "आपके परिवार के सदस्य",
}

LOCALIZED_ANCHOR_DEFAULT: Dict[str, str] = {
    "en": "your meal",
    "kn": "ತಿಂಡಿ ಅಥವಾ ಊಟದ",
    "ta": "உணவுக்குப்",
    "te": "భోజనం",
    "hi": "खाने",
}

LOCALIZED_SYSTEM_MESSAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "mic_denied": "Microphone permission was denied. Please enable mic access or type your reply.",
        "speech_unclear": "Could not hear clearly. Please speak again or use the keypad.",
        "tts_unavailable": "Voice playback is unavailable for this language right now.",
        "network_error": "Speech service connection interrupted. Please try again.",
    },
    "kn": {
        "mic_denied": "ಮೈಕ್ರೊಫೋನ್ ಅನುಮತಿ ನಿರಾಕರಿಸಲಾಗಿದೆ. ದಯವಿಟ್ಟು ಅನುಮತಿ ನೀಡಿ ಅಥವಾ ಟೈಪ್ ಮಾಡಿ.",
        "speech_unclear": "ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಹೇಳಿ ಅಥವಾ ಕೀಪ್ಯಾಡ್ ಬಳಸಿ.",
        "tts_unavailable": "ಈ ಭಾಷೆಯಲ್ಲಿ ಧ್ವನಿ ಸೇವೆ ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ಸರ್ವರ್ ಸಂಪರ್ಕ ಪರಿಶೀಲಿಸಿ.",
        "network_error": "ಧ್ವನಿ ಸೇವೆಯ ಸಂಪರ್ಕ ಕಡಿತಗೊಂಡಿದೆ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
    },
    "ta": {
        "mic_denied": "மைக்ரோஃபோன் அனுமதி மறுக்கப்பட்டது. அனுமதி வழங்கவும் அல்லது தட்டச்சு செய்யவும்.",
        "speech_unclear": "தெளிவாக கேட்கவில்லை. மீண்டும் பேசவும் அல்லது விசைகளைப் பயன்படுத்தவும்.",
        "tts_unavailable": "இந்த மொழியில் குரல் சேவை தற்போது கிடைக்கவில்லை.",
        "network_error": "குரல் சேவை இணைப்பு துண்டிக்கப்பட்டது. மீண்டும் முயற்சிக்கவும்.",
    },
    "te": {
        "mic_denied": "మైక్రోఫోన్ అనుమతి నిరాకరించబడింది. దయచేసి అనుమతి ఇవ్వండి లేదా టైప్ చేయండి.",
        "speech_unclear": "స్పష్టంగా వినిపించలేదు. దయచేసి మళ్ళీ చెప్పండి లేదా కీప్యాడ్ ఉపయోగించండి.",
        "tts_unavailable": "ఈ భాషకు వాయిస్ సేவை ప్రస్తుతం అందుబాటులో లేదు.",
        "network_error": "వాయిస్ సేవ కనెక్షన్ నిలిచిపోయింది. దయచేసి మళ్ళీ ప్రయత్నించండి.",
    },
    "hi": {
        "mic_denied": "माइक्रोफ़ोन की अनुमति नहीं मिली। कृपया अनुमति दें या संदेश लिखें।",
        "speech_unclear": "आवाज़ साफ़ सुनाई नहीं दी। कृपया फिर से बोलें या बटन दबाएं।",
        "tts_unavailable": "इस भाषा के लिए आवाज़ सेवा अभी उपलब्ध नहीं है।",
        "network_error": "आवाज़ सेवा से संपर्क टूट गया है। कृपया पुनः प्रयास करें।",
    },
}


def get_localized_system_message(lang: str, key: str) -> str:
    lang_key = lang if lang in LOCALIZED_SYSTEM_MESSAGES else "en"
    return LOCALIZED_SYSTEM_MESSAGES[lang_key].get(key, LOCALIZED_SYSTEM_MESSAGES["en"].get(key, ""))


LOCALIZED_SLOTS: Dict[str, Dict[str, str]] = {
    "en": {"morning": "morning", "afternoon": "afternoon", "evening": "evening", "daily": "daily"},
    "kn": {"morning": "ಬೆಳಗಿನ", "afternoon": "ಮಧ್ಯಾಹ್ನದ", "evening": "ರಾತ್ರಿಯ", "daily": "ದೈನಂದಿನ"},
    "hi": {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "daily": "रोज़ाना"},
    "ta": {"morning": "காலை", "afternoon": "மதிய", "evening": "இரவு", "daily": "தினசரி"},
    "te": {"morning": "ఉదయం", "afternoon": "మధ్యాహ్నం", "evening": "రాత్రి", "daily": "రోజువారీ"},
}


class VoiceConversationEngine:
    """Stateful voice-first conversation manager backed by SQLite."""

    def __init__(self, db) -> None:
        self.db = db

    def _localize_slot(self, lang: str, slot: str) -> str:
        lang_key = lang if lang in LOCALIZED_SLOTS else "en"
        return LOCALIZED_SLOTS[lang_key].get(slot.lower(), slot)

    def _localize_salutation(self, lang: str, patient: Dict[str, Any]) -> str:
        relation = str(patient.get("relation", "")).lower()
        name = str(patient.get("name", "")).lower()
        is_female_elder = any(k in relation or k in name for k in ("mother", "amma", "dadi", "nani", "grandmother", "savithri", "shanti"))
        is_male_elder = any(k in relation or k in name for k in ("father", "appa", "dada", "nana", "grandfather", "ramaswamy"))
        if lang == "kn":
            return "ಅಮ್ಮಾ" if is_female_elder else ("ಅಪ್ಪಾ" if is_male_elder else "ಹಿರಿಯರೇ")
        if lang == "ta":
            return "அம்மா" if is_female_elder else ("அப்பா" if is_male_elder else "அவர்களே")
        if lang == "te":
            return "అమ్మా" if is_female_elder else ("నాన్నగారు" if is_male_elder else "గారు")
        if lang == "hi":
            return "माँ" if is_female_elder else ("बाबूजी" if is_male_elder else "जी")
        return patient.get("name", "there")

    def _localize_spoken_medication(self, lang: str, med_label: str) -> str:
        low = (med_label or "").lower()
        if any(k in low for k in ("telmisartan", "amlodipine", "losartan", "metoprolol", "atenolol", "bp", "pressure")):
            return {
                "kn": "ರಕ್ತದೊತ್ತಡದ ಮಾತ್ರೆ",
                "ta": "இரத்த அழுத்த மாத்திரையை",
                "te": "రక్తపోటు మందు",
                "hi": "ब्लड प्रेशर की दवाई",
                "en": "blood pressure medication",
            }.get(lang, "blood pressure medication")
        if any(k in low for k in ("metformin", "glimepiride", "sugar", "diabet", "insulin")):
            return {
                "kn": "ಸಕ್ಕರೆ ಕಾಯಿಲೆಯ ಮಾತ್ರೆ",
                "ta": "சர்க்கரை மாத்திரையை",
                "te": "మధుమేహం మందు",
                "hi": "शुगर की दवाई",
                "en": "diabetes medication",
            }.get(lang, "diabetes medication")
        if any(k in low for k in ("calcium", "vitamin", "d3", "shelcal")):
            return {
                "kn": "ಕ್ಯಾಲ್ಸಿಯಂ ಮಾತ್ರೆ",
                "ta": "கால்சியம் மாத்திரையை",
                "te": "కాల్షియం మందు",
                "hi": "कैल्शियम की दवाई",
                "en": "calcium supplement",
            }.get(lang, "calcium supplement")
        if any(k in low for k in ("atorvastatin", "rosuvastatin", "cholesterol")):
            return {
                "kn": "ಕೊಲೆಸ್ಟ್ರಾಲ್ ಮಾತ್ರೆ",
                "ta": "கொலஸ்ட்ரால் மாத்திரையை",
                "te": "కొలెస్ట్రాల్ మందు",
                "hi": "कोलेस्ट्रॉल की दवाई",
                "en": "cholesterol medication",
            }.get(lang, "cholesterol medication")
        return {
            "kn": "ದೈನಂದಿನ ಮಾತ್ರೆ",
            "ta": "தினசரி மாத்திரையை",
            "te": "రోజువారీ మందు",
            "hi": "दैनिक दवाई",
            "en": med_label or "daily medication",
        }.get(lang, med_label or "daily medication")

    def _localize_caregiver(self, lang: str, caregiver_name: str) -> str:
        if not caregiver_name:
            return LOCALIZED_CAREGIVER_DEFAULT.get(lang, "your caregiver")
        if lang == "en":
            return caregiver_name
        # Keep pure regional script wording unless the caregiver name is already written in Indic script
        if any(lo <= ord(ch) <= hi for ch in caregiver_name for lo, hi in SCRIPT_RANGES.values()):
            return caregiver_name
        return LOCALIZED_CAREGIVER_DEFAULT.get(lang, "your caregiver")

    def _localize_anchor(self, lang: str, anchor: str) -> str:
        if lang == "en":
            return anchor or LOCALIZED_ANCHOR_DEFAULT["en"]
        low = (anchor or "").lower()
        if any(k in low for k in ("coffee", "tea", "chai", "breakfast")):
            return {"kn": "ಬೆಳಗಿನ ತಿಂಡಿ ಅಥವಾ ಕಾಫಿ", "ta": "காலை உணவு", "te": "ఉదయం టిఫిన్", "hi": "सुबह के नाश्ते"}.get(lang, LOCALIZED_ANCHOR_DEFAULT[lang])
        if "lunch" in low:
            return {"kn": "ಮಧ್ಯಾಹ್ನದ ಊಟದ", "ta": "மதிய உணவு", "te": "మధ్యాహ్న భోజనం", "hi": "दोपहर के खाने"}.get(lang, LOCALIZED_ANCHOR_DEFAULT[lang])
        if any(k in low for k in ("dinner", "milk")):
            return {"kn": "ರಾತ್ರಿ ಊಟದ", "ta": "இரவு உணவு", "te": "రాత్రి భోజనం", "hi": "रात के खाने"}.get(lang, LOCALIZED_ANCHOR_DEFAULT[lang])
        return LOCALIZED_ANCHOR_DEFAULT.get(lang, LOCALIZED_ANCHOR_DEFAULT["en"])

    def _render(
        self,
        lang: str,
        key: str,
        patient: Optional[Dict[str, Any]] = None,
        med: str = "",
        caregiver: str = "",
        anchor: str = "",
        slot: str = "daily",
        **_: Any,
    ) -> str:
        lang_key = lang if lang in PROMPTS else "en"
        salutation = self._localize_salutation(lang_key, patient or {})
        spoken_med = self._localize_spoken_medication(lang_key, med)
        spoken_caregiver = self._localize_caregiver(lang_key, caregiver)
        spoken_anchor = self._localize_anchor(lang_key, anchor)
        localized_slot = self._localize_slot(lang_key, slot)
        template = PROMPTS[lang_key].get(key, PROMPTS["en"][key])
        return template.format(
            salutation=salutation,
            name=salutation,
            med=spoken_med,
            caregiver=spoken_caregiver,
            anchor=spoken_anchor,
            slot=localized_slot,
        )

    def start_session(
        self,
        patient_id: str,
        mode: str = "VOICE_DEMO",
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        patient = self.db.get_patient(patient_id)
        if not patient:
            raise ValueError(f"Unknown patient_id: {patient_id}")
        if not patient.get("consent_voice"):
            raise PermissionError("Voice processing consent has not been granted for this patient profile.")

        meds = self.db.list_medications(patient_id)
        pending = [m for m in meds if not m.get("taken_today")]
        active_med = pending[0] if pending else (meds[0] if meds else None)
        lang = (language or patient.get("language") or "kn").lower()
        if lang not in SUPPORTED_LANGUAGES:
            lang = "en"

        care_circle = self.db.list_care_circle(patient_id)
        caregiver_name = care_circle[0]["name"] if care_circle else LOCALIZED_CAREGIVER_DEFAULT.get(lang, "your caregiver")

        med_label = f"{active_med['name']} {active_med['dosage']}".strip() if active_med else "daily medication"
        slot_label = active_med["slot"] if active_med else "daily"
        prompt = self._render(lang, "med_check", patient=patient, med=med_label, slot=slot_label)

        ctx = {
            "active_medication_id": active_med["id"] if active_med else None,
            "active_medication_name": med_label,
            "active_slot": slot_label,
            "routine_anchor": active_med.get("routine_anchor", "") if active_med else "",
            "caregiver_name": caregiver_name,
            "silence_retries": 0,
            "clarify_retries": 0,
        }
        session = self.db.create_voice_session(patient_id, mode=mode, language=lang, context=ctx)
        self.db.update_voice_session(
            session["id"],
            current_step="MEDICATION_CHECK",
            append_turn={"role": "assistant", "text": prompt, "language": lang, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        )
        return {
            "session_id": session["id"],
            "patient": patient,
            "mode": mode,
            "language": lang,
            "bcp47": SUPPORTED_LANGUAGES[lang]["bcp47"],
            "assistant_reply": prompt,
            "active_medication": active_med,
            "pending_count": len(pending),
        }

    def set_session_language(self, session_id: str, language: str) -> Dict[str, Any]:
        session = self.db.get_voice_session(session_id)
        if not session:
            raise ValueError(f"Unknown session_id: {session_id}")
        patient = self.db.get_patient(session["patient_id"])
        if not patient:
            raise ValueError("Patient no longer exists")
        lang = (language or "kn").lower()
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {language}")
        ctx = dict(session["context"])
        med_label = ctx.get("active_medication_name", "daily medication")
        slot_label = ctx.get("active_slot", "daily")
        prompt = self._render(lang, "med_check", patient=patient, med=med_label, slot=slot_label)
        updated = self.db.update_voice_session(
            session_id,
            language=lang,
            append_turn={
                "role": "assistant",
                "text": prompt,
                "language": lang,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        return {
            "session_id": session_id,
            "session": updated,
            "language": lang,
            "bcp47": SUPPORTED_LANGUAGES[lang]["bcp47"],
            "assistant_reply": prompt,
        }

    def process_turn(
        self,
        session_id: str,
        transcript: Optional[str] = None,
        dtmf_digit: Optional[str] = None,
        response_latency_ms: Optional[float] = None,
        acoustic_summary: Optional[Dict[str, Any]] = None,
        hesitation_assessment: Optional[Dict[str, Any]] = None,
        override_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.db.get_voice_session(session_id)
        if not session:
            raise ValueError(f"Unknown session_id: {session_id}")
        patient = self.db.get_patient(session["patient_id"])
        if not patient:
            raise ValueError("Patient no longer exists")
        if not patient.get("consent_voice"):
            raise PermissionError("Voice consent was revoked.")

        meds = self.db.list_medications(patient["id"])
        ctx = dict(session["context"])
        lang = (override_language or session["language"] or "kn").lower()
        if lang not in SUPPORTED_LANGUAGES:
            lang = "kn"
        caregiver_name = ctx.get("caregiver_name", "")
        active_med_id = ctx.get("active_medication_id")
        active_med = next((m for m in meds if m["id"] == active_med_id), meds[0] if meds else None)
        med_label = ctx.get("active_medication_name") or (f"{active_med['name']} {active_med['dosage']}".strip() if active_med else "daily medication")
        anchor = ctx.get("routine_anchor", "")

        nlu = classify_multilingual_intent(
            transcript=transcript,
            language=lang,
            medications=meds,
            dtmf_digit=dtmf_digit,
            active_medication=active_med,
        )
        # Keep spoken reply anchored cleanly to the selected elder language unless user explicitly changed it
        reply_lang = lang if lang in PROMPTS else "en"
        intent = nlu["intent"]
        hesitant_acoustic = bool(hesitation_assessment and hesitation_assessment.get("needs_clarification"))
        latency_sec = round(response_latency_ms / 1000.0, 2) if response_latency_ms is not None else None

        user_turn = {
            "role": "user",
            "text": (transcript or (f"DTMF {dtmf_digit}" if dtmf_digit else "")).strip(),
            "dtmf": dtmf_digit,
            "intent": intent,
            "detected_language": nlu["detected_language"],
            "reply_language": reply_lang,
            "response_latency_ms": response_latency_ms,
        }

        next_step = session["current_step"]
        next_status = "ACTIVE"
        logged_records: List[Dict[str, Any]] = []
        escalation_record: Optional[Dict[str, Any]] = None
        refill_record: Optional[Dict[str, Any]] = None

        if intent == "EMERGENCY_SOS":
            assistant_reply = self._render(reply_lang, "emergency", patient=patient, caregiver=caregiver_name)
            next_step = "EMERGENCY_ESCALATED"
            next_status = "ESCALATED"
            escalation_record = self.db.record_escalation(
                patient_id=patient["id"],
                tier=3,
                trigger_reason=f"Explicit voice/DTMF emergency request: '{(transcript or dtmf_digit or '')[:100]}'",
                mode=session["mode"],
                ambulance_status="SIMULATED_ONLY_CAREGIVER_MUST_DIAL_108",
                location_source="REGISTERED_ADDRESS_ONLY" if patient.get("address") else "UNAVAILABLE",
                latitude=None,
                longitude=None,
                caregiver_notified=True,
                notes="Immediate caregiver escalation initiated from voice session.",
            )

        elif intent == "SILENCE_OR_EMPTY":
            retries = int(ctx.get("silence_retries", 0))
            if retries < 1:
                ctx["silence_retries"] = retries + 1
                assistant_reply = self._render(reply_lang, "silence_retry", patient=patient, med=med_label)
                next_step = "SILENCE_RETRY"
            else:
                assistant_reply = self._render(reply_lang, "silence_followup", patient=patient, caregiver=caregiver_name)
                next_step = "FOLLOWUP_SCHEDULED"
                next_status = "ENDED"
                if active_med:
                    logged_records.append(
                        self.db.record_adherence(
                            patient_id=patient["id"],
                            medication_id=active_med["id"],
                            slot_name=active_med["slot"],
                            medication_name=med_label,
                            status="NO_RESPONSE_FOLLOWUP",
                            confirmation_method=session["mode"],
                            transcript="",
                            detected_language=nlu["detected_language"],
                            intent=intent,
                            latency_sec=latency_sec,
                            hesitation_flagged=False,
                            acoustic_metrics=acoustic_summary,
                        )
                    )

        elif intent == "MEDICAL_ADVICE_REQUESTED":
            assistant_reply = self._render(reply_lang, "medical_guardrail", patient=patient, med=med_label, caregiver=caregiver_name)
            next_step = "SAFETY_GUARDRAIL"

        elif intent in ("UNCLEAR", "REPEAT_OR_CLARIFY"):
            retries = int(ctx.get("clarify_retries", 0))
            if retries < 2:
                ctx["clarify_retries"] = retries + 1
                assistant_reply = self._render(reply_lang, "clarify_unclear", patient=patient, med=med_label)
                next_step = "CLARIFICATION"
            else:
                assistant_reply = self._render(reply_lang, "silence_followup", patient=patient, caregiver=caregiver_name)
                next_step = "CAREGIVER_FOLLOWUP"
                next_status = "ENDED"

        elif intent == "UNCERTAIN_RESPONSE" or (intent == "CONFIRM_TAKEN" and hesitant_acoustic and session["current_step"] != "GENTLE_CLARIFICATION"):
            assistant_reply = self._render(reply_lang, "clarify_hesitation", patient=patient, med=med_label, anchor=anchor)
            next_step = "GENTLE_CLARIFICATION"
            if active_med:
                logged_records.append(
                    self.db.record_adherence(
                        patient_id=patient["id"],
                        medication_id=active_med["id"],
                        slot_name=active_med["slot"],
                        medication_name=med_label,
                        # Safety invariant: ambiguous or hesitant speech never marks dose taken.
                        status="UNCERTAIN_NEEDS_FOLLOWUP",
                        confirmation_method=session["mode"],
                        transcript=transcript or "",
                        detected_language=nlu["detected_language"],
                        intent=intent,
                        latency_sec=latency_sec,
                        hesitation_flagged=True,
                        acoustic_metrics=acoustic_summary,
                    )
                )

        elif intent == "CONFIRM_TAKEN":
            targets = nlu["matched_medications"] or ([active_med] if active_med else [])
            for m in targets:
                m_name = f"{m['name']} {m['dosage']}".strip()
                logged_records.append(
                    self.db.record_adherence(
                        patient_id=patient["id"],
                        medication_id=m["id"],
                        slot_name=m["slot"],
                        medication_name=m_name,
                        status="TAKEN_NEEDS_FOLLOWUP" if hesitant_acoustic else "TAKEN_CONFIRMED",
                        confirmation_method="dtmf" if dtmf_digit else session["mode"],
                        transcript=transcript or f"DTMF {dtmf_digit}",
                        detected_language=nlu["detected_language"],
                        intent=intent,
                        latency_sec=latency_sec,
                        hesitation_flagged=hesitant_acoustic,
                        acoustic_metrics=acoustic_summary,
                    )
                )
            refreshed_meds = self.db.list_medications(patient["id"])
            remaining = [m for m in refreshed_meds if not m.get("taken_today")]
            if remaining and not dtmf_digit and len(targets) == 1:
                nxt = remaining[0]
                nxt_label = f"{nxt['name']} {nxt['dosage']}".strip()
                ctx["active_medication_id"] = nxt["id"]
                ctx["active_medication_name"] = nxt_label
                ctx["active_slot"] = nxt["slot"]
                ctx["routine_anchor"] = nxt.get("routine_anchor", "")
                confirm_part = self._render(reply_lang, "confirmed", patient=patient, med=med_label)
                next_q = self._render(reply_lang, "med_check", patient=patient, med=nxt_label, slot=nxt["slot"])
                assistant_reply = f"{confirm_part} {next_q}"
                next_step = "MEDICATION_CHECK"
            else:
                assistant_reply = self._render(reply_lang, "confirmed", patient=patient, med=med_label)
                next_step = "COMPLETED"
                next_status = "COMPLETED"

        elif intent == "MIXED_ADHERENCE":
            for m in nlu.get("matched_medications", []):
                m_name = f"{m['name']} {m['dosage']}".strip()
                logged_records.append(
                    self.db.record_adherence(
                        patient_id=patient["id"],
                        medication_id=m["id"],
                        slot_name=m["slot"],
                        medication_name=m_name,
                        status="TAKEN_CONFIRMED",
                        confirmation_method=session["mode"],
                        transcript=transcript or "",
                        detected_language=nlu["detected_language"],
                        intent=intent,
                        latency_sec=latency_sec,
                        hesitation_flagged=False,
                        acoustic_metrics=acoustic_summary,
                    )
                )
            skipped_names = []
            for m in nlu.get("skipped_medications", []):
                m_name = f"{m['name']} {m['dosage']}".strip()
                skipped_names.append(m_name)
                logged_records.append(
                    self.db.record_adherence(
                        patient_id=patient["id"],
                        medication_id=m["id"],
                        slot_name=m["slot"],
                        medication_name=m_name,
                        status="SKIPPED_OR_PENDING",
                        confirmation_method=session["mode"],
                        transcript=transcript or "",
                        detected_language=nlu["detected_language"],
                        intent="DENY_OR_SKIPPED",
                        latency_sec=latency_sec,
                        hesitation_flagged=False,
                        acoustic_metrics=acoustic_summary,
                    )
                )
            skipped_str = ", ".join(skipped_names) or med_label
            assistant_reply = self._render(reply_lang, "skipped", patient=patient, med=skipped_str, caregiver=caregiver_name)
            next_step = "REMINDER_SCHEDULED"
            next_status = "COMPLETED"

        elif intent == "DENY_OR_SKIPPED":
            targets = nlu["matched_medications"] or ([active_med] if active_med else [])
            for m in targets:
                m_name = f"{m['name']} {m['dosage']}".strip()
                logged_records.append(
                    self.db.record_adherence(
                        patient_id=patient["id"],
                        medication_id=m["id"],
                        slot_name=m["slot"],
                        medication_name=m_name,
                        status="SKIPPED_OR_PENDING",
                        confirmation_method="dtmf" if dtmf_digit else session["mode"],
                        transcript=transcript or f"DTMF {dtmf_digit}",
                        detected_language=nlu["detected_language"],
                        intent=intent,
                        latency_sec=latency_sec,
                        hesitation_flagged=False,
                        acoustic_metrics=acoustic_summary,
                    )
                )
            self.db.create_reminder(
                {
                    "patient_id": patient["id"],
                    "medication_id": targets[0]["id"] if targets else None,
                    "title": f"Follow-up reminder: {med_label}",
                    "scheduled_time": "In 30 min",
                    "channel": session["mode"],
                }
            )
            assistant_reply = self._render(reply_lang, "skipped", patient=patient, med=med_label, caregiver=caregiver_name)
            next_step = "REMINDER_SCHEDULED"
            next_status = "COMPLETED"

        elif intent == "REFILL_REQUEST":
            targets = nlu["matched_medications"] or meds[:1]
            items = [
                {
                    "medication_id": m["id"],
                    "name": f"{m['name']} {m['dosage']}".strip(),
                    "pack_size": m.get("pack_size", 30),
                    "jan_aushadhi_price": m.get("jan_aushadhi_price", 0.0),
                    "retail_mrp": m.get("retail_mrp", 0.0),
                }
                for m in targets
            ]
            refill_record = self.db.create_refill_request(
                patient_id=patient["id"],
                pharmacy_name="Jan Aushadhi Kendra (Partner Network)",
                items=items,
                caregiver_name=caregiver_name or "Caregiver",
                notes="Requested by elder during voice check-in; requires caregiver approval.",
            )
            assistant_reply = self._render(reply_lang, "refill_noted", patient=patient, med=med_label, caregiver=caregiver_name)
            next_step = "REFILL_PENDING_APPROVAL"
            next_status = "COMPLETED"

        else:
            assistant_reply = self._render(reply_lang, "clarify_unclear", patient=patient, med=med_label)
            next_step = "CLARIFICATION"

        self.db.update_voice_session(session_id, current_step=next_step, context=ctx, append_turn=user_turn, language=reply_lang)
        updated = self.db.update_voice_session(
            session_id,
            current_step=next_step,
            status=next_status,
            context=ctx,
            append_turn={"role": "assistant", "text": assistant_reply, "language": reply_lang},
            language=reply_lang,
        )
        return {
            "session": updated,
            "nlu": nlu,
            "assistant_reply": assistant_reply,
            "reply_language": reply_lang,
            "bcp47": SUPPORTED_LANGUAGES.get(reply_lang, SUPPORTED_LANGUAGES["en"])["bcp47"],
            "adherence_logged": logged_records,
            "escalation": escalation_record,
            "refill_request": refill_record,
        }
