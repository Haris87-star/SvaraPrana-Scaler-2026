"""
SvaraPrana (स्वरप्राण) - Zero-GPL Multilingual Text & Phoneme Frontend
Provides language-specific normalization, natural sentence boundary phrasing,
zero-GPL English -> Kokoro IPA conversion (Apache-2.0 Misaki lexicons + rules),
and stress-aware Hindi Devanagari -> Kokoro IPA conversion across strictly 5 languages:
Kannada (kn), Tamil (ta), Telugu (te), Hindi (hi), English (en).
"""

from __future__ import annotations

import importlib.resources
import json
import re
import threading
import unicodedata
from typing import Dict, List, Optional, Tuple

_LEXICON_LOCK = threading.Lock()
_EN_LEXICON: Optional[Dict[str, str]] = None

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def int_to_english_words(n: int) -> str:
    """Converts integer (0..999999) to spoken English words without LGPL dependencies."""
    if n < 0:
        return "minus " + int_to_english_words(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS[t] + (f" {_EN_ONES[r]}" if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES[h]} hundred" + (f" {int_to_english_words(r)}" if r else "")
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{int_to_english_words(th)} thousand" + (f" {int_to_english_words(r)}" if r else "")
    return " ".join(_EN_ONES[int(d)] for d in str(n))


_KN_0_19 = (
    "ಸೊನ್ನೆ", "ಒಂದು", "ಎರಡು", "ಮೂರು", "ನಾಲ್ಕು", "ಐದು", "ಆರು", "ಏಳು", "ಎಂಟು", "ಒಂಬತ್ತು",
    "ಹತ್ತು", "ಹನ್ನೊಂದು", "ಹನ್ನೆರಡು", "ಹದಿಮೂರು", "ಹದಿನಾಲ್ಕು", "ಹದಿನೈದು", "ಹದಿನಾರು",
    "ಹದಿನೇಳು", "ಹದಿನೆಂಟು", "ಹತ್ತೊಂಬತ್ತು",
)
_KN_TENS = {20: "ಇಪ್ಪತ್ತು", 30: "ಮೂವತ್ತು", 40: "ನಲವತ್ತು", 50: "ಐವತ್ತು", 60: "ಅರವತ್ತು", 70: "ಎಪ್ಪತ್ತು", 80: "ಎಂಬತ್ತು", 90: "ತೊಂಬತ್ತು"}
_KN_TENS_JOIN = {20: "ಇಪ್ಪತ್ತ", 30: "ಮೂವತ್ತ", 40: "ನಲವತ್ತ", 50: "ಐವತ್ತ", 60: "ಅರವತ್ತ", 70: "ಎಪ್ಪತ್ತ", 80: "ಎಂಬತ್ತ", 90: "ತೊಂಬತ್ತ"}
_KN_HUNDREDS = {1: "ನೂರು", 2: "ಇನ್ನೂರು", 3: "ಮುನ್ನೂರು", 4: "ನಾಲ್ಕು ನೂರು", 5: "ಐನೂರು", 6: "ಆರು ನೂರು", 7: "ಏಳು ನೂರು", 8: "ಎಂಟು ನೂರು", 9: "ಒಂಬತ್ತು ನೂರು"}
_KN_HUNDREDS_JOIN = {1: "ನೂರಾ", 2: "ಇನ್ನೂರ", 3: "ಮುನ್ನೂರ", 4: "ನಾಲ್ಕು ನೂರ", 5: "ಐನೂರ", 6: "ಆರು ನೂರ", 7: "ಏಳು ನೂರ", 8: "ಎಂಟು ನೂರ", 9: "ಒಂಬತ್ತು ನೂರ"}

_TA_0_19 = (
    "பூஜ்ஜியம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது",
    "பத்து", "பதினொன்று", "பன்னிரண்டு", "பதிமூன்று", "பதினான்கு", "பதினைந்து", "பதினாறு",
    "பதினேழு", "பதினெட்டு", "பத்தொன்பது",
)
_TA_TENS = {20: "இருபது", 30: "முப்பது", 40: "நாற்பது", 50: "ஐம்பது", 60: "அறுபது", 70: "எழுபது", 80: "எண்பது", 90: "தொண்ணூறு"}
_TA_TENS_JOIN = {20: "இருபத்து", 30: "முப்பத்து", 40: "நாற்பத்து", 50: "ஐம்பத்து", 60: "அறுபத்து", 70: "எழுபத்து", 80: "எண்பத்து", 90: "தொண்ணூற்று"}
_TA_HUNDREDS = {1: "நூறு", 2: "இருநூறு", 3: "முந்நூறு", 4: "நானூறு", 5: "ஐந்நூறு", 6: "அறுநூறு", 7: "எழுநூறு", 8: "எண்ணூறு", 9: "தொள்ளாயிரம்"}
_TA_HUNDREDS_JOIN = {1: "நூற்று", 2: "இருநூற்று", 3: "முந்நூற்று", 4: "நானூற்று", 5: "ஐந்நூற்று", 6: "அறுநூற்று", 7: "எழுநூற்று", 8: "எண்ணூற்று", 9: "தொள்ளாயிரத்து"}

_TE_0_19 = (
    "సున్నా", "ఒకటి", "రెండు", "మూడు", "నాలుగు", "ఐదు", "ఆరు", "ఏడు", "ఎనిమిది", "తొమ్మిది",
    "పది", "పదకొండు", "పన్నెండు", "పదమూడు", "పద్నాలుగు", "పదిహేను", "పదహారు",
    "పదిహేడు", "పద్దెనిమిది", "పంతొమ్మిది",
)
_TE_TENS = {20: "ఇరవై", 30: "ముప్పై", 40: "నలభై", 50: "యాభై", 60: "అరవై", 70: "డెబ్బై", 80: "ఎనభై", 90: "తొంభై"}
_TE_HUNDREDS = {1: "వంద", 2: "రెండు వందలు", 3: "మూడు వందలు", 4: "నాలుగు వందలు", 5: "ఐదు వందలు", 6: "ఆరు వందలు", 7: "ఏడు వందలు", 8: "ఎనిమిది వందలు", 9: "తొమ్మిది వందలు"}
_TE_HUNDREDS_JOIN = {1: "నూట", 2: "రెండు వందల", 3: "మూడు వందల", 4: "నాలుగు వందల", 5: "ఐదు వందల", 6: "ఆరు వందల", 7: "ఏడు వందల", 8: "ఎనిమిది వందల", 9: "తొమ్మిది వందల"}

_HI_0_99: Dict[int, str] = {
    0: "शून्य", 1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पांच", 6: "छह", 7: "सात", 8: "आठ", 9: "नौ",
    10: "दस", 11: "ग्यारह", 12: "बारह", 13: "तेरह", 14: "चौदह", 15: "पंद्रह", 16: "सोलह", 17: "सत्रह", 18: "अठारह", 19: "उन्नीस",
    20: "बीस", 21: "इक्कीस", 22: "बाईस", 23: "तेईस", 24: "चौबीस", 25: "पच्चीस", 26: "छब्बीस", 27: "सत्ताईस", 28: "अट्ठाईस", 29: "उनतीस",
    30: "तीस", 31: "इकतीस", 32: "बत्तीस", 33: "तैंतीस", 34: "चौंतीस", 35: "पैंतीस", 36: "छत्तीस", 37: "सैंतीस", 38: "अड़तीस", 39: "उनतालीस",
    40: "चालीस", 45: "पैंतालीस", 50: "पचास", 55: "पचपन", 60: "साठ", 65: "पैंसठ", 70: "सत्तर", 75: "पचहत्तर", 80: "अस्सी", 85: "पचासी", 90: "नब्बे", 95: "पचानवे",
}


def number_to_language_words(num_str: str, lang: str) -> str:
    """Converts numbers (0..999 cleanly, arbitrary integer digit fallback) into spoken language words."""
    try:
        val = int(num_str)
    except ValueError:
        return num_str

    if lang == "en":
        return int_to_english_words(val)

    if val < 0:
        return number_to_language_words(str(-val), lang)

    if lang == "hi":
        if val in _HI_0_99:
            return _HI_0_99[val]
        if 20 < val < 100:
            t, r = divmod(val, 10)
            tens_name = _HI_0_99.get(t * 10, "")
            return f"{tens_name} {_HI_0_99[r]}".strip()
        if 100 <= val < 1000:
            h, r = divmod(val, 100)
            base = f"{_HI_0_99[h]} सौ"
            return f"{base} {number_to_language_words(str(r), 'hi')}" if r else base
        return " ".join(_HI_0_99[int(ch)] for ch in str(val))

    if lang == "kn":
        if val < 20:
            return _KN_0_19[val]
        if val < 100:
            t, r = divmod(val, 10)
            return _KN_TENS[t * 10] if r == 0 else f"{_KN_TENS_JOIN[t * 10]} {_KN_0_19[r]}"
        if val < 1000:
            h, r = divmod(val, 100)
            return _KN_HUNDREDS[h] if r == 0 else f"{_KN_HUNDREDS_JOIN[h]} {number_to_language_words(str(r), 'kn')}"
        return " ".join(_KN_0_19[int(ch)] for ch in str(val))

    if lang == "ta":
        if val < 20:
            return _TA_0_19[val]
        if val < 100:
            t, r = divmod(val, 10)
            return _TA_TENS[t * 10] if r == 0 else f"{_TA_TENS_JOIN[t * 10]} {_TA_0_19[r]}"
        if val < 1000:
            h, r = divmod(val, 100)
            return _TA_HUNDREDS[h] if r == 0 else f"{_TA_HUNDREDS_JOIN[h]} {number_to_language_words(str(r), 'ta')}"
        return " ".join(_TA_0_19[int(ch)] for ch in str(val))

    if lang == "te":
        if val < 20:
            return _TE_0_19[val]
        if val < 100:
            t, r = divmod(val, 10)
            return _TE_TENS[t * 10] if r == 0 else f"{_TE_TENS[t * 10]} {_TE_0_19[r]}"
        if val < 1000:
            h, r = divmod(val, 100)
            return _TE_HUNDREDS[h] if r == 0 else f"{_TE_HUNDREDS_JOIN[h]} {number_to_language_words(str(r), 'te')}"
        return " ".join(_TE_0_19[int(ch)] for ch in str(val))

    return num_str


_UNIT_MAP: Dict[str, Dict[str, str]] = {
    "en": {"mg": "milligrams", "ml": "milliliters", "mcg": "micrograms", "iu": "units"},
    "hi": {"mg": "मिलीग्राम", "ml": "मिलीलीटर", "mcg": "माइक्रोग्राम", "iu": "यूनिट"},
    "kn": {"mg": "ಮಿಲಿಗ್ರಾಂ", "ml": "ಮಿಲಿಲೀಟರ್", "mcg": "ಮೈಕ್ರೋಗ್ರಾಂ", "iu": "ಯೂನಿಟ್"},
    "ta": {"mg": "மில்லிகிராம்", "ml": "மில்லிலிட்டர்", "mcg": "மைக்ரோகிராம்", "iu": "யூனிட்"},
    "te": {"mg": "మిల్లీగ్రామ్", "ml": "మిల్లీలీటర్", "mcg": "మైక్రోగ్రామ్", "iu": "యూనిట్"},
}

_ABBR_EXPANSIONS: Dict[str, Dict[str, str]] = {
    "en": {"dr": "Doctor", "bp": "blood pressure", "tab": "tablet", "tabs": "tablets", "cap": "capsule", "od": "once daily", "bd": "twice daily"},
    "hi": {"dr": "डॉक्टर", "bp": "ब्लड प्रेशर", "tab": "गोली", "tabs": "गोलियां", "cap": "कैप्सूल"},
    "kn": {"dr": "ಡಾಕ್ಟರ್", "bp": "ರಕ್ತದೊತ್ತಡ", "tab": "ಮಾತ್ರೆ", "tabs": "ಮಾತ್ರೆಗಳು", "cap": "ಕ್ಯಾಪ್ಸೂಲ್"},
    "ta": {"dr": "டாக்டர்", "bp": "இரத்த அழுத்தம்", "tab": "மாத்திரை", "tabs": "மாத்திரைகள்", "cap": "கேப்சூல்"},
    "te": {"dr": "డాక్టర్", "bp": "రక్తపోటు", "tab": "మాత్ర", "tabs": "మాత్రలు", "cap": "క్యాప్సూల్"},
}

_INDIC_MEDICINE_PHONETICS: Dict[str, Dict[str, str]] = {
    "metformin": {"kn": "ಮೆಟ್‌ಫಾರ್ಮಿನ್", "ta": "மெட்ஃபார்மின்", "te": "మెట్‌ఫార్మిన్", "hi": "मेटफ़ॉर्मिन"},
    "amlodipine": {"kn": "ಆಮ್ಲೋಡಿಪಿನ್", "ta": "ஆம்லோடிபின்", "te": "ఆమ్లోడిపిన్", "hi": "एम्लोडिपिन"},
    "atorvastatin": {"kn": "ಅಟೋರ್ವಾಸ್ಟಾಟಿನ್", "ta": "அடோர்வாஸ்டாடின்", "te": "అటోర్వాస్టాటిన్", "hi": "एटोरवास्टेटिन"},
    "glimepiride": {"kn": "ಗ್ಲಿಮೆಪಿರೈಡ್", "ta": "கிளிமெபிரைட்", "te": "గ్లిమెపిరైడ్", "hi": "ग्लिमेपिराइड"},
    "paracetamol": {"kn": "ಪ್ಯಾರಾಸಿಟಮಾಲ್", "ta": "பாராசிட்டமால்", "te": "పారాసిటమాల్", "hi": "पैरासिटामोल"},
    "losartan": {"kn": "ಲೋಸಾರ್ಟನ್", "ta": "லோசார்டன்", "te": "లోసార్టన్", "hi": "लोसार्टन"},
    "aspirin": {"kn": "ಆಸ್ಪಿರಿನ್", "ta": "ஆஸ்பிரின்", "te": "ఆస్పిరిన్", "hi": "एस्पिरिन"},
    "insulin": {"kn": "ಇನ್ಸುಲಿನ್", "ta": "இன்சுலின்", "te": "ఇన్సులిన్", "hi": "इंसुलिन"},
    "telmisartan": {"kn": "ಟೆಲ್ಮಿಸಾರ್ಟನ್", "ta": "டெல்மிசார்டன்", "te": "టెల్మిసార్టన్", "hi": "टेल्मिसार्टन"},
    "pantoprazole": {"kn": "ಪ್ಯಾಂಟೋಪ್ರಜೋಲ್", "ta": "பான்டோபிரசோல்", "te": "పాంటోప్రజోల్", "hi": "पैंटोप्राजोल"},
    "amoxicillin": {"kn": "ಅಮೋಕ್ಸಿಸಿಲಿನ್", "ta": "அமாக்சிசிலின்", "te": "అమోక్సిసిలిన్", "hi": "अमोक्सिसिलिन"},
    "thyroxine": {"kn": "ಥೈರಾಕ್ಸಿನ್", "ta": "தைராக்சின்", "te": "థైరాక్సిన్", "hi": "थायरोक्सिन"},
    "calcium": {"kn": "ಕ್ಯಾಲ್ಸಿಯಂ", "ta": "கால்சியம்", "te": "కాల్షియం", "hi": "कैल्शियम"},
    "shelcal": {"kn": "ಶೆಲ್‌ಕ್ಯಾಲ್", "ta": "ஷெல்கால்", "te": "షెల్‌కాల్", "hi": "शेलकैल"},
    "vitamin": {"kn": "ವಿಟಮಿನ್", "ta": "வைட்டமின்", "te": "విటమిన్", "hi": "विटामिन"},
    "svaraprana": {"kn": "ಸ್ವರಪ್ರಾಣ", "ta": "ஸ்வரபிராண", "te": "స్వరప్రాణ", "hi": "स्वरप्राण"},
    "jan aushadhi": {"kn": "ಜನ್ ಔಷಧಿ", "ta": "ஜன் ஔஷதி", "te": "జన్ ఔషధి", "hi": "जन औषधि"},
}


def _format_spoken_time(hour_s: str, min_s: str, ampm: str, lang: str) -> str:
    h = int(hour_s)
    m = int(min_s)
    period = ampm.upper() if ampm else ("AM" if 4 <= h < 12 else ("PM" if h >= 12 else ""))
    h12 = h if 1 <= h <= 12 else (12 if h % 12 == 0 else h % 12)
    hw = number_to_language_words(str(h12), lang)
    mw = number_to_language_words(str(m), lang) if m > 0 else ""

    if lang == "en":
        tag = "a.m." if period == "AM" else ("p.m." if period == "PM" else "")
        return f"{hw} {mw} {tag}".replace("  ", " ").strip()

    if lang == "hi":
        slot = "सुबह" if period == "AM" or (5 <= h < 12) else ("दोपहर" if 12 <= h < 16 else ("शाम" if 16 <= h < 20 else "रात"))
        return f"{slot} {hw} बजकर {mw} मिनट" if m > 0 else f"{slot} {hw} बजे"

    if lang == "kn":
        slot = "ಬೆಳಗ್ಗೆ" if period == "AM" or (5 <= h < 12) else ("ಮಧ್ಯಾಹ್ನ" if 12 <= h < 16 else ("ಸಂಜೆ" if 16 <= h < 20 else "ರಾತ್ರಿ"))
        return f"{slot} {hw} ಗಂಟೆ {mw} ನಿಮಿಷ" if m > 0 else f"{slot} {hw} ಗಂಟೆಗೆ"

    if lang == "ta":
        slot = "காலை" if period == "AM" or (5 <= h < 12) else ("மதியம்" if 12 <= h < 16 else ("மாலை" if 16 <= h < 20 else "இரவு"))
        return f"{slot} {hw} மணி {mw} நிமிடம்" if m > 0 else f"{slot} {hw} மணிக்கு"

    if lang == "te":
        slot = "ఉదయం" if period == "AM" or (5 <= h < 12) else ("మధ్యాహ్నం" if 12 <= h < 16 else ("సాయంత్రం" if 16 <= h < 20 else "రాత్రి"))
        return f"{slot} {hw} గంటల {mw} నిమిషాలకు" if m > 0 else f"{slot} {hw} గంటలకు"

    return f"{hw} {mw}".strip()


_DECIMAL_WORD = {"en": "point", "hi": "दशमलव", "kn": "ಪಾಯಿಂಟ್", "ta": "புள்ளி", "te": "పాయింట్"}


def normalize_medication_text(text: str, lang: str) -> str:
    """Applies rich language-specific healthcare text normalization while keeping native expressions intact."""
    clean = unicodedata.normalize("NFC", text or "").strip()
    if not clean:
        return ""

    # Preserve pause cues cleanly before stripping extraneous UI symbols
    clean = clean.replace("•", ", ").replace("·", ", ").replace("—", ", ").replace("–", ", ")
    clean = re.sub(r"[()\[\]]", " ", clean)
    clean = re.sub(r"\b(\d+(?:\.\d+)?)\s*(mg|ml|mcg|iu)\b", lambda m: f"{m.group(1)} {m.group(2).lower()}", clean, flags=re.IGNORECASE)

    # Spoken time normalization (08:00 AM, 20:30, 8:15 pm)
    clean = re.sub(
        r"\b(\d{1,2}):(\d{2})\s*(AM|PM|am|pm|a\.m\.|p\.m\.)?\b",
        lambda m: _format_spoken_time(m.group(1), m.group(2), (m.group(3) or "").replace(".", ""), lang),
        clean,
    )

    # Expand medical abbreviations carefully
    abbr_map = _ABBR_EXPANSIONS.get(lang, _ABBR_EXPANSIONS["en"])
    for abbr, expansion in abbr_map.items():
        clean = re.sub(rf"\b{re.escape(abbr)}\.?\b", expansion, clean, flags=re.IGNORECASE)

    # Expand units
    unit_table = _UNIT_MAP.get(lang, _UNIT_MAP["en"])
    for unit_key, spoken_unit in unit_table.items():
        clean = re.sub(rf"\b{unit_key}\b", spoken_unit, clean, flags=re.IGNORECASE)

    # Spoken decimal dosages (e.g. 2.5 -> two point five / ढाई-style decimal readout)
    dec_word = _DECIMAL_WORD.get(lang, "point")
    clean = re.sub(
        r"\b(\d+)\.(\d+)\b",
        lambda m: f"{number_to_language_words(m.group(1), lang)} {dec_word} "
        + " ".join(number_to_language_words(ch, lang) for ch in m.group(2)),
        clean,
    )

    # Localized phonetic medicine spellings for Indic speech synthesis
    if lang in ("kn", "ta", "te", "hi"):
        for eng_name, variants in _INDIC_MEDICINE_PHONETICS.items():
            repl = variants.get(lang)
            if repl:
                clean = re.sub(rf"\b{re.escape(eng_name)}\b", repl, clean, flags=re.IGNORECASE)

    # Standalone integers to spoken words
    clean = re.sub(r"\b\d{1,6}\b", lambda m: number_to_language_words(m.group(0), lang), clean)

    # Keep natural English acronyms if spoken standalone
    if lang == "en":
        clean = re.sub(r"\bA\.?\s*M\.?\b", "a.m.", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bP\.?\s*M\.?\b", "p.m.", clean, flags=re.IGNORECASE)

    clean = clean.replace("/", " ")
    clean = re.sub(r"\s+([,.;!?।])", r"\1", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def split_tts_sentences(text: str, max_chars: int = 230) -> List[str]:
    """
    Groups short companion replies into continuous natural breath units so the TTS engine
    preserves coarticulation instead of chopping two-word greetings from follow-up sentences.
    Splits only when surpassing max_chars or around explicit multi-question boundaries.
    """
    if not text:
        return []
    raw_parts = [p.strip() for p in re.split(r"(?<=[।.!?])\s+|\n+", text) if p.strip()]
    if not raw_parts:
        return []

    chunks: List[str] = []
    cur = ""
    for part in raw_parts:
        if not cur:
            cur = part
            continue
        # Merge brief companion acknowledgment + follow-up up to max_chars for cohesive prosody
        if len(cur) + 1 + len(part) <= max_chars:
            cur = f"{cur} {part}"
        else:
            chunks.append(cur)
            cur = part
    if cur:
        chunks.append(cur)

    # Final safety guard on unusually long run-on sentences
    final_chunks: List[str] = []
    for ch in chunks:
        if len(ch) <= max_chars + 40:
            final_chunks.append(ch)
            continue
        words = ch.split()
        buf: List[str] = []
        blen = 0
        for w in words:
            if buf and blen + 1 + len(w) > max_chars:
                final_chunks.append(" ".join(buf))
                buf = [w]
                blen = len(w)
            else:
                buf.append(w)
                blen += len(w) + (1 if buf else 0)
        if buf:
            final_chunks.append(" ".join(buf))
    return final_chunks


# ---------------------------------------------------------------------------
# Zero-GPL English -> Kokoro IPA G2P (Apache-2.0 Misaki JSON lexicons + rules)
# ---------------------------------------------------------------------------
_EXTRA_EN_IPA: Dict[str, str] = {
    "a.m.": "ˌA ˈɛm",
    "p.m.": "ˌpi ˈɛm",
    "metformin": "mɛtfˈɔɹmɪn",
    "amlodipine": "æmlˈɑdəpˌin",
    "atorvastatin": "ətˈɔɹvəstˌætɪn",
    "glimepiride": "ɡlˈɪməpˌIɹId",
    "paracetamol": "pˌæɹəsˈitəmˌɑl",
    "losartan": "loʊsˈɑɹtən",
    "telmisartan": "tˌɛlmɪsˈɑɹtən",
    "pantoprazole": "pæntˈɑpɹəzˌoʊl",
    "thyroxine": "θIɹˈɑksin",
    "amoxicillin": "əmˌɑksɪsˈɪlɪn",
    "aspirin": "ˈæspɹɪn",
    "insulin": "ˈɪnsəlɪn",
    "milligram": "mˈɪlɪɡɹˌæm",
    "milligrams": "mˈɪlɪɡɹˌæmz",
    "milliliter": "mˈɪlɪlˌiɾəɹ",
    "milliliters": "mˈɪlɪlˌiɾəɹz",
    "microgram": "mˈIkɹəɡɹˌæm",
    "micrograms": "mˈIkɹəɡɹˌæmz",
    "svaraprana": "svˌɑɹəpɹˈɑnə",
    "namaste": "nəmˈʌsteɪ",
    "amma": "ˈɑmə",
    "appa": "ˈɑpə",
    "ji": "ʤˈi",
    "aushadhi": "Wʃˈʌdi",
}


def _load_en_lexicon() -> Dict[str, str]:
    global _EN_LEXICON
    with _LEXICON_LOCK:
        if _EN_LEXICON is not None:
            return _EN_LEXICON
        lex: Dict[str, str] = {}
        for fname in ("us_silver.json", "gb_gold.json", "us_gold.json"):
            try:
                with importlib.resources.open_text("misaki.data", fname, encoding="utf-8") as f:
                    raw = json.load(f)
                for k, v in raw.items():
                    key = k.lower()
                    if isinstance(v, str):
                        lex[key] = v
                    elif isinstance(v, dict):
                        default_ipa = v.get("DEFAULT") or next((val for val in v.values() if isinstance(val, str)), None)
                        if default_ipa:
                            lex[key] = default_ipa
            except Exception:
                continue
        lex.update(_EXTRA_EN_IPA)
        _EN_LEXICON = lex
        return _EN_LEXICON


def _fallback_en_word_to_ipa(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    rules = [
        ("tion", "ʃən"), ("sion", "ʒən"), ("ough", "oʊ"), ("igh", "I"),
        ("th", "θ"), ("sh", "ʃ"), ("ch", "ʧ"), ("ph", "f"), ("ng", "ŋ"),
        ("qu", "kw"), ("ck", "k"), ("ee", "i"), ("oo", "u"), ("ai", "A"),
        ("ay", "A"), ("ea", "i"), ("oa", "O"), ("ou", "W"), ("ow", "W"),
        ("oi", "Y"), ("oy", "Y"), ("er", "əɹ"), ("ar", "ɑɹ"), ("or", "ɔɹ"),
    ]
    char_map = {
        "a": "æ", "b": "b", "c": "k", "d": "d", "e": "ɛ", "f": "f", "g": "ɡ",
        "h": "h", "i": "ɪ", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n",
        "o": "ɑ", "p": "p", "q": "k", "r": "ɹ", "s": "s", "t": "t", "u": "ʌ",
        "v": "v", "w": "w", "x": "ks", "y": "j", "z": "z",
    }
    out: List[str] = []
    i = 0
    while i < len(w):
        matched = False
        for pat, rep in rules:
            if w.startswith(pat, i):
                out.append(rep)
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        if ch == "c" and i + 1 < len(w) and w[i + 1] in "eiy":
            out.append("s")
        elif ch == "g" and i + 1 < len(w) and w[i + 1] in "eiy":
            out.append("ʤ")
        elif ch == "e" and i == len(w) - 1 and len(w) > 2:
            pass
        else:
            out.append(char_map.get(ch, ""))
        i += 1
    return "".join(out)


def english_to_kokoro_ipa(text: str, vocab: Dict[str, int]) -> str:
    """Converts normalized English text into Kokoro IPA symbols present in vocab."""
    lex = _load_en_lexicon()
    tokens = re.findall(r"a\.m\.|p\.m\.|[A-Za-z0-9']+|[.,!?;:—…\"()]", text, flags=re.IGNORECASE)
    out: List[str] = []
    for tok in tokens:
        if re.fullmatch(r"[.,!?;:—…\"()]", tok):
            if tok in vocab:
                out.append(tok)
            continue
        low = tok.lower()
        ipa = lex.get(low)
        if not ipa and low.endswith("'s") and len(low) > 2:
            base = lex.get(low[:-2])
            if base:
                ipa = base + "z"
        if not ipa and low.endswith("s") and len(low) > 3:
            base = lex.get(low[:-1])
            if base:
                ipa = base + "z"
        if not ipa:
            ipa = _fallback_en_word_to_ipa(low)
        if ipa:
            if out and out[-1] not in ("(", "“"):
                out.append(" ")
            out.append(ipa)
    joined = "".join(out)
    return "".join(ch for ch in joined if ch in vocab).strip()


# ---------------------------------------------------------------------------
# Stress-Aware Zero-GPL Hindi Devanagari -> Kokoro IPA G2P
# ---------------------------------------------------------------------------
_HI_INDEP_VOWELS: Dict[str, str] = {
    "अ": "ə", "आ": "ɑː", "इ": "ɪ", "ई": "iː", "उ": "ʊ", "ऊ": "uː",
    "ऋ": "ɾɪ", "ए": "eː", "ऐ": "ɛː", "ओ": "oː", "औ": "ɔː", "ऑ": "ɔ",
}
_HI_MATRAS: Dict[str, str] = {
    "ा": "ɑː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː",
    "ृ": "ɾɪ", "े": "eː", "ै": "ɛː", "ो": "oː", "ौ": "ɔː", "ॉ": "ɔ", "ॅ": "æ",
}
_HI_CONSONANTS: Dict[str, str] = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʰ", "ङ": "ŋ",
    "च": "ʧ", "छ": "ʧʰ", "ज": "ʤ", "झ": "ʤʰ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʰ", "ण": "ɳ",
    "त": "t", "थ": "tʰ", "द": "d", "ध": "dʰ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʰ", "म": "m",
    "य": "j", "र": "ɾ", "ल": "l", "व": "ʋ",
    "श": "ʃ", "ष": "ʂ", "स": "s", "ह": "h",
    "क़": "q", "ख़": "χ", "ग़": "ɣ", "ज़": "z", "ड़": "ɽ", "ढ़": "ɽʰ", "फ़": "f", "य़": "j",
}
_HI_VIRAMA = "्"
_HI_NUKTA = "़"

# Verified high-frequency conversational overrides ensuring crisp stress & vowel length
_HI_IPA_OVERRIDES: Dict[str, str] = {
    "नमस्ते": "nəˈməsteː",
    "अम्मा": "ˈəmmɑː",
    "अप्पा": "ˈəppɑː",
    "बाबूजी": "bɑːˈbuːʤiː",
    "धन्यवाद": "dʰənjəˈʋɑːd",
    "आपने": "ˈɑːpneː",
    "आप": "ˈɑːp",
    "आज": "ˈɑːʤ",
    "सुबह": "ˈsʊbəh",
    "दोपहर": "doːˈpəhəɾ",
    "शाम": "ˈʃɑːm",
    "रात": "ˈɾɑːt",
    "दवाई": "dəˈʋɑːiː",
    "गोली": "ˈɡoːliː",
    "दर्ज": "ˈdəɾʤ",
    "नोट": "ˈnoːʈ",
    "नहीं": "nəˈhiː̃",
    "हैं": "hɛ̃ː",
    "है": "hɛː",
    "हूँ": "huː̃",
    "मैंने": "ˈmɛ̃ːneː",
    "अभी": "əˈbʰiː",
    "कृपया": "ˈkɾɪpjɑː",
    "शायद": "ˈʃɑːjəd",
    "माफ़": "ˈmɑːf",
    "कीजिए": "ˈkiːʤɪeː",
    "चिंता": "ˈʧɪntɑː",
    "मेटफ़ॉर्मिन": "meːʈˈfɔɾmɪn",
    "एम्लोडिपिन": "ɛmloːˈɖɪpɪn",
    "मिलीग्राम": "ˈmɪliːɡɾɑːm",
}


def _hindi_word_to_ipa(word: str) -> str:
    """Converts a Devanagari word to Kokoro IPA with Hindi schwa deletion and primary stress."""
    if word in _HI_IPA_OVERRIDES:
        return _HI_IPA_OVERRIDES[word]

    units: List[Tuple[str, str]] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if i + 1 < len(word) and word[i + 1] == _HI_NUKTA and (ch + _HI_NUKTA) in _HI_CONSONANTS:
            units.append(("C", ch + _HI_NUKTA))
            i += 2
            continue
        if ch in _HI_CONSONANTS:
            units.append(("C", ch))
        elif ch in _HI_INDEP_VOWELS:
            units.append(("V", _HI_INDEP_VOWELS[ch]))
        elif ch in _HI_MATRAS:
            units.append(("M", _HI_MATRAS[ch]))
        elif ch == _HI_VIRAMA:
            units.append(("VIRAMA", ""))
        elif ch in ("ँ", "ं", "ः"):
            units.append(("NASAL", ch))
        i += 1

    # Syllable-grouped extraction to accurately place Hindi weight-sensitive stress
    syllables: List[str] = []
    cur_syl: List[str] = []
    n = len(units)
    idx = 0
    consonant_count = sum(1 for k, _ in units if k == "C")
    seen_vowels_or_schwa = 0

    def _flush_syl() -> None:
        nonlocal cur_syl
        if cur_syl:
            syllables.append("".join(cur_syl))
            cur_syl = []

    while idx < n:
        kind, val = units[idx]
        if kind == "V":
            _flush_syl()
            cur_syl.append(val)
            seen_vowels_or_schwa += 1
            idx += 1
            continue
        if kind == "NASAL":
            if val in ("ँ", "ं"):
                cur_syl.append("̃")
            elif val == "ः":
                cur_syl.append("h")
            idx += 1
            continue
        if kind == "C":
            c_ipa = _HI_CONSONANTS[val]
            next_kind = units[idx + 1][0] if idx + 1 < n else None
            if next_kind == "VIRAMA":
                cur_syl.append(c_ipa)
                idx += 2
                continue
            if cur_syl and any(v in "".join(cur_syl) for v in ("ə", "ɑ", "ɪ", "i", "ʊ", "u", "e", "ɛ", "o", "ɔ", "æ")):
                _flush_syl()
            cur_syl.append(c_ipa)
            if next_kind == "M":
                cur_syl.append(units[idx + 1][1])
                seen_vowels_or_schwa += 1
                idx += 2
                continue
            is_word_end = idx + 1 >= n or (idx + 1 == n - 1 and units[idx + 1][0] == "NASAL")
            prev_was_virama = idx > 0 and units[idx - 1][0] == "VIRAMA"
            # Preserve schwa ONLY for final post-liquids/semivowels (e.g. C+र/य) — NOT r-first conjuncts like दर्द/दर्ज
            prev_char = units[idx - 2][1] if (prev_was_virama and idx >= 2) else ""
            prev_was_repha_r = prev_was_virama and prev_char == "र"
            keep_cluster_schwa = prev_was_virama and not prev_was_repha_r and val in ("र", "ल", "य", "व")
            if is_word_end and not keep_cluster_schwa and consonant_count > 1:
                pass  # Standard Hindi final schwa deletion (including र-conjuncts like दर्ज -> dəɾʤ)
            elif is_word_end and consonant_count == 1 and seen_vowels_or_schwa > 0:
                pass
            else:
                nxt2 = units[idx + 2][0] if idx + 2 < n else None
                if (
                    idx + 2 < n
                    and next_kind == "C"
                    and nxt2 in ("M", "V")
                    and seen_vowels_or_schwa >= 1
                    and not prev_was_virama
                ):
                    pass
                else:
                    cur_syl.append("ə")
                    seen_vowels_or_schwa += 1
            idx += 1
            continue
        idx += 1
    _flush_syl()

    # Place primary stress before vowel of heaviest non-final (or final long) syllable in polysyllabic words
    if len(syllables) >= 2:
        heavy_idx = 0
        best_score = -1
        for s_i, syl in enumerate(syllables):
            is_long = "ː" in syl
            score = (3 if is_long else 1) + (1 if s_i < len(syllables) - 1 else 0)
            if score > best_score:
                best_score = score
                heavy_idx = s_i
        target = syllables[heavy_idx]
        m = re.search(r"[əɑɪiʊueɛoɔæ]", target)
        if m:
            pos = m.start()
            syllables[heavy_idx] = target[:pos] + "ˈ" + target[pos:]

    res = "".join(syllables)
    res = re.sub(r"̃([pb])", r"m\1", res)
    res = re.sub(r"̃([tdʈɖ])", r"n\1", res)
    res = re.sub(r"̃([kɡ])", r"ŋ\1", res)
    return res


def hindi_to_kokoro_ipa(text: str, vocab: Dict[str, int]) -> str:
    """Converts normalized Hindi (with optional English medicine words) into Kokoro IPA."""
    tokens = re.findall(r"[\u0900-\u097F]+|[A-Za-z0-9'.]+|[।.,!?;:—…\"()]", text)
    out: List[str] = []
    for tok in tokens:
        if tok == "।":
            if "." in vocab:
                out.append(".")
            continue
        if re.fullmatch(r"[.,!?;:—…\"()]", tok):
            if tok in vocab:
                out.append(tok)
            continue
        if re.match(r"[\u0900-\u097F]", tok):
            ipa = _hindi_word_to_ipa(tok)
        else:
            ipa = english_to_kokoro_ipa(tok, vocab)
        if ipa:
            if out and out[-1] not in ("(", "“"):
                out.append(" ")
            out.append(ipa)
    joined = "".join(out)
    return "".join(ch for ch in joined if ch in vocab).strip()
