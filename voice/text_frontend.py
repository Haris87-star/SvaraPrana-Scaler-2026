"""
SvaraPrana (स्वरप्राण) - Zero-GPL Multilingual Text & Phoneme Frontend
Provides:
- Healthcare dosage/time text normalization across kn, ta, te, hi, en
- Sentence chunking for bounded VITS / Kokoro inference without rushing
- Zero-GPL English -> Kokoro IPA converter (Apache-2.0 Misaki JSON lexicons + pure-Python rules)
- Zero-GPL Hindi Devanagari -> Kokoro IPA converter with schwa-deletion rules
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

# Pure-Python number expansion (zero LGPL dependencies)
_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def int_to_english_words(n: int) -> str:
    """Converts an integer (0..999999) into plain English words without external dependencies."""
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


_UNIT_MAP: Dict[str, Dict[str, str]] = {
    "en": {"mg": "milligrams", "ml": "milliliters", "mcg": "micrograms", "iu": "units"},
    "hi": {"mg": "मिलीग्राम", "ml": "मिलीलीटर", "mcg": "माइक्रोग्राम", "iu": "यूनिट"},
    "kn": {"mg": "ಮಿಲಿಗ್ರಾಂ", "ml": "ಮಿಲಿಲೀಟರ್", "mcg": "ಮೈಕ್ರೋಗ್ರಾಂ", "iu": "ಯೂನಿಟ್"},
    "ta": {"mg": "மில்லிகிராம்", "ml": "மில்லிலிட்டர்", "mcg": "மைக்ரோகிராம்", "iu": "யூனிட்"},
    "te": {"mg": "మిల్లీగ్రామ్", "ml": "మిల్లీలీటర్", "mcg": "మైక్రోగ్రామ్", "iu": "యూనిట్"},
}

# Phonetic localized renderings for common medicine names so Indic TTS models
# (which do not speak native English orthography well) pronounce them naturally.
_INDIC_MEDICINE_PHONETICS: Dict[str, Dict[str, str]] = {
    "metformin": {
        "kn": "ಮೆಟ್‌ಫಾರ್ಮಿನ್",
        "ta": "மெட்ஃபார்மின்",
        "te": "మెట్‌ఫార్మిన్",
        "hi": "मेटफ़ॉर्मिन",
    },
    "amlodipine": {
        "kn": "ಆಮ್ಲೋಡಿಪಿನ್",
        "ta": "ஆம்லோடிபின்",
        "te": "ఆమ్లోడిపిన్",
        "hi": "एम्लोडिपिन",
    },
    "atorvastatin": {
        "kn": "ಅಟೋರ್ವಾಸ್ಟಾಟಿನ್",
        "ta": "அடோர்வாஸ்டாடின்",
        "te": "అటోర్వాస్టాటిನ್",
        "hi": "एटोरवास्टेटिन",
    },
    "glimepiride": {
        "kn": "ಗ್ಲಿಮೆಪಿರೈಡ್",
        "ta": "கிளிமெபிரைட்",
        "te": "గ్లిమెపిరైడ్",
        "hi": "ग्लिमेपिराइड",
    },
    "paracetamol": {
        "kn": "ಪ್ಯಾರಾಸಿಟಮಾಲ್",
        "ta": "பாராசிட்டமால்",
        "te": "పారాసిటమాల్",
        "hi": "पैरासिटामोल",
    },
    "losartan": {
        "kn": "ಲೋಸಾರ್ಟನ್",
        "ta": "லோசார்டன்",
        "te": "లోసార్టన్",
        "hi": "लोसार्टन",
    },
    "aspirin": {
        "kn": "ಆಸ್ಪಿರಿನ್",
        "ta": "ஆஸ்பிரின்",
        "te": "ఆస్పిరిన్",
        "hi": "एस्पिरिन",
    },
    "insulin": {
        "kn": "ಇನ್ಸುಲಿನ್",
        "ta": "இன்சுலின்",
        "te": "ఇన్సులిన్",
        "hi": "इंसुलिन",
    },
    "telmisartan": {
        "kn": "ಟೆಲ್ಮಿಸಾರ್ಟನ್",
        "ta": "டெல்மிசார்டன்",
        "te": "టెల్మిసార్టన్",
        "hi": "टेल्मिसार्टन",
    },
    "pantoprazole": {
        "kn": "ಪ್ಯಾಂಟೋಪ್ರಜೋಲ್",
        "ta": "பான்டோபிரசோல்",
        "te": "పాంటోప్రజోల్",
        "hi": "पैंटोप्राजोल",
    },
    "amoxicillin": {
        "kn": "ಅಮೋಕ್ಸಿಸಿಲಿನ್",
        "ta": "அமாக்சிசிலின்",
        "te": "అమోక్సిసిలిన్",
        "hi": "अमोक्सिसिलिन",
    },
    "thyroxine": {
        "kn": "ಥೈರಾಕ್ಸಿನ್",
        "ta": "தைராக்சின்",
        "te": "థైరాక్సిన్",
        "hi": "थायरोक्सिन",
    },
    "svaraprana": {
        "kn": "ಸ್ವರಪ್ರಾಣ",
        "ta": "ஸ்வரபிராண",
        "te": "స్వరప్రాణ",
        "hi": "स्वरप्राण",
    },
    "jan aushadhi": {
        "kn": "ಜನ್ ಔಷಧಿ",
        "ta": "ஜன் ஔஷதி",
        "te": "జన్ ఔషధి",
        "hi": "जन औषधि",
    },
}

_SMALL_NUM_WORDS: Dict[str, Dict[int, str]] = {
    "hi": {
        0: "शून्य", 1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पांच",
        6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस", 20: "बीस",
        30: "तीस", 40: "चालीस", 50: "पचास", 100: "सौ", 250: "दो सौ पचास", 500: "पांच सौ",
    },
    "kn": {
        0: "ಸೊನ್ನೆ", 1: "ಒಂದು", 2: "ಎರಡು", 3: "ಮೂರು", 4: "ನಾಲ್ಕು", 5: "ಐದು",
        6: "ಆರು", 7: "ಏಳು", 8: "ಎಂಟು", 9: "ಒಂಬತ್ತು", 10: "ಹತ್ತು", 20: "ಇಪ್ಪತ್ತು",
        50: "ಐವತ್ತು", 100: "ನೂರು", 250: "ಇನ್ನೂರ ಐವತ್ತು", 500: "ಐನೂರು",
    },
    "ta": {
        0: "பூஜ்ஜியம்", 1: "ஒன்று", 2: "இரண்டு", 3: "மூன்று", 4: "நான்கு", 5: "ஐந்து",
        6: "ஆறு", 7: "ஏழு", 8: "எட்டு", 9: "ஒன்பது", 10: "பத்து", 20: "இருபது",
        50: "ஐம்பது", 100: "நூறு", 250: "இருநூற்று ஐம்பது", 500: "ஐந்நூறு",
    },
    "te": {
        0: "సున్నా", 1: "ఒకటి", 2: "రెండు", 3: "మూడు", 4: "నాలుగు", 5: "ఐదు",
        6: "ఆరు", 7: "ఏడు", 8: "ఎనిమిది", 9: "తొమ్మిది", 10: "పది", 20: "ఇరవై",
        50: "యాభై", 100: "వంద", 250: "రెండు వందల యాభై", 500: "ఐదు వందలు",
    },
}


def _indic_number_to_words(num_str: str, lang: str) -> str:
    try:
        val = int(num_str)
    except ValueError:
        return num_str
    if lang == "en":
        return int_to_english_words(val)
    table = _SMALL_NUM_WORDS.get(lang, {})
    if val in table:
        return table[val]
    # Digit-by-digit spoken fallback for arbitrary multi-digit numbers (safe & natural for phone/PIN/unlisted doses)
    return " ".join(table.get(int(ch), ch) for ch in str(val))


def normalize_medication_text(text: str, lang: str) -> str:
    """Normalizes healthcare dosages, units, times, and mixed-script terms per language."""
    clean = unicodedata.normalize("NFC", text or "").strip()
    if not clean:
        return ""

    # Expand 500mg -> 500 mg first so spacing is consistent
    clean = re.sub(r"(\d+(?:\.\d+)?)\s*(mg|ml|mcg|iu)\b", lambda m: f"{m.group(1)} {m.group(2).lower()}", clean, flags=re.IGNORECASE)

    unit_table = _UNIT_MAP.get(lang, _UNIT_MAP["en"])
    for unit_key, spoken_unit in unit_table.items():
        clean = re.sub(rf"\b{unit_key}\b", spoken_unit, clean, flags=re.IGNORECASE)

    # Expand 08:00 AM / 8:30 -> spoken time without colon distortion
    clean = re.sub(
        r"\b(\d{1,2}):00\s*(AM|PM|am|pm)?\b",
        lambda m: f"{_indic_number_to_words(m.group(1), lang)} {m.group(2) or ''}".strip(),
        clean,
    )
    clean = re.sub(
        r"\b(\d{1,2}):(\d{2})\b",
        lambda m: f"{_indic_number_to_words(m.group(1), lang)} {_indic_number_to_words(m.group(2), lang)}",
        clean,
    )

    # Transliterate common medicine names in Indic languages before number expansion
    if lang in ("kn", "ta", "te", "hi"):
        for eng_name, variants in _INDIC_MEDICINE_PHONETICS.items():
            repl = variants.get(lang)
            if repl:
                clean = re.sub(rf"\b{re.escape(eng_name)}\b", repl, clean, flags=re.IGNORECASE)

    # Normalize standalone integers
    clean = re.sub(r"\b\d{1,6}\b", lambda m: _indic_number_to_words(m.group(0), lang), clean)
    clean = clean.replace("•", ", ").replace("·", ", ").replace("/", " ")
    clean = re.sub(r"[()\[\]]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def split_tts_sentences(text: str, max_chars: int = 180) -> List[str]:
    """Splits text on sentence/clause boundaries into calm bounded chunks."""
    if not text:
        return []
    raw_parts = [p.strip() for p in re.split(r"(?<=[।.!?])\s+|\n+", text) if p.strip()]
    chunks: List[str] = []
    for part in raw_parts:
        if len(part) <= max_chars:
            chunks.append(part)
            continue
        words = part.split()
        cur: List[str] = []
        cur_len = 0
        for w in words:
            if cur and cur_len + 1 + len(w) > max_chars:
                chunks.append(" ".join(cur))
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += len(w) + (1 if cur else 0)
        if cur:
            chunks.append(" ".join(cur))
    return chunks


# ---------------------------------------------------------------------------
# Zero-GPL English -> Kokoro IPA G2P (Misaki Apache-2.0 JSON lexicons + rules)
# ---------------------------------------------------------------------------
_EXTRA_EN_IPA: Dict[str, str] = {
    "metformin": "mˌɛtfˈɔɹmɪn",
    "amlodipine": "ˌæmlˈɑdəpˌin",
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
    "amma": "ˈʌmə",
    "appa": "ˈʌpə",
    "aushadhi": "Wʃˈʌdi",
}


def _load_en_lexicon() -> Dict[str, str]:
    global _EN_LEXICON
    with _LEXICON_LOCK:
        if _EN_LEXICON is not None:
            return _EN_LEXICON
        lex: Dict[str, str] = {}
        # Apache-2.0 Misaki lexicon JSONs bundled inside misaki.data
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
    """Rule-based pure-Python English grapheme -> Kokoro IPA fallback for rare OOV words."""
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
            pass  # Silent trailing 'e'
        else:
            out.append(char_map.get(ch, ""))
        i += 1
    return "".join(out)


def english_to_kokoro_ipa(text: str, vocab: Dict[str, int]) -> str:
    """Converts normalized English text into Kokoro IPA symbols present in vocab."""
    lex = _load_en_lexicon()
    tokens = re.findall(r"[A-Za-z0-9']+|[.,!?;:—…\"()]", text)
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
# Zero-GPL Hindi Devanagari -> Kokoro IPA G2P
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
    # Nukta forms
    "क़": "q", "ख़": "χ", "ग़": "ɣ", "ज़": "z", "ड़": "ɽ", "ढ़": "ɽʰ", "फ़": "f", "य़": "j",
}
_HI_VIRAMA = "्"
_HI_NUKTA = "़"


def _hindi_word_to_ipa(word: str) -> str:
    """Converts a single Devanagari word into Kokoro-compatible IPA with Hindi schwa deletion."""
    # Group consonant + optional nukta into base glyphs
    units: List[Tuple[str, str]] = []  # (kind, text) kind: C, V, SIGN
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

    # Walk units tracking syllable positions so final inherent 'a' deletes naturally
    phonemes: List[str] = []
    n = len(units)
    idx = 0
    consonant_count = sum(1 for k, _ in units if k == "C")
    seen_vowels_or_schwa = 0

    while idx < n:
        kind, val = units[idx]
        if kind == "V":
            phonemes.append(val)
            seen_vowels_or_schwa += 1
            idx += 1
            continue
        if kind == "NASAL":
            if val in ("ँ", "ं"):
                phonemes.append("̃")
            elif val == "ः":
                phonemes.append("h")
            idx += 1
            continue
        if kind == "C":
            phonemes.append(_HI_CONSONANTS[val])
            next_kind = units[idx + 1][0] if idx + 1 < n else None
            if next_kind == "VIRAMA":
                # Explicit virama drops inherent vowel
                idx += 2
                continue
            if next_kind == "M":
                phonemes.append(units[idx + 1][1])
                seen_vowels_or_schwa += 1
                idx += 2
                continue
            # Inherent schwa decision: delete at word end unless single-consonant word
            is_word_end = idx + 1 >= n or (idx + 1 == n - 1 and units[idx + 1][0] == "NASAL")
            prev_was_virama = idx > 0 and units[idx - 1][0] == "VIRAMA"
            if is_word_end and not prev_was_virama and consonant_count > 1:
                pass  # Final Hindi schwa deletion (e.g., आज -> ɑːʤ, नाम -> nɑːm)
            elif is_word_end and consonant_count == 1 and seen_vowels_or_schwa > 0:
                pass
            else:
                # Check simple medial schwa syncope: CVCV + vowel (e.g. आपका a-pa-ka -> ɑːpkɑː)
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
                    phonemes.append("ə")
                    seen_vowels_or_schwa += 1
            idx += 1
            continue
        idx += 1

    # Convert explicit nasalization cleanly / map anusvara before oral stops (never double n/m)
    res = "".join(phonemes)
    res = re.sub(r"̃([pb])", r"m\1", res)
    res = re.sub(r"̃([tdʈɖ])", r"n\1", res)
    res = re.sub(r"̃([kɡ])", r"ŋ\1", res)
    return res


def hindi_to_kokoro_ipa(text: str, vocab: Dict[str, int]) -> str:
    """Converts normalized Hindi (with optional English words) into Kokoro IPA symbols."""
    tokens = re.findall(r"[\u0900-\u097F]+|[A-Za-z0-9']+|[।.,!?;:—…\"()]", text)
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
