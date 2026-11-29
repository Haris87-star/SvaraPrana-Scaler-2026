"""
SvaraPrana (स्वरप्राण) - Contextual Multilingual Voice NLU & Conversation Engine (Phase 3)
Supports Kannada (kn), Tamil (ta), Telugu (te), Hindi (hi), English (en),
and code-mixed utterances with deterministic state transitions and zero LLM dependency.

Safety & Healthcare Guarantees:
- Never fabricates affirmative transcripts or uses Whisper confidence alone as correctness.
- Evaluates emergency, medical-advice boundaries, corrections, ambiguity, and negation
  strictly before affirmation; requires explicit confirmation to record intake.
- Invalidates stale pending confirmations on session expiration and guards audio replays.
- Maintains strict per-session/per-patient state isolation in SQLite.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from storage.scheduler import normalize_slot_name

DEFAULT_SESSION_TTL_SEC = 1800

SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "kn": {"name": "Kannada (ಕನ್ನಡ)", "bcp47": "kn-IN", "twilio_lang": "kn-IN"},
    "ta": {"name": "Tamil (தமிழ்)", "bcp47": "ta-IN", "twilio_lang": "ta-IN"},
    "te": {"name": "Telugu (తెలుగు)", "bcp47": "te-IN", "twilio_lang": "te-IN"},
    "hi": {"name": "Hindi (हिन्दी)", "bcp47": "hi-IN", "twilio_lang": "hi-IN"},
    "en": {"name": "English (India)", "bcp47": "en-IN", "twilio_lang": "en-IN"},
}


def normalize_language_code(language: Optional[str], fallback: Optional[str] = "kn") -> Optional[str]:
    """Normalize BCP-47/regional UI tags (e.g. kn-IN -> kn) onto supported short codes."""
    raw = (language or "").strip().lower().replace("_", "-")
    if raw:
        base = raw.split("-")[0]
        if base in SUPPORTED_LANGUAGES:
            return base
    return fallback if (fallback is None or fallback in SUPPORTED_LANGUAGES) else "kn"

SCRIPT_RANGES = {
    "kn": (0x0C80, 0x0CFF),
    "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F),
    "hi": (0x0900, 0x097F),
}

EMERGENCY_PATTERNS = [
    r"\bchest\s*pain\b", r"\bheart\s*(pain|attack)\b", r"\bcan'?t\s*breathe?\b",
    r"\bshortness\s*of\s*breath\b", r"\bbreathless\b", r"\bfell\s*down\b",
    r"\bi\s*fell\b", r"\bfalling\b", r"\bambulance\b", r"\bcall\s*108\b",
    r"\bemergency\b", r"\bsos\b", r"\bdizzy\b", r"\bfainting\b", r"\bbleeding\b",
    r"\bsevere\s*pain\b", r"\bhelp\s*me\b",
    r"\bbachao\b", r"\bmadad\b", r"\bseene\s*mein\s*dard\b", r"\bsaans\s*nahi\b",
    r"\bgir\s*gay[aei]\b", r"\bchakkar\b", r"बचाओ", r"सीने\s*में\s*दर्द",
    r"सांस\s*नहीं", r"गिर\s*गय", r"एम्बुलेंस", r"चक्कर", r"छाती\s*में\s*दर्द",
    r"\bede\s*novu\b", r"\bbiddu\s*hode\b", r"\busirata\b", r"\bsahaya\b",
    r"ಎದೆ\s*ನೋವು", r"ಬಿದ್ದು", r"ಉಸಿರಾಟ", r"ಸಹಾಯ", r"ಆಂಬ್ಯುಲೆನ್ಸ್",
    r"\bnenju\s*vali\b", r"\bvizhundhutten\b", r"\bmoochu\b", r"\budhavi\b",
    r"நெஞ்சு\s*வலி", r"விழுந்த", r"மூச்சு", r"உதவி", r"ஆம்புலன்ஸ்",
    r"\bgunde\s*noppi\b", r"\bpadipoyanu\b", r"\boopiri\b", r"\bsahayam\b",
    r"గుండె\s*నొప్పి", r"పడిపోయాను", r"ఊపిరి", r"సహాయం", r"అంబులెన్స్", r"ఛాతీ\s*నొప్పి",
]

MEDICAL_ADVICE_PATTERNS = [
    r"\bchange\s*(?:my|the)?\s*dose\b", r"\bdouble\s*(?:my|the)?\s*dose\b",
    r"\bincrease\s*(?:my|the)?\s*dose\b", r"\breduce\s*(?:my|the)?\s*dose\b",
    r"\bstop\s*(?:taking)?\s*(?:my\s*)?medicine\b", r"\bdiagnos", r"\bprescrib",
    r"\bshould\s+i\s+take\s+(?:the\s*)?(?:missed|skipped|two|extra)\b",
    r"\btake\s+(?:two|double)\s+(?:pills?|tablets?|doses?)\b",
    r"\bwhat\s+(?:disease|illness|condition)\b",
    r"मात्रा\s*बदल", r"डबल\s*डोज", r"मिस\s*हुई\s*(?:गोली|दवाई)", r"दवाई\s*बंद\s*कर", r"बिमारी\s*क्या",
    r"ಡೋಸ್\s*ಬದಲ", r"ಅಳತೆ\s*ಹೆಚ್ಚು", r"ಮಾತ್ರೆ\s*ನಿಲ್ಲಿಸ", r"ಬಿಟ್ಟ\s*ಮಾತ್ರೆ",
    r"அளவு\s*மாற்ற", r"மருந்து\s*நிறுத்த", r"விட்ட\s*மாத்திரை",
    r"మోతాదు\s*మార్చ", r"మందులు\s*ఆప", r"తప్పిన\s*మాత్ర",
]

CORRECTION_PATTERNS = [
    r"\bactually\b", r"\bi\s*made\s*a\s*mistake\b", r"\bwrongly\b", r"\bmy\s*mistake\b",
    r"\bsorry[,\s]+(?:i|no|not)\b", r"\bwait[,\s]+(?:no|actually)\b", r"\bchange\s*(?:that|it)\b",
    r"\bcorrection\b", r"\bi\s*misspoke\b",
    r"\bgalati\b", r"\bgalti\b", r"\bmaaf\s*kijiye.*nahi\b", r"गलती\s*से", r"बदल\s*दीजिए", r"अरे\s*नहीं",
    r"ತಪ್ಪಾಗಿ", r"ಕ್ಷಮಿಸಿ.*ಇಲ್ಲ", r"ಬದಲಾಯಿಸಿ",
    r"தவறாக", r"மன்னிக்கவும்.*இல்லை", r"மாற்றுங்கள்",
    r"తప్పుగా", r"క్షమించండి.*లేదు", r"మార్చండి",
]

END_CONVERSATION_PATTERNS = [
    r"\b(?:good)?bye\b", r"\bend\s*(?:call|chat|session|conversation)\b", r"\bhang\s*up\b",
    r"\bthat'?s\s*all\b", r"\bno\s*more\s*questions?\b", r"\btalk\s*(?:to\s*you\s*)?later\b",
    r"\bbas\s+dhanyavaad\b", r"\bbaad\s+mein\s+baat\b", r"बस\s*धन्यवाद", r"कॉल\s*बंद", r"फोन\s*रख",
    r"ಸಾಕು\s*ಧನ್ಯವಾದ", r"ಕರೆ\s*ಮುಗಿಸಿ",
    r"போதும்\s*நன்றி", r"அழைப்பை\s*முடி",
    r"చాలు\s*ధన్యవాదాలు", r"కాల్\s*ఆపండి",
]

ASK_WHICH_MED_PATTERNS = [
    r"\bwhich\s+(?:medicine|medication|tablet|pill|drug)\b",
    r"\bwhat\s+(?:medicine|medication|tablet|pill)\b",
    r"\bkaun\s*si\s+(?:dawai|dawa|goli)\b", r"कौन\s*सी\s*(?:दवाई|गोली)",
    r"\byaava\s+(?:maatre|oushadhi)\b", r"ಯಾವ\s*(?:ಮಾತ್ರೆ|ಔಷಧಿ)",
    r"\bentha\s+(?:maathirai|marundhu)\b", r"எந்த\s*(?:மாத்திரை|மருந்து)",
    r"\bye\s+(?:matra|mandu)\b", r"ఏ\s*(?:మాత్ర|మందు)",
]

ASK_SCHEDULE_PATTERNS = [
    r"\bwhen\s+(?:should\s+i|do\s+i|to)\s+take\b", r"\bwhat\s+time\b",
    r"\bwhich\s+(?:time|slot)\b", r"\bschedule\b",
    r"\bkab\s+(?:leni|khani|lूं|लेनी)\b", r"कब\s*(?:लेनी|खानी|लूँ)", r"किस\s*समय",
    r"\byaavaga\s+(?:tagobeku|tegedukollabeku)\b", r"ಯಾವಾಗ\s*(?:ತೆಗೆದುಕೊಳ್ಳಬೇಕು|ತಗೋಬೇಕು)", r"ಎಷ್ಟು\s*ಗಂಟೆಗೆ",
    r"\beppo\s+(?:edukkanum|saapidanum)\b", r"எப்போது\s*(?:எடுக்க|சாப்பிட)", r"எத்தனை\s*மணிக்கு",
    r"\beppudu\s+(?:vesukovali|teesukovali)\b", r"ఎప్పుడు\s*(?:వేసుకోవాలి|తీసుకోవాలి)", r"ఎన్ని\s*గంటలకు",
]

CHANGE_LANGUAGE_CUE = [
    r"\b(?:speak|talk|switch|change)\s*(?:to|in)?\s*(kannada|tamil|telugu|hindi|english)\b",
    r"\b(kannada|tamil|telugu|hindi|english)\s*(?:please|mein|nalli|la|lo)\b",
    r"(कन्नड़|तमिल|तेलुगु|हिंदी|हिन्दी|अंग्रेज़ी)\s*में",
    r"(ಕನ್ನಡ|ತಮಿಳು|ತೆಲುಗು|ಹಿಂದಿ|ಇಂಗ್ಲಿಷ್)(?:ದಲ್ಲಿ|ನಲ್ಲಿ)?\s*(?:ಮಾತನಾಡಿ|ಹೇಳಿ|ಬದಲಿಸಿ)?",
    r"(தமிழ்|கன்னடம்|தெலுங்கு|இந்தி|ஆங்கிலம்)(?:ல்|இல்)?\s*(?:பேசுங்கள்|மாற்றுங்கள்)?",
    r"(తెలుగు|కన్నడ|తమిళం|హిందీ|ఇంగ్లీష్)(?:లో)?\s*(?:మాట్లాడండి|మార్చండి)?",
]

_LANG_NAME_TO_CODE = {
    "kannada": "kn", "ಕನ್ನಡ": "kn", "कन्नड़": "kn", "கன்னடம்": "kn", "కన్నడ": "kn",
    "tamil": "ta", "தமிழ்": "ta", "तमिल": "ta", "ತಮಿಳು": "ta", "తమిళం": "ta",
    "telugu": "te", "తెలుగు": "te", "तेलुगु": "te", "ತೆಲುಗು": "te", "தெலுங்கு": "te",
    "hindi": "hi", "हिंदी": "hi", "हिन्दी": "hi", "ಹಿಂದಿ": "hi", "இந்தி": "hi", "హిందీ": "hi",
    "english": "en", "अंग्रेज़ी": "en", "ಇಂಗ್ಲಿಷ್": "en", "ஆங்கிலம்": "en", "ఇంగ్లీష్": "en",
}

BARGE_IN_OR_REPEAT_PATTERNS = [
    r"\brepeat\b", r"\bpardon\b", r"\bsay\s*again\b", r"\bdidn'?t\s*hear\b",
    r"\bdidn'?t\s*understand\b", r"\bcan'?t\s*understand\b", r"\bwait\b", r"\bstop\b", r"\bslow\s*down\b",
    r"\bruko\b", r"\bphir\s*se\b", r"\bdobara\b", r"\bkya\s*bola\b", r"\bsamajh\s*nahi\b",
    r"फिर\s*से", r"रुको", r"समझ\s*नहीं", r"दोबारा", r"साफ़\s*नहीं",
    r"\bmattomme\b", r"\benu\b", r"ಮತ್ತೊಮ್ಮೆ", r"ನಿಲ್ಲಿ", r"ಅರ್ಥವಾಗಲಿಲ್ಲ", r"ಕೇಳಿಸಲಿಲ್ಲ",
    r"\bmarupadiyum\b", r"\bpuriya?lai?\b", r"மறுபடியும்", r"நில்லுங்க", r"புரியவில்லை", r"கேட்கவில்லை",
    r"\bmalli\s*cheppu\b", r"\baagu\b", r"మళ్ళీ\s*చెప్పు", r"ఆగండి", r"అర్థం\s*కాలేదు", r"వినిపించలేదు",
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

DOUBLE_NEG_AMBIGUITY_PATTERNS = [
    r"\bdon'?t\s+think\s+i\s+(?:didn'?t|missed|forgot)\b",
    r"\bnot\s+that\s+i\s+(?:didn'?t|forgot)\b",
    r"\bdidn'?t\s+not\s+take\b",
    r"\bcannot\s+say\s+for\s+sure\b",
]

NEGATION_PATTERNS = [
    r"\bno\b", r"\bnope\b", r"\bnot\s+yet\b", r"\bdid\s*not\b", r"\bdidn'?t\b",
    r"\bhaven'?t\b", r"\bhave\s*not\b", r"\bskip(?:ped)?\b", r"\bmissed\b", r"\bnever\s*took\b",
    r"\bnot\s*taken\b", r"\bforgot\b", r"\bforget\b", r"\bwill\s+take\s+later\b",
    r"\bnahi\b", r"\bnahin\b", r"\bna\b", r"\bmat\b", r"\bbhool\b", r"\bbaad\s*mein\b",
    r"नहीं\s*(?:ली|खाई|लिया|खाया)?", r"नही", r"नाही", r"भूल", r"बाकी\s*है", r"अभी\s*नहीं",
    r"\billa\b", r"\bbeda\b", r"\btegollilla\b", r"\btegedukondilla\b", r"\bmaretubitte\b", r"\bmaretu\b",
    r"ತೆಗೆದುಕೊಂಡಿಲ್ಲ", r"ತಗೊಂಡಿಲ್ಲ", r"ಇಲ್ಲ", r"ಮರೆತು", r"ಬೇಡ", r"इल्ल", r"इल्ला", r"तगोंडिल्ल", r"(?:तगे|त्गे)दू\s*कों?दिला", r"कोंटीला", r"बेडा",
    r"\billai\b", r"\bedukkala\b", r"\bedukkalai\b", r"\bedukkavillai\b", r"\bsaapidala\b", r"\bmarandhutten\b",
    r"எடுக்கவில்லை", r"சாப்பிடவில்லை", r"போடவில்லை", r"இல்லை", r"எடுக்கல", r"சாப்பிடல", r"மறந்து", r"इल्लै",
    r"\bledu\b", r"\bkaadu\b", r"\bvesukoledu\b", r"\bteesukoledu\b", r"\bmarchipoyanu\b",
    r"వేసుకోలేదు", r"తీసుకోలేదు", r"లేదు", r"కాదు", r"మర్చిపోయాను", r"మర్చిపో",
    r"लेदु", r"लेद", r"लेएद", r"लेएदु", r"लेएदू", r"लैगु", r"कादु", r"वेस्को\s*लेएदू?", r"विसको\s*लैगु", r"वेसुकोलेदु", r"तीसुकोलेदु", r"इलला", r"तगूंदिल्ला",
]

UNCERTAIN_PATTERNS = [
    r"\bmaybe\b", r"\bnot\s*sure\b", r"\bunsure\b", r"\bi\s*think\b", r"\bdon'?t\s*remember\b", r"\bdon'?t\s*know\b",
    r"\bi\s*guess\b", r"\bconfused\b", r"\bum+\b", r"\buh+\b", r"\bperhaps\b", r"\bmight\s+have\b", r"\bprobably\b",
    r"\bshayad\b", r"\byaad\s*nahi\b", r"\bpata\s*nahi\b", r"\bli\s*hogi\b", r"\blagta\s*hai\b",
    r"शायद", r"याद\s*नहीं", r"पता\s*नहीं", r"ली\s*होगी", r"लगता\s*है",
    r"\bga?ottilla\b", r"\bgottilla\b", r"\bnenapilla\b", r"\banisutte\b", r"ಗೊತ್ತಿಲ್ಲ", r"ನೆನಪಿಲ್ಲ", r"ಅನಿಸುತ್ತೆ", r"ಅನ್ಸುತ್ತೆ", r"ಅನ್ನಿಸುತ್ತೆ", r"ಇರಬಹುದು",
    r"(?:नेना|नें|नेन|ने\s*ना)\s*पिल्ल", r"(?:नन|नना|नाना)\s*गे\s*(?:ने\s*ना|नेन|नेना)\s*पिल्ल", r"गेनेन\s*पिल्ला", r"नहींने\s*पिल्ला", r"गोट्टिल्ल",
    r"\btheriyala\b", r"\bnyabagam\s*illai\b", r"தெரியல", r"தெரியவில்லை", r"நினைவில்லை", r"நினைப்ப\S*", r"ஞாபகம்", r"ஞாபக\S*", r"நியாபகம்", r"நியாபக்கும்", r"நியாபக\S*", r"தியாபகம்", r"தின்பகம்", r"நியாப்பகம்", r"நியாபாகம்", r"நேபகம்", r"நேர்பாக\S*", r"நேபாக\S*", r"நெபகம்", r"நாபகம்", r"நாப்பாக", r"நாப்பு\S*", r"நாப\S*", r"எனக்கு\s+(?:ஞா|நியா|நா|நெ|நே|தி|நினைப்?)\S*\s+இல்லை", r"நினைப்பத\S*", r"நின்ப\S*", r"எடுத்தேனா",
    r"நினைக்கிறேன்", r"என்று\s*நினைக்கிறேன்", r"நினைக்கிறேன", r"நினைக்கிற\S*", r"நினைக்கி\S*",
    r"\bteleedu\b", r"\bgurtuledu\b", r"తెలియదు", r"గుర్తు\s*లేదు", r"గుర్తులేదు", r"గొర్తు\s*లేదు", r"గొర్తులేదు", r"గుర్తె?\S*\s*లేదు", r"లేదో", r"వేసుకున్నట్టు", r"गुर्त[ोूु]\s*ले[एई]?दू?", r"गुर्त्त[ोूु]\s*ले[एई]?दू?", r"गुर्ट्त?[ोूु]\s*ले[एई]?दू?", r"गुर्तु\s*लेदु", r"गर्त[ोूु]\s*ले[एई]?(?:दू|दु)", r"गरत्तू\s*ले[एई]?दू?", r"गु[ड़र]्?त्त?[ोूु]\s*ले[ईए]?दू?", r"नाको?\s*(?:गुर्त|गुर्त्त|गुर्ट|गरत्तू|गुड़)",
]

AFFIRMATIVE_PATTERNS = [
    r"\byes\b", r"\byeah\b", r"\byep\b", r"\btaken\b", r"\btook\b", r"\bhad\s+it\b",
    r"\bdone\b", r"\bconfirmed\b", r"\bpress\s*1\b", r"\bdtmf\s*1\b",
    r"\bhaan\b", r"\bha\b", r"\bji\b", r"\ble\s*li\b", r"\bkha\s*li\b", r"\bli\s*hai\b", r"\bli\s*thi\b",
    r"हाँ", r"हां", r"(?:^|\s)हा(?:\s|[.,!?]|$)", r"ले\s*ली", r"लेली", r"लिली\s*है", r"(?:दवाई|दर्वाई|दर्वायी)\s*(?:ली|लिली|लेली)", r"खा\s*ली", r"हो\s*गया",
    r"\bhaudu\b", r"\bhoudu\b", r"\btagonde\b", r"\btegedukonde\b", r"\btegondidini\b", r"\baytu\b",
    r"ಹೌದು", r"ತೆಗೆದುಕೊಂಡೆ", r"ತೆಗೆದುಕೊಂಡಿದ್ದೇನೆ", r"ತೆಗೆದುಕೊಂಡಿದ್ದೀನಿ", r"ತೆಗೆದುಕೊಂಡೆನು", r"ತಗೊಂಡೆ", r"ತಗೊಂಡಿದ್ದೇನೆ", r"ತಗೊಂಡಿನಿ", r"ಆಯ್ತು", r"हौदु", r"हाउदु", r"आउदू", r"अवूदू", r"अवूदु", r"(?:^|\s)[अआ](?:दू|दु|गु|ग|वुद|वुदु|उ)(?:,|\s|[.!?]|$)", r"तो\s*(?:गुं?दे|गोंदे|गोंडे)", r"त्त\s*कों?दे", r"तोग[ोंूु]ं?दे", r"(?:तगे?|देगे)[दड]ू?\s*(?:को|कु)ं?[दट]िदेने", r"(?:तगे?|देगे)[दड]ू?\s*कुनिदेने", r"कों?टिदेने", r"देखेदू\s*कुं?टिदेने", r"तगोंडे", r"तगोंदे", r"तगे", r"आय्तु", r"आइत्तु",
    r"\baam\b", r"\baama\b", r"\beduthuten\b", r"\bsaapten\b", r"\bsaapittachu\b", r"\bpotten\b",
    r"ஆம்", r"ஆமாம்", r"எடுத்துட்டேன்", r"எடுத்துக்கொண்டே", r"சாப்பிட்டேன்", r"சாப்பிட்டாச்சு", r"போட்டேன்", r"आमाम्", r"साप्पिट्टेन",
    r"\bavunu\b", r"\bveskunna\b", r"\bvesukunnanu\b", r"\bteesukunna\b", r"\bayindi\b",
    r"అవును", r"వేసుకున్నాను", r"వేసుకున్నను", r"వేసుకున్నా", r"తీసుకున్నాను", r"తీసుకున్నను", r"అయింది", r"अव\s*नु", r"अवनु", r"आवनु", r"आउनु", r"वेस्कुन्ना", r"वेस्कुनानु", r"वेस्कुननु", r"वेस्कून", r"वेस\s*कुनानु", r"वेस्को\s*नानु", r"तीस्कुलना", r"तीसुकुन्ना",
]

ALL_MEDS_KEYWORDS = [
    "all", "both", "everything", "sab", "saare", "ellavoo", "ella", "ellam", "anni",
    "सब", "सारे", "ಎಲ್ಲ", "ಎಲ್ಲವೂ", "எல்லாம்", "అన్నీ",
]

SLOT_KEYWORDS = {
    "morning": ["morning", "breakfast", "coffee", "tea", "chai", "subah", "belagge", "kaalai", "udayam", "ಬೆಳಗ್ಗೆ", "ಬೆಳಗಿನ", "सुबह", "காலை", "ఉదయం"],
    "afternoon": ["afternoon", "noon", "lunch", "dopahar", "madhyahna", "madiyam", "madhyanam", "ಮಧ್ಯಾಹ್ನ", "ಮಧ್ಯಾಹ್ನದ", "दोपहर", "மதியம்", "మధ్యాహ్నం"],
    "evening": ["evening", "dinner", "milk", "shaam", "sanje", "maalai", "sayantram", "ಸಂಜೆ", "ಶುಭ ಸಂಜೆ", "शाम", "மாலை", "సాయంత్రం"],
    "night": ["night", "bedtime", "sleep", "raat", "ratri", "iravu", "raatri", "ರಾತ್ರಿ", "ರಾತ್ರಿಯ", "रात", "இரவு", "రాత్రి"],
}

_SLOT_CANONICAL = {"morning": "Morning", "afternoon": "Afternoon", "evening": "Evening", "night": "Night"}


def extract_explicit_slot_from_text(text_lower: str) -> Optional[str]:
    """Detects explicit time-of-day slot mentions across all 5 languages."""
    if not text_lower:
        return None
    for slot_key, kws in SLOT_KEYWORDS.items():
        for kw in kws:
            if kw.isascii():
                if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text_lower):
                    return _SLOT_CANONICAL[slot_key]
            elif kw in text_lower:
                return _SLOT_CANONICAL[slot_key]
    return None

_PHONETIC_MED_HINTS = {
    "metformin": ("ಮೆಟ್", "மெட்", "మెట్", "मेट", "मेटफार्मिन"),
    "amlodipine": ("ಆಮ್ಲೋ", "ஆம்லோ", "ఆమ్లో", "एम्लो"),
    "atorvastatin": ("ಅಟೋರ್", "அடோர்", "అటోర్", "एटोर", "एटोरवास्टैटिन"),
    "glimepiride": ("ಗ್ಲಿಮೆ", "கிளிமெ", "గ్లిమె", "ग्लिमे"),
    "telmisartan": ("ಟೆಲ್ಮಿ", "டெல்மி", "టెల్మి", "टेल्मि"),
    "paracetamol": ("ಪ್ಯಾರಾ", "பாரா", "పారా", "पैरा", "पारासिटामोल", "డోలో", "ಡೋಲೋ", "டோலோ", "डोलो"),
    "aspirin": ("ಆಸ್ಪಿರಿನ್", "ஆஸ்பிரின்", "ఆస్పిరిన్", "एस्पिरिन"),
    "losartan": ("ಲೋಸಾರ್ಟನ್", "லோசார்டன்", "లోసార్టన్", "लोसार्टन"),
    "insulin": ("ಇನ್ಸುಲಿನ್", "இன்சுலின்", "ఇన్సులిన్", "इंसुलिन"),
    "thyroxine": ("ಥೈರಾಕ್ಸಿನ್", "தைராக்சின்", "థైరాక్సిన్", "थायरोक्सिन"),
    "calcium": ("ಕ್ಯಾಲ್ಸಿ", "கால்சியம்", "కాల్షియం", "कैल्शियम"),
}

_EXTRANEOUS_MED_TOKENS = (
    "aspirin", "paracetamol", "dolo", "crocin", "ibuprofen", "atorvastatin",
    "rosuvastatin", "metformin", "glimepiride", "telmisartan", "amlodipine",
    "losartan", "thyroxine", "insulin", "pantoprazole", "omeprazole",
    "azithromycin", "amoxicillin", "ecosprin", "combiflam", "clopidogrel",
)

_NON_MED_ACTIVITY_TOKENS = (
    "walk", "walking", "garden", "park", "bus", "train", "weather", "rain",
    "television", "tv", "newspaper", "laundry", "cooking", "shopping", "market",
    "मौसम", "सैर", "बाज़ार", "ಹವಾಮಾನ", "ನಡಿಗೆ", "வானிலை", "వాతావరణం",
)

_EXPLICIT_YES_ONLY_TOKENS = (
    "yes", "yeah", "yep", "haan", "haudu", "houdu", "aytu", "aama", "aam", "avunu",
    "ಹೌದು", "ಆಯ್ತು", "ஆம்", "ஆமாம்", "అవును", "हाँ", "हां",
)


def _find_unmatched_medication_name(text_lower: str, medications: List[Dict[str, Any]]) -> Optional[str]:
    """Detects when speech explicitly names a medicine not on this patient's scheduled list."""
    if not medications:
        return None
    scheduled_names = " ".join(str(m.get("name", "")).lower() for m in medications)
    for drug in _EXTRANEOUS_MED_TOKENS:
        if drug in text_lower and drug not in scheduled_names:
            return drug
    for drug_key, prefixes in _PHONETIC_MED_HINTS.items():
        if drug_key not in scheduled_names and any(pref in text_lower for pref in prefixes):
            return drug_key
    return None


def _is_unrelated_conversational_chatter(text_lower: str, medications: List[Dict[str, Any]]) -> bool:
    """Rejects incidental 'took a walk' / 'done cooking' / weather remarks unless tied to meds/explicit yes."""
    if any(tok in text_lower for tok in _EXPLICIT_YES_ONLY_TOKENS):
        return False
    if match_medications_from_text(text_lower, medications):
        return False
    if any(k in text_lower for k in ("medicine", "medication", "tablet", "pill", "dose", "dawai", "dawa", "goli", "maatre", "maathirai", "mandu", "ಮಾತ್ರೆ", "ಔಷಧಿ", "மாத்திரை", "மருந்து", "మాత్ర", "మందు", "दवाई", "गोली")):
        return False
    return any(tok in text_lower for tok in _NON_MED_ACTIVITY_TOKENS)


def detect_script_language(text: str, fallback: str = "en") -> str:
    if not text:
        return fallback if fallback in SUPPORTED_LANGUAGES else "en"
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


def _has_cross_script_phonetic_devanagari(text: str, expected_lang: str) -> bool:
    """True when kn/ta/te audio contains Devanagari phonetic transcription (full or mixed)."""
    if expected_lang not in ("kn", "ta", "te") or not text:
        return False
    return any(0x0900 <= ord(c) <= 0x097F for c in text)


def _match_any(patterns: List[str], text: str) -> List[str]:
    hits = []
    for pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE | re.UNICODE):
            hits.append(pat)
    return hits


def match_medications_from_text(
    text_lower: str,
    medications: List[Dict[str, Any]],
    explicit_slot: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Matches medications directly, phonetically across scripts, by therapeutic hint, or slot."""
    if not medications:
        return []

    if any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text_lower) or k in text_lower for k in ALL_MEDS_KEYWORDS):
        return medications

    slot_hint = explicit_slot or extract_explicit_slot_from_text(text_lower)
    matched: List[Dict[str, Any]] = []
    name_or_drug_matched: List[Dict[str, Any]] = []
    for med in medications:
        name = str(med.get("name", "")).lower()
        slot = str(med.get("slot", "")).lower()
        anchor = str(med.get("routine_anchor", "")).lower()
        tokens = [t for t in re.split(r"[^a-z0-9]+", name) if len(t) >= 3]

        by_name_or_hint = any(tok in text_lower for tok in tokens)
        if not by_name_or_hint:
            for med_key, prefixes in _PHONETIC_MED_HINTS.items():
                if med_key in name and any(pref in text_lower for pref in prefixes):
                    by_name_or_hint = True
                    break
        if (
            not by_name_or_hint
            and ("telmisartan" in name or "amlodipine" in name or "bp" in name)
            and any(k in text_lower for k in ("bp", "blood pressure", "pressure", "ಬಿಪಿ", "बीपी", "ரத்த அழுத்த", "బీపీ"))
        ):
            by_name_or_hint = True
        if (
            not by_name_or_hint
            and ("metformin" in name or "sugar" in name or "diabet" in name)
            and any(k in text_lower for k in ("sugar", "diabetes", "diabetic", "glucose", "ಮಧುಮೇಹ", "ಸಕ್ಕರೆ", "शुगर", "சர்க்கரை", "షుగర్"))
        ):
            by_name_or_hint = True
        if (
            not by_name_or_hint
            and ("calcium" in name or "vitamin" in name or "shelcal" in name)
            and any(k in text_lower for k in ("calcium", "vitamin", "d3", "bone", "shelcal", "milk", "doodh", "haalu", "paal", "ಕ್ಯಾಲ್ಸಿಯಂ", "कैल्शियम"))
        ):
            by_name_or_hint = True

        is_hit = by_name_or_hint
        if not is_hit and slot in SLOT_KEYWORDS and any(k in text_lower for k in SLOT_KEYWORDS[slot]):
            is_hit = True
        if not is_hit and anchor:
            anchor_words = [w for w in re.split(r"[^a-z0-9]+", anchor) if len(w) >= 4]
            if any(w in text_lower for w in anchor_words):
                is_hit = True

        if by_name_or_hint:
            name_or_drug_matched.append(med)
        if is_hit:
            matched.append(med)

    if slot_hint and len(matched) > 1:
        slot_filtered = [m for m in matched if normalize_slot_name(m.get("slot"), m.get("scheduled_time")) == slot_hint]
        if slot_filtered:
            return slot_filtered
    if name_or_drug_matched and len(matched) > len(name_or_drug_matched):
        if slot_hint:
            slot_names = [m for m in name_or_drug_matched if normalize_slot_name(m.get("slot"), m.get("scheduled_time")) == slot_hint]
            if slot_names:
                return slot_names
        return name_or_drug_matched

    return matched


def classify_multilingual_intent(
    transcript: Optional[str],
    language: str = "kn",
    medications: Optional[List[Dict[str, Any]]] = None,
    dtmf_digit: Optional[str] = None,
    active_medication: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Classifies intent safely across kn, ta, te, hi, en, and mixed utterances.
    Never treats negation, uncertainty, contradictions, or ambiguous phrasing as confirmation.
    """
    meds = medications or []
    clean_transcript = (transcript or "").strip()
    detected_lang = detect_script_language(clean_transcript, fallback=language)
    cross_phonetic = _has_cross_script_phonetic_devanagari(clean_transcript, language)

    if dtmf_digit is not None and str(dtmf_digit).strip():
        digit = str(dtmf_digit).strip()
        target_meds = [active_medication] if active_medication else meds[:1]
        dtmf_map = {
            "1": ("CONFIRM_TAKEN", False, False, "dtmf_keypad"),
            "2": ("DENY_OR_SKIPPED", False, False, "dtmf_keypad"),
            "0": ("REPEAT_OR_CLARIFY", True, False, "dtmf_keypad"),
            "9": ("EMERGENCY_SOS", False, True, "dtmf_keypad"),
        }
        if digit in dtmf_map:
            intent_val, clarify, emerg, src = dtmf_map[digit]
            return {
                "intent": intent_val,
                "confidence": 1.0,
                "confidence_source": src,
                "detected_language": detected_lang,
                "matched_medications": [] if digit in ("0", "9") else target_meds,
                "needs_clarification": clarify,
                "emergency_detected": emerg,
                "hesitation_cue": False,
                "cross_script_phonetic": False,
            }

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
            "cross_script_phonetic": False,
        }

    text_lower = clean_transcript.lower()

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
            "cross_script_phonetic": cross_phonetic,
        }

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
            "cross_script_phonetic": cross_phonetic,
        }

    matched_meds = match_medications_from_text(text_lower, meds)
    explicit_slot = extract_explicit_slot_from_text(text_lower)
    ambiguous_occurrences: List[Dict[str, Any]] = []
    if len(matched_meds) > 1 and not explicit_slot:
        dup_names = len({str(m.get("name", "")).strip().lower() for m in matched_meds}) < len(matched_meds)
        if dup_names:
            if active_medication and any(m.get("id") == active_medication.get("id") for m in matched_meds):
                matched_meds = [active_medication]
            else:
                ambiguous_occurrences = list(matched_meds)
    wrong_med_ref = _find_unmatched_medication_name(text_lower, meds) if not matched_meds else None
    if wrong_med_ref:
        return {
            "intent": "WRONG_MEDICATION_REFERENCE",
            "wrong_medication": wrong_med_ref,
            "confidence": 0.85,
            "confidence_source": "rule_wrong_medication_guard",
            "detected_language": detected_lang,
            "matched_medications": [],
            "explicit_slot": explicit_slot,
            "ambiguous_occurrences": [],
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": False,
            "cross_script_phonetic": cross_phonetic,
        }

    context_bound_meds = matched_meds if matched_meds else ([active_medication] if active_medication else [])

    # Explicit correction of an earlier statement ("Sorry, I actually haven't taken it")
    if _match_any(CORRECTION_PATTERNS, clean_transcript):
        neg_c = _match_any(NEGATION_PATTERNS, clean_transcript)
        pos_c = _match_any(AFFIRMATIVE_PATTERNS, clean_transcript)
        direction = "TO_NOT_TAKEN" if (neg_c or not pos_c) else "TO_TAKEN"
        return {
            "intent": "CORRECT_PREVIOUS",
            "correction_direction": direction,
            "confidence": 0.88,
            "confidence_source": "rule_correction",
            "detected_language": detected_lang,
            "matched_medications": context_bound_meds,
            "explicit_slot": explicit_slot,
            "ambiguous_occurrences": ambiguous_occurrences,
            "needs_clarification": (direction == "TO_TAKEN" and not bool(pos_c)) or bool(ambiguous_occurrences),
            "emergency_detected": False,
            "hesitation_cue": False,
            "cross_script_phonetic": cross_phonetic,
        }

    # Explicit language switch request during live session
    for pat in CHANGE_LANGUAGE_CUE:
        m = re.search(pat, clean_transcript, flags=re.IGNORECASE | re.UNICODE)
        if m:
            target_tok = (m.group(1) or "").lower()
            target_code = _LANG_NAME_TO_CODE.get(target_tok)
            if target_code:
                return {
                    "intent": "CHANGE_LANGUAGE",
                    "target_language": target_code,
                    "confidence": 0.92,
                    "confidence_source": "rule_language_switch",
                    "detected_language": detected_lang,
                    "matched_medications": [],
                    "needs_clarification": False,
                    "emergency_detected": False,
                    "hesitation_cue": False,
                    "cross_script_phonetic": False,
                }

    # Medication identification or schedule inquiry
    if _match_any(ASK_WHICH_MED_PATTERNS, clean_transcript):
        return {
            "intent": "ASK_WHICH_MEDICATION",
            "confidence": 0.9,
            "confidence_source": "rule_which_medication",
            "detected_language": detected_lang,
            "matched_medications": context_bound_meds,
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": False,
            "cross_script_phonetic": cross_phonetic,
        }

    if _match_any(ASK_SCHEDULE_PATTERNS, clean_transcript):
        return {
            "intent": "ASK_SCHEDULE_TIME",
            "confidence": 0.9,
            "confidence_source": "rule_schedule_inquiry",
            "detected_language": detected_lang,
            "matched_medications": context_bound_meds,
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": False,
            "cross_script_phonetic": cross_phonetic,
        }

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
            "cross_script_phonetic": cross_phonetic,
        }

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
            "cross_script_phonetic": cross_phonetic,
        }

    neg_hits = _match_any(NEGATION_PATTERNS, clean_transcript)
    uncertain_hits = _match_any(UNCERTAIN_PATTERNS, clean_transcript)
    pos_hits = _match_any(AFFIRMATIVE_PATTERNS, clean_transcript)

    if _match_any(END_CONVERSATION_PATTERNS, clean_transcript) and not (pos_hits or neg_hits):
        return {
            "intent": "USER_END_CONVERSATION",
            "confidence": 0.9,
            "confidence_source": "rule_end_conversation",
            "detected_language": detected_lang,
            "matched_medications": [],
            "needs_clarification": False,
            "emergency_detected": False,
            "hesitation_cue": False,
            "cross_script_phonetic": cross_phonetic,
        }

    # Multi-medication split contrast ("Took BP but forgot Calcium")
    if pos_hits and neg_hits and len(meds) > 1:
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
            if confirmed_part and skipped_part:
                return {
                    "intent": "MIXED_ADHERENCE",
                    "confidence": 0.85,
                    "confidence_source": "clause_negation_parser",
                    "detected_language": detected_lang,
                    "matched_medications": confirmed_part,
                    "skipped_medications": skipped_part,
                    "needs_clarification": True,
                    "emergency_detected": False,
                    "hesitation_cue": False,
                    "cross_script_phonetic": cross_phonetic,
                }

    # Double negatives & ambiguous doubt ALWAYS force clarification
    if _match_any(DOUBLE_NEG_AMBIGUITY_PATTERNS, clean_transcript):
        return {
            "intent": "UNCERTAIN_RESPONSE",
            "confidence": 0.75,
            "confidence_source": "rule_double_negative_guard",
            "detected_language": detected_lang,
            "matched_medications": context_bound_meds,
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": True,
            "cross_script_phonetic": cross_phonetic,
        }

    if uncertain_hits:
        return {
            "intent": "UNCERTAIN_RESPONSE",
            "confidence": 0.78,
            "confidence_source": "rule_uncertainty_lexicon",
            "detected_language": detected_lang,
            "matched_medications": context_bound_meds,
            "needs_clarification": True,
            "emergency_detected": False,
            "hesitation_cue": True,
            "cross_script_phonetic": cross_phonetic,
        }

    # Negation ALWAYS takes precedence over affirmation for single-medication contradictions
    if neg_hits:
        return {
            "intent": "DENY_OR_SKIPPED",
            "confidence": 0.9,
            "confidence_source": "rule_negation_lexicon",
            "detected_language": detected_lang,
            "matched_medications": context_bound_meds,
            "explicit_medication_named": bool(matched_meds),
            "explicit_slot": explicit_slot,
            "ambiguous_occurrences": ambiguous_occurrences,
            "needs_clarification": bool(ambiguous_occurrences),
            "emergency_detected": False,
            "hesitation_cue": False,
            "cross_script_phonetic": cross_phonetic,
        }

    if pos_hits:
        if _is_unrelated_conversational_chatter(text_lower, meds):
            return {
                "intent": "UNRELATED_CONVERSATION",
                "confidence": 0.65,
                "confidence_source": "rule_unrelated_chatter_guard",
                "detected_language": detected_lang,
                "matched_medications": [],
                "explicit_slot": explicit_slot,
                "ambiguous_occurrences": [],
                "needs_clarification": True,
                "emergency_detected": False,
                "hesitation_cue": False,
                "cross_script_phonetic": cross_phonetic,
            }
        word_count = len(clean_transcript.split())
        conf = 0.91 if word_count <= 8 else 0.84
        return {
            "intent": "CONFIRM_TAKEN",
            "confidence": conf,
            "confidence_source": "rule_affirmative_lexicon",
            "detected_language": detected_lang,
            "matched_medications": context_bound_meds if context_bound_meds else matched_meds,
            "explicit_medication_named": bool(matched_meds),
            "explicit_slot": explicit_slot,
            "ambiguous_occurrences": ambiguous_occurrences,
            "needs_clarification": bool(ambiguous_occurrences) or (len(matched_meds) == 0 and active_medication is None and len(meds) > 1),
            "emergency_detected": False,
            "hesitation_cue": False,
            "cross_script_phonetic": cross_phonetic,
        }

    return {
        "intent": "UNCLEAR",
        "confidence": 0.35,
        "confidence_source": "no_intent_match",
        "detected_language": detected_lang,
        "matched_medications": context_bound_meds,
        "explicit_slot": explicit_slot,
        "ambiguous_occurrences": ambiguous_occurrences,
        "needs_clarification": True,
        "emergency_detected": False,
        "hesitation_cue": False,
        "cross_script_phonetic": cross_phonetic,
    }


def transcribe_audio_if_configured(
    audio_bytes: bytes,
    language: str = "kn",
    sample_rate: int = 16000,
) -> Dict[str, Any]:
    """Runs local offline Faster-Whisper recognition cleanly; never fabricates transcripts."""
    from voice.providers import get_voice_router

    router = get_voice_router()
    return router.stt_provider.transcribe(audio_bytes, language=language, sample_rate=sample_rate)


# Backward-compatible primary prompt map plus warm, respectful natural variants (Task 8)
PROMPTS: Dict[str, Dict[str, str]] = {
    "en": {
        "med_check": "Hello {salutation}, have you taken your {med} for the {slot} schedule?",
        "clarify_unclear": "Sorry {salutation}, I did not catch that clearly. Have you taken your {med} yet?",
        "clarify_hesitation": "Just to be sure, {salutation}, have you already taken your {med} after {anchor}, or are you unsure?",
        "confirmed": "Saved, {salutation} — {med} recorded.",
        "skipped": "Thank you for letting me know, {salutation}. I have noted that your {med} has not been taken yet, and {caregiver} can see this update.",
        "corrected": "Thank you for clarifying, {salutation}. I have updated your record so {med} is marked as not taken yet.",
        "which_med": "{salutation}, this check-in is for your {slot} {med}. Have you taken it today?",
        "schedule_info": "{salutation}, your {med} is scheduled for {slot} at {time}, usually with {anchor}. Have you taken it yet?",
        "low_conf_clarify": "Sorry {salutation}, the microphone sounded faint. Please confirm if you took your {med}, or press 1 if taken and 2 if not yet.",
        "manual_fallback_offer": "{salutation}, I am still having trouble hearing clearly. Please tap Speak Now once more, or tap button 1 for Taken or 2 for Not Taken.",
        "session_expired": "{salutation}, this check-in timed out to keep your schedule accurate. Please start a fresh check-in.",
        "goodbye": "Thank you for checking in today, {salutation}. Take care.",
        "refill_noted": "Got it {salutation}. I have asked {caregiver} to approve a refill for your {med}.",
        "emergency": "{salutation}, if this is an emergency, please dial 108 directly. SvaraPrana cannot dispatch emergency services, and I have logged an urgent alert for {caregiver}.",
        "silence_retry": "{salutation}, I did not hear anything yet. Please let me know whenever you are ready if you took your {med}.",
        "silence_followup": "I could not hear a reply right now, {salutation}. I have marked this check-in as incomplete so {caregiver} can follow up gently later.",
        "unable_to_complete": "{salutation}, I was unable to complete your voice check-in clearly right now. No tablet count was changed, and you can tap button 1 or 2 anytime or let {caregiver} help later.",
        "cancelled": "Paused cleanly, {salutation}. Speak or tap anytime when you are ready.",
        "audio_quality_retry": "{quality_msg} Please confirm if you took your {med}, or press 1 for taken or 2 for not yet.",
        "medical_guardrail": "I can only remind and record your scheduled doses, {salutation}. Please speak with your doctor, pharmacist, or {caregiver} before changing or making up a dose.",
        "all_done_today": "All scheduled medicines for today are now confirmed, {salutation}. If anything needs adjustment, say I made a mistake or use Correct this entry.",
        "wrong_med": "I heard a different medicine name, {salutation}. This check-in is specifically for your {med}. Have you taken your {med} today?",
        "no_meds_due_next": "Hello {salutation}, no medicines are due right now. Next: {next_med} at {next_time}.",
        "no_meds_due_done": "Hello {salutation}, today's medicines are completed. Say I made a mistake to adjust an entry.",
        "no_meds_due_none": "Hello {salutation}, no medicines are scheduled right now.",
        "routine_completed_next": "{slot} routine complete. Next: {next_med} at {next_time}.",
        "routine_completed_only": "{slot} routine complete, {salutation}.",
        "overdue_notice": "Note: {overdue_med} ({overdue_slot} {overdue_time}) is overdue and unconfirmed. Please do not double-dose; let me know if you already took it.",
        "occurrence_disambiguate": "{salutation}, I see multiple doses of {med} today ({options}). Which time or routine did you mean?",
        "historical_confirmed": "Thank you {salutation}. Recorded your {slot} ({time}) {med} dose.",
        "historical_skipped": "Noted {salutation}. Marked your {slot} ({time}) {med} dose as not taken yet, and {caregiver} can see this.",
    },
    "kn": {
        "med_check": "ನಮಸ್ಕಾರ {salutation}, ಇಂದು ಬೆಳಗಿನ ನಿಮ್ಮ {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
        "clarify_unclear": "ಕ್ಷಮಿಸಿ {salutation}, ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ. ನಿಮ್ಮ {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
        "clarify_hesitation": "ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಲು ಕೇಳುತ್ತಿದ್ದೇನೆ {salutation}, {anchor} ನಂತರ ನಿಮ್ಮ {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ ಅಥವಾ ಇನ್ನೂ ಅನುಮಾನವಿದೆಯೇ?",
        "confirmed": "ಸರಿ {salutation}, {med} ದಾಖಲಾಗಿದೆ.",
        "skipped": "ಸರಿ {salutation}, ಚಿಂತೆ ಬೇಡ. ನಿಮ್ಮ {med} ಇನ್ನೂ ತೆಗೆದುಕೊಂಡಿಲ್ಲ ಎಂದು ದಾಖಲಿಸಿದ್ದೇನೆ ಮತ್ತು {caregiver} ಅವರಿಗೆ ತಿಳಿಸಿದ್ದೇನೆ.",
        "corrected": "ಸರಿಪಡಿಸಿದಕ್ಕೆ ಧನ್ಯವಾದಗಳು {salutation}. ನಿಮ್ಮ {med} ಇನ್ನೂ ತೆಗೆದುಕೊಂಡಿಲ್ಲ ಎಂದು ದಾಖಲೆಯನ್ನು ನವೀಕರಿಸಿದ್ದೇನೆ.",
        "which_med": "{salutation}, ಇದು ನಿಮ್ಮ {slot} {med} ಬಗೆಗಿನ ವಿಚಾರಣೆ. ಇದನ್ನು ಇಂದು ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
        "schedule_info": "{salutation}, ನಿಮ್ಮ {med} ಮಾತ್ರೆ {slot} ವೇಳೆ {time} ಕ್ಕೆ, ಸಾಮಾನ್ಯವಾಗಿ {anchor} ಜೊತೆ ನಿಗದಿಯಾಗಿದೆ. ಈಗ ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
        "low_conf_clarify": "ಕ್ಷಮಿಸಿ {salutation}, ಧ್ವನಿ ಸ್ವಲ್ಪ ಕ್ಷೀಣವಾಗಿತ್ತು. ದಯವಿಟ್ಟು ನಿಮ್ಮ {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ ಎಂದು ಖಚಿತಪಡಿಸಿ, ಅಥವಾ 1 ಒತ್ತಿ.",
        "manual_fallback_offer": "{salutation}, ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಲು ತೊಂದರೆಯಾಗುತ್ತಿದೆ. ಮತ್ತೊಮ್ಮೆ ಮಾತನಾಡಿ ಅಥವಾ ತೆಗೆದುಕೊಂಡಿದ್ದರೆ 1, ಇಲ್ಲದಿದ್ದರೆ 2 ಒತ್ತಿ.",
        "session_expired": "ಸಮಯ ಮೀರಿದ ಕಾರಣ ಈ ಚೆಕ್-ಇನ್ ಮುಗಿದಿದೆ {salutation}. ದಯವಿಟ್ಟು ಹೊಸ ಚೆಕ್-ಇನ್ ಪ್ರಾರಂಭಿಸಿ.",
        "goodbye": "ಮಾತನಾಡಿದಕ್ಕೆ ಧನ್ಯವಾದಗಳು {salutation}. ಆರೋಗ್ಯದಿಂದಿರಿ.",
        "refill_noted": "ಸರಿ {salutation}. ನಿಮ್ಮ {med} ತರಿಸಲು {caregiver} ಅವರ ಅನುಮೋದನೆಗೆ ಕಳುಹಿಸಿದ್ದೇನೆ.",
        "emergency": "{salutation}, ಇದು ತುರ್ತು ಪರಿಸ್ಥಿತಿಯಾಗಿದ್ದರೆ ದಯವಿಟ್ಟು ನೇರವಾಗಿ ನೂರಾ ಎಂಟಕ್ಕೆ ಕರೆ ಮಾಡಿ. ಸ್ವರಪ್ರಾಣ ಆಂಬ್ಯುಲೆನ್ಸ್ ಕಳುಹಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ; {caregiver} ಅವರಿಗೆ ತುರ್ತು ಎಚ್ಚರಿಕೆ ದಾಖಲಿಸಿದ್ದೇನೆ.",
        "silence_retry": "{salutation}, ಕೇಳಿಸುತ್ತಿದೆಯೇ? ಸಿದ್ಧವಾದಾಗ ನಿಮ್ಮ {med} ತಗೊಂಡ್ರಾ ಎಂದು ಹೇಳಿ.",
        "silence_followup": "ಈಗ ಉತ್ತರ ಕೇಳಿಸಲಿಲ್ಲ {salutation}. ಈ ಚೆಕ್-ಇನ್ ಪೂರ್ಣಗೊಳ್ಳಲಿಲ್ಲ ಎಂದು ದಾಖಲಿಸಿದ್ದೇನೆ; {caregiver} ನಂತರ ವಿಚಾರಿಸುತ್ತಾರೆ.",
        "unable_to_complete": "ಕ್ಷಮಿಸಿ {salutation}, ಈಗ ಧ್ವನಿ ಚೆಕ್-ಇನ್ ಪೂರ್ಣಗೊಳಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಮಾತ್ರೆ ಲೆಕ್ಕ ಬದಲಿಸಿಲ್ಲ; 1 ಅಥವಾ 2 ಒತ್ತಿ ಅಥವಾ ನಂತರ {caregiver} ಸಹಾಯ ಪಡೆಯಿರಿ.",
        "cancelled": "ಸರಿ {salutation}, ಈಗ ನಿಲ್ಲಿಸಿದ್ದೇನೆ. ನೀವು ಸಿದ್ಧವಾದಾಗ ಮತ್ತೆ ಮಾತನಾಡಿ.",
        "audio_quality_retry": "{quality_msg} ನಿಮ್ಮ {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ ಎಂದು ಖಚಿತಪಡಿಸಿ, ಅಥವಾ 1 ಅಥವಾ 2 ಒತ್ತಿ.",
        "medical_guardrail": "ನಾನು ಕೇವಲ ನಿಮ್ಮ ನಿಗದಿತ {med} ನೆನಪಿಸಲು ಮತ್ತು ದಾಖಲಿಸಲು ಮಾತ್ರ ಸಹಾಯ ಮಾಡಬಲ್ಲೆ {salutation}. ಡೋಸ್ ಬದಲಿಸುವ ಮೊದಲು ದಯವಿಟ್ಟು ವೈದ್ಯರು ಅಥವಾ {caregiver} ಅವರನ್ನು ಕೇಳಿ.",
        "all_done_today": "ಇಂದಿನ ಎಲ್ಲಾ ನಿಗದಿತ ಔಷಧಿಗಳು ಈಗ ದೃಢಪಟ್ಟಿವೆ {salutation}. ಏನಾದರೂ ಬದಲಾಯಿಸಬೇಕಿದ್ದರೆ ನಾನು ತಪ್ಪು ಮಾಡಿದ್ದೇನೆ ಎಂದು ಹೇಳಬಹುದು.",
        "wrong_med": "ನೀವು ಬೇರೆ ಔಷಧಿಯ ಹೆಸರು ಹೇಳಿದಿರಿ {salutation}. ಇದು ನಿಮ್ಮ {med} ಮಾತ್ರೆಯ ವಿಚಾರಣೆ — ಇಂದು {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
        "no_meds_due_next": "ನಮಸ್ಕಾರ {salutation}, ಸದ್ಯಕ್ಕೆ ಔಷಧಿ ಬಾಕಿ ಇಲ್ಲ. ಮುಂದಿನದು {next_time} ಕ್ಕೆ {next_med}.",
        "no_meds_due_done": "ನಮಸ್ಕಾರ {salutation}, ಇಂದಿನ ಎಲ್ಲಾ ಔಷಧಿಗಳು ಪೂರ್ಣಗೊಂಡಿವೆ. ಬದಲಾಯಿಸಬೇಕಿದ್ದರೆ ತಪ್ಪಾಗಿದೆ ಎಂದು ಹೇಳಿ.",
        "no_meds_due_none": "ನಮಸ್ಕಾರ {salutation}, ಸದ್ಯಕ್ಕೆ ಯಾವುದೇ ಔಷಧಿ ನಿಗದಿಯಾಗಿಲ್ಲ.",
        "routine_completed_next": "{slot} ಔಷಧಿ ಮುಗಿಯಿತು. ಮುಂದಿನದು {next_time} ಕ್ಕೆ {next_med}.",
        "routine_completed_only": "{slot} ಔಷಧಿ ವಿಚಾರಣೆ ಪೂರ್ಣಗೊಂಡಿದೆ {salutation}.",
        "overdue_notice": "ಸೂಚನೆ: {overdue_slot} {overdue_time} ರ {overdue_med} ಇನ್ನೂ ದಾಖಲಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಎರಡು ಮಾತ್ರೆ ಒಟ್ಟಿಗೆ ತೆಗೆದುಕೊಳ್ಳಬೇಡಿ; ಮೊದಲೇ ತೆಗೆದುಕೊಂಡಿದ್ದರೆ ತಿಳಿಸಿ.",
        "occurrence_disambiguate": "{salutation}, ಇಂದು {med} ಮಾತ್ರೆಗೆ ಹಲವು ಸಮಯಗಳಿವೆ ({options}). ನೀವು ಯಾವ ಸಮಯದ ಬಗ್ಗೆ ಹೇಳುತ್ತಿದ್ದೀರಿ?",
        "historical_confirmed": "ಧನ್ಯವಾದಗಳು {salutation}. ನಿಮ್ಮ {slot} ({time}) {med} ಸೇವನೆ ದಾಖಲಿಸಿದ್ದೇನೆ.",
        "historical_skipped": "ಸರಿ {salutation}. ನಿಮ್ಮ {slot} ({time}) {med} ಇನ್ನೂ ತೆಗೆದುಕೊಂಡಿಲ್ಲ ಎಂದು ದಾಖಲಿಸಿದ್ದೇನೆ ಮತ್ತು {caregiver} ಅವರಿಗೆ ತಿಳಿಸಿದ್ದೇನೆ.",
    },
    "ta": {
        "med_check": "வணக்கம் {salutation}, இன்று உங்கள் {med} சாப்பிட்டீர்களா?",
        "clarify_unclear": "மன்னிக்கவும் {salutation}, தெளிவாகக் கேட்கவில்லை. உங்கள் {med} எடுத்துக்கொண்டீர்களா?",
        "clarify_hesitation": "உறுதிப்படுத்தக் கேட்கிறேன் {salutation}, {anchor} பிறகு {med} எடுத்துவிட்டீர்களா அல்லது உறுதியாகத் தெரியவில்லையா?",
        "confirmed": "நன்றி {salutation}, {med} பதிவானது.",
        "skipped": "பரவாயில்லை {salutation}. நீங்கள் இன்னும் {med} எடுக்கவில்லை என்று பதிவு செய்து {caregiver} அவர்களுக்குத் தெரிவிக்கிறேன்.",
        "corrected": "தெளிவுபடுத்தியதற்கு நன்றி {salutation}. உங்கள் {med} இன்னும் எடுக்கவில்லை என்று மாற்றியுள்ளேன்.",
        "which_med": "{salutation}, இது உங்கள் {slot} {med} பற்றிய கேள்வி. இன்று இதை எடுத்துக்கொண்டீர்களா?",
        "schedule_info": "{salutation}, உங்கள் {med} நேரம் {slot} {time}, பொதுவாக {anchor} நேரத்தில் எடுக்க வேண்டும். எடுத்துவிட்டீர்களா?",
        "low_conf_clarify": "மன்னிக்கவும் {salutation}, குரல் தெளிவாகக் கேட்கவில்லை. உங்கள் {med} எடுத்துக்கொண்டீர்களா என மீண்டும் சொல்லுங்கள் அல்லது 1 அழுத்தவும்.",
        "manual_fallback_offer": "{salutation}, தெளிவாகக் கேட்க சிரமமாக உள்ளது. மீண்டும் பேசவும் அல்லது எடுத்திருந்தால் 1, இல்லையெனில் 2 அழுத்தவும்.",
        "session_expired": "நேரம் முடிந்ததால் இந்தச் சரிபார்ப்பு நிறைவடைந்தது {salutation}. தயவுசெய்து புதிய சரிபார்ப்பைத் தொடங்கவும்.",
        "goodbye": "பேசினதற்கு நன்றி {salutation}. நலமுடன் இருங்கள்.",
        "refill_noted": "சரி {salutation}. உங்கள் {med} மீண்டும் வாங்க {caregiver} ஒப்புதலுக்கு அனுப்பியுள்ளேன்.",
        "emergency": "{salutation}, இது அவசரநிலை என்றால் உடனே நூற்றி எட்டு அழைக்கவும். ஸ்வரபிராணா அவசர சேவையை அனுப்ப முடியாது; {caregiver} அவர்களுக்கு அவசர தகவல் பதிவு செய்யப்பட்டுள்ளது.",
        "silence_retry": "{salutation}, கேட்கிறதா? தயாராகும்போது உங்கள் {med} எடுத்துக்கொண்டீர்களா என்று சொல்லுங்கள்.",
        "silence_followup": "இப்போது பதில் கேட்கவில்லை {salutation}. இந்தச் சரிபார்ப்பு முடிவடையவில்லை எனப் பதிவானது; {caregiver} பிறகு விசாரிப்பார்.",
        "unable_to_complete": "மன்னிக்கவும் {salutation}, இப்போது குரல் சரிபார்ப்பை முடிக்க முடியவில்லை. மாத்திரை எண்ணிக்கை மாற்றப்படவில்லை; 1 அல்லது 2 அழுத்தலாம்.",
        "cancelled": "சரி {salutation}, இப்போது நிறுத்திவிட்டேன். நீங்கள் தயாரானதும் மீண்டும் பேசலாம்.",
        "audio_quality_retry": "{quality_msg} உங்கள் {med} எடுத்துக்கொண்டீர்களா என உறுதிப்படுத்தவும் அல்லது 1 அல்லது 2 அழுத்தவும்.",
        "medical_guardrail": "பரிந்துரைக்கப்பட்ட {med} நினைவூட்ட மட்டுமே என்னால் உதவ முடியும் {salutation}. அளவை மாற்றும் முன் மருத்துவர் அல்லது {caregiver} அவர்களிடம் கேளுங்கள்.",
        "all_done_today": "இன்றைய அனைத்து மருந்துகளும் இப்போது உறுதிப்படுத்தப்பட்டுள்ளன {salutation}. ஏதேனும் மாற்றம் தேவைப்பட்டால் தவறாகப் பதிவானது என்று சொல்லலாம்.",
        "wrong_med": "நீங்கள் வேறு மருந்தின் பெயரைச் சொன்னீர்கள் {salutation}. இது உங்கள் {med} பற்றிய சரிபார்ப்பு — இன்று {med} எடுத்துக்கொண்டீர்களா?",
        "no_meds_due_next": "வணக்கம் {salutation}, இப்போது மருந்து நேரமில்லை. அடுத்தது {next_time} மணிக்கு {next_med}.",
        "no_meds_due_done": "வணக்கம் {salutation}, இன்றைய அனைத்து மருந்துகளும் முடிந்துவிட்டன. மாற்றம் தேவைப்பட்டால் தவறாகப் பதிவானது என்று சொல்லலாம்.",
        "no_meds_due_none": "வணக்கம் {salutation}, இப்போது எந்த மருந்தும் பட்டியலில் இல்லை.",
        "routine_completed_next": "{slot} சரிபார்ப்பு முடிந்தது. அடுத்தது {next_time} மணிக்கு {next_med}.",
        "routine_completed_only": "{slot} சரிபார்ப்பு நிறைவடைந்தது {salutation}.",
        "overdue_notice": "குறிப்பு: {overdue_slot} {overdue_time} மணி {overdue_med} இன்னும் பதிவு செய்யப்படவில்லை. இரண்டு மாத்திரைகளை ஒன்றாக எடுக்க வேண்டாம்; ஏற்கனவே எடுத்திருந்தால் சொல்லுங்கள்.",
        "occurrence_disambiguate": "{salutation}, இன்று {med} மருந்திற்குப் பல நேரங்கள் உள்ளன ({options}). நீங்கள் எந்த நேர மருந்தைச் சொல்கிறீர்கள்?",
        "historical_confirmed": "நன்றி {salutation}. உங்கள் {slot} ({time}) {med} எடுத்ததாகப் பதிவு செய்யப்பட்டது.",
        "historical_skipped": "சரி {salutation}. உங்கள் {slot} ({time}) {med} இன்னும் எடுக்கவில்லை என்று பதிவு செய்து {caregiver} அவர்களுக்குத் தெரிவிக்கிறேன்.",
    },
    "te": {
        "med_check": "నమస్కారం {salutation}, ఈరోజు మీ {med} వేసుకున్నారా?",
        "clarify_unclear": "క్షమించండి {salutation}, స్పష్టంగా వినిపించలేదు. మీరు {med} వేసుకున్నారా?",
        "clarify_hesitation": "నిర్ధారించుకోవడానికి అడుగుతున్నాను {salutation}, {anchor} తర్వాత {med} వేసుకున్నారా లేక సందేహంగా ఉందా?",
        "confirmed": "సరే {salutation}, {med} నమోదైంది.",
        "skipped": "పర్వాలేదు {salutation}. మీరు ఇంకా {med} వేసుకోలేదని నమోదు చేసి {caregiver} గారికి తెలియజేశాను.",
        "corrected": "చెప్పినందుకు ధన్యవాదాలు {salutation}. మీ {med} ఇంకా వేసుకోలేదని మార్చి నమోదు చేశాను.",
        "which_med": "{salutation}, ఇది మీ {slot} {med} గురించిన ప్రశ్న. ఈరోజు దీనిని వేసుకున్నారా?",
        "schedule_info": "{salutation}, మీ {med} సమయం {slot} {time} గంటలకు, సాధారణంగా {anchor} తర్వాత వేసుకోవాలి. వేసుకున్నారా?",
        "low_conf_clarify": "క్షమించండి {salutation}, గొంతు స్పష్టంగా వినిపించలేదు. దయచేసి మీ {med} వేసుకున్నారా అని నిర్ధారించండి లేదా 1 నొక్కండి.",
        "manual_fallback_offer": "{salutation}, స్పష్టంగా వినలేకపోతున్నాను. దయచేసి మళ్ళీ మాట్లాడండి లేదా వేసుకుంటే 1, లేకుంటే 2 నొక్కండి.",
        "session_expired": "సమయం ముగియడంతో ఈ చెక్-ఇన్ ముగిసింది {salutation}. దయచేసి కొత్త చెక్-ఇన్ ప్రారంభించండి.",
        "goodbye": "మాట్లాడినందుకు ధన్యవాదాలు {salutation}. జాగ్రత్తగా ఉండండి.",
        "refill_noted": "సరే {salutation}. మీ {med} మళ్ళీ తెప్పించడానికి {caregiver} అనుమతికి పంపాను.",
        "emergency": "{salutation}, ఇది అత్యవసర పరిస్థితి అయితే దయచేసి నేరుగా నూట ఎనిమిదికి కాల్ చేయండి. స్వరప్రాణ అత్యవసర వాహనాన్ని పంపలేదు; {caregiver} గారికి అత్యవసర హెచ్చరిక నమోదు చేశాము.",
        "silence_retry": "{salutation}, వినిపిస్తోందా? సిద్ధమైనప్పుడు మీ {med} వేసుకున్నారా చెప్పండి.",
        "silence_followup": "ప్రస్తుతం సమాధానం రాలేదు {salutation}. ఈ చెక్-ఇన్ పూర్తికాలేదని నమోదు చేశాము; {caregiver} తర్వాత మాట్లాడతారు.",
        "unable_to_complete": "క్షమించండి {salutation}, ఇప్పుడు వాయిస్ చెక్-ఇన్ పూర్తి చేయలేకపోయాము. మాత్రల సంఖ్య మార్చలేదు; 1 లేదా 2 నొక్కవచ్చు.",
        "cancelled": "సరే {salutation}, ఇప్పుడు ఆపివేశాను. మీరు సిద్ధంగా ఉన్నప్పుడు మళ్ళీ మాట్లాడండి.",
        "audio_quality_retry": "{quality_msg} మీ {med} వేసుకున్నారా అని నిర్ధారించండి లేదా 1 లేదా 2 నొక్కండి.",
        "medical_guardrail": "సూచించిన {med} గుర్తుచేయడానికి మాత్రమే నేను సహాయపడగలను {salutation}. మోతాదు మార్చే ముందు దయచేసి వైద్యుడిని లేదా {caregiver} గారిని అడగండి.",
        "all_done_today": "ఈరోజు మీ అన్ని మందులు ఇప్పుడు నిర్ధారించబడ్డాయి {salutation}. ఏదైనా మార్చాలంటే తప్పుగా నమోదైంది అని చెప్పవచ్చు.",
        "wrong_med": "మీరు వేరే మందు పేరు చెప్పారు {salutation}. ఇది మీ {med} గురించిన చెక్-ఇన్ — ఈరోజు {med} వేసుకున్నారా?",
        "no_meds_due_next": "నమస్కారం {salutation}, ఇప్పుడు మందు సమయం కాదు. తదుపరి {next_time} కు {next_med}.",
        "no_meds_due_done": "నమస్కారం {salutation}, ఈరోజు మీ అన్ని మందులు పూర్తయ్యాయి. ఏదైనా మార్చాలంటే తప్పుగా నమోదైంది అని చెప్పండి.",
        "no_meds_due_none": "నమస్కారం {salutation}, ప్రస్తుతం ఏ మందు షెడ్యూల్ కాలేదు.",
        "routine_completed_next": "{slot} సమయం పూర్తయింది. తదుపరి {next_time} కు {next_med}.",
        "routine_completed_only": "{slot} చెక్-ఇన్ పూర్తయింది {salutation}.",
        "overdue_notice": "గమనిక: {overdue_slot} {overdue_time} గంటల {overdue_med} ఇంకా నమోదు కాలేదు. దయచేసి రెండు మాత్రలు ఒకేసారి వేసుకోవద్దు; ముందే వేసుకుని ఉంటే చెప్పండి.",
        "occurrence_disambiguate": "{salutation}, ఈరోజు {med} మందుకు ఒకటి కంటే ఎక్కువ సమయాలు ఉన్నాయి ({options}). మీరు ఏ సమయం గురించి చెప్తున్నారు?",
        "historical_confirmed": "ధన్యవాదాలు {salutation}. మీ {slot} ({time}) {med} నమోదు చేశాను.",
        "historical_skipped": "పర్వాలేదు {salutation}. మీ {slot} ({time}) {med} ఇంకా వేసుకోలేదని నమోదు చేసి {caregiver} గారికి తెలియజేశాను.",
    },
    "hi": {
        "med_check": "नमस्ते {salutation}, क्या आपने आज अपनी {med} ली है?",
        "clarify_unclear": "माफ़ कीजिए {salutation}, आवाज़ साफ़ नहीं सुनाई दी। क्या आपने अपनी {med} ली है?",
        "clarify_hesitation": "पक्का करने के लिए पूछ रहा हूँ {salutation}, क्या आपने {anchor} के बाद {med} ली है या अभी तय नहीं है?",
        "confirmed": "ठीक है {salutation}, {med} दर्ज हो गई।",
        "skipped": "कोई बात नहीं {salutation}। मैंने नोट कर लिया है कि आपने अभी {med} नहीं ली है, और {caregiver} को सूचित कर दिया है।",
        "corrected": "बताने के लिए धन्यवाद {salutation}। मैंने आपका रिकॉर्ड बदलकर {med} को अभी नहीं ली गई में अपडेट कर दिया है।",
        "which_med": "{salutation}, यह जांच आपकी {slot} की {med} के बारे में है। क्या आपने आज यह ले ली है?",
        "schedule_info": "{salutation}, आपकी {med} का समय {slot} {time} है, आमतौर पर {anchor} के बाद। क्या आपने इसे ले लिया है?",
        "low_conf_clarify": "माफ़ कीजिए {salutation}, आवाज़ बहुत धीमी सुनाई दी। कृपया दोबारा बताएं कि आपने {med} ली है, या 1 दबाएं।",
        "manual_fallback_offer": "{salutation}, मुझे साफ़ सुनने में कठिनाई हो रही है। कृपया फिर से बोलें, या ली हो तो 1 और न ली हो तो 2 दबाएं।",
        "session_expired": "समय समाप्त होने के कारण यह सत्र बंद हो गया है {salutation}। कृपया नया चेक-इन शुरू करें।",
        "goodbye": "बात करने के लिए धन्यवाद {salutation}। अपना ध्यान रखिए।",
        "refill_noted": "ठीक है {salutation}। मैंने {med} मँगवाने के लिए {caregiver} की मंज़ूरी का अनुरोध भेजा है।",
        "emergency": "{salutation}, यदि यह आपात स्थिति है तो कृपया सीधे एक सौ आठ पर कॉल करें। स्वरप्राण एम्बुलेंस नहीं भेज सकता; मैंने {caregiver} के लिए तुरंत अलर्ट दर्ज कर दिया है।",
        "silence_retry": "{salutation}, क्या आप सुन पा रहे हैं? जब तैयार हों, बताएं कि आपने {med} ली है या नहीं।",
        "silence_followup": "अभी जवाब नहीं मिला {salutation}। यह चेक-इन पूरा नहीं हो सका; मैं {caregiver} को बाद में बात करने के लिए कह दूँगा।",
        "unable_to_complete": "माफ़ कीजिए {salutation}, अभी यह चेक-इन साफ़ पूरा नहीं हो सका। दवाई की गिनती नहीं बदली गई है; आप 1 या 2 दबा सकते हैं।",
        "cancelled": "ठीक है {salutation}, अभी रोक दिया है। जब आप तैयार हों तब फिर से बोलें।",
        "audio_quality_retry": "{quality_msg} कृपया पक्का बताएं कि आपने {med} ली है, या 1 या 2 दबाएं।",
        "medical_guardrail": "मैं केवल आपकी तय {med} की याद दिला सकता हूँ {salutation}। खुराक बदलने या छूटी गोली लेने से पहले कृपया डॉक्टर या {caregiver} से सलाह लें।",
        "all_done_today": "आज की आपकी सभी तय दवाइयाँ अब दर्ज हो गई हैं {salutation}। यदि कुछ बदलना हो तो आप बता सकते हैं कि गलती से दर्ज हो गया।",
        "wrong_med": "आपने किसी दूसरी दवाई का नाम लिया {salutation}। यह जांच आपकी {med} के लिए है — क्या आपने आज {med} ले ली है?",
        "no_meds_due_next": "नमस्ते {salutation}, अभी कोई दवाई बाकी नहीं है। अगली {next_time} बजे {next_med} है।",
        "no_meds_due_done": "नमस्ते {salutation}, आज की आपकी सभी तय दवाइयाँ पूरी हो गई हैं। यदि कुछ बदलना हो तो बताएं कि गलती से दर्ज हो गया।",
        "no_meds_due_none": "नमस्ते {salutation}, अभी कोई दवाई तय नहीं है।",
        "routine_completed_next": "{slot} की जांच पूरी हुई। अगली {next_time} बजे {next_med} है।",
        "routine_completed_only": "{slot} की जांच पूरी हुई {salutation}।",
        "overdue_notice": "सूचना: आपकी {overdue_slot} {overdue_time} की {overdue_med} अभी दर्ज नहीं हुई है। कृपया डबल डोज़ न लें; यदि पहले ले ली हो तो बताएं।",
        "occurrence_disambiguate": "{salutation}, आज {med} की एक से अधिक खुराक तय हैं ({options})। आप किस समय की दवाई के बारे में बता रहे हैं?",
        "historical_confirmed": "धन्यवाद {salutation}। आपकी {slot} ({time}) की {med} दर्ज कर ली गई है।",
        "historical_skipped": "ठीक है {salutation}। आपकी {slot} ({time}) की {med} अभी नहीं ली गई में दर्ज कर के {caregiver} को सूचित किया है।",
    },
}

PROMPT_VARIANTS: Dict[str, Dict[str, List[str]]] = {
    "en": {
        "med_check": [
            "Hello {salutation}, have you taken your {med} for your {slot} routine?",
            "Good day {salutation}. Just checking in, did you take your {med} today?",
        ],
        "confirmed": [
            "Saved, {salutation} — {med} recorded.",
            "Thank you {salutation}, {med} recorded.",
        ],
        "skipped": [
            "Thank you for letting me know, {salutation}. I have recorded that {med} has not been taken yet.",
            "Understood, {salutation}. Your {med} is marked as not taken yet, and tablet count was not changed.",
        ],
    },
    "kn": {
        "med_check": [
            "ನಮಸ್ಕಾರ {salutation}, ಇಂದು ನಿಮ್ಮ {med} ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
            "ನಮಸ್ತೆ {salutation}, ನಿಮ್ಮ {slot} ವೇಳೆಯ {med} ಸೇವನೆ ಆಯಿತೇ?",
        ],
        "confirmed": [
            "ಸರಿ {salutation}, {med} ದಾಖಲಾಗಿದೆ.",
            "ಧನ್ಯವಾದಗಳು {salutation}, {med} ಸೇವನೆ ದಾಖಲಾಗಿದೆ.",
        ],
        "skipped": [
            "ಸರಿ {salutation}, ಚಿಂತೆ ಬೇಡ. ನೀವು ಇನ್ನೂ {med} ತೆಗೆದುಕೊಂಡಿಲ್ಲ ಎಂದು ದಾಖಲಿಸಿದ್ದೇನೆ.",
            "ತಿಳಿಸಿದಕ್ಕೆ ಧನ್ಯವಾದಗಳು {salutation}. {med} ಇನ್ನೂ ತೆಗೆದುಕೊಂಡಿಲ್ಲ ಎಂದು ಗುರುತಿಸಲಾಗಿದೆ.",
        ],
    },
    "ta": {
        "med_check": [
            "வணக்கம் {salutation}, இன்று உங்கள் {med} சாப்பிட்டீர்களா?",
            "நலமா {salutation}, உங்கள் {slot} நேர {med} எடுத்துக்கொண்டீர்களா?",
        ],
        "confirmed": [
            "நன்றி {salutation}, {med} பதிவானது.",
            "சரி {salutation}, {med} பதிவு செய்யப்பட்டது.",
        ],
        "skipped": [
            "பரவாயில்லை {salutation}. நீங்கள் இன்னும் {med} எடுக்கவில்லை என்று பதிவு செய்துள்ளேன்.",
            "தெரிவித்ததற்கு நன்றி {salutation}. {med} இன்னும் எடுக்கவில்லை எனப் பதிவானது.",
        ],
    },
    "te": {
        "med_check": [
            "నమస్కారం {salutation}, ఈరోజు మీ {med} వేసుకున్నారా?",
            "నమస్తే {salutation}, మీ {slot} సమయం {med} తీసుకున్నారా?",
        ],
        "confirmed": [
            "సరే {salutation}, {med} నమోదైంది.",
            "ధన్యవాదాలు {salutation}, {med} నమోదైంది.",
        ],
        "skipped": [
            "పర్వాలేదు {salutation}. మీరు ఇంకా {med} వేసుకోలేదని నమోదు చేశాను.",
            "చెప్పినందుకు ధన్యవాదాలు {salutation}. {med} ఇంకా వేసుకోలేదని గుర్తుంచుకున్నాను.",
        ],
    },
    "hi": {
        "med_check": [
            "नमस्ते {salutation}, क्या आपने आज अपनी {med} ली है?",
            "प्रणाम {salutation}, आपकी {slot} की {med} हो गई है क्या?",
        ],
        "confirmed": [
            "ठीक है {salutation}, {med} दर्ज हो गई।",
            "धन्यवाद {salutation}, {med} सहेज ली गई है।",
        ],
        "skipped": [
            "कोई बात नहीं {salutation}। मैंने नोट कर लिया है कि आपने अभी {med} नहीं ली है।",
            "बताने के लिए धन्यवाद {salutation}। {med} को अभी नहीं ली गई के रूप में दर्ज किया गया है।",
        ],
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
        "speech_unclear": "స్పష్టంగా వినిపించలేదు. దయచేసి మళ్ళీ చెప్పండి లేదా కీప್ಯಾడ్ ఉపయోగించండి.",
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
    "en": {"morning": "morning", "afternoon": "afternoon", "evening": "evening", "night": "night", "daily": "daily"},
    "kn": {"morning": "ಬೆಳಗಿನ", "afternoon": "ಮಧ್ಯಾಹ್ನದ", "evening": "ಸಂಜೆಯ", "night": "ರಾತ್ರಿಯ", "daily": "ದೈನಂದಿನ"},
    "hi": {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम", "night": "रात", "daily": "रोज़ाना"},
    "ta": {"morning": "காலை", "afternoon": "மதிய", "evening": "மாலை", "night": "இரவு", "daily": "தினசரி"},
    "te": {"morning": "ఉదయం", "afternoon": "మధ్యాహ్నం", "evening": "సాయంత్రం", "night": "రాత్రి", "daily": "రోజువారీ"},
}


class VoiceConversationEngine:
    """Stateful, isolated, time-aware, expiration-aware conversation manager backed by SQLite."""

    def __init__(self, db, clock: Optional[Callable[[], datetime]] = None) -> None:
        self.db = db
        self.clock = clock

    @staticmethod
    def _session_ttl_sec() -> int:
        try:
            return max(5, int(os.getenv("SVARAPRANA_SESSION_TTL_SEC", str(DEFAULT_SESSION_TTL_SEC))))
        except ValueError:
            return DEFAULT_SESSION_TTL_SEC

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
                "en": med_label or "blood pressure medication",
            }.get(lang, med_label or "blood pressure medication")
        if any(k in low for k in ("metformin", "glimepiride", "sugar", "diabet", "insulin")):
            return {
                "kn": "ಸಕ್ಕರೆ ಕಾಯಿಲೆಯ ಮಾತ್ರೆ",
                "ta": "சர்க்கரை மாத்திரையை",
                "te": "మధుమేహం మందు",
                "hi": "शुगर की दवाई",
                "en": med_label or "diabetes medication",
            }.get(lang, med_label or "diabetes medication")
        if any(k in low for k in ("calcium", "vitamin", "d3", "shelcal")):
            return {
                "kn": "ಕ್ಯಾಲ್ಸಿಯಂ ಮಾತ್ರೆ",
                "ta": "கால்சியம் மாத்திரையை",
                "te": "కాల్షియం మందు",
                "hi": "कैल्शियम की दवाई",
                "en": med_label or "calcium supplement",
            }.get(lang, med_label or "calcium supplement")
        if any(k in low for k in ("atorvastatin", "rosuvastatin", "cholesterol")):
            return {
                "kn": "ಕೊಲೆಸ್ಟ್ರಾಲ್ ಮಾತ್ರೆ",
                "ta": "கொலஸ்ட்ரால் மாத்திரையை",
                "te": "కొలెస్ట్రాల్ మందు",
                "hi": "कोलेस्ट्रॉल की दवाई",
                "en": med_label or "cholesterol medication",
            }.get(lang, med_label or "cholesterol medication")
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
        scheduled_time: str = "08:00 AM",
        variant_idx: int = 0,
        quality_msg: str = "",
        next_med: str = "",
        next_time: str = "",
        next_slot: str = "daily",
        overdue_med: str = "",
        overdue_slot: str = "daily",
        overdue_time: str = "",
        options: str = "",
        **_: Any,
    ) -> str:
        lang_key = lang if lang in PROMPTS else "en"
        salutation = self._localize_salutation(lang_key, patient or {})
        spoken_med = self._localize_spoken_medication(lang_key, med)
        spoken_caregiver = self._localize_caregiver(lang_key, caregiver)
        spoken_anchor = self._localize_anchor(lang_key, anchor)
        localized_slot = self._localize_slot(lang_key, slot)
        spoken_next_med = next_med or self._localize_spoken_medication(lang_key, next_med)
        localized_next_slot = self._localize_slot(lang_key, next_slot) if next_slot else ""
        spoken_overdue_med = overdue_med or self._localize_spoken_medication(lang_key, overdue_med)
        localized_overdue_slot = self._localize_slot(lang_key, overdue_slot) if overdue_slot else ""
        variants = PROMPT_VARIANTS.get(lang_key, {}).get(key)
        if variants:
            template = variants[variant_idx % len(variants)]
        else:
            template = PROMPTS[lang_key].get(key, PROMPTS["en"][key])
        return template.format(
            salutation=salutation,
            name=salutation,
            med=spoken_med,
            caregiver=spoken_caregiver,
            anchor=spoken_anchor,
            slot=localized_slot,
            time=scheduled_time or "08:00 AM",
            quality_msg=quality_msg or "",
            next_med=spoken_next_med,
            next_time=next_time or "",
            next_slot=localized_next_slot,
            overdue_med=spoken_overdue_med,
            overdue_slot=localized_overdue_slot,
            overdue_time=overdue_time or "",
            options=options or "",
        )

    def _build_no_meds_due_reply(self, lang: str, patient: Dict[str, Any], sched: Dict[str, Any]) -> str:
        next_sched = sched.get("next_scheduled")
        counts = sched.get("counts") or {}
        if next_sched:
            base = self._render(
                lang,
                "no_meds_due_next",
                patient=patient,
                next_med=next_sched.get("medication_name", ""),
                next_time=next_sched.get("scheduled_time", ""),
                next_slot=next_sched.get("slot", "daily"),
            )
        elif counts.get("completed", 0) > 0 and counts.get("total", 0) > 0:
            base = self._render(lang, "no_meds_due_done", patient=patient)
        else:
            base = self._render(lang, "no_meds_due_none", patient=patient)

        overdue_occs = sched.get("overdue_occurrences") or []
        if overdue_occs:
            ov = overdue_occs[0]
            ov_msg = self._render(
                lang,
                "overdue_notice",
                patient=patient,
                overdue_med=ov.get("medication_name", ""),
                overdue_slot=ov.get("slot", "Morning"),
                overdue_time=ov.get("scheduled_time", ""),
            )
            return f"{base} {ov_msg}"
        return base

    def start_session(
        self,
        patient_id: str,
        mode: str = "VOICE_DEMO",
        language: Optional[str] = None,
        now_override: Optional[datetime | str] = None,
    ) -> Dict[str, Any]:
        patient = self.db.get_patient(patient_id)
        if not patient:
            raise ValueError(f"Unknown patient_id: {patient_id}")
        if not patient.get("consent_voice"):
            raise PermissionError("Voice processing consent has not been granted for this patient profile.")

        with self.db.connection():
            meds = self.db.list_medications(patient_id, clock=self.clock, now_override=now_override)
            sched = self.db.get_schedule_summary(patient_id, clock=self.clock, now_override=now_override)
            care_circle = self.db.list_care_circle(patient_id)

        lang = normalize_language_code(language or patient.get("language") or "kn", fallback="en") or "en"
        caregiver_name = care_circle[0]["name"] if care_circle else LOCALIZED_CAREGIVER_DEFAULT.get(lang, "your caregiver")

        due_occs = sched.get("due_occurrences") or []
        in_window_followup_occs = [
            o for o in (sched.get("occurrences") or [])
            if o.get("in_window") and o.get("schedule_status") in ("not_taken", "uncertain")
        ]
        overdue_occs = sched.get("overdue_occurrences") or []
        next_sched = sched.get("next_scheduled")
        active_occ = (
            due_occs[0]
            if due_occs
            else (in_window_followup_occs[0] if in_window_followup_occs else None)
        )
        active_med = (
            next((m for m in meds if m["id"] == active_occ["medication_id"]), None)
            if active_occ is not None
            else None
        )

        if active_med is not None and active_occ is not None:
            med_label = f"{active_med['name']} {active_med['dosage']}".strip()
            slot_label = active_occ["slot"]
            sched_time = active_occ.get("scheduled_time", "08:00")
            anchor = active_med.get("routine_anchor", "")
            prompt = self._render(lang, "med_check", patient=patient, med=med_label, slot=slot_label, scheduled_time=sched_time)
            step = "MEDICATION_CHECK"
            pending_q = "MEDICATION_CHECK"
        else:
            med_label = ""
            slot_label = ""
            sched_time = next_sched.get("scheduled_time", "") if next_sched else ""
            anchor = next_sched.get("routine_anchor", "") if next_sched else ""
            prompt = self._build_no_meds_due_reply(lang, patient, sched)
            step = "NO_MED_DUE"
            pending_q = "NO_MED_DUE"

        now_epoch = time.time()
        ctx = {
            "patient_id": patient_id,
            "active_medication_id": active_med["id"] if active_med else None,
            "active_occurrence_key": active_occ["occurrence_key"] if active_occ else "",
            "active_medication_name": med_label,
            "active_slot": slot_label,
            "active_scheduled_time": sched_time,
            "routine_anchor": anchor,
            "active_routine": sched.get("active_routine"),
            "next_scheduled_medication": next_sched,
            "caregiver_name": caregiver_name,
            "pending_question": pending_q,
            "previous_assistant_reply": prompt,
            "previous_user_intent": None,
            "pending_confirmation": None,
            "clarification_attempts": 0,
            "silence_retries": 0,
            "clarify_retries": 0,
            "expires_at_epoch": now_epoch + self._session_ttl_sec(),
            "confirmed_adherence_state": {
                str(m["id"]): m.get("adherence_state", "NOT_YET_CHECKED_IN") for m in meds
            },
            "recent_audio_hashes": [],
        }
        session = self.db.create_voice_session(patient_id, mode=mode, language=lang, context=ctx)
        self.db.update_voice_session(
            session["id"],
            current_step=step,
            context=ctx,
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
            "active_occurrence": active_occ,
            "active_routine": sched.get("active_routine"),
            "pending_count": len(due_occs),
            "due_count": len(due_occs),
            "overdue_occurrences": overdue_occs,
            "next_scheduled": next_sched,
            "schedule_summary": sched,
        }

    def set_session_language(self, session_id: str, language: str) -> Dict[str, Any]:
        session = self.db.get_voice_session(session_id)
        if not session:
            raise ValueError(f"Unknown session_id: {session_id}")
        patient = self.db.get_patient(session["patient_id"])
        if not patient:
            raise ValueError("Patient no longer exists")
        lang = normalize_language_code(language or "kn", fallback=None)
        if not lang:
            raise ValueError(f"Unsupported language: {language}")
        ctx = dict(session["context"])
        med_id = ctx.get("active_medication_id")
        if med_id is not None:
            med_label = ctx.get("active_medication_name", "daily medication")
            slot_label = ctx.get("active_slot", "daily")
            sched_time = ctx.get("active_scheduled_time", "08:00")
            prompt = self._render(lang, "med_check", patient=patient, med=med_label, slot=slot_label, scheduled_time=sched_time)
        else:
            sched = self.db.get_schedule_summary(patient["id"], clock=self.clock)
            prompt = self._build_no_meds_due_reply(lang, patient, sched)
        ctx["previous_assistant_reply"] = prompt
        ctx["expires_at_epoch"] = time.time() + self._session_ttl_sec()
        updated = self.db.update_voice_session(
            session_id,
            language=lang,
            context=ctx,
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
        stt_info: Optional[Dict[str, Any]] = None,
        audio_sha256: Optional[str] = None,
        audio_quality: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        cancelled: bool = False,
        now_override: Optional[datetime | str] = None,
    ) -> Dict[str, Any]:
        with self.db.get_session_lock(session_id), self.db.connection():
            return self._process_turn_locked(
                session_id=session_id,
                transcript=transcript,
                dtmf_digit=dtmf_digit,
                response_latency_ms=response_latency_ms,
                acoustic_summary=acoustic_summary,
                hesitation_assessment=hesitation_assessment,
                override_language=override_language,
                stt_info=stt_info,
                audio_sha256=audio_sha256,
                audio_quality=audio_quality,
                request_id=request_id,
                cancelled=cancelled,
                now_override=now_override,
            )

    def _process_turn_locked(
        self,
        session_id: str,
        transcript: Optional[str] = None,
        dtmf_digit: Optional[str] = None,
        response_latency_ms: Optional[float] = None,
        acoustic_summary: Optional[Dict[str, Any]] = None,
        hesitation_assessment: Optional[Dict[str, Any]] = None,
        override_language: Optional[str] = None,
        stt_info: Optional[Dict[str, Any]] = None,
        audio_sha256: Optional[str] = None,
        audio_quality: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        cancelled: bool = False,
        now_override: Optional[datetime | str] = None,
    ) -> Dict[str, Any]:
        session = self.db.get_voice_session(session_id)
        if not session:
            raise ValueError(f"Unknown session_id: {session_id}")
        patient = self.db.get_patient(session["patient_id"])
        if not patient:
            raise ValueError("Patient no longer exists")
        if not patient.get("consent_voice"):
            raise PermissionError("Voice consent was revoked.")

        ctx = dict(session["context"])
        # Cross-patient leakage invariant
        if ctx.get("patient_id") and ctx["patient_id"] != patient["id"]:
            raise PermissionError("Conversation context patient mismatch.")

        lang = normalize_language_code(override_language or session["language"] or "kn", fallback="kn") or "kn"
        reply_lang = lang if lang in PROMPTS else "en"

        meds = self.db.list_medications(patient["id"], clock=self.clock, now_override=now_override)
        sched = self.db.get_schedule_summary(patient["id"], clock=self.clock, now_override=now_override)
        caregiver_name = ctx.get("caregiver_name", "")
        active_med_id = ctx.get("active_medication_id")
        active_med = next((m for m in meds if m["id"] == active_med_id), None) if active_med_id is not None else None
        next_sched = sched.get("next_scheduled")
        fallback_ref = active_med or next_sched
        # Only label active medication when an active medication is actually due/present
        med_label = ctx.get("active_medication_name") or (
            f"{active_med['name']} {active_med['dosage']}".strip()
            if active_med
            else ""
        )
        slot_label = ctx.get("active_slot") or (
            active_med["slot"] if active_med else ""
        )
        sched_time = ctx.get("active_scheduled_time") or (
            active_med.get("scheduled_time", "08:00")
            if active_med
            else (next_sched.get("scheduled_time", "08:00") if next_sched else "08:00")
        )
        anchor = ctx.get("routine_anchor") or (
            fallback_ref.get("routine_anchor", "") if fallback_ref else ""
        )
        is_no_med_due = (
            (active_med is None)
            or (session.get("current_step") in ("NO_MED_DUE", "COMPLETED"))
            or (ctx.get("pending_question") in ("NO_MED_DUE", "COMPLETED"))
        )

        # 0. Request-id deduplication + cancellation / barge-in handling
        processed_ids: List[str] = list(ctx.get("processed_request_ids", []))
        if request_id and request_id in processed_ids:
            return {
                "session": session,
                "duplicate_request_ignored": True,
                "nlu": {"intent": "DUPLICATE_IGNORED", "confidence": 1.0, "detected_language": reply_lang, "needs_clarification": False},
                "assistant_reply": ctx.get("previous_assistant_reply") or self._render(reply_lang, "med_check", patient=patient, med=med_label, slot=slot_label),
                "reply_language": reply_lang,
                "bcp47": SUPPORTED_LANGUAGES.get(reply_lang, SUPPORTED_LANGUAGES["en"])["bcp47"],
                "adherence_logged": [],
                "escalation": None,
                "refill_request": None,
                "followup_action": "NONE",
            }
        if request_id:
            processed_ids.append(request_id)
            ctx["processed_request_ids"] = processed_ids[-20:]

        if cancelled:
            cancel_reply = self._render(reply_lang, "cancelled", patient=patient, med=med_label)
            updated = self.db.update_voice_session(
                session_id,
                current_step="BARGE_IN_READY",
                context=ctx,
                language=reply_lang,
            )
            return {
                "session": updated,
                "cancelled": True,
                "nlu": {"intent": "CANCELLED_BY_USER", "confidence": 1.0, "detected_language": reply_lang, "needs_clarification": False},
                "assistant_reply": cancel_reply,
                "reply_language": reply_lang,
                "bcp47": SUPPORTED_LANGUAGES.get(reply_lang, SUPPORTED_LANGUAGES["en"])["bcp47"],
                "adherence_logged": [],
                "escalation": None,
                "refill_request": None,
                "followup_action": "NONE",
            }

        # 1. Conversation expiration check invalidating stale pending confirmations (Task 7 & Task 12)
        now_epoch = time.time()
        exp_epoch = ctx.get("expires_at_epoch")
        if session["status"] == "EXPIRED" or (isinstance(exp_epoch, (int, float)) and now_epoch > float(exp_epoch)):
            ctx["pending_confirmation"] = None
            ctx["pending_question"] = "EXPIRED"
            expired_reply = self._render(reply_lang, "session_expired", patient=patient, med=med_label)
            updated = self.db.update_voice_session(
                session_id,
                current_step="EXPIRED",
                status="EXPIRED",
                context=ctx,
                append_turn={"role": "assistant", "text": expired_reply, "language": reply_lang},
            )
            return {
                "session": updated,
                "session_expired": True,
                "nlu": {"intent": "SESSION_EXPIRED", "confidence": 1.0, "detected_language": reply_lang, "needs_clarification": True},
                "assistant_reply": expired_reply,
                "reply_language": reply_lang,
                "bcp47": SUPPORTED_LANGUAGES[reply_lang]["bcp47"],
                "adherence_logged": [],
                "escalation": None,
                "refill_request": None,
            }

        # 2. Replayed audio hash guard preventing accidental duplicate stock deduction (Task 12)
        recent_hashes: List[str] = list(ctx.get("recent_audio_hashes", []))
        if audio_sha256 and audio_sha256 in recent_hashes and session["current_step"] in ("COMPLETED", "MEDICATION_CHECK"):
            prev_reply = ctx.get("previous_assistant_reply") or self._render(reply_lang, "confirmed", patient=patient, med=med_label)
            return {
                "session": session,
                "replay_prevented": True,
                "nlu": {"intent": "AUDIO_REPLAY_IGNORED", "confidence": 1.0, "detected_language": reply_lang, "needs_clarification": False},
                "assistant_reply": prev_reply,
                "reply_language": reply_lang,
                "bcp47": SUPPORTED_LANGUAGES[reply_lang]["bcp47"],
                "adherence_logged": [],
                "escalation": None,
                "refill_request": None,
            }
        if audio_sha256:
            recent_hashes.append(audio_sha256)
            ctx["recent_audio_hashes"] = recent_hashes[-8:]

        nlu = classify_multilingual_intent(
            transcript=transcript,
            language=lang,
            medications=meds,
            dtmf_digit=dtmf_digit,
            active_medication=active_med,
        )
        intent = nlu["intent"]
        if (
            ctx.get("disambiguation_candidates")
            and ctx.get("pending_question") == "OCCURRENCE_DISAMBIGUATION"
            and nlu.get("explicit_slot")
            and intent == "UNCLEAR"
        ):
            slot_targets = [
                m
                for m in meds
                if m["id"] in (ctx.get("disambiguation_candidates") or [])
                and normalize_slot_name(m.get("slot"), m.get("scheduled_time")) == nlu["explicit_slot"]
            ]
            if slot_targets:
                intent = ctx.get("disambiguation_intent") or "CONFIRM_TAKEN"
                nlu["intent"] = intent
                nlu["matched_medications"] = slot_targets
                nlu["explicit_medication_named"] = True
                nlu["needs_clarification"] = False
                nlu["ambiguous_occurrences"] = []
        hesitant_acoustic = bool(hesitation_assessment and hesitation_assessment.get("needs_clarification"))
        latency_sec = round(response_latency_ms / 1000.0, 2) if response_latency_ms is not None else None
        turn_idx = len(session.get("turns", []))

        quality_issue = str((audio_quality or {}).get("primary_issue") or "OK")
        quality_msg = str((audio_quality or {}).get("localized_message") or (audio_quality or {}).get("retry_reason") or "")
        if quality_issue != "OK":
            ctx["last_quality_issue"] = quality_issue
        degraded_quality_codes = {
            "LOW_VOLUME",
            "EXCESSIVE_CLIPPING",
            "EXCESSIVE_BACKGROUND_NOISE",
            "TRUNCATED_SPEECH",
            "TOO_LONG",
        }
        blocking_missing_speech = quality_issue in ("INSUFFICIENT_SPEECH_DURATION", "SILENCE", "EMPTY_AUDIO", "UNSUPPORTED_OR_CORRUPTED")
        trusted_stt_med_override = bool(
            stt_info
            and stt_info.get("transcribed")
            and float(stt_info.get("confidence", 0.0) or 0.0) >= 0.85
            and nlu.get("matched_medications")
            and quality_issue == "INSUFFICIENT_SPEECH_DURATION"
        )
        audio_unacceptable = bool(audio_quality and not audio_quality.get("acceptable_for_stt", True) and not trusted_stt_med_override)
        audio_degraded = bool(audio_quality and (quality_issue in degraded_quality_codes or (blocking_missing_speech and not trusted_stt_med_override)))

        # 3. ASR confidence + phonetic cross-script + audio-quality safety gate
        stt_low_confidence = False
        quality_gated = False
        phonetic_gated = False
        confirm_step_ready = session["current_step"] in ("GENTLE_CLARIFICATION", "PENDING_CONFIRMATION")
        if stt_info and stt_info.get("transcribed") and not dtmf_digit:
            asr_conf = float(stt_info.get("confidence", 1.0) or 0.0)
            nlu["asr_confidence"] = round(asr_conf, 3)
            if intent in ("CONFIRM_TAKEN", "MIXED_ADHERENCE") and (
                asr_conf < 0.52
                or (nlu.get("cross_script_phonetic") and asr_conf < 0.68)
                or (
                    (transcript or "").strip()
                    and len((transcript or "").split()) <= 1
                    and not nlu.get("matched_medications")
                    and not confirm_step_ready
                )
            ):
                stt_low_confidence = True
        if not dtmf_digit and intent in ("CONFIRM_TAKEN", "MIXED_ADHERENCE"):
            if audio_unacceptable or audio_degraded:
                quality_gated = True
            if nlu.get("cross_script_phonetic") and not confirm_step_ready:
                phonetic_gated = True

        if stt_low_confidence or quality_gated or phonetic_gated:
            nlu["needs_clarification"] = True
            nlu["confidence_gated"] = True
            nlu["safety_gate_reasons"] = [
                r
                for r, flag in (
                    ("LOW_ASR_CONFIDENCE", stt_low_confidence),
                    (f"AUDIO_{quality_issue}", quality_gated),
                    ("CROSS_SCRIPT_PHONETIC_UNCONFIRMED", phonetic_gated),
                )
                if flag
            ]

        user_turn = {
            "role": "user",
            "text": (transcript or (f"DTMF {dtmf_digit}" if dtmf_digit else "")).strip(),
            "dtmf": dtmf_digit,
            "intent": intent,
            "detected_language": nlu["detected_language"],
            "reply_language": reply_lang,
            "response_latency_ms": response_latency_ms,
            "quality_issue": quality_issue if quality_issue != "OK" else None,
        }

        next_step = session["current_step"]
        next_status = "ACTIVE"
        logged_records: List[Dict[str, Any]] = []
        escalation_record: Optional[Dict[str, Any]] = None
        refill_record: Optional[Dict[str, Any]] = None
        state_map = dict(ctx.get("confirmed_adherence_state") or {})
        followup_action = "NONE"

        if intent == "EMERGENCY_SOS":
            assistant_reply = self._render(reply_lang, "emergency", patient=patient, caregiver=caregiver_name)
            next_step = "EMERGENCY_ESCALATED"
            next_status = "ESCALATED"
            ctx["pending_confirmation"] = None
            followup_action = "URGENT_CAREGIVER_ALERT_LOGGED"
            escalation_record = self.db.record_escalation(
                patient_id=patient["id"],
                tier=3,
                trigger_reason=f"Explicit voice/DTMF emergency request: '{(transcript or dtmf_digit or '')[:100]}'",
                mode=session["mode"],
                ambulance_status="SIMULATED_ONLY_CAREGIVER_MUST_DIAL_108",
                location_source="REGISTERED_ADDRESS_ONLY" if patient.get("address") else "UNAVAILABLE",
                latitude=None,
                longitude=None,
                caregiver_notified=False,
                notes="Urgent alert logged locally (no live SMS/call sent in offline mode); caregiver or elder must dial 108 directly.",
            )

        elif (nlu.get("ambiguous_occurrences") or (ctx.get("disambiguation_candidates") and not nlu.get("explicit_slot") and intent in ("CONFIRM_TAKEN", "DENY_OR_SKIPPED", "CORRECT_PREVIOUS", "UNCERTAIN_RESPONSE"))):
            amb_cands = nlu.get("ambiguous_occurrences") or [
                m for m in meds if m["id"] in (ctx.get("disambiguation_candidates") or [])
            ]
            opts = ", ".join(
                f"{m.get('slot', '')} {m.get('scheduled_time', '')}".strip()
                for m in amb_cands
            )
            amb_name = amb_cands[0].get("name", med_label) if amb_cands else med_label
            ctx["disambiguation_candidates"] = [m["id"] for m in amb_cands]
            ctx["disambiguation_intent"] = intent
            assistant_reply = self._render(
                reply_lang,
                "occurrence_disambiguate",
                patient=patient,
                med=amb_name,
                options=opts,
            )
            next_step = "PENDING_CONFIRMATION"
            ctx["pending_question"] = "OCCURRENCE_DISAMBIGUATION"

        elif intent == "MEDICAL_ADVICE_REQUESTED":
            assistant_reply = self._render(reply_lang, "medical_guardrail", patient=patient, med=med_label, caregiver=caregiver_name)
            next_step = "SAFETY_GUARDRAIL"
            ctx["pending_question"] = "MEDICAL_GUARDRAIL"

        elif intent == "CHANGE_LANGUAGE":
            ctx["clarification_attempts"] = 0
            ctx["silence_retries"] = 0
            new_lang = nlu.get("target_language") or reply_lang
            if new_lang in SUPPORTED_LANGUAGES:
                reply_lang = new_lang
                self.db.update_patient_languages(patient["id"], elder_language=new_lang)
            if active_med is not None:
                assistant_reply = self._render(reply_lang, "med_check", patient=patient, med=med_label, slot=slot_label, variant_idx=turn_idx)
                ctx["pending_question"] = "MEDICATION_CHECK"
                next_step = "MEDICATION_CHECK"
            else:
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                ctx["pending_question"] = "NO_MED_DUE"
                next_step = "NO_MED_DUE"

        elif intent == "ASK_WHICH_MEDICATION":
            if active_med is not None:
                assistant_reply = self._render(reply_lang, "which_med", patient=patient, med=med_label, slot=slot_label, scheduled_time=sched_time)
                ctx["pending_question"] = "MEDICATION_CHECK"
                next_step = "MEDICATION_CHECK"
            else:
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                ctx["pending_question"] = "NO_MED_DUE"
                next_step = "NO_MED_DUE"

        elif intent == "WRONG_MEDICATION_REFERENCE":
            assistant_reply = self._render(reply_lang, "wrong_med", patient=patient, med=med_label)
            next_step = "PENDING_CONFIRMATION"
            followup_action = "CLARIFY_MEDICATION"
            if active_med:
                ctx["pending_confirmation"] = {
                    "medication_id": active_med["id"],
                    "medication_name": med_label,
                    "slot": slot_label,
                    "reason": f"Spoken reply referenced unscheduled medicine ({nlu.get('wrong_medication', 'other')}).",
                }
                state_map[str(active_med["id"])] = "PENDING_CONFIRMATION"

        elif intent == "UNRELATED_CONVERSATION":
            if active_med is not None:
                assistant_reply = self._render(reply_lang, "which_med", patient=patient, med=med_label, slot=slot_label)
                next_step = "CLARIFICATION"
            else:
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                next_step = "NO_MED_DUE"

        elif intent == "ASK_SCHEDULE_TIME":
            assistant_reply = self._render(reply_lang, "schedule_info", patient=patient, med=med_label, slot=slot_label, scheduled_time=sched_time, anchor=anchor)
            ctx["pending_question"] = "MEDICATION_CHECK" if active_med is not None else "NO_MED_DUE"
            next_step = "MEDICATION_CHECK" if active_med is not None else "NO_MED_DUE"

        elif intent == "USER_END_CONVERSATION":
            ctx["pending_confirmation"] = None
            ctx["pending_question"] = "ENDED"
            assistant_reply = self._render(reply_lang, "goodbye", patient=patient)
            next_step = "COMPLETED"
            next_status = "ENDED"

        elif intent == "CORRECT_PREVIOUS":
            # Safety invariant: CORRECT_PREVIOUS must only target confirmed occurrences.
            nlu_matched = [m for m in nlu["matched_medications"] if m.get("taken_today")]
            targets = nlu_matched
            if not targets:
                last_occ_key = ctx.get("last_confirmed_occurrence_key")
                last_id = ctx.get("last_confirmed_medication_id")
                if last_occ_key:
                    found = next((m for m in meds if m.get("occurrence_key") == last_occ_key), None)
                    if found:
                        targets = [found]
                if not targets and last_id is not None:
                    found = next((m for m in meds if m["id"] == last_id), None)
                    if found:
                        targets = [found]
                if not targets and active_med and active_med.get("taken_today"):
                    targets = [active_med]
                if not targets:
                    taken_meds = [m for m in meds if m.get("taken_today")]
                    if taken_meds:
                        targets = [taken_meds[-1]]
                    elif active_med:
                        targets = [active_med]

            target_label = (
                f"{targets[0]['name']} {targets[0]['dosage']}".strip()
                if targets else med_label
            )
            if nlu.get("correction_direction") == "TO_NOT_TAKEN":
                for m in targets:
                    m_name = f"{m['name']} {m['dosage']}".strip()
                    rec = self.db.record_adherence(
                        patient_id=patient["id"],
                        medication_id=m["id"],
                        slot_name=m["slot"],
                        medication_name=m_name,
                        status="SKIPPED_OR_PENDING",
                        confirmation_method=session["mode"],
                        transcript=transcript or "",
                        detected_language=nlu["detected_language"],
                        intent="CORRECT_PREVIOUS",
                        latency_sec=latency_sec,
                        hesitation_flagged=False,
                        acoustic_metrics=acoustic_summary,
                        allow_daily_update=True,
                        occurrence_key=m.get("occurrence_key"),
                        scheduled_time=m.get("scheduled_time"),
                        now_override=now_override,
                    )
                    logged_records.append(rec)
                    state_map[str(m["id"])] = "REPORTED_NOT_TAKEN"
                ctx["pending_confirmation"] = None
                ctx["disambiguation_candidates"] = []
                ctx["clarification_attempts"] = 0
                ctx["silence_retries"] = 0
                ctx["last_confirmed_medication_id"] = None
                ctx["last_confirmed_occurrence_key"] = None
                ctx["last_confirmed_medication_name"] = None
                ctx["all_medications_confirmed_today"] = False
                if targets:
                    primary = targets[0]
                    ctx["active_medication_id"] = primary["id"]
                    ctx["active_occurrence_key"] = primary.get("occurrence_key", "")
                    ctx["active_medication_name"] = target_label
                    ctx["active_slot"] = primary["slot"]
                    ctx["active_scheduled_time"] = primary.get("scheduled_time", "08:00")
                    ctx["routine_anchor"] = primary.get("routine_anchor", "")
                assistant_reply = self._render(reply_lang, "corrected", patient=patient, med=target_label, caregiver=caregiver_name)
                next_step = "MEDICATION_CHECK" if targets else "REMINDER_SCHEDULED"
                next_status = "ACTIVE"
            else:
                assistant_reply = self._render(reply_lang, "clarify_hesitation", patient=patient, med=target_label, anchor=anchor)
                ctx["pending_confirmation"] = {
                    "medication_id": targets[0]["id"] if targets else (active_med["id"] if active_med else None),
                    "medication_name": target_label,
                    "slot": targets[0]["slot"] if targets else slot_label,
                }
                next_step = "PENDING_CONFIRMATION"

        elif intent == "SILENCE_OR_EMPTY":
            retries = int(ctx.get("silence_retries", 0))
            if is_no_med_due:
                # Informational check-in when no dose is currently due:
                # Do not ask about future doses, do not escalate nonadherence, do not decrement stock.
                if retries < 1:
                    ctx["silence_retries"] = retries + 1
                    assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                    next_step = "NO_MED_DUE"
                    next_status = "ACTIVE"
                    followup_action = "NONE"
                else:
                    ctx["silence_retries"] = retries + 1
                    ctx["pending_confirmation"] = None
                    assistant_reply = self._render(reply_lang, "goodbye", patient=patient)
                    next_step = "COMPLETED"
                    next_status = "COMPLETED"
                    followup_action = "NONE"
            elif retries < 1:
                ctx["silence_retries"] = retries + 1
                assistant_reply = (
                    f"{quality_msg} " + self._render(reply_lang, "silence_retry", patient=patient, med=med_label)
                    if quality_msg and quality_issue not in ("OK", "SILENCE")
                    else self._render(reply_lang, "silence_retry", patient=patient, med=med_label)
                )
                next_step = "SILENCE_RETRY"
            else:
                ctx["silence_retries"] = retries + 1
                ctx["pending_confirmation"] = None
                ctx["failure_reason"] = quality_issue if quality_issue != "OK" else "No speech detected after retry"
                ctx["unable_med_id"] = active_med["id"] if active_med else None
                assistant_reply = self._render(reply_lang, "unable_to_complete", patient=patient, med=med_label, caregiver=caregiver_name)
                next_step = "UNABLE_TO_COMPLETE"
                next_status = "UNABLE_TO_COMPLETE"
                followup_action = "CAREGIVER_FOLLOWUP_RECOMMENDED"
                if active_med:
                    logged_records.append(
                        self.db.record_adherence(
                            patient_id=patient["id"],
                            medication_id=active_med["id"],
                            slot_name=active_med["slot"],
                            medication_name=med_label,
                            status="UNABLE_TO_COMPLETE",
                            confirmation_method=session["mode"],
                            transcript="",
                            detected_language=nlu["detected_language"],
                            intent=intent,
                            latency_sec=latency_sec,
                            hesitation_flagged=False,
                            acoustic_metrics=acoustic_summary,
                            notes=f"Unable to complete voice check-in ({ctx['failure_reason']}).",
                        )
                    )
                    state_map[str(active_med["id"])] = "UNABLE_TO_COMPLETE"

        elif intent == "REPEAT_OR_CLARIFY":
            retries = int(ctx.get("clarify_retries", 0))
            ctx["clarify_retries"] = retries + 1
            if is_no_med_due:
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                next_step = "NO_MED_DUE"
            elif retries >= 2:
                assistant_reply = self._render(reply_lang, "manual_fallback_offer", patient=patient, med=med_label)
                next_step = "MANUAL_FALLBACK_OFFERED"
            else:
                prev_q = ctx.get("previous_assistant_reply")
                assistant_reply = prev_q or self._render(reply_lang, "med_check", patient=patient, med=med_label, slot=slot_label)
                next_step = "CLARIFICATION"

        elif stt_low_confidence or quality_gated or phonetic_gated or intent == "UNCLEAR":
            if is_no_med_due:
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                next_step = "NO_MED_DUE"
            else:
                attempts = int(ctx.get("clarification_attempts", 0)) + 1
                ctx["clarification_attempts"] = attempts
                gate_reason = (
                    quality_issue if quality_gated
                    else ("Cross-script phonetic transcript needs confirmation" if phonetic_gated else "Low speech confidence / unclear reply")
                )
                followup_action = "CAREGIVER_FOLLOWUP_RECOMMENDED"
                if attempts >= 3:
                    ctx["pending_confirmation"] = None
                    ctx["failure_reason"] = gate_reason
                    ctx["unable_med_id"] = active_med["id"] if active_med else None
                    assistant_reply = self._render(reply_lang, "unable_to_complete", patient=patient, med=med_label, caregiver=caregiver_name)
                    next_step = "UNABLE_TO_COMPLETE"
                    next_status = "UNABLE_TO_COMPLETE"
                    if active_med:
                        logged_records.append(
                            self.db.record_adherence(
                                patient_id=patient["id"],
                                medication_id=active_med["id"],
                                slot_name=active_med["slot"],
                                medication_name=med_label,
                                status="UNABLE_TO_COMPLETE",
                                confirmation_method=session["mode"],
                                transcript="",
                                detected_language=nlu["detected_language"],
                                intent=intent,
                                latency_sec=latency_sec,
                                hesitation_flagged=False,
                                acoustic_metrics=acoustic_summary,
                                notes=f"Unable to complete after retries ({gate_reason}).",
                            )
                        )
                        state_map[str(active_med["id"])] = "UNABLE_TO_COMPLETE"
                elif attempts == 2:
                    assistant_reply = self._render(reply_lang, "manual_fallback_offer", patient=patient, med=med_label)
                    next_step = "MANUAL_FALLBACK_OFFERED"
                    if active_med:
                        ctx["pending_confirmation"] = {
                            "medication_id": active_med["id"],
                            "medication_name": med_label,
                            "slot": slot_label,
                            "reason": gate_reason,
                        }
                elif stt_low_confidence or quality_gated or phonetic_gated:
                    if quality_gated and quality_msg:
                        assistant_reply = self._render(reply_lang, "audio_quality_retry", patient=patient, med=med_label, quality_msg=quality_msg)
                    else:
                        assistant_reply = self._render(reply_lang, "low_conf_clarify", patient=patient, med=med_label)
                    ctx["pending_confirmation"] = {
                        "medication_id": active_med["id"] if active_med else None,
                        "medication_name": med_label,
                        "slot": slot_label,
                        "reason": gate_reason,
                    }
                    if active_med:
                        state_map[str(active_med["id"])] = "PENDING_CONFIRMATION"
                    next_step = "PENDING_CONFIRMATION"
                else:
                    assistant_reply = self._render(reply_lang, "clarify_unclear", patient=patient, med=med_label)
                    next_step = "CLARIFICATION"

        elif intent == "UNCERTAIN_RESPONSE" or (intent == "CONFIRM_TAKEN" and hesitant_acoustic and not confirm_step_ready):
            if active_med is None and not nlu.get("explicit_medication_named") and not nlu.get("explicit_slot"):
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                next_step = "NO_MED_DUE"
            else:
                target_u = (nlu.get("matched_medications") or [active_med])[0] if (nlu.get("matched_medications") or active_med) else None
                u_label = f"{target_u['name']} {target_u.get('dosage', '')}".strip() if target_u else med_label
                u_anchor = target_u.get("routine_anchor", "") if target_u else anchor
                assistant_reply = self._render(reply_lang, "clarify_hesitation", patient=patient, med=u_label, anchor=u_anchor)
                next_step = "PENDING_CONFIRMATION"
                ctx["pending_question"] = "CONFIRM_AMBIGUOUS_INTAKE"
                followup_action = "CAREGIVER_FOLLOWUP_RECOMMENDED"
                if target_u:
                    ctx["pending_confirmation"] = {
                        "medication_id": target_u["id"],
                        "medication_name": u_label,
                        "slot": target_u["slot"],
                        "reason": "Elder expressed uncertainty or hesitant response pause.",
                    }
                    logged_records.append(
                        self.db.record_adherence(
                            patient_id=patient["id"],
                            medication_id=target_u["id"],
                            slot_name=target_u["slot"],
                            medication_name=u_label,
                            status="UNCERTAIN_NEEDS_FOLLOWUP",
                            confirmation_method=session["mode"],
                            transcript=transcript or "",
                            detected_language=nlu["detected_language"],
                            intent=intent,
                            latency_sec=latency_sec,
                            hesitation_flagged=True,
                            acoustic_metrics=acoustic_summary,
                            notes="Uncertain or hesitant response; awaiting confirmation without stock deduction.",
                            occurrence_key=target_u.get("occurrence_key"),
                            scheduled_time=target_u.get("scheduled_time"),
                            now_override=now_override,
                        )
                    )
                    state_map[str(target_u["id"])] = "UNCERTAIN"

        elif intent == "CONFIRM_TAKEN":
            explicit_scope = bool(nlu.get("explicit_medication_named") or nlu.get("explicit_slot"))
            if ctx.get("disambiguation_candidates") and nlu.get("explicit_slot"):
                slot_cand = [
                    m for m in meds
                    if m["id"] in ctx["disambiguation_candidates"]
                    and normalize_slot_name(m.get("slot"), m.get("scheduled_time")) == nlu["explicit_slot"]
                ]
                targets = slot_cand or nlu["matched_medications"]
            elif explicit_scope and nlu.get("matched_medications"):
                targets = nlu["matched_medications"]
            elif active_med is not None:
                targets = [active_med]
            else:
                targets = []

            if not targets:
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                next_step = "NO_MED_DUE"
                ctx["pending_confirmation"] = None
            else:
                ctx["disambiguation_candidates"] = []
                last_target_label = med_label
                confirmed_slot = targets[0]["slot"]
                confirmed_time = targets[0].get("scheduled_time", "")
                explicit_out_of_window = bool(
                    (active_med is None)
                    or (active_med is not None and all(m["id"] != active_med["id"] for m in targets))
                )
                for m in targets:
                    m_name = f"{m['name']} {m['dosage']}".strip()
                    last_target_label = m_name
                    confirmed_slot = m["slot"]
                    confirmed_time = m.get("scheduled_time", "")
                    status_val = "TAKEN_NEEDS_FOLLOWUP" if (hesitant_acoustic and not confirm_step_ready) else "TAKEN_CONFIRMED"
                    logged_records.append(
                        self.db.record_adherence(
                            patient_id=patient["id"],
                            medication_id=m["id"],
                            slot_name=m["slot"],
                            medication_name=m_name,
                            status=status_val,
                            confirmation_method="dtmf" if dtmf_digit else session["mode"],
                            transcript=transcript or f"DTMF {dtmf_digit}",
                            detected_language=nlu["detected_language"],
                            intent=intent,
                            latency_sec=latency_sec,
                            hesitation_flagged=hesitant_acoustic,
                            acoustic_metrics=acoustic_summary,
                            occurrence_key=m.get("occurrence_key"),
                            scheduled_time=m.get("scheduled_time"),
                            now_override=now_override,
                        )
                    )
                    state_map[str(m["id"])] = "CONFIRMED_TAKEN" if status_val == "TAKEN_CONFIRMED" else "PENDING_CONFIRMATION"
                    if status_val == "TAKEN_CONFIRMED":
                        ctx["last_confirmed_medication_id"] = m["id"]
                        ctx["last_confirmed_occurrence_key"] = m.get("occurrence_key", "")
                        ctx["last_confirmed_medication_name"] = m_name
                        ctx["last_confirmed_slot"] = m["slot"]
                ctx["pending_confirmation"] = None
                ctx["clarification_attempts"] = 0
                ctx["silence_retries"] = 0

                sched_after = self.db.get_schedule_summary(patient["id"], clock=self.clock, now_override=now_override)
                due_after = sched_after.get("due_occurrences") or []
                same_routine_due = [o for o in due_after if o["slot"] == confirmed_slot]
                remaining_due_occ = (same_routine_due[0] if same_routine_due else (due_after[0] if due_after else None))

                if explicit_out_of_window and active_med is not None and any(o["medication_id"] == active_med["id"] for o in due_after):
                    hist_part = self._render(
                        reply_lang,
                        "historical_confirmed",
                        patient=patient,
                        med=last_target_label,
                        slot=confirmed_slot,
                        scheduled_time=confirmed_time,
                    )
                    active_q = self._render(
                        reply_lang,
                        "med_check",
                        patient=patient,
                        med=med_label,
                        slot=slot_label,
                        variant_idx=turn_idx + 1,
                    )
                    assistant_reply = f"{hist_part} {active_q}"
                    next_step = "MEDICATION_CHECK"
                elif remaining_due_occ is not None and len(targets) == 1:
                    nxt = next((m for m in meds if m["id"] == remaining_due_occ["medication_id"]), None)
                    nxt_label = remaining_due_occ["medication_name"]
                    ctx["active_medication_id"] = remaining_due_occ["medication_id"]
                    ctx["active_occurrence_key"] = remaining_due_occ["occurrence_key"]
                    ctx["active_medication_name"] = nxt_label
                    ctx["active_slot"] = remaining_due_occ["slot"]
                    ctx["active_scheduled_time"] = remaining_due_occ.get("scheduled_time", "08:00")
                    ctx["routine_anchor"] = (nxt or {}).get("routine_anchor", "")
                    ctx["pending_question"] = "MEDICATION_CHECK"
                    ctx["routine_completed"] = False
                    ctx["all_due_medications_confirmed"] = False
                    ctx["all_medications_confirmed_today"] = False
                    confirm_part = self._render(reply_lang, "confirmed", patient=patient, med=last_target_label, variant_idx=turn_idx)
                    next_q = self._render(reply_lang, "med_check", patient=patient, med=nxt_label, slot=remaining_due_occ["slot"], variant_idx=turn_idx + 1)
                    assistant_reply = f"{confirm_part} {next_q}"
                    next_step = "MEDICATION_CHECK"
                else:
                    next_sched = sched_after.get("next_scheduled")
                    counts_after = sched_after.get("counts") or {}
                    all_confirmed_day = (
                        counts_after.get("total", 0) > 0
                        and counts_after.get("completed", 0) == counts_after.get("total", 0)
                    )
                    ctx["active_medication_id"] = None
                    ctx["active_occurrence_key"] = ""
                    ctx["active_medication_name"] = ""
                    ctx["active_slot"] = ""
                    ctx["routine_completed"] = True
                    ctx["completed_routine"] = confirmed_slot
                    ctx["all_due_medications_confirmed"] = True
                    ctx["all_medications_confirmed_today"] = all_confirmed_day
                    ctx["next_scheduled_medication"] = next_sched
                    ctx["pending_question"] = "COMPLETED"

                    if explicit_out_of_window:
                        confirm_part = self._render(
                            reply_lang,
                            "historical_confirmed",
                            patient=patient,
                            med=last_target_label,
                            slot=confirmed_slot,
                            scheduled_time=confirmed_time,
                        )
                    else:
                        confirm_part = self._render(reply_lang, "confirmed", patient=patient, med=last_target_label, variant_idx=turn_idx)

                    if next_sched:
                        tail = self._render(
                            reply_lang,
                            "routine_completed_next",
                            patient=patient,
                            slot=confirmed_slot,
                            next_med=next_sched.get("medication_name", ""),
                            next_time=next_sched.get("scheduled_time", ""),
                            next_slot=next_sched.get("slot", "daily"),
                        )
                    elif all_confirmed_day:
                        tail = self._render(reply_lang, "all_done_today", patient=patient, med=last_target_label)
                    else:
                        tail = self._render(reply_lang, "routine_completed_only", patient=patient, slot=confirmed_slot)

                    assistant_reply = f"{confirm_part} {tail}"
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
                state_map[str(m["id"])] = "CONFIRMED_TAKEN"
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
                state_map[str(m["id"])] = "REPORTED_NOT_TAKEN"
            ctx["pending_confirmation"] = None
            skipped_str = ", ".join(skipped_names) or med_label
            assistant_reply = self._render(reply_lang, "skipped", patient=patient, med=skipped_str, caregiver=caregiver_name, variant_idx=turn_idx)
            next_step = "REMINDER_SCHEDULED"
            next_status = "COMPLETED"

        elif intent == "DENY_OR_SKIPPED":
            explicit_scope = bool(nlu.get("explicit_medication_named") or nlu.get("explicit_slot"))
            if ctx.get("disambiguation_candidates") and nlu.get("explicit_slot"):
                slot_cand = [
                    m for m in meds
                    if m["id"] in ctx["disambiguation_candidates"]
                    and normalize_slot_name(m.get("slot"), m.get("scheduled_time")) == nlu["explicit_slot"]
                ]
                targets = slot_cand or nlu["matched_medications"]
            elif explicit_scope and nlu.get("matched_medications"):
                targets = nlu["matched_medications"]
            elif active_med is not None:
                targets = [active_med]
            else:
                targets = []

            if not targets:
                assistant_reply = self._build_no_meds_due_reply(reply_lang, patient, sched)
                next_step = "NO_MED_DUE"
                ctx["pending_confirmation"] = None
            else:
                ctx["disambiguation_candidates"] = []
                skipped_label = f"{targets[0]['name']} {targets[0]['dosage']}".strip()
                skipped_slot = targets[0]["slot"]
                skipped_time = targets[0].get("scheduled_time", "")
                explicit_out_of_window = bool(
                    (active_med is None)
                    or (active_med is not None and all(m["id"] != active_med["id"] for m in targets))
                )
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
                            allow_daily_update=True,
                            occurrence_key=m.get("occurrence_key"),
                            scheduled_time=m.get("scheduled_time"),
                            now_override=now_override,
                        )
                    )
                    state_map[str(m["id"])] = "REPORTED_NOT_TAKEN"
                ctx["pending_confirmation"] = None
                ctx["clarification_attempts"] = 0
                ctx["silence_retries"] = 0
                followup_action = "CAREGIVER_FOLLOWUP_RECOMMENDED"

                sched_after = self.db.get_schedule_summary(patient["id"], clock=self.clock, now_override=now_override)
                due_after = sched_after.get("due_occurrences") or []
                same_routine_due = [o for o in due_after if o["slot"] == skipped_slot]
                remaining_due_occ = same_routine_due[0] if same_routine_due else (due_after[0] if due_after else None)

                if explicit_out_of_window and active_med is not None and any(o["medication_id"] == active_med["id"] for o in due_after):
                    hist_s = self._render(
                        reply_lang,
                        "historical_skipped",
                        patient=patient,
                        med=skipped_label,
                        caregiver=caregiver_name,
                        slot=skipped_slot,
                        scheduled_time=skipped_time,
                    )
                    active_q = self._render(reply_lang, "med_check", patient=patient, med=med_label, slot=slot_label, variant_idx=turn_idx + 1)
                    assistant_reply = f"{hist_s} {active_q}"
                    next_step = "MEDICATION_CHECK"
                elif remaining_due_occ is not None:
                    nxt = next((m for m in meds if m["id"] == remaining_due_occ["medication_id"]), None)
                    nxt_label = remaining_due_occ["medication_name"]
                    ctx["active_medication_id"] = remaining_due_occ["medication_id"]
                    ctx["active_occurrence_key"] = remaining_due_occ["occurrence_key"]
                    ctx["active_medication_name"] = nxt_label
                    ctx["active_slot"] = remaining_due_occ["slot"]
                    ctx["active_scheduled_time"] = remaining_due_occ.get("scheduled_time", "08:00")
                    ctx["routine_anchor"] = (nxt or {}).get("routine_anchor", "")
                    skip_part = self._render(reply_lang, "skipped", patient=patient, med=skipped_label, caregiver=caregiver_name, variant_idx=turn_idx)
                    next_q = self._render(reply_lang, "med_check", patient=patient, med=nxt_label, slot=remaining_due_occ["slot"], variant_idx=turn_idx + 1)
                    assistant_reply = f"{skip_part} {next_q}"
                    next_step = "MEDICATION_CHECK"
                else:
                    assistant_reply = (
                        self._render(
                            reply_lang,
                            "historical_skipped",
                            patient=patient,
                            med=skipped_label,
                            caregiver=caregiver_name,
                            slot=skipped_slot,
                            scheduled_time=skipped_time,
                        )
                        if explicit_out_of_window
                        else self._render(reply_lang, "skipped", patient=patient, med=skipped_label, caregiver=caregiver_name, variant_idx=turn_idx)
                    )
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
            followup_action = "CAREGIVER_APPROVAL_NEEDED"

        else:
            assistant_reply = self._render(reply_lang, "clarify_unclear", patient=patient, med=med_label)
            next_step = "CLARIFICATION"

        sched_final = self.db.get_schedule_summary(patient["id"], clock=self.clock, now_override=now_override)
        ctx["next_scheduled_medication"] = sched_final.get("next_scheduled")
        ctx["previous_assistant_reply"] = assistant_reply
        ctx["previous_user_intent"] = intent
        ctx["confirmed_adherence_state"] = state_map
        ctx["expires_at_epoch"] = time.time() + self._session_ttl_sec()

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
            "session_expired": False,
            "nlu": nlu,
            "assistant_reply": assistant_reply,
            "reply_language": reply_lang,
            "bcp47": SUPPORTED_LANGUAGES.get(reply_lang, SUPPORTED_LANGUAGES["en"])["bcp47"],
            "adherence_logged": logged_records,
            "escalation": escalation_record,
            "refill_request": refill_record,
            "followup_action": followup_action,
            "schedule_summary": sched_final,
        }
