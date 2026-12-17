"""Unicode-aware state, status, list-intent, and control-method detection (deterministic)."""

from __future__ import annotations

import re

# Indic postposition/case suffixes allowed after a state name token
INDIC_SUFFIXES = r"(?:में|मे|मध्ये|तील|चे|ची|चा|मधील|त|માં|થી|નો|ની|नुं|માંના|ಲ್ಲಿ|ನಲ್ಲಿ|ದ|ಕ್ಕೆ|లో|లోని|కి|కు|ல|ல்|ில்|இல்|তে|য়|ের|র|तील|ൽ|ിലെ|ക്ക്|വിച്ച്|ਵਿੱਚ)?"

# All 34 ILORA states mapped from English/modern names and Indic names
STATE_SYNONYMS: dict[str, list[str]] = {
    "Andhra Pradesh": ["andhra pradesh", "andhra", "आंध्र प्रदेश", "ఆంధ్రప్రదేశ్", "ஆந்திரா"],
    "Arunachal Pradesh": ["arunachal pradesh", "arunachal", "अरुणाचल प्रदेश"],
    "Assam": ["assam", "असम", "অসম"],
    "Bihar": ["bihar", "बिहार"],
    "Chandigarh": ["chandigarh", "चंडीगढ़"],
    "Chhattisgarh": ["chhattisgarh", "छत्तीसगढ़"],
    "Dadra and Nagar Haveli": ["dadra and nagar haveli", "dadra"],
    "Daman and Diu": ["daman and diu", "daman", "diu"],
    "Delhi": ["delhi", "new delhi", "दिल्ली", "नई दिल्ली"],
    "Goa": ["goa", "गोवा"],
    "Gujarat": ["gujarat", "गुजरात", "ગુજરાત"],
    "Haryana": ["haryana", "हरियाणा"],
    "Himachal Pradesh": ["himachal pradesh", "himachal", "हिमाचल प्रदेश"],
    "Jammu and Kashmir": ["jammu and kashmir", "jammu & kashmir", "jammu", "kashmir", "जम्मू और कश्मीर", "जम्मू", "कश्मीर"],
    "Jharkhand": ["jharkhand", "झारखंड"],
    "Karnataka": ["karnataka", "कर्नाटक", "ಕರ್ನಾಟಕ"],
    "Kerala": ["kerala", "केरल", "കേരളം", "കേരള"],
    "Madhya Pradesh": ["madhya pradesh", "मध्य प्रदेश"],
    "Maharashtra": ["maharashtra", "महाराष्ट्र"],
    "Manipur": ["manipur", "मणिपुर"],
    "Meghalaya": ["meghalaya", "मेघालय"],
    "Mizoram": ["mizoram", "मिजोरम"],
    "Nagaland": ["nagaland", "नागालैंड"],
    "Orissa": ["orissa", "odisha", "ओडिशा", "उड़ीसा"],
    "Puducherry": ["puducherry", "pondicherry", "पुदुचेरी"],
    "Punjab": ["punjab", "पंजाब", "ਪੰਜਾਬ"],
    "Rajasthan": ["rajasthan", "राजस्थान"],
    "Sikkim": ["sikkim", "सिक्किम"],
    "Tamil Nadu": ["tamil nadu", "tamilnadu", "तमिलनाडु", "தமிழ்நாடு"],
    "Telangana": ["telangana", "तेलंगाना", "తెలంగాణ"],
    "Tripura": ["tripura", "त्रिपुरा"],
    "Uttar Pradesh": ["uttar pradesh", "उत्तर प्रदेश"],
    "Uttaranchal": ["uttaranchal", "uttarakhand", "उत्तराखंड", "उत्तरांचल"],
    "West Bengal": ["west bengal", "bengal", "पश्चिम बंगाल", "बंगाल", "পশ্চিমবঙ্গ", "বাংলা"],
}

# Precompile Unicode-aware token boundary patterns per state
_STATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = []
for _canonical, _aliases in STATE_SYNONYMS.items():
    for _alias in sorted(_aliases, key=len, reverse=True):
        if _alias.isascii():
            _pat = re.compile(rf"(?<![A-Za-z]){re.escape(_alias)}(?![A-Za-z])", re.IGNORECASE)
        else:
            # Unicode-aware whitespace/punctuation boundary so combining matras (e.g. असमान) never split
            _pat = re.compile(
                rf"(?:^|(?<=[\s,.;:!?()\[\]\"'\-/])){re.escape(_alias)}{INDIC_SUFFIXES}(?:$|(?=[\s,.;:!?()\[\]\"'\-/]))"
            )
        _STATE_PATTERNS.append((_canonical, _pat))

LIST_INTENT_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])(?:list|all|which|are\s+there|show\s+me|find\s+all)(?![A-Za-z])|"
    r"(?:बताइए|कौन[- ]?कौन|सूची|दाखवा|यादी|ತಿಳಿಸಿ|ಪಟ್ಟಿ|கண்டுபிடி|பட்டியல்|தெரிவிக்கவும்|జాబితా|తెలపండి|তালিকা|പട്ടിക))",
    re.IGNORECASE,
)

ENGLISH_STATUS_PATTERNS = [
    (re.compile(r"(?<![A-Za-z])(?:casual\s+alien|casual\s+species)(?![A-Za-z])", re.IGNORECASE), "Casual Alien"),
    (re.compile(r"(?<![A-Za-z])cryptogenic(?![A-Za-z])", re.IGNORECASE), "Cryptogenic"),
    (re.compile(r"(?<![A-Za-z])naturalized(?![A-Za-z])", re.IGNORECASE), "Naturalized"),
    (re.compile(r"(?<![A-Za-z])invasive(?![A-Za-z])", re.IGNORECASE), "Invasive"),
    (re.compile(r"(?<![A-Za-z])native\s+(?:species|plants|flora)(?![A-Za-z])", re.IGNORECASE), "Native"),
]

INDIC_STATUS_ALIASES = {
    "कैजुअल": "Casual Alien",
    "क्रिप्टोजेनिक": "Cryptogenic",
    "आक्रामक": "Invasive",
    "आक्रमक": "Invasive",
    "ಆಕ್ರಮಣಕಾರಿ": "Invasive",
    "ஆக்கிரமிப்பு": "Invasive",
    "આક્રમક": "Invasive",
    "আগ্রাসী": "Invasive",
    "അധിനിവേശ": "Invasive",
    "प्राकृतिक": "Naturalized",
    "देशज": "Native",
    "स्वदेशी": "Native",
}

CONTROL_PATTERNS = [
    re.compile(
        r"(?<![A-Za-z])(?:"
        r"how\s+(?:can\s+i\s+|do\s+i\s+|to\s+)?(?:control|manage|remove|kill|destroy|eradicate|get\s+rid\s+of)|"
        r"control\s+(?:methods?|measures?|protocol)|eradicate|eradication|herbicide|pesticide|weedicide|"
        r"get\s+rid\s+of|kill|destroy|remove|"
        r"(?:kaise\s+roken|hatayein|khatam\s+kare|upay)"
        r")(?![A-Za-z])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:नियंत्रित|नियंत्रण|रोकथाम|उपाय|हटाएं|नष्ट|कसे\s+नियंत्रित|कसे\s+नष्ट\s+करावे|"
        r"கட்டுப்படுத்த|அழிக்க|ನಿರ್ವಹಣೆ|ನಿಯಂತ್ರಣ|నియంత్రణ|ఎలా\s+నియంత్రించాలి|দমন|নিয়ন্ত্রণ)"
    ),
]


def detect_states_in_query(query: str, available_states: list[str] | None = None) -> list[str]:
    """Detect zero, one, or multiple ILORA states mentioned in `query` (Unicode-aware)."""
    text = query or ""
    found: list[str] = []
    allowed = set(available_states) if available_states is not None else set(STATE_SYNONYMS.keys())
    for canonical, pat in _STATE_PATTERNS:
        if canonical in allowed and canonical not in found and pat.search(text):
            found.append(canonical)
    return found


def has_list_intent(query: str) -> bool:
    """Return True if query expresses list/filter browsing intent."""
    return bool(LIST_INTENT_PATTERN.search(query or ""))


def detect_status_in_query(query: str) -> str | None:
    """
    Detect explicit invasion status ONLY when query has list/filter intent
    and does not negate status or ask about native range.
    """
    text = query or ""
    if not has_list_intent(text):
        return None
    if re.search(r"\bnative\s+range\b", text, re.IGNORECASE):
        return None
    if re.search(r"\b(?:non[-\s]?invasive|not\s+invasive)\b", text, re.IGNORECASE):
        return None
    for pattern, canonical in ENGLISH_STATUS_PATTERNS:
        if pattern.search(text):
            return canonical
    q_lower = text.lower()
    for alias, canonical in INDIC_STATUS_ALIASES.items():
        if re.search(
            rf"(?:^|(?<=[\s,.;:!?()\[\]\"'\-/])){re.escape(alias)}{INDIC_SUFFIXES}(?:$|(?=[\s,.;:!?()\[\]\"'\-/]))",
            q_lower,
        ):
            return canonical
    return None


def is_control_method_query(query: str) -> bool:
    """
    Detect weed control/eradication questions while avoiding false positives on
    'erosion control' (an ILORA economic use) or 'Biodiversity Management Committee'.
    """
    text = query or ""
    if re.search(r"\berosion\s+control\b", text, re.IGNORECASE):
        return False
    if re.search(r"\bbiodiversity\s+management\s+committee\b", text, re.IGNORECASE):
        return False
    return any(p.search(text) for p in CONTROL_PATTERNS)
