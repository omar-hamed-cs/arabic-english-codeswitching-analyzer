"""Script & Variant Normalization for Franco/Arabizi, Egyptian dialect, and English-in-Arabic.

Supports two operating modes:
1. Rule + Lexicon Hybrid Normalizer (deterministic, zero-dependency baseline & fallback)
2. Neural Model 1 (From-Scratch PyTorch Transformer Encoder–Decoder) + Safe Franco Gate:
   detects Franco/Arabizi tokens, transliterates them via Model 1's Seq2Seq checkpoint
   (keeping real English tokens intact!), and optionally maps English-in-Arabic-script
   loanwords (e.g., 'الموفي' -> 'movie', 'اوفر ريتد' -> 'overrated').

Used in:
- Task 2 (Script & Variant Normalization output)
- Ablation 1 (With vs. Without Franco / Transliteration Normalization)
- Bonus 5.1 Interactive Streamlit App
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple

from src.data.preprocessing import (
    ARABIC_CHAR_RE,
    ENGLISH_IN_ARABIC_SCRIPT,
    is_franco_token,
    normalize_arabic_orthography,
    tokenize_social_text,
)

# Curated high-frequency Egyptian & Pan-Arabic Franco -> Arabic script lexicon
FRANCO_LEXICON: Dict[str, str] = {
    "el": "ال",
    "al": "ال",
    "ana": "أنا",
    "enta": "أنت",
    "enti": "أنتي",
    "enty": "أنتي",
    "e7na": "إحنا",
    "ehna": "إحنا",
    "howa": "هو",
    "heya": "هي",
    "homa": "هم",
    "3ayez": "عايز",
    "3ayz": "عايز",
    "3ayza": "عايزة",
    "3ayzen": "عايزين",
    "7aga": "حاجة",
    "haga": "حاجة",
    "7agat": "حاجات",
    "gamda": "جامدة",
    "gamed": "جامد",
    "gameda": "جامدة",
    "gedan": "جدا",
    "geddan": "جدا",
    "awi": "أوي",
    "awy": "أوي",
    "2awi": "أوي",
    "2awy": "أوي",
    "ktier": "كتير",
    "kteer": "كتير",
    "ketir": "كتير",
    "mesh": "مش",
    "msh": "مش",
    "mish": "مش",
    "bas": "بس",
    "bs": "بس",
    "keda": "كده",
    "kda": "كده",
    "da": "ده",
    "dah": "ده",
    "di": "دي",
    "dy": "دي",
    "dool": "دول",
    "kan": "كان",
    "kanet": "كانت",
    "kant": "كانت",
    "kono": "كانوا",
    "7elw": "حلو",
    "helw": "حلو",
    "7elwa": "حلوة",
    "helwa": "حلوة",
    "wa7esh": "وحش",
    "we7esh": "وحش",
    "wa7sha": "وحشة",
    "we7sha": "وحشة",
    "kwayes": "كويس",
    "kowayes": "كويس",
    "kwayesa": "كويسة",
    "5alas": "خلاص",
    "khalas": "خلاص",
    "5ales": "خالص",
    "khales": "خالص",
    "tamam": "تمام",
    "tmm": "تمام",
    "shokran": "شكرا",
    "shukran": "شكرا",
    "3afwan": "عفوا",
    "7abibi": "حبيبي",
    "habibi": "حبيبي",
    "7abeeby": "حبيبي",
    "yalla": "يلا",
    "yala": "يلا",
    "wallahi": "والله",
    "wallah": "والله",
    "walahi": "والله",
    "begad": "بجد",
    "bgad": "بجد",
    "bgd": "بجد",
    "aslan": "أصلا",
    "asln": "أصلا",
    "ya3ni": "يعني",
    "ya3ny": "يعني",
    "y3ni": "يعني",
    "yani": "يعني",
    "3ashan": "عشان",
    "3shan": "عشان",
    "ashan": "عشان",
    "alashan": "علشان",
    "3alashan": "علشان",
    "3ala": "على",
    "3la": "على",
    "ma3": "مع",
    "ma3ak": "معاك",
    "ma3aya": "معايا",
    "ba3d": "بعد",
    "ba3den": "بعدين",
    "2abl": "قبل",
    "abl": "قبل",
    "el-naharda": "النهاردة",
    "elnaharda": "النهاردة",
    "naharda": "النهاردة",
    "bokra": "بكرة",
    "embare7": "امبارح",
    "embareh": "امبارح",
    "delwa2ti": "دلوقتي",
    "delwa2ty": "دلوقتي",
    "dlwa2ti": "دلوقتي",
    "ezay": "إزاي",
    "ezayak": "إزيك",
    "ezayek": "إزيك",
    "eih": "إيه",
    "eh": "إيه",
    "leih": "ليه",
    "leh": "ليه",
    "fein": "فين",
    "fen": "فين",
    "emta": "إمتى",
    "meen": "مين",
    "men": "من",
    "mn": "من",
    "fel": "في ال",
    "fi": "في",
    "fe": "في",
    "f": "في",
    "w": "و",
    "we": "و",
    "wala": "ولا",
    "wla": "ولا",
    "la2": "لأ",
    "la2a": "لأ",
    "ah": "آه",
    "aywa": "أيوه",
    "aiwa": "أيوه",
    "sa7": "صح",
    "8alat": "غلط",
    "ghalat": "غلط",
    "momken": "ممكن",
    "lazem": "لازم",
    "akeed": "أكيد",
    "akid": "أكيد",
    "tab3an": "طبعا",
    "tb3an": "طبعا",
    "kaman": "كمان",
    "bardo": "برضو",
    "bardo": "برضو",
    "shwaya": "شوية",
    "shwayya": "شوية",
    "kol": "كل",
    "kolo": "كله",
    "kolha": "كلها",
    "3aref": "عارف",
    "3arfa": "عارفة",
    "fahem": "فاهم",
    "fahma": "فاهمة",
    "shoft": "شفت",
    "ro7t": "رحت",
    "geet": "جيت",
    "3amalt": "عملت",
    "3amel": "عامل",
    "3amla": "عاملة",
    "ba7eb": "بحب",
    "ba7ebo": "بحبه",
    "ba7ebha": "بحبها",
    "ba3sha2": "بعشق",
    "bakrah": "بكره",
    "to7fa": "تحفة",
    "tohfa": "تحفة",
    "fazi3": "فظيع",
    "faze3": "فظيع",
    "fazi3a": "فظيعة",
    "zift": "زفت",
    "zeft": "زفت",
    "khara": "سيء",
    "mabsout": "مبسوط",
    "mabsouta": "مبسوطة",
    "za3lan": "زعلان",
    "za3lana": "زعلانة",
    "metdaye2": "متضايق",
    "metday2a": "متضايقة",
    "raye2": "رايق",
    "ray2a": "رايقة",
    "ga3an": "جعان",
    "ta3ban": "تعبان",
    "moshkela": "مشكلة",
    "so2al": "سؤال",
    "masa2": "مساء",
    "saba7": "صباح",
    "el7amdolelah": "الحمدلله",
    "inshallah": "إن شاء الله",
    "mashallah": "ما شاء الله",
    "yarab": "يارب",
    "bta3": "بتاع",
    "beta3": "بتاع",
    "beta3y": "بتاعي",
    "bta3t": "بتاعة",
    "mafish": "مفيش",
    "mafesh": "مفيش",
    "fih": "فيه",
    "feh": "فيه",
    "hena": "هنا",
    "henak": "هناك",
    "ba2a": "بقى",
    "b2a": "بقى",
    "yasta": "ياسطا",
    "sa7bi": "صاحبي",
    "shoghl": "شغل",
    "makan": "مكان",
    "akl": "أكل",
    "2akl": "أكل",
    "laziz": "لذيذ",
    "momtaz": "ممتاز",
    "saye2": "سيء",
    "ma2boul": "مقبول",
    "morye7": "مريح",
    "7ob": "حب",
    "me7tag": "محتاج",
    "talabt": "طلبت",
    "gheir": "غير",
    "ghali": "غالي",
    "8ali": "غالي",
    "ra5ees": "رخيص",
    "saree3": "سريع",
    "batee2": "بطيء",
    "3ady": "عادي",
    "3adi": "عادي",
    "mohem": "مهم",
    "gameel": "جميل",
    "gamila": "جميلة",
    "kebeer": "كبير",
    "soghayar": "صغير",
    "gedeeda": "جديدة",
    "gedeed": "جديد",
    "2adeem": "قديم",
}

# Ordered multi-character then single-character rule-based fallback transliteration map
_RULE_DIGRAPHS: List[Tuple[str, str]] = [
    ("3'", "غ"),
    ("7'", "خ"),
    ("6'", "ظ"),
    ("9'", "ض"),
    ("kh", "خ"),
    ("gh", "غ"),
    ("sh", "ش"),
    ("ch", "ش"),
    ("th", "ث"),
    ("dh", "ذ"),
    ("ee", "ي"),
    ("ei", "ي"),
    ("oo", "و"),
    ("ou", "و"),
    ("aa", "ا"),
]

_RULE_SINGLE: Dict[str, str] = {
    "2": "أ",
    "3": "ع",
    "4": "ش",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "ق",
    "9": "ص",
    "a": "ا",
    "b": "ب",
    "c": "ك",
    "d": "د",
    "e": "ي",
    "f": "ف",
    "g": "ج",
    "h": "ه",
    "i": "ي",
    "j": "ج",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "o": "و",
    "p": "ب",
    "q": "ق",
    "r": "ر",
    "s": "س",
    "t": "ت",
    "u": "و",
    "v": "ف",
    "w": "و",
    "x": "كس",
    "y": "ي",
    "z": "ز",
}


def rule_transliterate_franco_word(word: str) -> str:
    """Deterministic lexicon + phoneme-rule transliterator for a single Franco token."""
    low = word.lower()
    if low in FRANCO_LEXICON:
        return FRANCO_LEXICON[low]

    # Handle definite article prefix el- / al-
    prefix = ""
    stem = low
    if stem.startswith("el-") or stem.startswith("al-"):
        prefix = "ال"
        stem = stem[3:]
        if stem in FRANCO_LEXICON:
            return prefix + FRANCO_LEXICON[stem]

    # Collapse repeated letters (>2 -> 1 for cleaner Arabic spelling)
    stem = re.sub(r"(.)\1{2,}", r"\1", stem)

    out: List[str] = []
    i = 0
    n = len(stem)
    while i < n:
        matched = False
        for dg, ar in _RULE_DIGRAPHS:
            if stem.startswith(dg, i):
                out.append(ar)
                i += len(dg)
                matched = True
                break
        if matched:
            continue
        ch = stem[i]
        # Short internal vowels 'e'/'i'/'a'/'o' are often omitted in Arabic script unless initial/final
        if ch in ("e", "a") and 0 < i < n - 1 and stem[i - 1] not in "aeiou2356789" and stem[i + 1] not in "aeiou":
            if ch == "a":
                out.append("ا")
            i += 1
            continue
        out.append(_RULE_SINGLE.get(ch, ch))
        i += 1
    result = prefix + "".join(out)
    return result if result else word


class FrancoDialectNormalizer:
    """Unified normalizer combining neural Model 1 Seq2Seq (optional) + lexicon/rule fallback.

    Handles:
      1. Franco / Arabizi -> Arabic script (preserving true English tokens intact!)
      2. English written in Arabic letters -> optional English canonicalization (or annotation)
      3. Arabic orthographic cleanup (tatweel, diacritics, elongation collapse)
    """

    def __init__(
        self,
        neural_transliterator: Optional[Callable[[str], str]] = None,
        normalize_english_in_arabic: bool = False,
        normalize_arabic_chars: bool = False,
    ) -> None:
        self.neural_transliterator = neural_transliterator
        self.normalize_english_in_arabic = normalize_english_in_arabic
        self.normalize_arabic_chars = normalize_arabic_chars

    def normalize_token(self, token: str) -> Tuple[str, str]:
        """Normalize a single token and return `(normalized_token, action)`.

        `action` is one of: 'unchanged', 'franco_lexicon', 'franco_neural',
        'franco_rule', 'ar_translit_en', 'ar_orthography'.
        """
        if not token:
            return token, "unchanged"

        # Case 1: English written in Arabic letters (e.g., الموفي -> movie)
        if ARABIC_CHAR_RE.search(token):
            norm_ar = normalize_arabic_orthography(token)
            if self.normalize_english_in_arabic:
                if token in ENGLISH_IN_ARABIC_SCRIPT:
                    return ENGLISH_IN_ARABIC_SCRIPT[token], "ar_translit_en"
                if norm_ar in ENGLISH_IN_ARABIC_SCRIPT:
                    return ENGLISH_IN_ARABIC_SCRIPT[norm_ar], "ar_translit_en"
            if self.normalize_arabic_chars and norm_ar != token:
                return norm_ar, "ar_orthography"
            return token, "unchanged"

        # Case 2: Franco / Arabizi token -> Arabic script
        if is_franco_token(token):
            low = token.lower()
            if low in FRANCO_LEXICON:
                return FRANCO_LEXICON[low], "franco_lexicon"
            if self.neural_transliterator is not None:
                pred = self.neural_transliterator(low).strip()
                if pred and ARABIC_CHAR_RE.search(pred):
                    return pred, "franco_neural"
            return rule_transliterate_franco_word(token), "franco_rule"

        # Case 3: English or punctuation -> preserve untouched!
        return token, "unchanged"

    def normalize_tokens(self, tokens: List[str]) -> Tuple[List[str], List[str]]:
        """Normalize a list of tokens, preserving 1-to-1 token alignment for token-level LID."""
        norm_tokens: List[str] = []
        actions: List[str] = []
        for tok in tokens:
            nt, act = self.normalize_token(tok)
            # Keep 1-to-1 alignment for LID (replace internal spaces in multi-word map if needed)
            norm_tokens.append(nt)
            actions.append(act)
        return norm_tokens, actions

    def normalize_text(self, text: str) -> Dict[str, object]:
        """Normalize a raw social media string and return detailed transformation trace."""
        tokens = tokenize_social_text(text)
        norm_tokens, actions = self.normalize_tokens(tokens)
        changed = [
            {"original": orig, "normalized": norm, "action": act}
            for orig, norm, act in zip(tokens, norm_tokens, actions)
            if act != "unchanged"
        ]
        return {
            "original_text": text,
            "normalized_text": " ".join(norm_tokens),
            "original_tokens": tokens,
            "normalized_tokens": norm_tokens,
            "actions": actions,
            "changes": changed,
        }
