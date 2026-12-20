"""Language- and script-aware preprocessing for Arabic / Franco (Arabizi) / English text.

Design principles (strictly honoring Spec Section 5):
1. NEVER blindly strip digits or punctuation — Franco/Arabizi digits (2, 3, 5, 6, 7, 8, 9)
   encode Arabic phonemes (ء، ع، خ، ط، ح، ق، ص), and punctuation/emojis carry sentiment.
2. Preserve mixed-script tokens and track per-token script metadata (`arabic_script`,
   `arabizi`, `latin_en`, `ar_translit_en`, `other`) for downstream error slicing.
3. Support explicit, toggleable normalization rather than destructive cleaning.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

# Unicode ranges
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
ARABIC_WORD_RE = re.compile(r"^[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+$")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
# Franco digits embedded inside or adjacent to Latin letters (e.g., 3ayez, 7aga, so2al, 5alas, m3ah)
FRANCO_DIGIT_TOKEN_RE = re.compile(r"^(?:[A-Za-z]*[2356789][A-Za-z]+|[A-Za-z]+[2356789][A-Za-z]*)$")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
TATWEEL_RE = re.compile(r"\u0640+")
DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\uFEFF]")
ELONGATION_RE = re.compile(r"(.)\1{2,}")
PUNCT_ONLY_RE = re.compile(r"^[\W_0-9]+$", re.UNICODE)

# Tokenization regex preserving URLs, mentions, hashtags, Franco alphanumeric words, Arabic words, and punctuation
SOCIAL_TOKEN_RE = re.compile(
    r"https?://\S+|www\.\S+|@[A-Za-z0-9_]+|#[A-Za-z0-9_\u0600-\u06FF]+"
    r"|[A-Za-z0-9]+(?:'[A-Za-z]+)?"
    r"|[\u0600-\u06FF]+"
    r"|[^\s]",
    re.UNICODE,
)

# High-frequency Egyptian / Arabic Franco words that lack digits (so Franco detector catches them too)
COMMON_FRANCO_NO_DIGIT_LEXICON = {
    "el", "al", "ana", "enta", "enti", "enty", "ehna", "e7na", "howa", "heya", "homa",
    "mesh", "msh", "mish", "bas", "keda", "kda", "dah", "da", "di", "dy", "dool",
    "gamda", "gamed", "gameda", "gedan", "geddan", "awi", "awy", "ktier", "kteer", "ketir",
    "wallahi", "wallah", "walahi", "yalla", "yala", "khalas", "tamam", "tab", "tayeb",
    "shokran", "shukran", "habibi", "habibti", "ya", "yani", "ya3ni", "lazem", "lazm",
    "momken", "mumkin", "akeed", "akid", "kaman", "bardoh", "bardo", "fela", "fel", "fil",
    "leh", "leih", "eh", "eih", "ezay", "ezayak", "ezayek", "fain", "fein", "fen", "emta",
    "kwayes", "kowayes", "helw", "helwa", "hilw", "zay", "zayy", "bess", "khales", "khalis",
    "begad", "bgad", "bgd", "aslan", "asln", "haga", "hagga", "naharda", "bokra", "embareh",
    "shwaya", "shwayya", "kol", "kolo", "kolha", "wla", "wala", "wel", "we", "w", "f", "fi",
    "men", "mn", "min", "le", "li", "lel", "lil", "ma", "msh", "kan", "kanet", "kant", "kono",
    "roht", "ro7t", "geet", "get", "shoft", "shofto", "fhem", "fahem", "fahma", "aref", "arfa",
    "mashallah", "inshallah", "inchallah", "alhamdulillah", "subhanallah", "yarab", "rabena",
    "mabrook", "mabrouk", "salam", "marhaba", "ahlan", "bta3", "beta3", "bta3t", "homa",
    "tani", "tany", "marra", "mara", "wahed", "wahda", "etnein", "talata", "shoghla", "shoghl",
    "makan", "makkan", "akle", "akl", "shewaya", "elhamdolelah", "hamdellah", "asaf", "asef",
    "mazbout", "mazboot", "sa7", "ghalat", "galat", "kebeer", "kebir", "soghayar", "soghayara",
    "gamil", "gamila", "gameel", "gamel", "mohim", "mohem", "moshkela", "mushkila", "fakra",
    "feker", "efham", "esm", "esmo", "esmaha", "bet", "beit", "bait", "nass", "nas", "dunya",
    "donia", "hayat", "hayah", "qalb", "alb", "albi", "rouh", "rooh", "zaman", "waqt", "wakt",
    "sana", "yom", "youm", "leila", "laila", "sobh", "masa", "delwa2ti", "delwakti", "dilwaqti",
    "hader", "hadr", "mafi", "mafish", "mafesh", "fih", "feh", "fiha", "feha", "hina", "hena",
    "henak", "honak", "barra", "gowa", "taht", "fo2", "fok", "odam", "wara", "ganb", "ben",
    "baad", "abl", "qabl", "lamma", "lama", "law", "iza", "eza", "ashan", "alashan", "عشان",
    "bs", "bzbt", "bezabt", "bezzabt", "ya3ny", "y3ni", "b2a", "ba2a", "baqa", "kolo", "keda",
    "yasta", "yassta", "broo", "sahbi", "sa7bi", "khoya", "akhoya", "okhti", "mama", "baba",
    "elmovie", "el-movie", "el-film", "elfilm", "mabsout", "mabsouta", "za3lan", "zalan",
    "metdaye2", "motdaye2", "met2aked", "raye2", "rayeq", "tohfa", "to7fa", "khayal", "faze3",
    "fazi3", "gamd", "tayyeb", "shater", "shatra", "latif", "lateef", "gheer", "gheir", "ghair",
}

# Common English words written phonetically in Arabic script (Egyptian/Arab social media)
ENGLISH_IN_ARABIC_SCRIPT: Dict[str, str] = {
    "الموفي": "the movie",
    "موفي": "movie",
    "الفيلم": "the film",
    "اوفر": "over",
    "أوفر": "over",
    "ريتد": "rated",
    "اوفرريتد": "overrated",
    "اندريتد": "underrated",
    "اندرريتد": "underrated",
    "تيك": "take",
    "ايزي": "easy",
    "مان": "man",
    "كول": "cool",
    "نايس": "nice",
    "كيوت": "cute",
    "سوبر": "super",
    "ميجا": "mega",
    "توب": "top",
    "بيست": "best",
    "وورست": "worst",
    "باد": "bad",
    "جود": "good",
    "بيرفكت": "perfect",
    "اميزنج": "amazing",
    "أميزنج": "amazing",
    "اللينك": "the link",
    "لينك": "link",
    "كومنت": "comment",
    "الكومنت": "the comment",
    "الكومنتات": "comments",
    "لايك": "like",
    "شير": "share",
    "بوست": "post",
    "البوست": "the post",
    "ابلكيشن": "application",
    "الابلكيشن": "the application",
    "أبلكيشن": "application",
    "ابديت": "update",
    "الأبديت": "the update",
    "الابديت": "the update",
    "دليفري": "delivery",
    "الدليفري": "the delivery",
    "سيرفر": "server",
    "السيرفر": "the server",
    "فيدباك": "feedback",
    "الفيدباك": "the feedback",
    "سيرفس": "service",
    "السيرفس": "the service",
    "كواليتي": "quality",
    "الكواليتي": "the quality",
    "فيديو": "video",
    "الفيديو": "the video",
    "موبايل": "mobile",
    "الموبايل": "the mobile",
    "لاب": "laptop",
    "لابتوب": "laptop",
    "انترنت": "internet",
    "الإنترنت": "the internet",
    "واي فاي": "wifi",
    "ميتنج": "meeting",
    "الميتنج": "the meeting",
    "ديدلاين": "deadline",
    "الديدلاين": "the deadline",
    "بروجكت": "project",
    "البروجكت": "the project",
    "تيم": "team",
    "التيم": "the team",
    "جروب": "group",
    "الجروب": "the group",
    "تشات": "chat",
    "شات": "chat",
    "اونلاين": "online",
    "أونلاين": "online",
    "اوفلاين": "offline",
    "ستوري": "story",
    "الستوري": "the story",
    "ريلز": "reels",
    "ترند": "trend",
    "الترند": "the trend",
    "فايب": "vibe",
    "فايبز": "vibes",
    "الفايبز": "the vibes",
    "مود": "mood",
    "المود": "the mood",
    "سبويلر": "spoiler",
    "تريلر": "trailer",
    "كاست": "cast",
    "سينما": "cinema",
    "كافيه": "cafe",
    "منيو": "menu",
    "المنيو": "the menu",
    "اوردر": "order",
    "الأوردر": "the order",
    "الاوردر": "the order",
    "كاستمر": "customer",
    "براند": "brand",
    "البراند": "the brand",
    "سيل": "sale",
    "ديسكاونت": "discount",
    "اكونت": "account",
    "الأكونت": "the account",
    "باسورد": "password",
    "ريبورت": "report",
    "فاينال": "final",
    "الفاينال": "the final",
    "كويز": "quiz",
    "لكتشر": "lecture",
    "سكشن": "section",
    "اسايمنت": "assignment",
    "دراماتيك": "dramatic",
    "بوزيتيف": "positive",
    "نيجاتيف": "negative",
    "توكسيك": "toxic",
    "كرينج": "cringe",
    "ريل": "real",
    "فيك": "fake",
    "فاندوم": "fandom",
    "سبورت": "support",
    "ريفيو": "review",
    "الريفيو": "the review",
}


def normalize_arabic_orthography(text: str, strip_diacritics: bool = True) -> str:
    """Gentle Arabic orthographic normalization that preserves Franco digits & English text."""
    text = ZERO_WIDTH_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    if strip_diacritics:
        text = DIACRITICS_RE.sub("", text)
    # Normalize Alef variants (أ، إ، آ -> ا) and Alef Maksura (ى -> ي) carefully
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    # Preserve ة vs ه lightly or leave ة intact so gender/lexical distinctions survive;
    # keep ة intact by default to avoid losing meaning on Egyptian feminine adjectives.
    return text


def clean_social_text(
    text: str,
    replace_urls: bool = True,
    replace_mentions: bool = True,
    collapse_elongations: bool = True,
    normalize_ar: bool = False,
) -> str:
    """Clean social media text while preserving Franco digits (2,3,5,6,7,8,9) and punctuation."""
    if not isinstance(text, str):
        return ""
    text = ZERO_WIDTH_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    if replace_urls:
        text = URL_RE.sub("<URL>", text)
    if replace_mentions:
        text = MENTION_RE.sub("<USER>", text)
    # Keep hashtag word content, replace underscores with spaces
    text = re.sub(r"#([A-Za-z0-9_\u0600-\u06FF]+)", lambda m: m.group(1).replace("_", " "), text)
    if collapse_elongations:
        # Collapse 3+ identical characters to 2 (e.g., gamdaaaaa -> gamdaa, جمييييل -> جمييل)
        text = ELONGATION_RE.sub(r"\1\1", text)
    if normalize_ar:
        text = normalize_arabic_orthography(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_social_text(text: str) -> List[str]:
    """Whitespace & script-aware tokenizer preserving Franco tokens (e.g., 3ayez, 7aga, don't)."""
    if not text:
        return []
    return SOCIAL_TOKEN_RE.findall(text)


def is_franco_token(token: str) -> bool:
    """Detect whether a Latin/alphanumeric token is likely Franco/Arabizi rather than English."""
    if not token or ARABIC_CHAR_RE.search(token):
        return False
    low = token.lower().strip(".,!?\"'()[]{}:;")
    if not low or not LATIN_CHAR_RE.search(low):
        return False
    # 1. Explicit Franco digit embedded with Latin letters (e.g., 3ayez, 7aga, so2al, 5alas)
    if FRANCO_DIGIT_TOKEN_RE.match(low):
        # Guard against common English ordinal / alphanumeric tokens like 2nd, 3rd, 1st, 4th, mp3, 5g, 7pm, 2024
        if re.match(r"^(?:\d+(?:st|nd|rd|th|pm|am|k|m|g|d|x|s)|(?:mp|ps|m|v|h|g|i|b)\d+|covid19|web3)$", low):
            return False
        return True
    # 2. High-confidence Egyptian/Arabic Franco lexicon
    if low in COMMON_FRANCO_NO_DIGIT_LEXICON:
        return True
    # 3. Hyphenated Arabic definite article prefix (el-movie, al-ahly) -> treat prefix carefully
    if re.match(r"^(?:el|al)-[a-z]+$", low) and low.split("-")[1] in COMMON_FRANCO_NO_DIGIT_LEXICON:
        return True
    return False


def detect_token_script(token: str) -> str:
    """Classify a single token's script category for script-based error analysis."""
    if not token:
        return "other"
    if token in ("<URL>", "<USER>") or token.startswith("@") or token.startswith("http"):
        return "other"
    has_ar = bool(ARABIC_CHAR_RE.search(token))
    has_lat = bool(LATIN_CHAR_RE.search(token))
    if has_ar and not has_lat:
        norm = normalize_arabic_orthography(token)
        if token in ENGLISH_IN_ARABIC_SCRIPT or norm in ENGLISH_IN_ARABIC_SCRIPT:
            return "ar_translit_en"
        return "arabic_script"
    if has_lat and not has_ar:
        if is_franco_token(token):
            return "arabizi"
        return "latin"
    if has_ar and has_lat:
        return "mixed_script"
    if PUNCT_ONLY_RE.match(token):
        return "other"
    return "other"


def classify_switch_pattern(lid_labels: List[str]) -> str:
    """Determine sentence-level code-switching pattern for switch-point error analysis.

    Returns one of:
      - 'intra_sentential': switches between AR and EN within a single clause/sentence
      - 'inter_sentential': switches across sentence-boundary punctuation (., !, ?, newline)
      - 'monolingual_ar': only AR (+ OTHER) tokens
      - 'monolingual_en': only EN (+ OTHER) tokens
      - 'other_only': only OTHER tokens
    """
    lang_seq = [lbl for lbl in lid_labels if lbl in ("AR", "EN")]
    unique_langs = set(lang_seq)
    if not unique_langs:
        return "other_only"
    if unique_langs == {"AR"}:
        return "monolingual_ar"
    if unique_langs == {"EN"}:
        return "monolingual_en"
    return "intra_sentential"


def classify_switch_pattern_with_tokens(tokens: List[str], lid_labels: List[str]) -> str:
    """Distinguish intra-sentential vs inter-sentential switching using sentence delimiters."""
    lang_seq = [lbl for lbl in lid_labels if lbl in ("AR", "EN")]
    unique_langs = set(lang_seq)
    if not unique_langs:
        return "other_only"
    if unique_langs == {"AR"}:
        return "monolingual_ar"
    if unique_langs == {"EN"}:
        return "monolingual_en"

    # Split into clauses on strong sentence punctuation (., !, ?, ؛, ؟, \n)
    clause_langs: List[set] = [set()]
    for tok, lbl in zip(tokens, lid_labels):
        if tok in {".", "!", "?", "؟", "؛", "\n"} or re.match(r"^[.!?؟]+$", tok):
            if clause_langs[-1]:
                clause_langs.append(set())
        elif lbl in ("AR", "EN"):
            clause_langs[-1].add(lbl)
    clause_langs = [c for c in clause_langs if c]

    # If ANY single clause contains both AR and EN -> intra-sentential switching
    if any(len(c) > 1 for c in clause_langs):
        return "intra_sentential"
    # Otherwise each clause is monolingual, but clauses differ in language -> inter-sentential!
    if len(clause_langs) >= 2:
        return "inter_sentential"
    return "intra_sentential"


def get_switch_point_mask(lid_labels: List[str]) -> List[bool]:
    """Return a boolean per token indicating whether a language switch occurs at this token.

    A token at index i (with label in {AR, EN}) is a switch point if the previous
    non-OTHER token had the opposite language.
    """
    mask: List[bool] = []
    prev_lang: str | None = None
    for lbl in lid_labels:
        if lbl in ("AR", "EN"):
            is_switch = prev_lang is not None and lbl != prev_lang
            mask.append(is_switch)
            prev_lang = lbl
        else:
            mask.append(False)
    return mask
