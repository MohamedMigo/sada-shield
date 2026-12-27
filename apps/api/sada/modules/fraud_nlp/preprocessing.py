"""Stateless text preprocessing shared by deduplication, training and inference."""

import re
import unicodedata

_SPEAKER = re.compile(r"^\s*(?:المتصل|المستقبل)\s*:", re.MULTILINE)
_MARKS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ی": "ي", "ک": "ك", "ـ": ""})


def normalize_arabic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _MARKS.sub("", text).translate(_LETTERS)
    text = _SPEAKER.sub(" ", text)
    text = re.sub(r"\d+", " num ", text)
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def contains_arabic(text: str) -> bool:
    return any(char.isalpha() and "ARABIC" in unicodedata.name(char, "") for char in text)
