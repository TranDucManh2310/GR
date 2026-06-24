"""Vietnamese text normalization and tokenization utilities.

This system serves Vietnamese users, so all lexical processing must handle
Vietnamese diacritics correctly. The ASCII-only regex `[a-zA-Z0-9_]+` shreds
words such as "tăng huyết áp" into useless fragments, so search/indexing must
go through these helpers instead.

Strategy: fold diacritics consistently on BOTH the index side and the query
side. This means a user typing "tang huyet ap" (no diacritics — very common in
Vietnamese input) still matches indexed content written as "tăng huyết áp".
Display fields (snippet/content) keep their original diacritics; only the
match tokens are folded.
"""

import re
import unicodedata

# Vietnamese đ/Đ do not decompose under Unicode NFD, so map them explicitly.
_DJ_MAP = str.maketrans({"đ": "d", "Đ": "D"})
_COMBINING_MARKS = re.compile(r"[̀-ͯ]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_nfc(text: str) -> str:
    """Normalize to canonical composed form (NFC).

    Vietnamese can be typed/encoded as precomposed ("ế") or as a base letter
    plus a combining mark ("e" + ◌̂ + ◌́). NFC unifies them so equal strings
    compare and tokenize identically.
    """
    return unicodedata.normalize("NFC", text)


def fold_diacritics(text: str) -> str:
    """Strip Vietnamese diacritics, returning an ASCII-folded string.

    "Tăng huyết áp đái tháo đường" -> "Tang huyet ap dai thao duong".
    """
    text = text.translate(_DJ_MAP)
    decomposed = unicodedata.normalize("NFD", text)
    stripped = _COMBINING_MARKS.sub("", decomposed)
    return unicodedata.normalize("NFC", stripped)


def tokenize(text: str, stopwords: frozenset[str] | set[str] = frozenset(), min_len: int = 3) -> list[str]:
    """Tokenize text for lexical/BM25 matching, diacritic-insensitive.

    Tokens are diacritic-folded and lowercased so Vietnamese content and
    queries match regardless of whether diacritics were typed.
    """
    folded = fold_diacritics(text).lower()
    return [
        token
        for token in _TOKEN_RE.findall(folded)
        if len(token) >= min_len and token not in stopwords
    ]
