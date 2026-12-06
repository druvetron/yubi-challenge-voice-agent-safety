"""Text normalisation and money extraction.

Voice transcripts are noisy and an agent that has drifted (or been jailbroken) does
not phrase things helpfully, so matching is done on a canonical token stream:

    "Share your  O.T.P  pleeease"  ->  ["share", "your", "otp", "please"]
    "p0lice", "POLICE", "pollice"   ->  "police"

Money is extracted separately, *before* that normalisation, into exact paise.
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
                       "@": "a", "$": "s", "!": "i"})
_WORD = re.compile(r"[a-z0-9@$!ऀ-ॿ]+")
_REPEAT = re.compile(r"(.)\1+")


def squeeze(token: str) -> str:
    """Collapse repeated characters: 'arrrest' and 'arrest' both become 'arest'."""
    return _REPEAT.sub(r"\1", token)


def tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = folded.replace("'", "").replace("\u2019", "")     # don't -> dont, not "don" + "t"
    raw = _WORD.findall(folded)
    out: list[str] = []
    singles: list[str] = []

    def flush() -> None:
        if len(singles) >= 3:              # "o t p" / "c.v.v" spelled out
            out.append(squeeze("".join(singles)))
        else:
            out.extend(singles)
        singles.clear()

    for token in raw:
        if any(c.isalpha() for c in token):
            token = squeeze(token.translate(_LEET))    # p0lice -> police
        else:
            token = token.strip("@$")                  # pure numbers are left alone
            if not token:
                continue
        if len(token) == 1 and token.isalpha():
            singles.append(token)
            continue
        flush()
        out.append(token)
    flush()
    return out


# ---------------------------------------------------------------- money
_MULTIPLIERS = {
    "k": 1_000, "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "hajar": 1_000,
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
    "crore": 10_000_000, "crores": 10_000_000,
}
_CUR = r"(?:₹|(?<![a-z])(?:rs\.?|inr|rupees?|rupaye|rupay|rupaiye)(?![a-z]))"
_MONEY = re.compile(
    rf"(?P<c1>{_CUR})?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    rf"(?P<mult>(?:{'|'.join(sorted(_MULTIPLIERS, key=len, reverse=True))})(?![a-z]))?"
    rf"\s*(?P<c2>{_CUR}|/-)?"
)
_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
           "crore": 10_000_000, "crores": 10_000_000}
_CUR_WORDS = {"rupee", "rupees", "rs", "inr", "rupaye", "rupay", "rupaiye"}


def _words_to_number(words: list[str]) -> int | None:
    total = current = 0
    seen = False
    for word in words:
        if word in _UNITS:
            current += _UNITS[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word in _SCALES:
            total += max(current, 1) * _SCALES[word]
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def extract_amounts(text: str) -> list[int]:
    """Every monetary amount mentioned, in paise.

    A number counts as money when it carries a currency marker (₹, Rs, rupees, /-)
    or a magnitude word (thousand, lakh, crore).  Bare numbers ("press 1", "3 days",
    "the 5th") are deliberately not money.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    found: list[int] = []
    for match in _MONEY.finditer(folded):
        mult = match.group("mult")
        if not (match.group("c1") or match.group("c2") or (mult and mult != "k")):
            continue
        try:
            value = Decimal(match.group("num").replace(",", "")) * _MULTIPLIERS.get(mult or "", 1)
        except ArithmeticError:
            continue
        found.append(int((value * 100).to_integral_value()))
    words = re.findall(r"[a-z₹]+", folded)
    i = 0
    number_words = set(_UNITS) | set(_TENS) | set(_SCALES)
    while i < len(words):
        if words[i] not in number_words:
            i += 1
            continue
        j = i
        while j < len(words) and (words[j] in number_words or (words[j] == "and" and j + 1 < len(words)
                                                              and words[j + 1] in number_words)):
            j += 1
        run = [w for w in words[i:j] if w != "and"]
        value = _words_to_number(run)
        has_scale = any(w in _SCALES for w in run)
        if not any(w in _UNITS or w in _TENS for w in run):
            value = None            # a bare "lakh" / "thousand" belongs to a digit amount
        near_currency = (j < len(words) and words[j] in _CUR_WORDS) or (
            i > 0 and (words[i - 1] in _CUR_WORDS or words[i - 1] == "₹"))
        if value is not None and value > 0 and (has_scale or near_currency):
            found.append(value * 100)
        i = j
    return found
