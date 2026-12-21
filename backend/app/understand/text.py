"""Text normalisation shared by the lexicon build and the rule parser, so a catalog phrase and a typed query
reduce to the same tokens.

    normalize("Nike ₹3,000 ke andar, 8GB/128GB!")  ->  "nike ₹ 3000 ke andar 8 gb / 128 gb"

Lower case, curly quotes made straight, thousands commas removed, a number split from a unit glued to it
("8gb" -> "8 gb", "5kg" -> "5 kg"), and punctuation other than . ' - / & + % ₹ turned into spaces. "3k", "4k",
"s23", "i5" and "5g" stay one token: the parser reads them itself.
"""

import re

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "×": "x"})
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_RUPEE = re.compile(r"(₹|\brs\.?|\binr)(?=\d)")
# a unit glued to the number before it; "k", "g" (5g networks) and resolutions stay attached
_UNIT = re.compile(r"(?<![a-z])(\d+(?:\.\d+)?)(gb|tb|mb|mah|mp|inch|inches|cm|mm|kg|kgs|gm|gms|grams?|ml|ltr|litres?|"
                   r"liters?|l|w|watts?|hz|hrs?|hours?|pcs|pc|pack|yrs?|years?|mins?|mtr|meters?|metres?|m|x|ft|"
                   r"lakhs?|lacs?|th|st|nd|rd)(?![a-z])")
_DASH_RANGE = re.compile(r"(?<=\d)\s*-\s*(?=\d)")
_INCH_MARK = re.compile(r"(?<=\d)\s*(\"|'')")
_PUNCT = re.compile(r"[^\w\s.'\-/&+%₹]")
_LONE_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")
_SLASH = re.compile(r"\s*/\s*")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    s = (text or "").translate(_QUOTES).lower()
    s = _THOUSANDS.sub("", s)
    s = _INCH_MARK.sub(" inch ", s)
    s = _RUPEE.sub(r"\1 ", s)
    s = s.replace("₹", " ₹ ")
    s = _DASH_RANGE.sub(" - ", s)
    s = _PUNCT.sub(" ", s)
    s = _LONE_DOT.sub(" ", s)
    s = _SLASH.sub(" / ", s)
    s = _UNIT.sub(r"\1 \2", s)
    s = re.sub(r"(?<=\s)'|'(?=\s)|^'|'$", " ", s)   # quotes used as quotes, not as in "levi's"
    return _SPACES.sub(" ", s).strip()


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def key(text: str) -> str:
    """Lexicon key of a phrase: its normalised tokens joined by single spaces."""
    return " ".join(tokens(text))
