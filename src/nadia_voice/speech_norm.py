"""Pure-Python English text normalization for lexicon-based ONNX TTS (Kokoro & Piper)."""

from __future__ import annotations

import re

_ONES = (
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)
_ORD_SPECIAL = {
    1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth",
    12: "twelfth",
}
_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CITATION_RE = re.compile(r"\s*\[\d+\]")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", flags=re.M)
_MD_BULLET_RE = re.compile(r"^\s*[-*•]\s+", flags=re.M)
_MD_STYLE_RE = re.compile(r"[*_`~]+")

_ACRONYMS: dict[str, str] = {
    "MCU": "M C U",
    "AI": "A I",
    "API": "A P I",
    "OCR": "O C R",
    "CPU": "C P U",
    "GPU": "G P U",
    "NPU": "N P U",
    "LLM": "L L M",
    "LLMs": "L L Ms",
    "PDF": "P D F",
    "URL": "U R L",
    "US": "U S",
    "UK": "U K",
    "TV": "T V",
    "AM": "A M",
    "PM": "P M",
    "RAM": "ram",
    "SSD": "S S D",
    "HTTP": "H T T P",
    "JSON": "jay son",
}


def number_to_words(n: int) -> str:
    """Convert an integer (including negatives up to billions) into spoken English words."""
    if n == 0:
        return "zero"
    if n < 0:
        return f"minus {number_to_words(-n)}"
    parts: list[str] = []
    for scale_val, scale_name in (
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ):
        if n >= scale_val:
            chunk, n = divmod(n, scale_val)
            parts.append(f"{_under_1000(chunk)} {scale_name}")
    if n > 0:
        parts.append(_under_1000(n))
    return " ".join(parts)


def _under_1000(n: int) -> str:
    parts: list[str] = []
    if n >= 100:
        hundreds, n = divmod(n, 100)
        parts.append(f"{_ONES[hundreds]} hundred")
    if n >= 20:
        tens, rem = divmod(n, 10)
        parts.append(_TENS[tens])
        if rem:
            parts.append(_ONES[rem])
    elif n > 0:
        parts.append(_ONES[n])
    return " ".join(parts)


def ordinal_to_words(n: int) -> str:
    """Convert a positive integer into its spoken ordinal form (e.g. 27 -> 'twenty seventh')."""
    if n < 0:
        return f"minus {ordinal_to_words(-n)}"
    if n in _ORD_SPECIAL:
        return _ORD_SPECIAL[n]
    words = number_to_words(n).split()
    last = words[-1]
    if last in {"one", "two", "three", "five", "eight", "nine", "twelve"}:
        special_map = {
            "one": "first",
            "two": "second",
            "three": "third",
            "five": "fifth",
            "eight": "eighth",
            "nine": "ninth",
            "twelve": "twelfth",
        }
        words[-1] = special_map[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def year_to_words(year: int) -> str:
    """Pronounce 4-digit years naturally (e.g. 1996 -> 'nineteen ninety six')."""
    if year == 2000:
        return "two thousand"
    if 2001 <= year <= 2009:
        return f"two thousand {_ONES[year - 2000]}"
    if 1900 <= year <= 2099:
        hi, lo = divmod(year, 100)
        if lo == 0:
            return f"{number_to_words(hi)} hundred"
        if lo < 10:
            return f"{number_to_words(hi)} oh {_ONES[lo]}"
        return f"{number_to_words(hi)} {number_to_words(lo)}"
    return number_to_words(year)


def decimal_to_words(num_str: str) -> str:
    """Convert a signed integer or decimal string into spoken English words."""
    raw = num_str.replace(",", "").strip()
    neg = raw.startswith("-")
    if neg:
        raw = raw[1:]
    prefix = "minus " if neg else ""
    if "." in raw:
        whole_s, frac_s = raw.split(".", 1)
        whole = number_to_words(int(whole_s or "0"))
        frac = " ".join(_DIGIT_WORDS[int(ch)] for ch in frac_s if ch.isdigit())
        if frac:
            return f"{prefix}{whole} point {frac}"
        return f"{prefix}{whole}"
    if raw.isdigit():
        return f"{prefix}{number_to_words(int(raw))}"
    return num_str


def _expand_time(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    mer = (match.group(3) or "").strip().upper()
    if not mer:
        if hour == 0:
            disp_h, mer = 12, "AM"
        elif hour == 12:
            disp_h, mer = 12, "PM"
        elif hour > 12:
            disp_h, mer = hour - 12, "PM"
        else:
            disp_h, mer = hour, ""
    else:
        disp_h = 12 if hour == 0 else (hour - 12 if hour > 12 else hour)

    h_word = number_to_words(disp_h)
    if minute == 0:
        m_word = "o'clock" if not mer else ""
    elif minute < 10:
        m_word = f"oh {_ONES[minute]}"
    else:
        m_word = number_to_words(minute)
    mer_word = "A M" if mer == "AM" else ("P M" if mer == "PM" else "")
    return " ".join(p for p in (h_word, m_word, mer_word) if p)


def _expand_currency(match: re.Match[str], singular: str, plural: str) -> str:
    raw = match.group(1).replace(",", "")
    if "." in raw:
        dollars_s, cents_s = raw.split(".", 1)
        dollars = int(dollars_s or "0")
        cents = int((cents_s + "0")[:2])
        d_word = f"{number_to_words(dollars)} {singular if dollars == 1 else plural}"
        if cents > 0:
            c_unit = "cent" if cents == 1 else "cents"
            return f"{d_word} and {number_to_words(cents)} {c_unit}"
        return d_word
    amount = int(raw)
    return f"{number_to_words(amount)} {singular if amount == 1 else plural}"


def normalize_text_for_speech(text: str) -> str:
    """Clean markdown and expand numbers, times, temperatures, units & acronyms for TTS."""
    s = text.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", ", ").replace("\u2013", ", ")
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _CITATION_RE.sub("", s)
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    s = _MD_STYLE_RE.sub("", s)
    s = re.sub(r"\bN\.A\.D\.I\.A\.?", "Nadia", s, flags=re.I)

    # Units that contain slashes before replacing remaining slashes
    s = re.sub(
        r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*°\s*C\b",
        lambda m: f"{decimal_to_words(m.group(1))} degrees Celsius",
        s,
        flags=re.I,
    )
    s = re.sub(
        r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*°\s*F\b",
        lambda m: f"{decimal_to_words(m.group(1))} degrees Fahrenheit",
        s,
        flags=re.I,
    )
    s = re.sub(
        r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*°",
        lambda m: f"{decimal_to_words(m.group(1))} degrees",
        s,
    )
    s = re.sub(r"\bkm/h\b", "kilometers per hour", s, flags=re.I)
    s = re.sub(r"\bmph\b", "miles per hour", s, flags=re.I)
    for unit_pat, unit_word in (
        (r"GiB", "gigabytes"),
        (r"GB", "gigabytes"),
        (r"MB", "megabytes"),
        (r"KB", "kilobytes"),
        (r"ms", "milliseconds"),
        (r"kHz", "kilohertz"),
        (r"Hz", "hertz"),
    ):
        s = re.sub(
            rf"\b(\d+(?:\.\d+)?)\s*{unit_pat}\b",
            lambda m, u=unit_word: f"{decimal_to_words(m.group(1))} {u}",
            s,
        )
    s = re.sub(r"Disney\+", "Disney Plus", s, flags=re.I)
    s = re.sub(r"\b([A-Za-z])&([A-Za-z])\b", r"\1 and \2", s)
    s = re.sub(r"\s*&\s*", " and ", s)
    s = re.sub(r"([A-Za-z])/([A-Za-z])", r"\1, \2", s)

    # Time (e.g. 12:44 AM, 00:44, 14:30)
    s = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*(AM|PM|am|pm))?\b", _expand_time, s)

    # Currency & percentages
    s = re.sub(
        r"\$(\d[\d,]*(?:\.\d{1,2})?)",
        lambda m: _expand_currency(m, "dollar", "dollars"),
        s,
    )
    s = re.sub(
        r"€(\d[\d,]*(?:\.\d{1,2})?)",
        lambda m: _expand_currency(m, "euro", "euros"),
        s,
    )
    s = re.sub(
        r"£(\d[\d,]*(?:\.\d{1,2})?)",
        lambda m: _expand_currency(m, "pound", "pounds"),
        s,
    )
    s = re.sub(
        r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*%",
        lambda m: f"{decimal_to_words(m.group(1))} percent",
        s,
    )

    # Ordinals (1st, 2nd, 3rd, 27th)
    s = re.sub(
        r"\b(\d+)(?:st|nd|rd|th)\b",
        lambda m: ordinal_to_words(int(m.group(1))),
        s,
        flags=re.I,
    )

    # Hyphenated words like "privacy-first" -> "privacy first"
    s = re.sub(r"([A-Za-z])-([A-Za-z])", r"\1 \2", s)

    # Common years (not part of decimals/version strings like 3.1996)
    s = re.sub(
        r"(?<![.\d])(19\d{2}|20\d{2})(?!\.\d)(?!\d)",
        lambda m: year_to_words(int(m.group(1))),
        s,
    )

    # Remaining signed decimals, comma integers, and standalone integers
    s = re.sub(
        r"(?<![A-Za-z])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z])",
        lambda m: decimal_to_words(m.group(1)),
        s,
    )

    # Acronyms
    for acr, spoken in _ACRONYMS.items():
        s = re.sub(rf"\b{re.escape(acr)}\b", spoken, s)

    # Replace parentheses with gentle pauses so lexicon tokenizers never skip "(word" or "word)"
    s = s.replace("(", ", ").replace(")", ", ")
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r",\s*\.", ".", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
