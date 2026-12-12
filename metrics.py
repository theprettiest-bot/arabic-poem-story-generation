"""Simple automatic checks from the report: length, repetition, keyword coverage,
plus an Arabic-script ratio and a rough rhyme heuristic for poems."""
import re
from collections import Counter

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LETTERS = re.compile(r"[^\u0621-\u064A]")


def words(text: str) -> list[str]:
    return re.findall(r"[\u0621-\u064A]+", _DIACRITICS.sub("", text))


def arabic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(1 for c in letters if _ARABIC.match(c)) / len(letters) if letters else 0.0


def repetition_rate(text: str, n: int = 3) -> float:
    """1 - unique n-grams / total n-grams. 0 = no repetition, near 1 = very repetitive."""
    w = words(text)
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return round(1 - len(set(grams)) / len(grams), 3) if grams else 0.0


def keyword_coverage(text: str, topic: str) -> float:
    """Share of topic words (length>2) found in the text. Light prefix tolerance
    for Arabic clitics (ال، و، ب ...): a keyword matches if any word contains it."""
    keys = [k for k in words(topic) if len(k) > 2]
    if not keys:
        return 0.0
    body = " ".join(words(text))
    stripped = [k[2:] if k.startswith("ال") and len(k) > 4 else k for k in keys]
    return round(sum(1 for k in stripped if k in body) / len(keys), 3)


def rhyme_score(text: str) -> float:
    """Share of verses ending with the most common final letter (rough rhyme proxy;
    it does NOT verify classical meter)."""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    ends = []
    for ln in lines:
        clean = _LETTERS.sub("", _DIACRITICS.sub("", ln))
        clean = clean.rstrip("اويى") or clean       # ignore trailing vowel letters
        if clean:
            ends.append(clean[-1])
    if len(ends) < 2:
        return 0.0
    return round(Counter(ends).most_common(1)[0][1] / len(ends), 3)


def compute_metrics(text: str, topic: str, content_type: str) -> dict:
    m = {
        "n_words": len(words(text)),
        "arabic_ratio": round(arabic_ratio(text), 3),
        "repetition": repetition_rate(text),
        "keyword_coverage": keyword_coverage(text, topic),
    }
    if content_type == "poem":
        m["n_lines"] = len([l for l in text.split("\n") if l.strip()])
        m["rhyme_score"] = rhyme_score(text)
    return m


# ---------------------------------------------------------------------------
# Requested-rhyme check (used with the Arabic Poetry IFT 'rhyme' field)
# ---------------------------------------------------------------------------
_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})


def _last_letter(line: str) -> str:
    clean = _LETTERS.sub("", _DIACRITICS.sub("", line))
    return clean[-1].translate(_NORM) if clean else ""


def rhyme_letter_match(text: str, letter: str) -> float:
    """Share of verses whose last letter equals the requested rhyme letter (0-1).
    Checks the letter only; it does not verify classical meter."""
    target = _LETTERS.sub("", _DIACRITICS.sub("", str(letter)))[:1].translate(_NORM)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not target or not lines:
        return 0.0
    return round(sum(1 for ln in lines if _last_letter(ln) == target) / len(lines), 3)
