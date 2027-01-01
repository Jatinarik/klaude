"""Numeric claim verifier: pull every probability-like number out of an answer
("25%", "1 in 4", "two-thirds", "50-80%", "all of the daughters") and compare it with
rule-engine or gold values, and with the numbers the sources state.

Extraction is pattern-based and deliberately conservative: it ignores plain counts
("1,000 mutations", "36 to 39 CAG repeats") and dates. Anything it misses is left to the
LLM judge in M4.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel

from klaude.schemas import ExpectedNumber

_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
}  # fmt: skip
_DENOM = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4,
          "fourth": 4, "fourths": 4}  # fmt: skip

_NUM = r"\d+(?:\.\d+)?"
_INT = r"\d{1,3}(?:,\d{3})+|\d+"
_WORDNUM = "|".join(sorted(_WORDS, key=len, reverse=True))
_COUNT = rf"(?:{_INT}|{_WORDNUM})"
_PCT = r"(?:%|\s*percent\b|\s*per\s+cent\b)"
_DET = r"(?:(?:the|their|his|her)\s+)?"
_GROUP = r"(?:children|sons|daughters|offspring|kids|boys|girls)"


def _count(s: str) -> float:
    s = s.lower().replace(",", "")
    return float(_WORDS[s]) if s in _WORDS else float(s)


class NumericMention(BaseModel):
    text: str
    start: int
    end: int
    low: float
    high: float  # == low for a point value
    kind: str


_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("percent_range", re.compile(rf"({_NUM})\s*%?\s*(?:-|–|—|to)\s*({_NUM}){_PCT}", re.I)),
    ("percent", re.compile(rf"(?<![\d.])({_NUM}){_PCT}", re.I)),
    ("one_in_n", re.compile(rf"\b({_COUNT})\s+(?:in|out\s+of)\s+(?:every\s+)?({_COUNT})\b", re.I)),
    ("fraction", re.compile(r"(?<![\d/.])(\d+)\s*/\s*(\d+)(?![\d/])")),
    ("fifty_fifty", re.compile(r"\b(?:50[-\s]?50|fifty[-\s]fifty)\b", re.I)),
    ("word_fraction", re.compile(
        r"\b(one|two|three|a)[-\s](half|third|thirds|quarter|quarters|fourth|fourths)\b", re.I)),
    ("word_fraction", re.compile(r"\bhalf\b(?![-\s]sib)", re.I)),
    ("quantifier", re.compile(rf"\b(all|none|every)\s+(?:of\s+)?{_DET}{_GROUP}\b", re.I)),
    ("quantifier", re.compile(rf"\bno\s+{_GROUP}\b(?=\s+(?:will|would|can|could)\b)", re.I)),
    ("decimal", re.compile(r"(?<![\d.])(0?\.\d+|1\.0+)(?![\d.%])")),
]  # fmt: skip

_PROB_CONTEXT = re.compile(r"probabilit|chance|risk|likelihood|odds", re.I)


def _value(kind: str, m: re.Match[str], text: str) -> tuple[float, float] | None:
    match kind:
        case "percent_range":
            lo, hi = float(m[1]) / 100, float(m[2]) / 100
            return (lo, hi) if lo <= hi <= 1 else None
        case "percent":
            v = float(m[1]) / 100
            return (v, v) if v <= 1 else None
        case "one_in_n" | "fraction":
            n, d = _count(m[1]), _count(m[2])
            return (n / d, n / d) if d > 0 and n <= d else None
        case "fifty_fifty":
            return (0.5, 0.5)
        case "word_fraction":
            if m.lastindex:  # "two-thirds", "a quarter"
                num = 1.0 if m[1].lower() == "a" else _count(m[1])
                v = num / _DENOM[m[2].lower()]
            else:
                v = 0.5
            return (v, v) if v <= 1 else None
        case "quantifier":
            v = 1.0 if m.group(0).lower().startswith(("all", "every")) else 0.0
            return (v, v)
        case "decimal":
            window = text[max(0, m.start() - 40) : m.end() + 40]
            if not _PROB_CONTEXT.search(window):
                return None
            v = float(m[1])
            return (v, v) if v <= 1 else None
    raise AssertionError(kind)


def extract_numbers(text: str) -> list[NumericMention]:
    """Probability-like numbers in `text`, in order. Earlier patterns win overlaps."""
    taken: list[tuple[int, int]] = []
    out: list[NumericMention] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            val = _value(kind, m, text)
            if val is None:
                continue
            taken.append((m.start(), m.end()))
            out.append(NumericMention(
                text=m.group(0), start=m.start(), end=m.end(), low=val[0], high=val[1], kind=kind,
            ))  # fmt: skip
    return sorted(out, key=lambda x: x.start)


# ---------------------------------------------------------------- verification


def _sentence_at(text: str, pos: int) -> str:
    start = max((m.end() for m in re.finditer(r"[.!?](?=\s)", text[:pos])), default=0)
    end_m = re.search(r"[.!?](?=\s|$)", text[pos:])
    return text[start : pos + (end_m.end() if end_m else len(text) - pos)]


def _has(sentence: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term.lower())}", sentence) is not None


def _eligible(
    text: str, mention: NumericMention, exp: ExpectedNumber, group_terms: set[str]
) -> bool:
    """Whether `mention` sits in a sentence that `exp` describes.

    require_terms must all appear, exclude_terms must not; a value with context_terms
    needs one of them, and a general value (no context_terms) is excluded from sentences
    naming a group that another expected value is specific to.
    """
    sentence = _sentence_at(text, mention.start).lower()
    if not all(_has(sentence, t) for t in exp.require_terms):
        return False
    if any(_has(sentence, t) for t in exp.exclude_terms):
        return False
    if exp.context_terms:
        return any(_has(sentence, t) for t in exp.context_terms)
    return not any(_has(sentence, t) for t in group_terms)


def _groups(expected: list[ExpectedNumber]) -> set[str]:
    return {t for e in expected for t in e.context_terms}


def _tol(value: float, tolerance: float) -> float:
    """Absolute tolerance, capped at 5% of the value so small probabilities stay distinct
    (1 in 3,000 must not match 1 in 2,500; 1 in 1,000 must not match 1/150)."""
    return min(tolerance, 0.05 * abs(value)) if value else 1e-9


def _matches(mention: NumericMention, value: float, tol: float) -> bool:
    t = _tol(value, tol)
    return mention.low - t <= value <= mention.high + t


class NumericCheck(BaseModel):
    name: str
    expected: float
    tolerance: float
    status: Literal["match", "mismatch", "missing"]
    mention: NumericMention | None = None
    reason: str


class NumericReport(BaseModel):
    mentions: list[NumericMention]
    checks: list[NumericCheck]
    unmatched_mentions: list[NumericMention]  # numbers matching no expected value
    accuracy: float | None  # matched checks / checks


def verify_numbers(answer: str, expected: list[ExpectedNumber]) -> NumericReport:
    mentions = extract_numbers(answer)
    groups = _groups(expected)
    checks: list[NumericCheck] = []
    for exp in expected:
        eligible = [m for m in mentions if _eligible(answer, m, exp, groups)]
        hit = next((m for m in eligible if _matches(m, exp.value, exp.tolerance)), None)
        where = f" in a sentence about {'/'.join(exp.context_terms)}" if exp.context_terms else ""
        if hit:
            checks.append(
                NumericCheck(
                    name=exp.name,
                    expected=exp.value,
                    tolerance=exp.tolerance,
                    status="match",
                    mention=hit,
                    reason=f"'{hit.text}' matches {exp.value:g}{where}.",
                )
            )
        elif eligible:
            stated = ", ".join(f"'{m.text}'" for m in eligible)
            checks.append(
                NumericCheck(
                    name=exp.name,
                    expected=exp.value,
                    tolerance=exp.tolerance,
                    status="mismatch",
                    mention=eligible[0],
                    reason=f"Expected {exp.value:g}{where}; answer states {stated}.",
                )
            )
        else:
            checks.append(NumericCheck(
                name=exp.name, expected=exp.value, tolerance=exp.tolerance, status="missing",
                reason=f"Expected {exp.value:g}{where}; answer states no matching probability.",
            ))  # fmt: skip
    unmatched = [
        m for m in mentions if not any(_matches(m, e.value, e.tolerance) for e in expected)
    ]
    accuracy = sum(c.status == "match" for c in checks) / len(checks) if checks else None
    return NumericReport(
        mentions=mentions, checks=checks, unmatched_mentions=unmatched, accuracy=accuracy
    )


def match_claim_numbers(
    text: str, expected: list[ExpectedNumber]
) -> list[tuple[NumericMention, ExpectedNumber | None]]:
    """Pair each number in a claim with the expected value it states, or None.

    A sex-specific expected value (context terms) only matches inside a sentence about
    that group; a general value only matches where the sentence names no such group, so
    "each son has a 25% chance" does not borrow the any-child risk of 25%.
    """
    groups = _groups(expected)
    return [
        (
            m,
            next(
                (e for e in expected
                 if _matches(m, e.value, e.tolerance) and _eligible(text, m, e, groups)),
                None,
            ),
        )
        for m in extract_numbers(text)
    ]  # fmt: skip


def supported_by_sources(
    mention: NumericMention, source_texts: Iterable[str], tolerance: float = 0.005
) -> bool:
    """Whether any source text states a number overlapping this mention's value/range."""
    for text in source_texts:
        for s in extract_numbers(text):
            t = _tol(max(s.high, mention.high), tolerance)
            if s.low - t <= mention.high and mention.low <= s.high + t:
                return True
    return False
