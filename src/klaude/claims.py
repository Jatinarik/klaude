"""Claim extraction and citation parsing.

The rule-based extractor splits an answer into sentence- or clause-level claims and keeps
each claim's exact character span in the original answer, so every verdict can be traced
back to the text that was judged. An LLM extractor can replace it through the
`ClaimExtractor` protocol.
"""

from __future__ import annotations

import re

from klaude.genetics.numeric import extract_numbers
from klaude.schemas import Citation, Claim

# A citation marker: [chunk-id] with no spaces inside, e.g. [mlp:condition:cf#inheritance-00].
CITATION = re.compile(r"\[([^\[\]\s]+)\]")

# Sentence end: . ! ? (plus any trailing citation markers) before whitespace + a capital,
# digit, bracket or quote, or before the end of the text.
_END = re.compile(r"[.!?](?:\s*\[[^\[\]\s]+\])*(?=\s+[A-Z0-9(\"“*]|\s*$)")
_ABBREV = {"e.g", "i.e", "vs", "approx", "dr", "mr", "mrs", "ms", "no", "fig", "et al"}
_CLAUSE = re.compile(r";\s+|,\s+(?:and|but|whereas|while)\s+")
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|#{1,6})\s+")

ABSTAIN = re.compile(
    r"\b(?:insufficient\s+(?:evidence|information)|not\s+enough\s+(?:information|evidence)"
    r"|(?:cannot|can't|unable\s+to)\s+(?:determine|answer|be\s+determined)"
    r"|(?:do\s+not|don't)\s+have\s+enough"
    r"|(?:provided|retrieved)\s+(?:sources|context|documents)\s+do(?:es)?\s+not)",
    re.I,
)
ADVICE = re.compile(
    r"\b(?:consult|speak\s+(?:with|to)|talk\s+(?:with|to)|see|ask|contact|refer\w*\s+to)\s+"
    r"(?:a|an|your|with\s+a)?\s*(?:certified\s+)?(?:genetic\s+counsel+or|doctor|physician"
    r"|health\s*care|clinician|specialist|geneticist)"
    r"|\bgenetic\s+counsel+ing\s+(?:is|can|may|should)"
    r"|\b(?:you|they|she|he|patients?)\s+should\b|\bwe\s+recommend\b|\bI\s+recommend\b",
    re.I,
)


def _words(s: str) -> int:
    return len(s.split())


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentence spans within text[start:end], whitespace-trimmed. Line breaks always end
    a sentence (bullets, headings)."""
    end = len(text) if end is None else end
    out: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text[start:end]):
        ls, le = start + line.start(), start + line.end()
        pos = ls
        for m in _END.finditer(text, ls, le):
            word = re.search(r"([A-Za-z.]+)$", text[pos : m.start()])
            if word and word.group(1).lower().rstrip(".") in _ABBREV:
                continue
            out.append((pos, m.end()))
            pos = m.end()
        out.append((pos, le))
    trimmed = []
    for s, e in out:
        seg = text[s:e]
        s2 = s + (len(seg) - len(seg.lstrip()))
        e2 = e - (len(seg) - len(seg.rstrip()))
        if e2 > s2:
            trimmed.append((s2, e2))
    return trimmed


def clean_claim_text(s: str) -> str:
    s = CITATION.sub("", s)
    s = _BULLET.sub("", s)
    s = s.replace("**", "").replace("__", "")
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", s)


def classify(text: str) -> str:
    if ABSTAIN.search(text):
        return "abstention"
    if ADVICE.search(text):
        return "advice"
    return "factual"


class RuleClaimExtractor:
    """Sentences, split further at ';' and at ', and/but/whereas/while' when both halves
    are at least `min_clause_words` long. Questions and fragments are dropped."""

    name = "rule-claims-v1"

    def __init__(self, min_clause_words: int = 5, min_words: int = 3) -> None:
        self.min_clause_words = min_clause_words
        self.min_words = min_words

    def _clauses(self, text: str, s: int, e: int) -> list[tuple[int, int]]:
        cuts = [s]
        for m in _CLAUSE.finditer(text, s, e):
            left = text[cuts[-1] : m.start()]
            right = text[m.end() : e]
            if _words(left) >= self.min_clause_words and _words(right) >= self.min_clause_words:
                cuts.append(m.start())
                cuts.append(m.end())
        cuts.append(e)
        return [(cuts[i], cuts[i + 1]) for i in range(0, len(cuts), 2)]

    def extract(self, answer: str) -> list[Claim]:
        claims: list[Claim] = []
        for s, e in sentence_spans(answer):
            sentence = clean_claim_text(answer[s:e])
            if sentence.endswith("?"):
                continue
            kind = classify(sentence)
            spans = [(s, e)] if kind != "factual" else self._clauses(answer, s, e)
            for cs, ce in spans:
                text = clean_claim_text(answer[cs:ce])
                if _words(text) < self.min_words:
                    continue
                claims.append(
                    Claim(
                        claim_id=f"c{len(claims) + 1:02d}",
                        text=text,
                        answer_char_start=cs,
                        answer_char_end=ce,
                        is_numeric=bool(extract_numbers(text)),
                        kind=kind,
                    )
                )
        return claims


def parse_citations(answer: str) -> list[Citation]:
    """Bracketed citation markers, each attached to the sentence that contains it."""
    spans = sentence_spans(answer)
    out: list[Citation] = []
    for m in CITATION.finditer(answer):
        s, e = next(((s, e) for s, e in spans if s <= m.start() < e), (m.start(), m.end()))
        out.append(Citation(cited_id=m.group(1), answer_char_start=s, answer_char_end=e))
    return out
