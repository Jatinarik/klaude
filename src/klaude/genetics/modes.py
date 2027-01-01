"""Find inheritance-mode statements in text ("autosomal recessive", "X-linked")."""

from __future__ import annotations

import re
from dataclasses import dataclass

from klaude.taxonomy import InheritanceMode as M

_X = frozenset({M.X_LINKED_DOMINANT, M.X_LINKED_RECESSIVE})

_PATTERNS: list[tuple[re.Pattern[str], frozenset[M]]] = [
    (re.compile(r"\bautosomal[-\s]+dominant", re.I), frozenset({M.AUTOSOMAL_DOMINANT})),
    (re.compile(r"\bautosomal[-\s]+recessive", re.I), frozenset({M.AUTOSOMAL_RECESSIVE})),
    (re.compile(r"\bx[-\s]+linked[-\s]+dominant", re.I), frozenset({M.X_LINKED_DOMINANT})),
    (re.compile(r"\bx[-\s]+linked[-\s]+recessive", re.I), frozenset({M.X_LINKED_RECESSIVE})),
    (re.compile(r"\bx[-\s]+linked\b(?![-\s]+(?:dominant|recessive))", re.I), _X),
    (re.compile(r"\by[-\s]+linked\b", re.I), frozenset({M.Y_LINKED})),
    (
        # Not bare "mitochondrial": that also names conditions (MELAS).
        re.compile(
            r"\bmitochondrial\s+(?:inheritance|pattern)|\bmaternal(?:ly)?\s+inherit\w*"
            r"|\binherited\s+(?:only\s+)?from\s+the\s+mother",
            re.I,
        ),
        frozenset({M.MITOCHONDRIAL}),
    ),
]

# Phrases that mean a mode is being contrasted or denied, not asserted.
_HEDGE = re.compile(r"\b(?:not|unlike|rather\s+than|instead\s+of|isn't|aren't|neither|nor)\b", re.I)


@dataclass(frozen=True)
class ModeMention:
    modes: frozenset[M]  # one mode, or both X-linked modes for a bare "X-linked"
    start: int
    end: int


def find_modes(text: str) -> list[ModeMention]:
    out: list[ModeMention] = []
    for pattern, modes in _PATTERNS:
        for m in pattern.finditer(text):
            if not any(m.start() < o.end and o.start < m.end() for o in out):
                out.append(ModeMention(modes, m.start(), m.end()))
    return sorted(out, key=lambda x: x.start)


def asserted_mode(text: str) -> frozenset[M] | None:
    """The single mode a sentence asserts, or None if it names none, several, or hedges."""
    mentions = find_modes(text)
    if len({mm.modes for mm in mentions}) != 1 or _HEDGE.search(text):
        return None
    return mentions[0].modes
