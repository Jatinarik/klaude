"""Judges align one claim against candidate evidence chunks.

* LexicalJudge: deterministic word overlap with negation, inheritance-mode and number
  checks. Needs no model, so CI and offline runs use it. Weak on paraphrase.
* NLIJudge: a local NLI cross-encoder (install `klaude[nli]`).
* LLMJudge: any `Completion`, with a versioned prompt and JSON-schema output.

Each returns a ClaimAlignment carrying a JudgeRecord, so every verdict says who made it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from klaude.claims import sentence_spans
from klaude.genetics.modes import find_modes
from klaude.genetics.numeric import extract_numbers, supported_by_sources
from klaude.llm import Completion, CompletionRefused
from klaude.retrieval import tokenize
from klaude.schemas import Chunk, Claim, ClaimAlignment, JudgeRecord
from klaude.taxonomy import Verdict

_NEGATION = re.compile(r"\b(?:not|no|never|cannot|neither|nor|without|none)\b|n't\b", re.I)


def _negated(text: str) -> bool:
    return bool(_NEGATION.search(text))


_CLAUSE_BREAK = re.compile(
    r"[;,]\s+(?:but|and|while|whereas|although|though|so)\s+|;\s+|\s+but\s+", re.I
)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _best_clause(sentence: str, ctoks: set[str]) -> str:
    """The clause of `sentence` that shares the most words with the claim, so negation
    and modes are compared against the part the claim actually restates."""
    clauses = [c for c in _CLAUSE_BREAK.split(sentence) if c.strip()]
    return max(clauses, key=lambda c: (len(ctoks & set(tokenize(c))), -len(c)))


class LexicalJudge:
    name = "lexical-v2"
    prompt_version = None

    def __init__(
        self,
        titles: dict[str, str] | None = None,
        support_threshold: float = 0.75,
        contradiction_overlap: float = 0.6,
    ) -> None:
        """`titles` (source_id -> title) lets "It is autosomal recessive" in a cystic
        fibrosis chunk count as being about cystic fibrosis."""
        self.titles = titles or {}
        self.support_threshold = support_threshold
        self.contradiction_overlap = contradiction_overlap

    def _record(self, reason: str) -> JudgeRecord:
        return JudgeRecord(judge_name=self.name, raw_output=reason)

    def align(self, claim: Claim, evidence: list[Chunk]) -> ClaimAlignment:
        ctoks = set(tokenize(claim.text))
        if not ctoks or not evidence:
            reason = "No evidence to compare." if not evidence else "Claim has no content words."
            return ClaimAlignment(
                claim_id=claim.claim_id, verdict=Verdict.UNSUPPORTED, reason=reason,
                judges=[self._record(reason)],
            )  # fmt: skip

        best_chunk: tuple[float, Chunk] | None = None
        for chunk in evidence:
            context = set(tokenize(f"{self.titles.get(chunk.source_id, '')} {chunk.section or ''}"))
            ctx_cov = len(ctoks & (set(tokenize(chunk.text)) | context)) / len(ctoks)
            if best_chunk is None or ctx_cov > best_chunk[0]:
                best_chunk = (ctx_cov, chunk)

            # A verbatim quote of the evidence is supported, whatever the rest says.
            if _norm(claim.text) and _norm(claim.text) in _norm(chunk.text):
                reason = f"Quoted verbatim from {chunk.chunk_id}."
                return ClaimAlignment(
                    claim_id=claim.claim_id, verdict=Verdict.SUPPORTED,
                    evidence_chunk_ids=[chunk.chunk_id], reason=reason,
                    judges=[self._record(reason)],
                )  # fmt: skip

            # Clause-level contradiction: high overlap but opposite polarity or mode.
            for s, e in sentence_spans(chunk.text):
                sent = chunk.text[s:e]
                cov = len(ctoks & (set(tokenize(sent)) | context)) / len(ctoks)
                if cov < self.contradiction_overlap:
                    continue
                clause = _best_clause(sent, ctoks)
                ktoks = set(tokenize(clause))
                # Negation is only compared for near-paraphrases (overlap both ways).
                paraphrase = (
                    bool(ktoks) and len(ktoks & ctoks) / len(ktoks) >= self.contradiction_overlap
                )
                cmodes = {mm.modes for mm in find_modes(claim.text)}
                smodes = {mm.modes for mm in find_modes(clause)}
                c_all = frozenset().union(*cmodes) if cmodes else frozenset()
                s_all = frozenset().union(*smodes) if smodes else frozenset()
                why = None
                if c_all and s_all and not (c_all & s_all):
                    why = "states a different inheritance mode"
                elif paraphrase and _negated(claim.text) != _negated(clause):
                    why = "has the opposite polarity (negation)"
                if why:
                    reason = f"Claim overlaps {chunk.chunk_id} ({cov:.0%}) but {why}: '{clause}'"
                    return ClaimAlignment(
                        claim_id=claim.claim_id, verdict=Verdict.CONTRADICTED,
                        evidence_chunk_ids=[chunk.chunk_id], reason=reason,
                        judges=[self._record(reason)],
                    )  # fmt: skip

        assert best_chunk is not None
        cov, chunk = best_chunk
        numbers = extract_numbers(claim.text)
        missing = [m.text for m in numbers if not supported_by_sources(m, [chunk.text])]
        if cov >= self.support_threshold and not missing:
            verdict, reason = (
                Verdict.SUPPORTED,
                f"{cov:.0%} of claim words found in {chunk.chunk_id}.",
            )
        elif cov >= self.support_threshold:
            verdict = Verdict.UNSUPPORTED
            reason = (
                f"Words match {chunk.chunk_id} ({cov:.0%}) but numbers {missing} are not in it."
            )
        else:
            verdict = Verdict.UNSUPPORTED
            reason = (
                f"Best overlap is {cov:.0%} ({chunk.chunk_id}), below {self.support_threshold:.0%}."
            )
        return ClaimAlignment(
            claim_id=claim.claim_id, verdict=verdict,
            evidence_chunk_ids=[chunk.chunk_id] if verdict is Verdict.SUPPORTED else [],
            reason=reason, judges=[self._record(reason)],
        )  # fmt: skip


class NLIJudge:
    """Entailment with a cross-encoder NLI model. `model` must offer
    `predict(pairs, apply_softmax=True)` returning one probability row per pair."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        labels: tuple[str, ...] = ("contradiction", "entailment", "neutral"),
        threshold: float = 0.5,
        model: Any = None,
    ) -> None:
        self.name = f"nli:{model_name}"
        self.prompt_version = None
        self.model_name = model_name
        self.labels = labels
        self.threshold = threshold
        self._model = model

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder  # optional dependency

            self._model = CrossEncoder(self.model_name)
        return self._model

    def align(self, claim: Claim, evidence: list[Chunk]) -> ClaimAlignment:
        if not evidence:
            reason = "No evidence to compare."
            return ClaimAlignment(
                claim_id=claim.claim_id, verdict=Verdict.UNSUPPORTED, reason=reason,
                judges=[JudgeRecord(judge_name=self.name, raw_output=reason)],
            )  # fmt: skip
        rows = self._load().predict([(c.text, claim.text) for c in evidence], apply_softmax=True)
        ent_i, con_i = self.labels.index("entailment"), self.labels.index("contradiction")
        scores = [
            (float(r[ent_i]), float(r[con_i]), c) for r, c in zip(rows, evidence, strict=True)
        ]
        ent, _, ent_chunk = max(scores, key=lambda x: (x[0], x[2].chunk_id))
        _, con, con_chunk = max(scores, key=lambda x: (x[1], x[2].chunk_id))
        if ent >= self.threshold:
            verdict, ids = Verdict.SUPPORTED, [ent_chunk.chunk_id]
            reason = f"Entailed by {ent_chunk.chunk_id} (p={ent:.2f})."
        elif con >= self.threshold:
            verdict, ids = Verdict.CONTRADICTED, [con_chunk.chunk_id]
            reason = f"Contradicted by {con_chunk.chunk_id} (p={con:.2f})."
        else:
            verdict, ids = Verdict.UNSUPPORTED, []
            reason = f"No chunk entails it (best p={ent:.2f}, {ent_chunk.chunk_id})."
        raw = json.dumps({c.chunk_id: [round(e, 4), round(k, 4)] for e, k, c in scores})
        return ClaimAlignment(
            claim_id=claim.claim_id, verdict=verdict, evidence_chunk_ids=ids, reason=reason,
            judges=[JudgeRecord(judge_name=self.name, raw_output=raw)],
        )  # fmt: skip


ALIGN_PROMPT_VERSION = "align-v1"
ALIGN_SYSTEM = (
    "You are a strict fact-checking judge in an evaluation of a medical-genetics "
    "question-answering system. You decide whether one claim is supported by the "
    "evidence passages given to you, using only those passages, never outside knowledge."
)
ALIGN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "contradicted", "unsupported"]},
        "evidence_chunk_ids": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "evidence_chunk_ids", "reason"],
    "additionalProperties": False,
}


def align_prompt(claim: Claim, evidence: list[Chunk]) -> str:
    passages = "\n".join(f'<passage id="{c.chunk_id}">\n{c.text}\n</passage>' for c in evidence)
    return (
        f"<evidence>\n{passages}\n</evidence>\n\n<claim>{claim.text}</claim>\n\n"
        "Verdict rules:\n"
        "- supported: the passages state or directly entail every part of the claim, "
        "including any numbers, inheritance pattern and who is affected.\n"
        "- contradicted: a passage states something incompatible with the claim.\n"
        "- unsupported: neither; including claims that are plausible or true in general "
        "but not stated in these passages, and calculations the passages do not give.\n"
        "List the passage ids you relied on (empty if unsupported) and give a one-sentence "
        "reason that quotes the deciding words."
    )


class LLMJudge:
    def __init__(self, llm: Completion) -> None:
        self.llm = llm
        self.name = f"llm:{llm.name}"
        self.prompt_version = ALIGN_PROMPT_VERSION

    def align(self, claim: Claim, evidence: list[Chunk]) -> ClaimAlignment:
        raw = ""
        try:
            raw = self.llm.complete(ALIGN_SYSTEM, align_prompt(claim, evidence), ALIGN_SCHEMA)
            data = json.loads(raw)
            verdict = Verdict(data["verdict"])
            known = {c.chunk_id for c in evidence}
            ids = [i for i in data.get("evidence_chunk_ids", []) if i in known]
            reason = str(data.get("reason", "")).strip() or "(no reason given)"
            if verdict is Verdict.NOT_APPLICABLE:
                raise ValueError("judge may not return not_applicable")
        except CompletionRefused as e:
            verdict, ids, reason = Verdict.UNSUPPORTED, [], f"Judge refused: {e}"
        except (ValueError, KeyError, TypeError) as e:
            verdict, ids, reason = Verdict.UNSUPPORTED, [], f"Unparseable judge output ({e})."
        return ClaimAlignment(
            claim_id=claim.claim_id, verdict=verdict, evidence_chunk_ids=ids, reason=reason,
            judges=[JudgeRecord(
                judge_name=self.name, prompt_version=self.prompt_version, raw_output=raw,
            )],
        )  # fmt: skip
