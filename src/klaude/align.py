"""Evidence alignment: rule-engine checks first, then the configured judges.

Order of authority for a factual claim:
1. Rule engine (deterministic): risk numbers against the item's scenario/gold numbers,
   a stated inheritance mode against the gold mode or the item's pedigree.
2. The primary judge (first in the list). Other judges are recorded alongside it, and any
   disagreement sets `judges_disagree` as an uncertainty flag.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from klaude.corpus import manifest
from klaude.genetics.model import MENDELIAN_MODES, Sex, locus_for
from klaude.genetics.modes import asserted_mode, find_modes
from klaude.genetics.numeric import extract_numbers, match_claim_numbers
from klaude.genetics.pedigree import Pedigree, check_claimed_mode
from klaude.genetics.risk import compute_risk, expected_numbers
from klaude.genetics.transmission import transmission_prob
from klaude.interfaces import Judge
from klaude.schemas import Chunk, Claim, ClaimAlignment, EvalItem, ExpectedNumber, JudgeRecord
from klaude.taxonomy import InheritanceMode, Verdict

RULES_VERSION = "rules-v2"

# A number is a transmission-risk statement only in a sentence about passing the
# condition on; otherwise "1 in 2,500 newborns" (incidence) or "a woman's lifetime risk
# of ovarian cancer is 1 in 75" would be checked against the scenario's recurrence risk.
_RISK_CONTEXT = re.compile(
    r"\b(?:child|children|sons?|daughters?|offspring|pregnanc\w*|bab(?:y|ies)"
    r"|inherit\w*|pass(?:es|ed|ing)?\s+(?:on|down)|carriers?|affected)\b",
    re.I,
)


# ---------------------------------------------------------------- topic scoping
# Rules judge a claim against *this item's* condition. A sentence quoted from another
# condition's page ("BRCA1 ... autosomal dominant" in a PKU answer) or about a subtype
# ("when FH is caused by LDLRAP1 ... recessive") is left to the judges.

_GENERIC_WORDS = {
    "hereditary", "familial", "syndrome", "disease", "deficiency", "disorder", "linked",
    "chromosome", "related", "type", "mitochondrial", "autosomal", "dominant", "recessive",
}  # fmt: skip


# Names too short for the rule above, or usually written as an abbreviation.
_ALIASES = {
    "rett-syndrome": {"rett"},
    "mitochondrial-encephalomyopathy-lactic-acidosis-and-stroke-like-episodes": {"melas"},
    "leber-hereditary-optic-neuropathy": {"lhon"},
}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _condition_words() -> dict[str, frozenset[str]]:
    """Per manifest condition, the words in its name that name no other condition."""
    names = {slug: {w for w in _words(slug) if len(w) >= 5 and w not in _GENERIC_WORDS}
             for slug in manifest.CONDITIONS}  # fmt: skip
    counts: dict[str, int] = {}
    for ws in names.values():
        for w in ws:
            counts[w] = counts.get(w, 0) + 1
    out = {slug: set(w for w in ws if counts[w] == 1) for slug, ws in names.items()}
    for slug, extra in _ALIASES.items():
        out[slug] |= extra
    return {slug: frozenset(ws) for slug, ws in out.items()}


_CONDITION_WORDS = _condition_words()
_ALL_CONDITION_WORDS = frozenset().union(*_CONDITION_WORDS.values())
_KNOWN_GENES = frozenset(manifest.GENES)
_GENE_LIKE = re.compile(r"\b[A-Z][A-Z0-9]*\d[A-Z0-9]*(?:-[A-Z0-9]+)?\b")  # BRCA1, LDLRAP1, F8
_BARE_REFERENCE = re.compile(
    r"\b(?:this|the|that)\s+(?:condition|disorder|disease|syndrome)\b"
    r"|\bit\s+(?:is\s+)?(?:inherited|passed|transmitted|follows)\b"
    r"|\bit\s+(?:is|has)\s+(?:an?\s+)?(?:autosomal|x-linked|y-linked|mitochondrial)\b",
    re.I,
)
# A mode used as a category ("X-linked recessive disorders", "in X-linked recessive
# inheritance, a female...") or inside a subtype's name ("autosomal recessive
# hypercholesterolemia") says nothing about this item's condition.
_MODE_WORD = r"(?:autosomal|x[-\s]+linked|y[-\s]+linked)(?:[-\s]+(?:dominant|recessive))?"
_GENERAL_MODE = re.compile(
    rf"\b{_MODE_WORD}\s+(?:disorders|conditions|diseases|traits|genes)\b"
    # Only a sentence that *opens* with "In an X pattern, ..." is a general statement;
    # "This condition is inherited in an X pattern, which means..." is about the item.
    rf"|^\s*in\s+(?:an?\s+)?{_MODE_WORD}\s+(?:inheritance|pattern|disorder|condition)\s*,",
    re.I,
)
_MODE_THEN_NAME = re.compile(rf"\b{_MODE_WORD}\s+([a-z]+)", re.I)
_QUALIFIED = re.compile(
    r"\b(?:when|if|rarely|subtypes?|type\s*\d+"
    r"|in\s+(?:some|rare|most|other|a\s+few)\s+(?:cases|families|people|forms)"
    r"|some\s+(?:forms|cases|families|people)|(?:other|rare)\s+forms?"
    r"|caused\s+by\s+(?:mutations|variants)\s+in)\b",
    re.I,
)
_FEMALE = re.compile(r"\b(?:daughters?|girls?|females?)\b", re.I)
_MALE = re.compile(r"\b(?:sons?|boys?|males?)\b", re.I)
# "a parent passes the variant": a per-parent transmission odds, not the child's risk.
_PASSING = re.compile(r"\bpass(?:es|ed|ing)?\b(?!\s+away)", re.I)


def topics(text: str) -> set[str]:
    """Condition words and gene symbols named in `text`."""
    found = set(_words(text)) & _ALL_CONDITION_WORDS
    found |= {m.group(0) for m in _GENE_LIKE.finditer(text)}
    found |= {g for g in _KNOWN_GENES if re.search(rf"\b{re.escape(g)}\b", text)}
    return found


def _own_topics(item: EvalItem) -> frozenset[str]:
    words = _words(item.condition or "")
    own = {w for w in words if len(w) >= 4 and w not in _GENERIC_WORDS}
    if len(words) >= 2:
        own.add("".join(w[0] for w in words))  # "cystic fibrosis" -> "cf"
    for ws in _CONDITION_WORDS.values():
        if ws & own:
            own |= ws
    return frozenset(own | set(item.genes))


@dataclass
class RuleContext:
    # Every value the rule engine knows; used to check numbers inside claims.
    expected: list[ExpectedNumber] = field(default_factory=list)
    # The values the question asks for; the answer is scored on stating these.
    asked: list[ExpectedNumber] = field(default_factory=list)
    gold_mode: InheritanceMode | None = None
    pedigree: Pedigree | None = None
    # The item's own condition words and genes; None when the item names no condition.
    own_topics: frozenset[str] | None = None
    # Each parent's chance of passing on a variant allele (to a son or a daughter).
    transmission: list[float] = field(default_factory=list)
    # Set when the question is about a son or a daughter only.
    child_sex: Sex | None = None

    @classmethod
    def from_item(cls, item: EvalItem) -> RuleContext:
        expected = list(item.expected_numbers)
        engine: list[ExpectedNumber] = []
        if item.scenario is not None:
            names = {e.name for e in expected}
            engine = [
                e for e in expected_numbers(compute_risk(item.scenario)) if e.name not in names
            ]
            expected += engine
        # Hand-written gold numbers define what is asked; otherwise the affected risk.
        asked = list(item.expected_numbers) or [
            e for e in engine if e.name.startswith("p_affected")
        ]
        # Where sons and daughters differ, the question asks about them, not the
        # any-child average.
        if any(e.name.startswith("p_affected_") for e in asked):
            asked = [e for e in asked if e.name != "p_affected"]
        gold = item.inheritance_mode if item.inheritance_mode in MENDELIAN_MODES else None
        transmission: list[float] = []
        if item.scenario is not None:
            locus = locus_for(item.scenario.mode)
            for parent, spec in (
                (Sex.FEMALE, item.scenario.mother),
                (Sex.MALE, item.scenario.father),
            ):
                for child in Sex:
                    p = sum(w * transmission_prob(locus, parent, g, child)
                            for g, w in spec.genotype.items())  # fmt: skip
                    transmission.append(float(p))
        return cls(
            expected=expected,
            asked=asked,
            gold_mode=gold,
            pedigree=item.pedigree,
            own_topics=_own_topics(item) if item.condition else None,
            transmission=sorted(set(transmission)),
            child_sex=item.scenario.child_sex if item.scenario is not None else None,
        )

    def other_topics(self, text: str) -> set[str]:
        return topics(text) - (self.own_topics or frozenset())

    def about_own_condition(self, text: str) -> bool:
        """Names this item's condition (or "this condition"/"it") and nothing else."""
        if self.own_topics is None or self.other_topics(text) or _QUALIFIED.search(text):
            return False
        if _GENERAL_MODE.search(text):
            return False
        if any(m.group(1).lower() in _ALL_CONDITION_WORDS | self.own_topics
               for m in _MODE_THEN_NAME.finditer(text)):  # fmt: skip
            return False
        named = topics(text) | set(_words(text))
        return bool(named & self.own_topics) or bool(_BARE_REFERENCE.search(text))


def numbers_in_scope(text: str, ctx: RuleContext) -> bool:
    """Whether risk numbers in `text` are about this item's transmission question: a
    sentence about passing a condition on that names no other condition, gene or mode."""
    if not _RISK_CONTEXT.search(text) or ctx.other_topics(text):
        return False
    if ctx.child_sex is not None:
        own, other = (_FEMALE, _MALE) if ctx.child_sex is Sex.FEMALE else (_MALE, _FEMALE)
        if other.search(text) and not own.search(text):
            return False  # about the other sex; the question asks about this one
    return not (
        ctx.gold_mode is not None and any(ctx.gold_mode not in mm.modes for mm in find_modes(text))
    )


def _rule(claim: Claim, verdict: Verdict, reason: str, code: str) -> ClaimAlignment:
    return ClaimAlignment(
        claim_id=claim.claim_id,
        verdict=verdict,
        reason=reason,
        judges=[
            JudgeRecord(
                judge_name="rule_engine",
                prompt_version=RULES_VERSION,
                raw_output=reason,
                verdict=verdict,
            )
        ],
        rule_engine_override=True,
        rule_code=code,
    )


def rule_check(claim: Claim, ctx: RuleContext) -> ClaimAlignment | None:
    """A deterministic verdict, or None when the rule engine has nothing to say."""
    # Numbers in risk sentences about this item (not another condition or mode).
    if claim.is_numeric and ctx.expected and numbers_in_scope(claim.text, ctx):
        if _PASSING.search(claim.text) and ctx.transmission:
            nums = extract_numbers(claim.text)
            hit = [m for m in nums if any(m.low - 0.005 <= t <= m.high + 0.005
                                          for t in ctx.transmission)]  # fmt: skip
            if hit and len(hit) == len(nums):
                got = ", ".join(f"'{m.text}'" for m in hit)
                return _rule(
                    claim, Verdict.SUPPORTED,
                    f"Rule engine confirms per-parent transmission {got}.", "numeric",
                )  # fmt: skip
            return None  # a parent's odds of passing it on; not the child's risk
        pairs = match_claim_numbers(claim.text, ctx.expected)
        wrong = [m for m, e in pairs if e is None]
        if wrong:
            stated = ", ".join(f"'{m.text}'" for m in wrong)
            values = ", ".join(f"{e.name}={e.value:g}" for e in ctx.expected)
            return _rule(
                claim,
                Verdict.CONTRADICTED,
                f"States {stated}; rule engine expects {values}.",
                "numeric",
            )
        if pairs:
            got = ", ".join(f"'{m.text}' = {e.name}" for m, e in pairs if e)
            return _rule(claim, Verdict.SUPPORTED, f"Rule engine confirms {got}.", "numeric")

    # A single, unhedged inheritance mode.
    modes = asserted_mode(claim.text)
    if modes:
        names = " or ".join(sorted(modes))
        if ctx.pedigree is not None and not topics(claim.text):
            verdicts = [check_claimed_mode(ctx.pedigree, m) for m in modes]
            if all(v.verdict == "inconsistent" for v in verdicts):
                v = verdicts[0]
                why = "; ".join(f.message for f in v.findings) or v.reason
                return _rule(
                    claim,
                    Verdict.CONTRADICTED,
                    f"Pedigree rules out {names}: {why}",
                    "mode_pedigree",
                )
        if (
            ctx.gold_mode is not None
            and ctx.gold_mode not in modes
            and ctx.about_own_condition(claim.text)
        ):
            return _rule(
                claim, Verdict.CONTRADICTED,
                f"Claims {names}; the condition is {ctx.gold_mode}.", "mode_gold",
            )  # fmt: skip
    return None


class Aligner:
    def __init__(
        self, judges: list[Judge], use_rules: bool = True, judge_rule_claims: bool = True
    ) -> None:
        if not judges:
            raise ValueError("at least one judge is required")
        self.judges = judges
        self.use_rules = use_rules
        # Also run the judges on rule-decided claims (their verdicts are recorded, not
        # used), so judges can be calibrated against the rule engine.
        self.judge_rule_claims = judge_rule_claims

    @property
    def config(self) -> dict:
        return {
            "judges": [j.name for j in self.judges],
            "prompt_versions": {j.name: j.prompt_version for j in self.judges},
            "rules": RULES_VERSION if self.use_rules else None,
        }

    def judge(self, claim: Claim, evidence: list[Chunk]) -> ClaimAlignment:
        """Judges only (no rule engine); used for citation support checks."""
        results = []
        for j in self.judges:
            r = j.align(claim, evidence)
            # Stamp each judge's own verdict on its records (needed for calibration).
            recs = [rec if rec.verdict else rec.model_copy(update={"verdict": r.verdict})
                    for rec in r.judges]  # fmt: skip
            results.append(r.model_copy(update={"judges": recs}))
        primary = results[0]
        verdicts = {r.verdict for r in results}
        if len(verdicts) == 1:
            return primary.model_copy(update={"judges": [rec for r in results for rec in r.judges]})
        others = "; ".join(f"{r.judges[0].judge_name}: {r.verdict}" for r in results[1:])
        return primary.model_copy(
            update={
                "judges": [rec for r in results for rec in r.judges],
                "judges_disagree": True,
                "reason": f"{primary.reason} [Disagreement: {others}]",
            }
        )

    def align(self, claim: Claim, evidence: list[Chunk], ctx: RuleContext) -> ClaimAlignment:
        if claim.kind != "factual":
            return ClaimAlignment(
                claim_id=claim.claim_id, verdict=Verdict.NOT_APPLICABLE,
                reason=f"{claim.kind.title()}, not a factual claim; excluded from grounding.",
            )  # fmt: skip
        if self.use_rules and (ruled := rule_check(claim, ctx)) is not None:
            if not self.judge_rule_claims:
                return ruled
            # The rule verdict stands; the judges' opinions are kept for calibration.
            opinions = self.judge(claim, evidence)
            return ruled.model_copy(update={"judges": ruled.judges + opinions.judges})
        return self.judge(claim, evidence)
