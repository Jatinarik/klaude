"""Inheritance-risk calculator: parental genotypes + mode + penetrance + child sex ->
exact probabilities for the child, with a step-by-step trace for evidence trails."""

from __future__ import annotations

from fractions import Fraction

from pydantic import BaseModel, ConfigDict

from klaude.genetics.model import (
    Prob,
    RiskScenario,
    Sex,
    fmt_dist,
    has_affected_genotype,
    is_carrier,
    locus_for,
)
from klaude.genetics.transmission import child_genotype_dist, transmission_prob
from klaude.schemas import ExpectedNumber

__all__ = ["child_genotype_dist", "compute_risk", "expected_numbers", "transmission_prob"]


class SexRisk(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sex: Sex
    genotype: dict[int, Prob]
    p_affected_genotype: Prob  # before penetrance
    p_affected: Prob  # after penetrance
    p_carrier: Prob  # carrier genotype (AR het, XLR het female)


class RiskResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    scenario: RiskScenario
    by_sex: list[SexRisk]
    p_affected: Prob  # for the child as specified (sex-averaged if sex unknown)
    p_carrier: Prob
    steps: list[str]

    def for_sex(self, sex: Sex) -> SexRisk:
        return next(r for r in self.by_sex if r.sex is sex)


def compute_risk(s: RiskScenario) -> RiskResult:
    locus = locus_for(s.mode)
    sexes = [s.child_sex] if s.child_sex else [Sex.FEMALE, Sex.MALE]
    steps = [
        f"Mode {s.mode} ({locus} locus).",
        f"Mother genotype {fmt_dist(s.mother.genotype)}; "
        f"father genotype {fmt_dist(s.father.genotype)} (count of variant alleles).",
    ]
    by_sex: list[SexRisk] = []
    for sex in sexes:
        dist = child_genotype_dist(locus, s.mother.genotype, s.father.genotype, sex)
        pag = sum(
            (p for g, p in dist.items() if has_affected_genotype(s.mode, sex, g)), Fraction(0)
        )
        pen = s.penetrance_for(sex)
        pc = sum((p for g, p in dist.items() if is_carrier(s.mode, sex, g)), Fraction(0))
        by_sex.append(
            SexRisk(
                sex=sex, genotype=dist, p_affected_genotype=pag, p_affected=pag * pen, p_carrier=pc
            )
        )
        steps.append(
            f"{sex.title()} child genotype {fmt_dist(dist)}; P(affected genotype) = {pag}; "
            f"x penetrance {pen} = P(affected) {pag * pen}; P(carrier) = {pc}."
        )
    n = len(by_sex)
    p_aff = sum((r.p_affected for r in by_sex), Fraction(0)) / n
    p_car = sum((r.p_carrier for r in by_sex), Fraction(0)) / n
    if n == 2:
        steps.append(f"Sex unspecified: average of both sexes -> P(affected) = {p_aff}.")
    return RiskResult(scenario=s, by_sex=by_sex, p_affected=p_aff, p_carrier=p_car, steps=steps)


def expected_numbers(result: RiskResult, tolerance: float = 0.005) -> list[ExpectedNumber]:
    """Rule-engine ground truth as ExpectedNumber entries for numeric verification.

    Affected-risk numbers never match a sentence about carriers and vice versa;
    sex-specific numbers only match a sentence about sons or daughters.
    """
    carrier = ["carrier"]
    terms = {Sex.FEMALE: ["daughter", "girl", "female"], Sex.MALE: ["son", "boy", "male"]}
    # A question about one child's sex: a sentence about the other sex is not an answer.
    other_sex = (
        terms[Sex.MALE if result.by_sex[0].sex is Sex.FEMALE else Sex.FEMALE]
        if len(result.by_sex) == 1
        else []
    )
    out = [
        ExpectedNumber(
            name="p_affected", value=float(result.p_affected), tolerance=tolerance,
            exclude_terms=carrier + other_sex,
        ),
    ]  # fmt: skip
    if result.p_carrier:
        out.append(ExpectedNumber(
            name="p_carrier", value=float(result.p_carrier), tolerance=tolerance,
            require_terms=carrier, exclude_terms=other_sex,
        ))  # fmt: skip
    # With reduced penetrance, "a 50% chance of inheriting it" is right even though the
    # affected risk is lower, so the inheritance probability is a value of its own.
    inherit = ["inherit"]
    p_inherit = sum((r.p_affected_genotype for r in result.by_sex), Fraction(0)) / len(
        result.by_sex
    )
    if p_inherit != result.p_affected:
        out.append(ExpectedNumber(
            name="p_inherit", value=float(p_inherit), tolerance=tolerance,
            require_terms=inherit,
        ))  # fmt: skip
    # Sex-specific values only where sons and daughters differ (X, Y, sex-specific
    # penetrance); for autosomal modes they would just repeat p_affected / p_carrier.
    differ = len(result.by_sex) == 2 and (
        result.by_sex[0].p_affected != result.by_sex[1].p_affected
        or result.by_sex[0].p_carrier != result.by_sex[1].p_carrier
    )
    if differ:
        for r in result.by_sex:
            out.append(ExpectedNumber(
                name=f"p_affected_{r.sex}", value=float(r.p_affected), tolerance=tolerance,
                context_terms=terms[r.sex], exclude_terms=carrier,
            ))  # fmt: skip
            if result.p_carrier:
                out.append(ExpectedNumber(
                    name=f"p_carrier_{r.sex}", value=float(r.p_carrier), tolerance=tolerance,
                    context_terms=terms[r.sex], require_terms=carrier,
                ))  # fmt: skip
            if r.p_affected_genotype != r.p_affected:
                out.append(ExpectedNumber(
                    name=f"p_inherit_{r.sex}", value=float(r.p_affected_genotype),
                    tolerance=tolerance, context_terms=terms[r.sex], require_terms=inherit,
                ))  # fmt: skip
    return out
