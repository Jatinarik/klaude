"""Genotype model shared by the risk calculator, Bayesian helpers and pedigree checker.

A genotype is the number of variant (disease) alleles a person has at the locus:

| locus        | female | male | notes                                       |
|--------------|--------|------|---------------------------------------------|
| autosomal    | 0,1,2  | 0,1,2|                                             |
| X            | 0,1,2  | 0,1  | males are hemizygous                        |
| Y            | 0      | 0,1  |                                             |
| mitochondrial| 0,1    | 0,1  | 1 = carries the variant (homoplasmy assumed)|

Probabilities are `fractions.Fraction` so hand-verified values (1/4, 2/3, 1/150) compare
exactly. They accept "1/25", 0.04 (read as its decimal string) or ints.
"""

from __future__ import annotations

from enum import StrEnum
from fractions import Fraction
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    PlainSerializer,
    field_validator,
    model_validator,
)

from klaude.taxonomy import InheritanceMode


class Sex(StrEnum):
    FEMALE = "female"
    MALE = "male"


class Locus(StrEnum):
    AUTOSOMAL = "autosomal"
    X = "x"
    Y = "y"
    MITO = "mitochondrial"


class UnsupportedMode(ValueError):
    """The mode has no single-locus Mendelian model (de novo, multifactorial, n/a)."""


_LOCUS = {
    InheritanceMode.AUTOSOMAL_DOMINANT: Locus.AUTOSOMAL,
    InheritanceMode.AUTOSOMAL_RECESSIVE: Locus.AUTOSOMAL,
    InheritanceMode.X_LINKED_DOMINANT: Locus.X,
    InheritanceMode.X_LINKED_RECESSIVE: Locus.X,
    InheritanceMode.Y_LINKED: Locus.Y,
    InheritanceMode.MITOCHONDRIAL: Locus.MITO,
}

MENDELIAN_MODES: tuple[InheritanceMode, ...] = tuple(_LOCUS)


def locus_for(mode: InheritanceMode) -> Locus:
    try:
        return _LOCUS[mode]
    except KeyError:
        raise UnsupportedMode(f"no Mendelian model for {mode}") from None


def valid_genotypes(locus: Locus, sex: Sex) -> tuple[int, ...]:
    if locus is Locus.AUTOSOMAL:
        return (0, 1, 2)
    if locus is Locus.X:
        return (0, 1, 2) if sex is Sex.FEMALE else (0, 1)
    if locus is Locus.Y:
        return (0, 1) if sex is Sex.MALE else (0,)
    return (0, 1)


def has_affected_genotype(mode: InheritanceMode, sex: Sex, g: int) -> bool:
    """Whether genotype `g` causes the condition at full penetrance."""
    match mode:
        case InheritanceMode.AUTOSOMAL_DOMINANT | InheritanceMode.X_LINKED_DOMINANT:
            return g >= 1
        case InheritanceMode.AUTOSOMAL_RECESSIVE:
            return g == 2
        case InheritanceMode.X_LINKED_RECESSIVE:
            return g == (1 if sex is Sex.MALE else 2)
        case InheritanceMode.Y_LINKED | InheritanceMode.MITOCHONDRIAL:
            return g == 1
    raise UnsupportedMode(f"no Mendelian model for {mode}")


def is_carrier(mode: InheritanceMode, sex: Sex, g: int) -> bool:
    """Carries at least one variant allele without the affected genotype
    (AR heterozygote, XLR heterozygous female)."""
    return g >= 1 and not has_affected_genotype(mode, sex, g)


# ---------------------------------------------------------------- probabilities


def to_fraction(x: Any) -> Fraction:
    if isinstance(x, bool):
        raise ValueError("probability cannot be a bool")
    if isinstance(x, Fraction):
        f = x
    elif isinstance(x, int):
        f = Fraction(x)
    elif isinstance(x, float):
        f = Fraction(str(x))  # 0.1 -> 1/10, not the binary approximation
    elif isinstance(x, str):
        f = Fraction(x.strip())
    else:
        raise ValueError(f"not a probability: {x!r}")
    if not 0 <= f <= 1:
        raise ValueError(f"probability out of [0, 1]: {f}")
    return f


Prob = Annotated[
    Fraction,
    BeforeValidator(to_fraction),
    PlainSerializer(str, return_type=str),
]

GenotypeDist = dict[int, Prob]


def point(g: int) -> dict[int, Fraction]:
    return {g: Fraction(1)}


def fmt_dist(d: dict[int, Fraction]) -> str:
    return "{" + ", ".join(f"{g}: {p}" for g, p in sorted(d.items())) + "}"


class ParentSpec(BaseModel):
    """A parent's genotype, known (`2`) or uncertain (`{"0": "1/3", "1": "2/3"}`)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    genotype: GenotypeDist

    @field_validator("genotype", mode="before")
    @classmethod
    def _int_shortcut(cls, v: Any) -> Any:
        return {v: 1} if isinstance(v, int) and not isinstance(v, bool) else v

    @model_validator(mode="after")
    def _sums_to_one(self) -> ParentSpec:
        if sum(self.genotype.values()) != 1:
            raise ValueError(f"genotype distribution must sum to 1: {fmt_dist(self.genotype)}")
        return self


class RiskScenario(BaseModel):
    """A structured, machine-checkable transmission question."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mode: InheritanceMode
    mother: ParentSpec
    father: ParentSpec
    child_sex: Sex | None = None  # None = sex not specified (1/2 each)
    # One value for both sexes, or per sex (e.g. LHON: male 1/2, female 1/10).
    # Stored per sex; a sex missing from a dict input gets full penetrance.
    penetrance: dict[Sex, Prob] = {Sex.FEMALE: Fraction(1), Sex.MALE: Fraction(1)}

    @field_validator("penetrance", mode="before")
    @classmethod
    def _per_sex(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return {Sex.FEMALE: 1, Sex.MALE: 1, **{Sex(k): p for k, p in v.items()}}
        return {Sex.FEMALE: v, Sex.MALE: v}

    @model_validator(mode="after")
    def _genotypes_fit_locus(self) -> RiskScenario:
        locus = locus_for(self.mode)
        for sex, parent in ((Sex.FEMALE, self.mother), (Sex.MALE, self.father)):
            allowed = valid_genotypes(locus, sex)
            bad = [g for g, p in parent.genotype.items() if p and g not in allowed]
            if bad:
                raise ValueError(f"{sex} genotype(s) {bad} invalid for {locus} locus")
        return self

    def penetrance_for(self, sex: Sex) -> Fraction:
        return self.penetrance[sex]
