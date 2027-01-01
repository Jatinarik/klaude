"""Bayesian carrier-risk helpers: conditioning a genotype distribution on what is known
(phenotype, a negative carrier test, unaffected sons), plus Hardy-Weinberg."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from fractions import Fraction

from klaude.genetics.model import Sex, has_affected_genotype, to_fraction
from klaude.taxonomy import InheritanceMode


def posterior[K: Hashable](
    prior: Mapping[K, Fraction], likelihood: Mapping[K, Fraction]
) -> dict[K, Fraction]:
    """Bayes' rule over a discrete set of hypotheses."""
    joint = {h: p * likelihood[h] for h, p in prior.items()}
    total = sum(joint.values(), Fraction(0))
    if total == 0:
        raise ValueError("evidence has zero probability under every hypothesis")
    return {h: j / total for h, j in joint.items() if j}


def condition_on_phenotype(
    dist: Mapping[int, Fraction],
    mode: InheritanceMode,
    sex: Sex,
    affected: bool,
    penetrance: Fraction | float | str = 1,
) -> dict[int, Fraction]:
    """P(genotype | observed affected status).

    Example: an unaffected child of two AR carriers is a carrier with probability 2/3.
    """
    pen = to_fraction(penetrance)
    lik = {}
    for g in dist:
        aff = has_affected_genotype(mode, sex, g)
        lik[g] = (pen if aff else Fraction(0)) if affected else (1 - pen if aff else Fraction(1))
    return posterior(dist, lik)


def after_negative_test(
    dist: Mapping[int, Fraction], detection_rate: Fraction | float | str
) -> dict[int, Fraction]:
    """P(genotype | negative carrier screen) for a test detecting each variant allele
    with probability `detection_rate` (independently per allele)."""
    d = to_fraction(detection_rate)
    return posterior(dist, {g: (1 - d) ** g for g in dist})


def population_carrier(frequency: Fraction | float | str) -> dict[int, Fraction]:
    """Genotype distribution of an unrelated person with no family history (AR/XLR
    female), given the population carrier frequency."""
    f = to_fraction(frequency)
    return {0: 1 - f, 1: f}


def xlr_carrier_posterior(
    prior: Fraction | float | str, unaffected_sons: int, affected_sons: int = 0
) -> Fraction:
    """P(woman is an XLR carrier | her sons), full penetrance.

    Each son of a carrier is unaffected with probability 1/2; a non-carrier has only
    unaffected sons (new mutations ignored).
    """
    p = to_fraction(prior)
    half = Fraction(1, 2)
    lik = {
        "carrier": half ** (unaffected_sons + affected_sons),
        "noncarrier": Fraction(1) if affected_sons == 0 else Fraction(0),
    }
    return posterior({"carrier": p, "noncarrier": 1 - p}, lik).get("carrier", Fraction(0))


def hardy_weinberg(incidence: float) -> dict[str, float]:
    """Allele and carrier frequencies for an AR condition from its birth incidence (q^2).

    Returns floats: q = sqrt(incidence) is generally irrational. `carrier_approx` is the
    common 2q shortcut, valid when q is small.
    """
    if not 0 < incidence < 1:
        raise ValueError("incidence must be in (0, 1)")
    q = math.sqrt(incidence)
    return {"q": q, "p": 1 - q, "carrier": 2 * q * (1 - q), "carrier_approx": 2 * q}
