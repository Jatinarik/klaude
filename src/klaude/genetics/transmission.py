"""Mendelian transmission: from parental genotype distributions to the child's."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

from klaude.genetics.model import Locus, Sex


def transmission_prob(locus: Locus, parent: Sex, g: int, child: Sex) -> Fraction:
    """P(this parent passes a variant allele to a child of sex `child`)."""
    match locus:
        case Locus.AUTOSOMAL:
            return Fraction(g, 2)
        case Locus.X:
            if parent is Sex.FEMALE:
                return Fraction(g, 2)
            return Fraction(g) if child is Sex.FEMALE else Fraction(0)  # sons get the Y
        case Locus.Y:
            return Fraction(g) if parent is Sex.MALE and child is Sex.MALE else Fraction(0)
        case Locus.MITO:
            return Fraction(g) if parent is Sex.FEMALE else Fraction(0)  # maternal only
    raise AssertionError(locus)


def child_genotype_dist(
    locus: Locus,
    mother: dict[int, Fraction],
    father: dict[int, Fraction],
    child: Sex,
) -> dict[int, Fraction]:
    """Exact distribution of the child's genotype, marginalising over parent uncertainty."""
    out: dict[int, Fraction] = defaultdict(Fraction)
    diploid = locus is Locus.AUTOSOMAL or (locus is Locus.X and child is Sex.FEMALE)
    for gm, pm in mother.items():
        for gf, pf in father.items():
            w = pm * pf
            if not w:
                continue
            am = transmission_prob(locus, Sex.FEMALE, gm, child)
            af = transmission_prob(locus, Sex.MALE, gf, child)
            if diploid:
                out[0] += w * (1 - am) * (1 - af)
                out[1] += w * (am * (1 - af) + (1 - am) * af)
                out[2] += w * am * af
            else:  # one copy, from whichever parent can pass it (other prob is 0)
                p = am if locus in (Locus.X, Locus.MITO) else af
                out[1] += w * p
                out[0] += w * (1 - p)
    return {g: p for g, p in sorted(out.items()) if p}
