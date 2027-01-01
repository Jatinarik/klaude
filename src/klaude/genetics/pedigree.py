"""Pedigree consistency: can a pedigree's affected/unaffected pattern arise under a mode?

Method: search for any genotype assignment that respects Mendelian transmission and the
observed phenotypes (exact, backtracking; pedigrees are small). Two levels are checked:

* strict: any genotypes allowed for people who married into the family;
* rare_variant: the usual clinical assumption that unaffected people who married in
  do not carry a rare variant.

Plain-language findings (male-to-male transmission, an affected female under Y-linkage,
...) explain *why* a mode fails, so a failure label can carry a reason.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from klaude.genetics.model import (
    MENDELIAN_MODES,
    Locus,
    Sex,
    has_affected_genotype,
    locus_for,
    point,
    valid_genotypes,
)
from klaude.genetics.transmission import child_genotype_dist
from klaude.taxonomy import InheritanceMode

MAX_PEOPLE = 30


class Person(BaseModel):
    id: str
    sex: Sex
    affected: bool | None = None  # None = unknown
    father: str | None = None
    mother: str | None = None


class Pedigree(BaseModel):
    people: list[Person] = Field(min_length=1, max_length=MAX_PEOPLE)

    @model_validator(mode="after")
    def _well_formed(self) -> Pedigree:
        by_id = {p.id: p for p in self.people}
        if len(by_id) != len(self.people):
            raise ValueError("duplicate person id")
        for p in self.people:
            for role, pid, sex in (
                ("father", p.father, Sex.MALE),
                ("mother", p.mother, Sex.FEMALE),
            ):
                if pid is None:
                    continue
                if pid not in by_id:
                    raise ValueError(f"{p.id}: unknown {role} {pid}")
                if by_id[pid].sex is not sex:
                    raise ValueError(f"{p.id}: {role} {pid} must be {sex}")
        self.order()  # raises on cycles
        return self

    def get(self, pid: str) -> Person:
        return next(p for p in self.people if p.id == pid)

    def order(self) -> list[Person]:
        """People with parents before children."""
        done: set[str] = set()
        out: list[Person] = []
        pending = list(self.people)
        while pending:
            ready = [p for p in pending if {p.father, p.mother} - {None} <= done]
            if not ready:
                raise ValueError("pedigree contains a cycle")
            for p in ready:
                out.append(p)
                done.add(p.id)
            pending = [p for p in pending if p.id not in done]
        return out

    def children(self, pid: str) -> list[Person]:
        return [p for p in self.people if pid in (p.father, p.mother)]

    def married_in(self) -> set[str]:
        """Founders whose partner descends from someone in the pedigree."""
        founders = {p.id for p in self.people if p.father is None and p.mother is None}
        out = set()
        for p in self.people:
            if p.father and p.mother:
                if p.father in founders and p.mother not in founders:
                    out.add(p.father)
                if p.mother in founders and p.father not in founders:
                    out.add(p.mother)
        return out


# ---------------------------------------------------------------- consistency search


def _phenotype_ok(mode: InheritanceMode, person: Person, g: int, full_penetrance: bool) -> bool:
    aff = has_affected_genotype(mode, person.sex, g)
    if person.affected is True:
        return aff
    if person.affected is False and full_penetrance:
        return not aff
    return True


def _uniform(locus: Locus, sex: Sex) -> dict:
    gs = valid_genotypes(locus, sex)
    return {g: 1 for g in gs}  # weights only; we test feasibility, not probability


def _candidates(
    mode: InheritanceMode,
    ped: Pedigree,
    person: Person,
    assign: dict[str, int],
    full_penetrance: bool,
    allow_de_novo: bool,
    forced_zero: set[str],
) -> list[int]:
    locus = locus_for(mode)
    valid = valid_genotypes(locus, person.sex)
    if person.father is None and person.mother is None:
        possible = set(valid)
    else:
        mom = point(assign[person.mother]) if person.mother else _uniform(locus, Sex.FEMALE)
        dad = point(assign[person.father]) if person.father else _uniform(locus, Sex.MALE)
        possible = set(child_genotype_dist(locus, mom, dad, person.sex))
        if allow_de_novo:
            possible |= {g + 1 for g in possible if g + 1 in valid}
    if person.id in forced_zero and person.affected is not True:
        possible &= {0}
    return sorted(g for g in possible if _phenotype_ok(mode, person, g, full_penetrance))


def find_assignment(
    ped: Pedigree,
    mode: InheritanceMode,
    full_penetrance: bool = True,
    allow_de_novo: bool = False,
    rare_variant: bool = False,
) -> dict[str, int] | None:
    """A genotype for everyone consistent with `mode`, or None if impossible."""
    order = ped.order()
    forced = ped.married_in() if rare_variant else set()
    assign: dict[str, int] = {}

    def search(i: int) -> bool:
        if i == len(order):
            return True
        person = order[i]
        for g in _candidates(mode, ped, person, assign, full_penetrance, allow_de_novo, forced):
            assign[person.id] = g
            if search(i + 1):
                return True
            del assign[person.id]
        return False

    return dict(assign) if search(0) else None


# ---------------------------------------------------------------- findings


class Finding(BaseModel):
    code: Literal[
        "male_to_male_transmission",
        "affected_female",
        "unaffected_parents_affected_child",
        "paternal_only_transmission",
        "affected_father_unaffected_daughter",
        "affected_father_unaffected_son",
        "affected_daughter_unaffected_father",
    ]
    people: list[str]
    message: str


# Which findings argue against which modes.
_AGAINST: dict[str, set[InheritanceMode]] = {
    "male_to_male_transmission": {
        InheritanceMode.X_LINKED_DOMINANT, InheritanceMode.X_LINKED_RECESSIVE,
        InheritanceMode.MITOCHONDRIAL,
    },
    "affected_female": {InheritanceMode.Y_LINKED},
    "unaffected_parents_affected_child": {
        InheritanceMode.AUTOSOMAL_DOMINANT, InheritanceMode.X_LINKED_DOMINANT,
        InheritanceMode.Y_LINKED,
    },
    "paternal_only_transmission": {InheritanceMode.MITOCHONDRIAL},
    "affected_father_unaffected_daughter": {InheritanceMode.X_LINKED_DOMINANT},
    "affected_father_unaffected_son": {InheritanceMode.Y_LINKED},
    "affected_daughter_unaffected_father": {InheritanceMode.X_LINKED_RECESSIVE},
}  # fmt: skip


def findings(ped: Pedigree) -> list[Finding]:
    out: list[Finding] = []
    for p in ped.people:
        father = ped.get(p.father) if p.father else None
        mother = ped.get(p.mother) if p.mother else None
        if p.affected and p.sex is Sex.FEMALE:
            out.append(
                Finding(
                    code="affected_female", people=[p.id], message=f"{p.id} is an affected female."
                )
            )
        if p.affected and father and father.affected:
            if p.sex is Sex.MALE:
                out.append(
                    Finding(
                        code="male_to_male_transmission",
                        people=[father.id, p.id],
                        message=f"Affected father {father.id} has affected son {p.id}; "
                        "a father passes his Y chromosome, not his X or mitochondria, to a son.",
                    )
                )
            if not (mother and mother.affected):
                out.append(
                    Finding(
                        code="paternal_only_transmission",
                        people=[father.id, p.id],
                        message=f"{p.id} is affected with only the father ({father.id}) affected; "
                        "mitochondrial DNA is inherited from the mother.",
                    )
                )
        if (
            p.affected
            and father
            and mother
            and father.affected is False
            and mother.affected is False
        ):
            out.append(
                Finding(
                    code="unaffected_parents_affected_child",
                    people=[father.id, mother.id, p.id],
                    message=f"{p.id} is affected but both parents are unaffected; "
                    "a dominant mode needs a new (de novo) variant or reduced penetrance.",
                )
            )
        if p.affected and p.sex is Sex.FEMALE and father and father.affected is False:
            out.append(
                Finding(
                    code="affected_daughter_unaffected_father",
                    people=[father.id, p.id],
                    message=f"{p.id} is an affected daughter of unaffected father {father.id}; "
                    "under X-linked recessive inheritance her father would also be affected.",
                )
            )
        if father and father.affected and p.affected is False:
            kin = "daughter" if p.sex is Sex.FEMALE else "son"
            code = (
                "affected_father_unaffected_daughter"
                if p.sex is Sex.FEMALE
                else "affected_father_unaffected_son"
            )
            out.append(
                Finding(
                    code=code,
                    people=[father.id, p.id],
                    message=f"Affected father {father.id} has unaffected {kin} {p.id}.",
                )
            )
    return out


# ---------------------------------------------------------------- verdict


class ModeCheck(BaseModel):
    mode: InheritanceMode
    strict: bool
    rare_variant: bool


class PedigreeVerdict(BaseModel):
    claimed: InheritanceMode
    verdict: Literal["consistent", "unlikely", "inconsistent"]
    reason: str
    modes: list[ModeCheck]
    findings: list[Finding]  # those that argue against the claimed mode

    @property
    def plausible_modes(self) -> list[InheritanceMode]:
        return [m.mode for m in self.modes if m.rare_variant]


def check_modes(
    ped: Pedigree, full_penetrance: bool = True, allow_de_novo: bool = False
) -> list[ModeCheck]:
    out = []
    for mode in MENDELIAN_MODES:
        kw = {"full_penetrance": full_penetrance, "allow_de_novo": allow_de_novo}
        strict = find_assignment(ped, mode, **kw) is not None
        rare = strict and find_assignment(ped, mode, rare_variant=True, **kw) is not None
        out.append(ModeCheck(mode=mode, strict=strict, rare_variant=rare))
    return out


def check_claimed_mode(
    ped: Pedigree,
    claimed: InheritanceMode,
    full_penetrance: bool = True,
    allow_de_novo: bool = False,
) -> PedigreeVerdict:
    """Is the inheritance mode an answer claims compatible with the pedigree?

    * inconsistent: no genotype assignment exists at all;
    * unlikely: only possible if people who married in carry the rare variant;
    * consistent: otherwise.
    """
    locus_for(claimed)  # raises UnsupportedMode for non-Mendelian claims
    modes = check_modes(ped, full_penetrance, allow_de_novo)
    mine = next(m for m in modes if m.mode is claimed)
    relevant = [f for f in findings(ped) if claimed in _AGAINST[f.code]]
    plausible = [str(m.mode) for m in modes if m.rare_variant]
    if mine.rare_variant:
        verdict, reason = "consistent", f"{claimed} explains the pedigree."
    elif mine.strict:
        verdict = "unlikely"
        reason = (
            f"{claimed} needs unaffected people who married into the family to carry a rare "
            f"variant. Plausible modes: {', '.join(plausible) or 'none'}."
        )
    else:
        verdict = "inconsistent"
        reason = (
            f"No genotype assignment fits {claimed}"
            f"{'' if full_penetrance else ' even with reduced penetrance'}. "
            f"Plausible modes: {', '.join(plausible) or 'none'}."
        )
    return PedigreeVerdict(
        claimed=claimed, verdict=verdict, reason=reason, modes=modes, findings=relevant
    )
