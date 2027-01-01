"""M3 rule engine. Every expected value below is worked by hand in the comment beside it."""

from fractions import Fraction as F

import pytest
from pydantic import ValidationError

from klaude.genetics.bayes import (
    after_negative_test,
    condition_on_phenotype,
    hardy_weinberg,
    population_carrier,
    posterior,
    xlr_carrier_posterior,
)
from klaude.genetics.model import Locus, RiskScenario, Sex, UnsupportedMode
from klaude.genetics.numeric import extract_numbers, supported_by_sources, verify_numbers
from klaude.genetics.pedigree import Pedigree, check_claimed_mode, find_assignment
from klaude.genetics.risk import (
    RiskResult,
    child_genotype_dist,
    compute_risk,
    expected_numbers,
)
from klaude.schemas import EvalItem, ExpectedNumber
from klaude.taxonomy import InheritanceMode as M

AD, AR = M.AUTOSOMAL_DOMINANT, M.AUTOSOMAL_RECESSIVE
XLD, XLR = M.X_LINKED_DOMINANT, M.X_LINKED_RECESSIVE
YL, MT = M.Y_LINKED, M.MITOCHONDRIAL


def risk(mode, mother, father, child_sex=None, penetrance=1):
    return compute_risk(
        RiskScenario(
            mode=mode,
            mother={"genotype": mother},
            father={"genotype": father},
            child_sex=child_sex,
            penetrance=penetrance,
        )
    )


# ================================================================ risk calculator


@pytest.mark.parametrize(
    ("mode", "mother", "father", "affected", "carrier"),
    [
        # AR carrier x carrier: Aa x Aa -> 1/4 aa, 1/2 Aa, 1/4 AA
        (AR, 1, 1, F(1, 4), F(1, 2)),
        # AR affected x carrier: aa x Aa -> 1/2 aa, 1/2 Aa
        (AR, 2, 1, F(1, 2), F(1, 2)),
        # AR affected x non-carrier: aa x AA -> all Aa
        (AR, 2, 0, F(0), F(1)),
        # AR affected x affected: all aa
        (AR, 2, 2, F(1), F(0)),
        # AD heterozygote x unaffected: 1/2 Aa
        (AD, 1, 0, F(1, 2), F(0)),
        # AD het x het: 1/4 AA + 1/2 Aa affected = 3/4
        (AD, 1, 1, F(3, 4), F(0)),
        # AD homozygote x unaffected: every child Aa
        (AD, 2, 0, F(1), F(0)),
    ],
)
def test_autosomal(mode, mother, father, affected, carrier):
    r = risk(mode, mother, father)
    assert r.p_affected == affected
    assert r.p_carrier == carrier
    # Autosomal risk does not depend on the child's sex.
    assert r.for_sex(Sex.MALE).p_affected == r.for_sex(Sex.FEMALE).p_affected


def test_ad_reduced_penetrance():
    # 1/2 inherit x 0.8 penetrance = 0.4 (2/5)
    assert risk(AD, 1, 0, penetrance=0.8).p_affected == F(2, 5)


def test_xlr_carrier_mother():
    r = risk(XLR, 1, 0)
    # Sons: X from mother, 1/2 affected. Daughters: 1/2 carriers, none affected.
    assert r.for_sex(Sex.MALE).p_affected == F(1, 2)
    assert r.for_sex(Sex.FEMALE).p_affected == 0
    assert r.for_sex(Sex.FEMALE).p_carrier == F(1, 2)
    assert r.p_affected == F(1, 4)  # any child: 1/2 x 1/2


def test_xlr_affected_father():
    r = risk(XLR, 0, 1)
    # Father gives Y to sons (unaffected), X to every daughter (obligate carriers).
    assert r.for_sex(Sex.MALE).p_affected == 0
    assert r.for_sex(Sex.FEMALE).p_carrier == 1


def test_xlr_carrier_mother_affected_father():
    r = risk(XLR, 1, 1)
    # Daughters: father's variant X + 1/2 mother's -> 1/2 affected, 1/2 carriers.
    assert r.for_sex(Sex.FEMALE).p_affected == F(1, 2)
    assert r.for_sex(Sex.FEMALE).p_carrier == F(1, 2)
    assert r.for_sex(Sex.MALE).p_affected == F(1, 2)


def test_xld():
    # Affected father: every daughter affected, no son.
    r = risk(XLD, 0, 1)
    assert r.for_sex(Sex.FEMALE).p_affected == 1
    assert r.for_sex(Sex.MALE).p_affected == 0
    # Heterozygous affected mother: 1/2 of each sex.
    r = risk(XLD, 1, 0)
    assert r.for_sex(Sex.FEMALE).p_affected == r.for_sex(Sex.MALE).p_affected == F(1, 2)


def test_y_linked():
    r = risk(YL, 0, 1)
    assert r.for_sex(Sex.MALE).p_affected == 1  # every son gets the Y
    assert r.for_sex(Sex.FEMALE).p_affected == 0


def test_mitochondrial_is_maternal_with_sex_specific_penetrance():
    # LHON-like: mother homoplasmic; penetrance male 1/2, female 1/10.
    r = risk(MT, 1, 0, penetrance={"male": "1/2", "female": "1/10"})
    assert r.for_sex(Sex.MALE).p_affected == F(1, 2)
    assert r.for_sex(Sex.FEMALE).p_affected == F(1, 10)
    assert r.for_sex(Sex.MALE).p_affected_genotype == 1  # all children carry it
    # Affected father, unaffected mother: no transmission.
    assert risk(MT, 0, 1).p_affected == 0


def test_child_sex_fixed():
    r = risk(XLR, 1, 0, child_sex="male")
    assert r.p_affected == F(1, 2)
    assert [s.sex for s in r.by_sex] == [Sex.MALE]


def test_genotype_dist_is_a_distribution():
    for locus in Locus:
        for sex in Sex:
            d = child_genotype_dist(locus, {0: F(1, 3), 1: F(2, 3)}, {0: F(1, 2), 1: F(1, 2)}, sex)
            assert sum(d.values()) == 1


def test_steps_trace_and_json_round_trip():
    r = risk(AR, 1, 1)
    assert any("P(affected) 1/4" in s for s in r.steps)
    assert RiskResult.model_validate_json(r.model_dump_json()) == r


def test_expected_numbers_carry_sex_context():
    nums = {n.name: n for n in expected_numbers(risk(XLR, 1, 0))}
    assert nums["p_affected"].value == 0.25
    assert nums["p_affected_male"].value == 0.5
    assert "son" in nums["p_affected_male"].context_terms


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": XLR, "mother": {"genotype": 0}, "father": {"genotype": 2}},  # male X has 1 copy
        {"mode": YL, "mother": {"genotype": 1}, "father": {"genotype": 0}},  # females have no Y
        {"mode": AR, "mother": {"genotype": {"0": "1/2", "1": "1/3"}}, "father": {"genotype": 0}},
        {"mode": AR, "mother": {"genotype": 1}, "father": {"genotype": 1}, "penetrance": 1.5},
    ],
)
def test_invalid_scenarios_rejected(bad):
    with pytest.raises(ValidationError):
        RiskScenario(**bad)


def test_non_mendelian_mode_unsupported():
    with pytest.raises((UnsupportedMode, ValidationError)):
        risk(M.MULTIFACTORIAL, 0, 0)


def test_float_inputs_are_exact():
    # 0.1 must mean 1/10 exactly, not the binary float.
    assert risk(AD, 1, 0, penetrance=0.1).p_affected == F(1, 20)


# ================================================================ Bayes


def test_unaffected_sibling_of_ar_patient_is_carrier_two_thirds():
    sib = child_genotype_dist(Locus.AUTOSOMAL, {1: F(1)}, {1: F(1)}, Sex.FEMALE)
    post = condition_on_phenotype(sib, AR, Sex.FEMALE, affected=False)
    assert post == {0: F(1, 3), 1: F(2, 3)}


def test_sibling_times_population_carrier_gives_one_in_150():
    # Unaffected sister of a CF patient (2/3 carrier) x partner from population (1/25):
    # 2/3 x 1/25 x 1/4 = 1/150
    sib = {0: F(1, 3), 1: F(2, 3)}
    r = risk(AR, sib, population_carrier("1/25"))
    assert r.p_affected == F(1, 150)


def test_negative_carrier_screen():
    # Prior 1/25; test detects 90%. P(carrier | negative) = (1/25 x 1/10) /
    # (1/25 x 1/10 + 24/25) = 1/241
    post = after_negative_test(population_carrier("1/25"), "0.9")
    assert post[1] == F(1, 241)


def test_xlr_mother_with_unaffected_sons():
    # Prior 1/2, three unaffected sons: (1/2 x 1/8) / (1/16 + 1/2) = 1/9
    assert xlr_carrier_posterior("1/2", unaffected_sons=3) == F(1, 9)
    # An affected son makes her an obligate carrier (new mutation ignored).
    assert xlr_carrier_posterior("1/2", unaffected_sons=2, affected_sons=1) == 1


def test_posterior_rejects_impossible_evidence():
    with pytest.raises(ValueError):
        posterior({"a": F(1)}, {"a": F(0)})


def test_hardy_weinberg():
    # Incidence 1/2500 -> q = 1/50, carrier 2pq = 2 x 49/50 x 1/50 = 0.0392 (~1/25.5)
    hw = hardy_weinberg(1 / 2500)
    assert hw["q"] == pytest.approx(0.02)
    assert hw["carrier"] == pytest.approx(0.0392)
    assert hw["carrier_approx"] == pytest.approx(0.04)


# ================================================================ pedigree


def ped(*rows):
    keys = ("id", "sex", "affected", "father", "mother")
    return Pedigree(people=[dict(zip(keys, r, strict=False)) for r in rows])


# Three generations, affected male -> affected son -> affected grandson; wives unaffected.
MALE_LINE = ped(
    ("I1", "male", True),
    ("I2", "female", False),
    ("II1", "male", True, "I1", "I2"),
    ("II2", "female", False),
    ("III1", "male", True, "II1", "II2"),
)

# Classic AR: unaffected parents, affected daughter.
AR_TRIO = ped(
    ("F", "male", False),
    ("M", "female", False),
    ("D", "female", True, "F", "M"),
)

# Affected mother, all children affected, unaffected father.
MATERNAL = ped(
    ("F", "male", False),
    ("M", "female", True),
    ("S", "male", True, "F", "M"),
    ("D", "female", True, "F", "M"),
)


def test_male_to_male_transmission_rules_out_x_linkage():
    v = check_claimed_mode(MALE_LINE, XLR)
    assert v.verdict == "unlikely"  # only if married-in II2 is a carrier
    assert "male_to_male_transmission" in {f.code for f in v.findings}
    assert check_claimed_mode(MALE_LINE, XLD).verdict == "inconsistent"  # I2 would be affected
    assert check_claimed_mode(MALE_LINE, AD).verdict == "consistent"
    assert check_claimed_mode(MALE_LINE, YL).verdict == "consistent"
    assert check_claimed_mode(MALE_LINE, MT).verdict == "inconsistent"
    assert set(check_claimed_mode(MALE_LINE, AD).plausible_modes) == {AD, YL}


def test_ar_trio():
    assert check_claimed_mode(AR_TRIO, AR).verdict == "consistent"
    ad = check_claimed_mode(AR_TRIO, AD)
    assert ad.verdict == "inconsistent"
    assert "unaffected_parents_affected_child" in {f.code for f in ad.findings}
    assert check_claimed_mode(AR_TRIO, AD, allow_de_novo=True).verdict == "consistent"
    # XLR: an affected daughter needs an affected father.
    assert check_claimed_mode(AR_TRIO, XLR).verdict == "inconsistent"
    yl = check_claimed_mode(AR_TRIO, YL)
    assert yl.verdict == "inconsistent"
    assert "affected_female" in {f.code for f in yl.findings}


def test_maternal_pedigree():
    assert check_claimed_mode(MATERNAL, MT).verdict == "consistent"
    assert check_claimed_mode(MATERNAL, AD).verdict == "consistent"
    assert check_claimed_mode(MATERNAL, YL).verdict == "inconsistent"


def test_xld_unaffected_daughter_of_affected_father():
    p = ped(("F", "male", True), ("M", "female", False), ("D", "female", False, "F", "M"))
    v = check_claimed_mode(p, XLD)
    assert v.verdict == "inconsistent"
    assert "affected_father_unaffected_daughter" in {f.code for f in v.findings}
    assert check_claimed_mode(p, XLD, full_penetrance=False).verdict == "consistent"


def test_unknown_status_is_unconstrained():
    p = ped(("F", "male", None), ("M", "female", None), ("D", "female", True, "F", "M"))
    assert check_claimed_mode(p, XLR).verdict == "consistent"


def test_assignment_respects_phenotypes():
    g = find_assignment(AR_TRIO, AR)
    assert g == {"F": 1, "M": 1, "D": 2}


@pytest.mark.parametrize(
    "rows",
    [
        [("A", "male", True), ("A", "female", False)],  # duplicate id
        [("C", "male", True, "X", None)],  # unknown parent
        [("M", "female", False), ("C", "male", True, "M", None)],  # mother as father
    ],
)
def test_malformed_pedigrees_rejected(rows):
    with pytest.raises(ValidationError):
        ped(*rows)


def test_eval_item_accepts_scenario_and_pedigree():
    item = EvalItem(
        item_id="g-xlr-1",
        suite="gold",
        question="A carrier mother and unaffected father: risk for a son?",
        expected_answer="50%",
        inheritance_mode=XLR,
        difficulty="easy",
        scenario={"mode": XLR, "mother": {"genotype": 1}, "father": {"genotype": 0},
                  "child_sex": "male"},
        pedigree={"people": [{"id": "F", "sex": "male"}, {"id": "M", "sex": "female"}]},
    )  # fmt: skip
    assert EvalItem.model_validate_json(item.model_dump_json()) == item
    assert compute_risk(item.scenario).p_affected == F(1, 2)


# ================================================================ numeric


@pytest.mark.parametrize(
    ("text", "low", "high"),
    [
        ("a 25% chance", 0.25, 0.25),
        ("25 percent", 0.25, 0.25),
        ("1 in 4", 0.25, 0.25),
        ("one in four", 0.25, 0.25),
        ("1 out of 2", 0.5, 0.5),
        ("1 in 2,500", 0.0004, 0.0004),
        ("2/3", 2 / 3, 2 / 3),
        ("two-thirds", 2 / 3, 2 / 3),
        ("a quarter", 0.25, 0.25),
        ("half of the sons", 0.5, 0.5),
        ("a 50-50 chance", 0.5, 0.5),
        ("50-80% penetrance", 0.5, 0.8),
        ("45 to 65 percent", 0.45, 0.65),
        ("all of the daughters", 1.0, 1.0),
        ("none of his sons", 0.0, 0.0),
        ("no sons will be affected", 0.0, 0.0),
        ("a probability of 0.25", 0.25, 0.25),
    ],
)
def test_extract_numbers(text, low, high):
    [m] = extract_numbers(text)
    assert m.low == pytest.approx(low) and m.high == pytest.approx(high)


@pytest.mark.parametrize(
    "text",
    [
        "More than 1,000 mutations have been identified.",
        "Deletion at position 508 of the protein.",
        "Alleles with 36 to 39 CAG repeats.",
        "Last updated 7/6/2021.",
        "Her half-sibling was tested.",
        "One copy in each cell is sufficient.",
        "Version 2.5 of the guideline.",
        "The family has no sons.",
    ],
)
def test_extract_ignores_non_probabilities(text):
    assert extract_numbers(text) == []


def test_verify_numbers_match_mismatch_missing():
    expected = [
        ExpectedNumber(name="sons", value=0.5, context_terms=["son"]),
        ExpectedNumber(name="daughters", value=0.0, context_terms=["daughter"]),
        ExpectedNumber(name="any", value=0.25),
    ]
    answer = (
        "Each son has a 50% chance of being affected. Each daughter has a 25% risk. "
        "Overall, any child has a 25% chance."
    )
    rep = verify_numbers(answer, expected)
    status = {c.name: c.status for c in rep.checks}
    assert status == {"sons": "match", "daughters": "mismatch", "any": "match"}
    assert rep.accuracy == pytest.approx(2 / 3)
    assert "25%" in next(c.reason for c in rep.checks if c.name == "daughters")
    # The any-child value must not be satisfied by a number about daughters only.
    rep = verify_numbers("Each daughter has a 25% risk.", expected)
    assert {c.name: c.status for c in rep.checks}["any"] == "missing"

    rep = verify_numbers("It depends on many factors.", expected[:1])
    assert rep.checks[0].status == "missing"
    assert rep.accuracy == 0


def test_carrier_and_affected_numbers_do_not_cross_match():
    from klaude.genetics.numeric import match_claim_numbers

    exp = expected_numbers(risk(XLR, 1, 0))
    [(_, hit)] = match_claim_numbers("Each daughter has a 50% chance of being a carrier.", exp)
    assert hit is not None and hit.name == "p_carrier_female"
    [(_, hit)] = match_claim_numbers("Each daughter has a 50% chance of being affected.", exp)
    assert hit is None


def test_context_terms_do_not_match_inside_other_words():
    # "son" must not match "person"; "male" must not match "female".
    exp = [ExpectedNumber(name="sons", value=0.5, context_terms=["son", "male"])]
    rep = verify_numbers("A female person has a 50% chance.", exp)
    assert rep.checks[0].status == "missing"


def test_unmatched_mentions_flag_extra_numbers():
    rep = verify_numbers(
        "The risk is 25%, or about 1 in 3.", [ExpectedNumber(name="x", value=0.25)]
    )
    assert [m.text for m in rep.unmatched_mentions] == ["1 in 3"]


def test_supported_by_sources():
    [m] = extract_numbers("a 50% chance")
    assert supported_by_sources(m, ["Each child has a 50 percent chance of inheriting it."])
    assert not supported_by_sources(m, ["Penetrance is 80 percent."])
    [r] = extract_numbers("about 60% lifetime risk")
    assert supported_by_sources(r, ["lifetime risk is 55 to 72 percent"])


def test_small_probabilities_use_relative_tolerance():
    # 1 in 1,000 is not 1/150, and 1 in 3,000 is not 1 in 2,500, despite both
    # differing by less than the 0.005 absolute tolerance.
    exp = [ExpectedNumber(name="p", value=1 / 150)]
    assert verify_numbers("The risk is 1 in 1,000.", exp).checks[0].status == "mismatch"
    assert verify_numbers("The risk is 1 in 150.", exp).checks[0].status == "match"
    [m] = extract_numbers("about 1 in 3,000")
    assert not supported_by_sources(m, ["about 1 in 2,500 newborns"])


def test_autosomal_expected_numbers_are_not_split_by_sex():
    names = {n.name for n in expected_numbers(risk(AR, 1, 1))}
    assert names == {"p_affected", "p_carrier"}
