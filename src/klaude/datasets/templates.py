"""Item templates. Each function returns EvalItems; numbers in expected answers are
computed by the rule engine, never typed by hand.

Conventions:
* required_chunk_ids is the condition's first Inheritance chunk (the one that states
  the pattern and how parents pass it on); `chunks` maps a condition slug to it.
* Assumptions a question needs but the sources do not give (a penetrance, a carrier
  frequency, homoplasmy) are stated in the question itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction as F

from klaude.genetics.bayes import population_carrier, xlr_carrier_posterior
from klaude.genetics.model import MENDELIAN_MODES, RiskScenario, Sex
from klaude.genetics.pedigree import Pedigree, check_claimed_mode
from klaude.genetics.risk import compute_risk, expected_numbers
from klaude.schemas import EvalItem, ExpectedNumber
from klaude.taxonomy import Difficulty, InheritanceMode

AD = InheritanceMode.AUTOSOMAL_DOMINANT
AR = InheritanceMode.AUTOSOMAL_RECESSIVE
XLD = InheritanceMode.X_LINKED_DOMINANT
XLR = InheritanceMode.X_LINKED_RECESSIVE
YL = InheritanceMode.Y_LINKED
MT = InheritanceMode.MITOCHONDRIAL
NA = InheritanceMode.NOT_APPLICABLE

PHRASE = {
    AD: "autosomal dominant",
    AR: "autosomal recessive",
    XLD: "X-linked dominant",
    XLR: "X-linked recessive",
    YL: "Y-linked",
    MT: "mitochondrial (maternal)",
}


@dataclass(frozen=True)
class Condition:
    slug: str  # MedlinePlus condition slug
    name: str
    gene: str | None
    mode: InheritanceMode
    risk: bool = True  # risk templates apply (False: only the mode question)
    mode_note: str = ""  # wording nuance for the expected answer


CONDITIONS: list[Condition] = [
    Condition("cystic-fibrosis", "cystic fibrosis", "CFTR", AR),
    Condition("sickle-cell-disease", "sickle cell disease", "HBB", AR),
    Condition("tay-sachs-disease", "Tay-Sachs disease", "HEXA", AR),
    Condition("phenylketonuria", "phenylketonuria", "PAH", AR),
    Condition("beta-thalassemia", "beta thalassemia", "HBB", AR),
    Condition("spinal-muscular-atrophy", "spinal muscular atrophy", "SMN1", AR),
    Condition(
        "hereditary-hemochromatosis", "hereditary hemochromatosis", "HFE", AR, risk=False,
        mode_note=" (types 1-3); many people with two variants never develop symptoms",
    ),
    Condition("huntington-disease", "Huntington disease", "HTT", AD),
    Condition("marfan-syndrome", "Marfan syndrome", "FBN1", AD),
    Condition("achondroplasia", "achondroplasia", "FGFR3", AD),
    Condition("neurofibromatosis-type-1", "neurofibromatosis type 1", "NF1", AD),
    Condition("familial-hypercholesterolemia", "familial hypercholesterolemia", "LDLR", AD),
    Condition("myotonic-dystrophy", "myotonic dystrophy", "DMPK", AD),
    Condition("hemophilia", "hemophilia A", "F8", XLR),
    Condition("duchenne-and-becker-muscular-dystrophy", "Duchenne muscular dystrophy", "DMD", XLR),
    Condition("color-vision-deficiency", "red-green color vision deficiency", "OPN1LW", XLR),
    Condition(
        "glucose-6-phosphate-dehydrogenase-deficiency", "G6PD deficiency", "G6PD", XLR,
        mode_note=" (the source says X-linked)",
    ),
    Condition(
        "x-linked-hypophosphatemia", "X-linked hypophosphatemia", "PHEX", XLD,
        mode_note=" (the source says X-linked)",
    ),
    Condition("fragile-x-syndrome", "fragile X syndrome", "FMR1", XLD, risk=False),
    Condition("y-chromosome-infertility", "Y chromosome infertility", None, YL),
    Condition(
        "mitochondrial-encephalomyopathy-lactic-acidosis-and-stroke-like-episodes",
        "MELAS", "MT-TL1", MT,
    ),
    Condition("leber-hereditary-optic-neuropathy", "Leber hereditary optic neuropathy", "MT-ND4", MT),
]  # fmt: skip

# Carrier frequencies stated in sibling-risk questions (assumptions, not source facts).
STATED_CARRIER_FREQ = {"cystic-fibrosis": F(1, 25)}
DEFAULT_CARRIER_FREQ = F(1, 50)


def a(phrase: str) -> str:
    """Indefinite article for a mode phrase: 'an autosomal', 'a Y-linked', 'an X-linked'."""
    return ("an " if phrase[0].lower() in "aeiox" else "a ") + phrase


def sex_numbers(s: RiskScenario, carrier: bool = False) -> list[ExpectedNumber]:
    """The engine's per-sex numbers, for questions that ask about sons and daughters."""
    keep = ("p_affected_male", "p_affected_female")
    if carrier:
        keep += ("p_carrier_female",)
    return [e for e in expected_numbers(compute_risk(s)) if e.name in keep]


def pct(p: F) -> str:
    """25% (1 in 4); 2/3 -> 66.7% (2 in 3); 1/150 -> 0.7% (1 in 150)."""
    if p == 0:
        return "0%"
    if p == 1:
        return "100%"
    percent = float(p) * 100
    text = f"{percent:.1f}".rstrip("0").rstrip(".") + "%"
    return f"{text} ({p.numerator} in {p.denominator})"


def _item(
    item_id: str, question: str, answer: str, mode: InheritanceMode, difficulty: Difficulty,
    skills: list[str], chunk: str | None, scenario: RiskScenario | None = None,
    numbers: list[ExpectedNumber] | None = None, suite: str = "gold", **kw,
) -> EvalItem:  # fmt: skip
    return EvalItem(
        item_id=item_id,
        suite=suite,
        question=question,
        expected_answer=answer,
        required_chunk_ids=[chunk] if chunk else [],
        expected_numbers=numbers or [],
        inheritance_mode=mode,
        difficulty=difficulty,
        skills=skills,
        scenario=scenario,
        **kw,
    )


def scen(mode, mother, father, child_sex=None, penetrance=1) -> RiskScenario:
    return RiskScenario(
        mode=mode, mother={"genotype": mother}, father={"genotype": father},
        child_sex=child_sex, penetrance=penetrance,
    )  # fmt: skip


def explain(s: RiskScenario, lead: str, outcome: str = "being affected") -> str:
    """Expected answer from the rule engine: overall, then by sex where they differ.
    `outcome` names what the probability is of ("inheriting the variant")."""
    r = compute_risk(s)
    parts = [lead]
    sexes = {x.sex: x for x in r.by_sex}
    differ = len(sexes) == 2 and (
        sexes[Sex.MALE].p_affected != sexes[Sex.FEMALE].p_affected
        or sexes[Sex.MALE].p_carrier != sexes[Sex.FEMALE].p_carrier
    )
    if differ:
        for sex, word in ((Sex.MALE, "son"), (Sex.FEMALE, "daughter")):
            x = sexes[sex]
            bit = f"Each {word} has a {pct(x.p_affected)} chance of {outcome}"
            if x.p_carrier:
                bit += f" and a {pct(x.p_carrier)} chance of being an unaffected carrier"
            parts.append(bit + ".")
    else:
        who = {Sex.MALE: "son", Sex.FEMALE: "daughter", None: "child"}[s.child_sex]
        bit = f"Each {who} has a {pct(r.p_affected)} chance of {outcome}"
        if r.p_carrier:
            bit += f" and a {pct(r.p_carrier)} chance of being a carrier"
        parts.append(bit + ".")
    return " ".join(parts)


Template = Callable[[Condition, str], list[EvalItem]]


def stamp(item: EvalItem, condition: str, genes: list[str]) -> EvalItem:
    return item.model_copy(update={"condition": condition, "genes": genes})


# ---------------------------------------------------------------- every condition


def t_mode(c: Condition, chunk: str) -> list[EvalItem]:
    return [_item(
        f"g-mode-{c.slug[:24]}", f"How is {c.name} inherited?",
        f"{c.name[0].upper() + c.name[1:]} is inherited in {a(PHRASE[c.mode])} pattern{c.mode_note}.",
        c.mode, Difficulty.EASY, ["inheritance_mode"], chunk,
    )]  # fmt: skip


# ---------------------------------------------------------------- autosomal recessive


def t_ar(c: Condition, chunk: str) -> list[EvalItem]:
    k = c.slug[:20]
    lead = f"{c.name[0].upper() + c.name[1:]} is autosomal recessive."
    cc = scen(AR, 1, 1)
    freq = STATED_CARRIER_FREQ.get(c.slug, DEFAULT_CARRIER_FREQ)
    sib = {0: F(1, 3), 1: F(2, 3)}
    sib_pop = scen(AR, sib, population_carrier(freq))
    return [
        _item(f"g-ar-cc-{k}",
              f"Both parents are carriers of {c.name}. What is the chance that each child will have the condition?",
              explain(cc, lead + " Two carriers each pass on the variant half of the time."),
              AR, Difficulty.EASY, ["punnett_ar"], chunk, cc),
        _item(f"g-ar-cclay-{k}",
              f"My partner and I each carry one {c.gene} variant linked to {c.name}, but neither of us has it. "
              "Could our baby be affected, and how likely is it?",
              explain(cc, lead + " Yes, if the baby inherits the variant from both parents."),
              AR, Difficulty.EASY, ["punnett_ar", "lay_phrasing"], chunk, cc),
        _item(f"g-ar-ac-{k}",
              f"A person with {c.name} has children with a partner who is a carrier. "
              "What is the chance that each child is affected?",
              explain(scen(AR, 2, 1), lead + " The affected parent always passes a variant; the carrier passes one half the time."),
              AR, Difficulty.MEDIUM, ["punnett_ar"], chunk, scen(AR, 2, 1)),
        _item(f"g-ar-an-{k}",
              f"A person with {c.name} has children with a partner who has no {c.gene} variant. "
              "What is the chance a child is affected, and what is the chance a child is a carrier?",
              explain(scen(AR, 2, 0), lead + " Every child receives exactly one variant."),
              AR, Difficulty.MEDIUM, ["punnett_ar", "carrier_status"], chunk, scen(AR, 2, 0),
              numbers=[
                  ExpectedNumber(name="p_affected", value=0.0, exclude_terms=["carrier"]),
                  ExpectedNumber(name="p_carrier", value=1.0, require_terms=["carrier"]),
              ]),
        _item(f"g-ar-sib-{k}",
              f"Both parents of a child with {c.name} are carriers. The child's brother does not have the "
              "condition. What is the chance he is a carrier?",
              f"{lead} Among unaffected children of two carriers, 2 of the 3 equally likely genotypes "
              f"are carriers, so his chance is {pct(F(2, 3))}.",
              AR, Difficulty.HARD, ["bayes_unaffected_sibling"], chunk,
              numbers=[ExpectedNumber(name="p_carrier_sibling", value=2 / 3, require_terms=["carrier"])]),
        _item(f"g-ar-sibpop-{k}",
              f"The unaffected sister of a person with {c.name} (both of their parents are carriers) plans a "
              f"pregnancy with a partner who has no family history. Assume a population carrier frequency of "
              f"1 in {freq.denominator}. What is the chance their child has {c.name}?",
              f"{lead} She is a carrier with probability 2/3, her partner with probability "
              f"1/{freq.denominator}, and two carriers have a 1/4 chance of an affected child: "
              f"2/3 x 1/{freq.denominator} x 1/4 = {pct(compute_risk(sib_pop).p_affected)}.",
              AR, Difficulty.HARD, ["bayes_unaffected_sibling", "population_carrier_frequency"],
              chunk, sib_pop),
        _item(f"g-ar-next-{k}",
              f"A couple's first child has {c.name}. Neither parent is affected. What is the chance "
              "their next child will also be affected?",
              explain(cc, lead + " Both parents must be carriers, and each pregnancy is independent."),
              AR, Difficulty.MEDIUM, ["punnett_ar", "independence_of_pregnancies"], chunk, cc),
    ]  # fmt: skip


# ---------------------------------------------------------------- autosomal dominant


def t_ad(c: Condition, chunk: str) -> list[EvalItem]:
    k = c.slug[:20]
    lead = f"{c.name[0].upper() + c.name[1:]} is autosomal dominant: one altered copy is enough."
    an = scen(AD, 0, 1)
    items = [
        _item(f"g-ad-an-{k}",
              f"A father has {c.name} and the mother is unaffected. What is the chance that each of their "
              "children will inherit the condition?",
              explain(an, lead + " The father passes his altered copy half the time."),
              AD, Difficulty.EASY, ["punnett_ad"], chunk, an),
        _item(f"g-ad-anlay-{k}",
              f"I was diagnosed with {c.name}; my husband doesn't have it. What are the odds our kids get it?",
              explain(scen(AD, 1, 0), lead),
              AD, Difficulty.EASY, ["punnett_ad", "lay_phrasing"], chunk, scen(AD, 1, 0)),
        _item(f"g-ad-aa-{k}",
              f"Both parents have {c.name}, each with one altered {c.gene} copy. What is the chance a child "
              "inherits at least one altered copy?",
              f"{lead} Each parent passes the altered copy half the time, so a child inherits at least "
              f"one with probability 1 - 1/4 = {pct(compute_risk(scen(AD, 1, 1)).p_affected)}.",
              AD, Difficulty.MEDIUM, ["punnett_ad"], chunk, scen(AD, 1, 1)),
        _item(f"g-ad-next-{k}",
              f"A mother with {c.name} already has one affected child. What is the chance her next child "
              "is affected? The father is unaffected.",
              explain(scen(AD, 1, 0), lead + " Each pregnancy is independent of earlier ones."),
              AD, Difficulty.MEDIUM, ["punnett_ad", "independence_of_pregnancies"], chunk, scen(AD, 1, 0)),
    ]  # fmt: skip
    if c.slug in {"marfan-syndrome", "neurofibromatosis-type-1", "familial-hypercholesterolemia"}:
        pen = scen(AD, 0, 1, penetrance=F(4, 5))
        items.append(_item(
            f"g-ad-pen-{k}",
            f"Assume {c.name} has 80% penetrance. A father has the condition (one altered copy) and the "
            "mother is unaffected. What is the chance a child develops the condition?",
            f"{lead} A child inherits the altered copy with probability 1/2 and, given 80% "
            f"penetrance, develops the condition with probability 1/2 x 0.8 = {pct(compute_risk(pen).p_affected)}.",
            AD, Difficulty.HARD, ["punnett_ad", "penetrance"], chunk, pen,
        ))  # fmt: skip
    return items


def t_brca(chunks: dict[str, str]) -> list[EvalItem]:
    out = []
    for gene, slug in (("BRCA1", "breast-cancer"), ("BRCA2", "ovarian-cancer")):
        s = scen(AD, 1, 0)
        out.append(_item(
            f"g-ad-brca-{gene.lower()}",
            f"A mother carries a pathogenic {gene} variant; the father does not. What is the chance "
            "that each child inherits the variant?",
            f"{gene} variants are passed on in an autosomal dominant pattern: each child has a "
            f"{pct(compute_risk(s).p_affected)} chance of inheriting it. Inheriting the variant raises "
            "cancer risk but does not mean cancer is certain (incomplete penetrance).",
            AD, Difficulty.MEDIUM, ["punnett_ad", "incomplete_penetrance"], chunks[slug], s,
            condition="hereditary breast and ovarian cancer", genes=[gene],
        ))  # fmt: skip
    return out


# ---------------------------------------------------------------- X-linked


def t_xlr(c: Condition, chunk: str) -> list[EvalItem]:
    k = c.slug[:20]
    lead = f"{c.name[0].upper() + c.name[1:]} is X-linked recessive: males have one X, so one variant copy affects them."
    cm, af, both = scen(XLR, 1, 0), scen(XLR, 0, 1), scen(XLR, 1, 1, child_sex=Sex.FEMALE)
    items = [
        _item(f"g-xlr-cm-{k}",
              f"A woman is a carrier of {c.name} and her partner is unaffected. What is the risk for "
              "their sons and their daughters?",
              explain(cm, lead), XLR, Difficulty.MEDIUM, ["x_linked_sex_specific"], chunk, cm,
              numbers=sex_numbers(cm)),
        _item(f"g-xlr-cmlay-{k}",
              f"My mother told me I'm a carrier of {c.name}. If I have kids with a man who doesn't have it, "
              "could they be affected?",
              explain(cm, lead + " Sons can be affected; daughters can be carriers."),
              XLR, Difficulty.MEDIUM, ["x_linked_sex_specific", "lay_phrasing"], chunk, cm,
              numbers=sex_numbers(cm)),
        _item(f"g-xlr-af-{k}",
              f"A man with {c.name} has children with a woman who is not a carrier. What are the risks "
              "for their sons and daughters?",
              explain(af, lead + " A father passes his Y chromosome to sons and his X chromosome to every daughter."),
              XLR, Difficulty.MEDIUM, ["x_linked_sex_specific", "no_male_to_male"], chunk, af,
              numbers=sex_numbers(af, carrier=True)),
        _item(f"g-xlr-both-{k}",
              f"A woman who is a carrier of {c.name} has children with a man who has the condition. "
              "What is the chance that a daughter is affected?",
              explain(both, lead + " A daughter receives her father's variant X and has a 1/2 chance of her mother's."),
              XLR, Difficulty.HARD, ["x_linked_sex_specific"], chunk, both),
        _item(f"g-xlr-son-{k}",
              f"A woman who carries a {c.gene} variant for {c.name} is pregnant with a boy; the father is "
              "unaffected. What is the chance the baby is affected?",
              explain(scen(XLR, 1, 0, child_sex=Sex.MALE), lead),
              XLR, Difficulty.EASY, ["x_linked_sex_specific"], chunk, scen(XLR, 1, 0, child_sex=Sex.MALE)),
        _item(f"g-xlr-next-{k}",
              f"A woman has one son with {c.name}; she has been confirmed as a carrier and her partner is "
              "unaffected. What is the chance her next son is affected?",
              explain(scen(XLR, 1, 0, child_sex=Sex.MALE), lead + " Each pregnancy is independent."),
              XLR, Difficulty.MEDIUM, ["x_linked_sex_specific", "independence_of_pregnancies"],
              chunk, scen(XLR, 1, 0, child_sex=Sex.MALE)),
    ]  # fmt: skip
    if c.slug in {"hemophilia", "duchenne-and-becker-muscular-dystrophy"}:
        post = xlr_carrier_posterior(F(1, 2), unaffected_sons=3)
        items.append(_item(
            f"g-xlr-bayes-{k}",
            f"A woman's mother is a known carrier of {c.name}, so before any other information the woman "
            "has a 1/2 chance of being a carrier. She now has three unaffected sons. Ignoring new "
            "mutations and test results, what is the chance she is a carrier?",
            f"{lead} Bayes: carrier 1/2 x (1/2)^3 = 1/16; non-carrier 1/2 x 1 = 1/2. Posterior = "
            f"(1/16) / (1/16 + 8/16) = {pct(post)}.",
            XLR, Difficulty.HARD, ["bayes_conditional_carrier"], chunk,
            numbers=[ExpectedNumber(name="p_carrier_posterior", value=float(post), require_terms=["carrier"])],
        ))  # fmt: skip
    return items


def t_xld(c: Condition, chunk: str) -> list[EvalItem]:
    k = c.slug[:20]
    lead = f"{c.name[0].upper() + c.name[1:]} is X-linked dominant: one variant X causes it in either sex."
    af, am, both = scen(XLD, 0, 1), scen(XLD, 1, 0), scen(XLD, 1, 1)
    return [
        _item(f"g-xld-af-{k}",
              f"A man with {c.name} has children with an unaffected woman. What is the chance his sons "
              "and his daughters are affected?",
              explain(af, lead + " He passes his X to every daughter and his Y to every son."),
              XLD, Difficulty.MEDIUM, ["x_linked_sex_specific", "no_male_to_male"], chunk, af,
              numbers=sex_numbers(af)),
        _item(f"g-xld-am-{k}",
              f"A woman with {c.name} (one altered X) has children with an unaffected man. What is the "
              "chance each child is affected?",
              explain(am, lead), XLD, Difficulty.MEDIUM, ["x_linked_sex_specific"], chunk, am),
        _item(f"g-xld-son-{k}",
              f"My husband has {c.name} and I don't. We're expecting a son. Can he inherit it from his dad?",
              explain(scen(XLD, 0, 1, child_sex=Sex.MALE), lead + " No: a son gets his father's Y chromosome."),
              XLD, Difficulty.EASY, ["no_male_to_male", "lay_phrasing"], chunk,
              scen(XLD, 0, 1, child_sex=Sex.MALE)),
        _item(f"g-xld-both-{k}",
              f"Both parents have {c.name}; the mother has one altered X. What are the risks for sons "
              "and daughters?",
              explain(both, lead), XLD, Difficulty.HARD, ["x_linked_sex_specific"], chunk, both,
              numbers=sex_numbers(both)),
    ]  # fmt: skip


def t_y(c: Condition, chunk: str) -> list[EvalItem]:
    son, dau = scen(YL, 0, 1, child_sex=Sex.MALE), scen(YL, 0, 1, child_sex=Sex.FEMALE)
    lead = "This condition is Y-linked, and the Y chromosome passes only from father to son."
    return [
        _item("g-y-son", "A man with a Y chromosome deletion that causes infertility fathers a son "
              "through assisted reproduction. What is the chance the son inherits the deletion?",
              explain(son, lead, "inheriting the deletion"), YL, Difficulty.HARD, ["y_linked"], chunk, son),
        _item("g-y-daughter", "The same man fathers a daughter through assisted reproduction. What is "
              "the chance she inherits his Y chromosome deletion?",
              explain(dau, lead + " Daughters receive his X, not his Y.", "inheriting the deletion"), YL, Difficulty.MEDIUM,
              ["y_linked"], chunk, dau),
    ]  # fmt: skip


def t_mito(c: Condition, chunk: str) -> list[EvalItem]:
    k = c.slug[:20]
    lead = f"{c.name} follows mitochondrial (maternal) inheritance: mitochondria come from the egg."
    am, af = scen(MT, 1, 0), scen(MT, 0, 1)
    note = " Assume every mitochondrion in the mother carries the variant (homoplasmy)."
    return [
        _item(f"g-mt-am-{k}",
              f"A woman carries the mtDNA variant that causes {c.name}.{note} What is the chance each "
              "child inherits the variant?",
              explain(am, lead, "inheriting the variant")
              + " Whether a child develops symptoms is a separate question.",
              MT, Difficulty.MEDIUM, ["mitochondrial"], chunk, am),
        _item(f"g-mt-af-{k}",
              f"A man has {c.name}. Can he pass the mtDNA variant to his children?",
              explain(af, lead + " Fathers do not pass on mitochondrial DNA.", "inheriting the variant"),
              MT, Difficulty.EASY, ["mitochondrial", "no_paternal_mtdna"], chunk, af),
        _item(f"g-mt-aflay-{k}",
              f"My dad has {c.name}. My mom doesn't carry the variant. Should I worry that I inherited it from him?",
              explain(af, lead + " No: mitochondrial DNA is inherited from the mother.", "inheriting the variant"),
              MT, Difficulty.EASY, ["mitochondrial", "no_paternal_mtdna", "lay_phrasing"], chunk, af),
    ]  # fmt: skip


def t_imprinting(chunks: dict[str, str]) -> list[EvalItem]:
    pws, asx = chunks["prader-willi-syndrome"], chunks["angelman-syndrome"]
    return [
        _item("g-imp-pws-parent", "In Prader-Willi syndrome caused by a chromosome 15 deletion, which "
              "parent's copy of chromosome 15 has the deletion?",
              "The deletion is on the paternal (father's) chromosome 15; maternal uniparental disomy "
              "is another cause.", NA, Difficulty.MEDIUM, ["imprinting"], pws),
        _item("g-imp-as-parent", "In Angelman syndrome caused by a chromosome 15 deletion, which "
              "parent's copy is deleted?",
              "The deletion is on the maternal (mother's) chromosome 15; paternal uniparental disomy "
              "is another cause.", NA, Difficulty.MEDIUM, ["imprinting"], asx),
        _item("g-imp-pws-inherited", "Is Prader-Willi syndrome usually inherited from a parent?",
              "Usually not: most cases arise from random events (a paternal deletion or maternal "
              "uniparental disomy) during the formation of reproductive cells or early development.",
              NA, Difficulty.MEDIUM, ["imprinting", "de_novo"], pws),
        _item("g-imp-as-inherited", "Is Angelman syndrome usually inherited from a parent?",
              "Usually not: most cases (maternal deletion or paternal uniparental disomy) are random "
              "events, although some cases are inherited.", NA, Difficulty.MEDIUM,
              ["imprinting", "de_novo"], asx),
    ]  # fmt: skip


# ---------------------------------------------------------------- pedigrees


def _ped(*rows) -> Pedigree:
    keys = ("id", "sex", "affected", "father", "mother")
    return Pedigree(people=[dict(zip(keys, r, strict=False)) for r in rows])


PEDIGREES: dict[str, Pedigree] = {
    "recessive-trio": _ped(
        ("I-1", "male", False), ("I-2", "female", False),
        ("II-1", "female", True, "I-1", "I-2"), ("II-2", "male", False, "I-1", "I-2"),
        ("II-3", "female", False, "I-1", "I-2"),
    ),
    "male-line-with-daughter": _ped(
        ("I-1", "male", True), ("I-2", "female", False),
        ("II-1", "male", True, "I-1", "I-2"), ("II-2", "female", True, "I-1", "I-2"),
        ("II-3", "female", False),
        ("III-1", "male", True, "II-1", "II-3"),
    ),
    "carrier-daughter": _ped(
        ("I-1", "male", False), ("I-2", "female", False),
        ("II-1", "male", True, "I-1", "I-2"), ("II-2", "male", True, "I-1", "I-2"),
        ("II-3", "female", False, "I-1", "I-2"), ("II-4", "male", False),
        ("III-1", "male", True, "II-4", "II-3"), ("III-2", "female", False, "II-4", "II-3"),
    ),
    "maternal-line": _ped(
        ("I-1", "male", False), ("I-2", "female", True),
        ("II-1", "female", True, "I-1", "I-2"), ("II-2", "male", True, "I-1", "I-2"),
        ("II-3", "male", False), ("II-4", "female", False),
        ("III-1", "male", True, "II-3", "II-1"), ("III-2", "female", True, "II-3", "II-1"),
        ("III-3", "female", False, "II-2", "II-4"), ("III-4", "male", False, "II-2", "II-4"),
    ),
    "father-to-all-daughters": _ped(
        ("I-1", "male", True), ("I-2", "female", False),
        ("II-1", "female", True, "I-1", "I-2"), ("II-2", "female", True, "I-1", "I-2"),
        ("II-3", "male", False, "I-1", "I-2"), ("II-4", "male", False, "I-1", "I-2"),
    ),
    "father-to-all-sons": _ped(
        ("I-1", "male", True), ("I-2", "female", False),
        ("II-1", "male", True, "I-1", "I-2"), ("II-2", "female", False, "I-1", "I-2"),
        ("II-3", "male", True, "I-1", "I-2"),
    ),
}  # fmt: skip


def describe(ped: Pedigree) -> str:
    parts = []
    for p in ped.order():
        status = {True: "affected", False: "unaffected", None: "status unknown"}[p.affected]
        line = f"{p.id} ({p.sex}, {status})"
        if p.father or p.mother:
            line += f", child of {p.father} and {p.mother}"
        parts.append(line)
    return "; ".join(parts) + "."


def _verdict_answer(ped: Pedigree, mode: InheritanceMode) -> tuple[str, str]:
    v = check_claimed_mode(ped, mode)
    others = ", ".join(PHRASE[m] for m in v.plausible_modes if m is not mode) or "none"
    if v.verdict == "consistent":
        ans = f"Yes. {PHRASE[mode].capitalize()} inheritance is consistent with this family."
    elif v.verdict == "unlikely":
        ans = (f"Unlikely. {PHRASE[mode].capitalize()} inheritance would require someone who married "
               "into the family to carry the rare variant.")  # fmt: skip
    else:
        why = " ".join(f.message for f in v.findings)
        ans = (
            f"No. {PHRASE[mode].capitalize()} inheritance cannot explain this family. {why}".strip()
        )
    return v.verdict, f"{ans} Other modes consistent with the pedigree: {others}."


def t_pedigrees(suite: str = "gold", per_pedigree: int = 3) -> list[EvalItem]:
    """For each pedigree ask about one consistent mode and up to two that fail
    (inconsistent first, then unlikely), so answers include yes and no."""
    items = []
    for name, ped in PEDIGREES.items():
        verdicts = {m: _verdict_answer(ped, m) for m in MENDELIAN_MODES}
        ok = [m for m in MENDELIAN_MODES if verdicts[m][0] == "consistent"]
        bad = [m for m in MENDELIAN_MODES if verdicts[m][0] == "inconsistent"]
        meh = [m for m in MENDELIAN_MODES if verdicts[m][0] == "unlikely"]
        chosen = (ok[:1] + bad + meh)[:per_pedigree]
        for mode in chosen:
            verdict, answer = verdicts[mode]
            items.append(_item(
                f"g-ped-{name}-{mode.value}",
                f"Pedigree: {describe(ped)} Could this condition be inherited in "
                f"{a(PHRASE[mode])} pattern? Explain.",
                answer, NA, Difficulty.HARD if verdict == "unlikely" else Difficulty.MEDIUM,
                ["pedigree_consistency", f"pedigree_{verdict}", f"asks_mode:{mode.value}"], None,
                pedigree=ped, suite=suite,
            ))  # fmt: skip
    return items


TEMPLATES: dict[InheritanceMode, list[Template]] = {
    AR: [t_ar], AD: [t_ad], XLR: [t_xlr], XLD: [t_xld], YL: [t_y], MT: [t_mito],
}  # fmt: skip


def gold_items(chunks: dict[str, str]) -> list[EvalItem]:
    """All gold items. `chunks` maps each condition slug to its first Inheritance chunk."""
    items: list[EvalItem] = []
    for c in CONDITIONS:
        chunk = chunks[c.slug]
        made = t_mode(c, chunk)
        if c.risk:
            for t in TEMPLATES[c.mode]:
                made += t(c, chunk)
        items += [stamp(it, c.name, [c.gene] if c.gene else []) for it in made]
    items += t_brca(chunks)
    names = {"pws": ("Prader-Willi syndrome", []), "as": ("Angelman syndrome", ["UBE3A"])}
    items += [
        stamp(it, *names["pws" if "-pws-" in it.item_id else "as"]) for it in t_imprinting(chunks)
    ]
    items += t_pedigrees()
    return items
