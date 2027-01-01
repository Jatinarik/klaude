"""What the default corpus contains. Chosen to cover every inheritance mode and the
special topics in the spec (penetrance, anticipation, imprinting, de novo, mosaicism)."""

from __future__ import annotations

# MedlinePlus Genetics condition slugs -> the topic each one is here to cover.
CONDITIONS: dict[str, str] = {
    "cystic-fibrosis": "autosomal recessive",
    "sickle-cell-disease": "autosomal recessive",
    "tay-sachs-disease": "autosomal recessive",
    "phenylketonuria": "autosomal recessive",
    "beta-thalassemia": "autosomal recessive",
    "spinal-muscular-atrophy": "autosomal recessive",
    "hereditary-hemochromatosis": "autosomal recessive, reduced penetrance",
    "huntington-disease": "autosomal dominant, anticipation",
    "marfan-syndrome": "autosomal dominant",
    "achondroplasia": "autosomal dominant, mostly de novo",
    "neurofibromatosis-type-1": "autosomal dominant, variable expressivity",
    "familial-hypercholesterolemia": "autosomal dominant, semi-dominant",
    "myotonic-dystrophy": "autosomal dominant, anticipation",
    "breast-cancer": "BRCA1/BRCA2, incomplete penetrance",
    "ovarian-cancer": "BRCA1/BRCA2, incomplete penetrance",
    "hemophilia": "X-linked recessive",
    "duchenne-and-becker-muscular-dystrophy": "X-linked recessive",
    "color-vision-deficiency": "X-linked recessive",
    "glucose-6-phosphate-dehydrogenase-deficiency": "X-linked recessive",
    "fragile-x-syndrome": "X-linked, repeat expansion",
    "x-linked-hypophosphatemia": "X-linked dominant",
    "rett-syndrome": "X-linked dominant, mostly de novo",
    "y-chromosome-infertility": "Y-linked",
    "mitochondrial-encephalomyopathy-lactic-acidosis-and-stroke-like-episodes": "mitochondrial",
    "leber-hereditary-optic-neuropathy": "mitochondrial, reduced penetrance",
    "prader-willi-syndrome": "imprinting",
    "angelman-syndrome": "imprinting",
}

# Gene symbols for MedlinePlus gene pages and ClinVar variant summaries.
GENES: list[str] = [
    "CFTR", "HBB", "HEXA", "PAH", "SMN1", "HFE",
    "HTT", "FBN1", "FGFR3", "NF1", "LDLR", "DMPK",
    "BRCA1", "BRCA2",
    "F8", "F9", "DMD", "G6PD", "FMR1", "PHEX", "MECP2",
    "MT-TL1", "MT-ND4", "UBE3A",
]  # fmt: skip

# ClinVar is mitochondrial-genome aware but MT- genes have few single-gene entries;
# fetch at most this many pathogenic variants per gene.
CLINVAR_VARIANTS_PER_GENE = 5
