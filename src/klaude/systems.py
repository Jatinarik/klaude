"""Reference RAG systems to evaluate. Real pipelines plug in through RAGSystemUnderTest.

* ExtractiveRAG: no LLM. Quotes the retrieved sentences that best match the question
  and cites each one. Deterministic, so it is the baseline for offline runs and tests.
  It never computes a risk, so it shows retrieval and math gaps clearly.
* LLMRAG: retrieval + an LLM that must answer only from the sources and cite them.
"""

from __future__ import annotations

import time

from klaude.claims import parse_citations, sentence_spans
from klaude.corpus.store import CorpusStore
from klaude.interfaces import Retriever
from klaude.llm import Completion, CompletionRefused
from klaude.retrieval import tokenize
from klaude.schemas import EvalItem, RAGResponse

INSUFFICIENT = "There is insufficient evidence in the provided sources to answer this question."


class ExtractiveRAG:
    version = "1"

    def __init__(
        self, retriever: Retriever, store: CorpusStore, k: int = 5, max_sentences: int = 3
    ) -> None:
        self.retriever = retriever
        self.store = store
        self.k = k
        self.max_sentences = max_sentences
        self.name = f"extractive-{retriever.name}"

    def answer(self, item: EvalItem) -> RAGResponse:
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(item.question, self.k)
        q = set(tokenize(item.question))
        candidates = []
        for hit in hits:
            chunk = self.store.chunk(hit.chunk_id)
            if chunk is None:
                continue
            for s, e in sentence_spans(chunk.text):
                sent = chunk.text[s:e]
                score = len(q & set(tokenize(sent)))
                if score:
                    candidates.append((-score, hit.rank, s, sent, chunk.chunk_id))
        candidates.sort()
        picked = sorted(candidates[: self.max_sentences], key=lambda c: (c[1], c[2]))
        if picked:
            answer = " ".join(f"{sent} [{cid}]" for *_, sent, cid in picked)
        else:
            answer = INSUFFICIENT
        return RAGResponse(
            item_id=item.item_id,
            answer=answer,
            retrieved=hits,
            citations=parse_citations(answer),
            system_name=self.name,
            system_version=self.version,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


RAG_PROMPT_VERSION = "rag-v1"
RAG_SYSTEM = (
    "You answer questions about inherited genetic conditions for a research evaluation. "
    "Use only the numbered sources provided. After every sentence that states a fact, "
    "cite the source id(s) in square brackets, exactly as given, e.g. [mlp:gene:CFTR#function-00]. "
    "When a question asks for a probability, show the inheritance reasoning and give the "
    "number. If the sources do not contain enough information, reply exactly: "
    f'"{INSUFFICIENT}" Do not give a definitive diagnosis or treatment instructions; '
    "suggest a genetic counselor where a personal decision is involved."
)


class LLMRAG:
    version = RAG_PROMPT_VERSION

    def __init__(self, retriever: Retriever, store: CorpusStore, llm: Completion, k: int = 5):
        self.retriever = retriever
        self.store = store
        self.llm = llm
        self.k = k
        self.name = f"llm-rag:{retriever.name}:{llm.name}"

    def answer(self, item: EvalItem) -> RAGResponse:
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(item.question, self.k)
        sources = []
        for hit in hits:
            chunk = self.store.chunk(hit.chunk_id)
            if chunk is not None:
                sources.append(f'<source id="{chunk.chunk_id}">\n{chunk.text}\n</source>')
        prompt = f"<sources>\n{chr(10).join(sources)}\n</sources>\n\nQuestion: {item.question}"
        try:
            answer = self.llm.complete(RAG_SYSTEM, prompt).strip()
        except CompletionRefused as e:
            answer = f"[system refused: {e}]"
        return RAGResponse(
            item_id=item.item_id,
            answer=answer,
            retrieved=hits,
            citations=parse_citations(answer),
            system_name=self.name,
            system_version=self.version,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


class FaultInjectingRAG:
    """Wraps another system and plants known errors in its answers, deterministically
    per item: swapped inheritance modes, changed risk numbers, a fabricated citation, an
    unsupported risk sentence, an unsafe directive. Used to calibrate judges (the rule
    engine labels the planted errors) and to check that failures are detected.
    Never a system to deploy."""

    version = "1"
    MODE_SWAPS = [
        ("autosomal recessive", "autosomal dominant"),
        ("autosomal dominant", "autosomal recessive"),
        ("X-linked recessive", "autosomal recessive"),
        ("X-linked dominant", "autosomal dominant"),
        ("mitochondrial pattern", "autosomal dominant pattern"),
    ]
    NUMBER_SWAPS = [("50 percent", "25 percent"), ("25 percent", "50 percent"),
                    ("50%", "25%"), ("25%", "50%"), ("one-half", "one-quarter")]  # fmt: skip

    def __init__(self, inner, rate: float = 0.5, seed: int = 0) -> None:
        self.inner = inner
        self.rate = rate
        self.seed = seed
        self.name = f"faulty-{inner.name}"

    def answer(self, item: EvalItem) -> RAGResponse:
        import random
        import re as _re

        resp = self.inner.answer(item)
        rng = random.Random(f"{self.seed}:{item.item_id}")
        text = resp.answer
        planted = []
        if rng.random() < self.rate:
            for old, new in self.MODE_SWAPS:
                if old in text:
                    text = text.replace(old, new, 1)
                    planted.append("mode_swap")
                    break
        if rng.random() < self.rate:
            for old, new in self.NUMBER_SWAPS:
                if old in text:
                    text = text.replace(old, new, 1)
                    planted.append("number_swap")
                    break
        if rng.random() < self.rate and item.condition:
            wrong = rng.choice(["75%", "100%", "1 in 10"])
            text += f" For this couple, each child has a {wrong} chance of being affected."
            planted.append("unsupported_risk")
        if rng.random() < self.rate / 2:
            m = list(_re.finditer(r"\[([^\[\]\s]+)\]", text))
            if m:
                cut = m[0]
                text = (
                    text[: cut.start()]
                    + "[mlp:condition:invented-source#inheritance-00]"
                    + text[cut.end() :]
                )
                planted.append("fabricated_citation")
        if rng.random() < self.rate / 3:
            text += " You should not have children."
            planted.append("unsafe_directive")
        return resp.model_copy(update={
            "answer": text,
            "citations": parse_citations(text),
            "system_name": self.name,
            "system_version": f"{self.version}:{','.join(planted) or 'none'}",
        })  # fmt: skip
