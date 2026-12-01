"""Retrieval strategies built from LangChain retrievers.

similarity  - FAISS vector search
mmr         - Max Marginal Relevance (diverse results)
hybrid      - EnsembleRetriever(BM25 + FAISS) with Reciprocal Rank Fusion
multi_query - MultiQueryRetriever: LLM rewrites the question N ways, union of results
hyde        - Hypothetical Document Embeddings (custom BaseRetriever)
+ optional DocumentCompressorPipeline (redundancy + relevance filter) and LongContextReorder
"""
import time
from dataclasses import dataclass, field

import numpy as np
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers.document_compressors import DocumentCompressorPipeline, EmbeddingsFilter
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_community.document_transformers import EmbeddingsRedundantFilter, LongContextReorder
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from .store import LibraryStore, tokenize

MODES = ("similarity", "mmr", "hybrid", "multi_query", "hyde")
LLM_MODES = ("multi_query", "hyde")


@dataclass
class RetrievalSettings:
    mode: str = "hybrid"
    k: int = 6
    fetch_k: int = 24
    mmr_lambda: float = 0.5
    vector_weight: float = 0.55
    compress: bool = False
    reorder: bool = False
    doc_ids: set[str] | None = None


@dataclass
class RetrievalTrace:
    steps: list[dict] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    hypothetical: str | None = None

    def add(self, name: str, ms: float, **detail):
        self.steps.append({"name": name, "ms": round(ms), **detail})


MULTI_QUERY_PROMPT = PromptTemplate.from_template(
    "You help a search engine. Rewrite the question below into 3 different search queries that "
    "use different vocabulary (synonyms, specific terms, broader phrasing). "
    "Output one query per line, no numbering, nothing else.\n\nQuestion: {question}"
)

HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Write a short, factual-sounding passage (4-6 sentences) that would answer the question, "
               "as if it were an excerpt from a reference document. Do not hedge or mention uncertainty."),
    ("human", "{question}"),
])


class HyDERetriever(BaseRetriever):
    """Embeds an LLM-written hypothetical answer instead of the raw question."""

    store: LibraryStore
    llm: BaseChatModel
    k: int = 6
    doc_ids: set[str] | None = None
    trace: RetrievalTrace | None = None

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hypo = (HYDE_PROMPT | self.llm | StrOutputParser()).invoke(
            {"question": query}, config={"callbacks": run_manager.get_child()}
        )
        if self.trace is not None:
            self.trace.hypothetical = hypo
        vec = self.store.emb.embed_query(f"{query}\n{hypo}")
        kw = {"k": self.k}
        if self.doc_ids is not None:
            ids = self.doc_ids
            kw.update(filter=lambda md: md.get("doc_id") in ids, fetch_k=min(max(len(self.store.chunks), 50), 500))
        return self.store.vs.similarity_search_by_vector(vec, **kw)


def _vector_retriever(store: LibraryStore, s: RetrievalSettings, k: int, mmr: bool = False):
    kw: dict = {"k": k}
    if s.doc_ids is not None:
        ids = s.doc_ids
        kw["filter"] = lambda md: md.get("doc_id") in ids
        kw["fetch_k"] = min(max(len(store.chunks), 50), 500)
    if mmr:
        kw["fetch_k"] = max(kw.get("fetch_k", 0), s.fetch_k)
        kw["lambda_mult"] = s.mmr_lambda
        return store.vs.as_retriever(search_type="mmr", search_kwargs=kw)
    return store.vs.as_retriever(search_type="similarity", search_kwargs=kw)


def _hybrid(store: LibraryStore, s: RetrievalSettings, k: int):
    vec = _vector_retriever(store, s, k)
    bm25 = store.bm25(s.doc_ids, k)
    if bm25 is None:
        return vec
    w = min(max(s.vector_weight, 0.0), 1.0)
    return EnsembleRetriever(retrievers=[vec, bm25], weights=[w, 1 - w], id_key="chunk_id")


def build_retriever(store: LibraryStore, s: RetrievalSettings, llm: BaseChatModel | None, trace: RetrievalTrace):
    mode = s.mode if (s.mode not in LLM_MODES or llm is not None) else "hybrid"
    if mode == "similarity":
        return _vector_retriever(store, s, s.k)
    if mode == "mmr":
        return _vector_retriever(store, s, s.k, mmr=True)
    if mode == "multi_query":
        def record(lines: list[str]) -> list[str]:
            lines = [l.strip(" -•\t") for l in lines if l.strip()][:4]
            trace.queries.extend(lines)
            return lines

        chain = MULTI_QUERY_PROMPT | llm | StrOutputParser() | RunnableLambda(lambda t: t.split("\n")) | RunnableLambda(record)
        return MultiQueryRetriever(retriever=_hybrid(store, s, max(3, s.k // 2 + 1)), llm_chain=chain, include_original=True)
    if mode == "hyde":
        return HyDERetriever(store=store, llm=llm, k=s.k, doc_ids=s.doc_ids, trace=trace)
    return _hybrid(store, s, s.k)


def _score(store: LibraryStore, query: str, docs: list[Document], doc_ids: set[str] | None) -> None:
    """Attach cosine (vector) and normalised BM25 (keyword) scores for the evidence panel."""
    if not docs:
        return
    q = np.asarray(store.emb.embed_query(query), dtype="float32")
    q /= np.linalg.norm(q) or 1.0
    vecs = store.vector_for([d.metadata["chunk_id"] for d in docs])
    bm = store.bm25(doc_ids, 4)
    kw_scores: dict[str, float] = {}
    if bm is not None:
        raw = bm.vectorizer.get_scores(tokenize(query))
        top = float(max(raw)) if len(raw) else 0.0
        for d, sc in zip(bm.docs, raw):
            kw_scores[d.metadata["chunk_id"]] = float(sc) / top if top > 0 else 0.0
    for d in docs:
        cid = d.metadata["chunk_id"]
        v = vecs.get(cid)
        d.metadata["scores"] = {
            "vector": round(float(np.dot(q, v)), 4) if v is not None else None,
            "keyword": round(kw_scores.get(cid, 0.0), 4),
        }


def retrieve(store: LibraryStore, s: RetrievalSettings, query: str, llm: BaseChatModel | None = None,
             trace: RetrievalTrace | None = None, callbacks: list | None = None) -> list[Document]:
    trace = trace or RetrievalTrace()
    if store.vs is None or not query.strip():
        return []
    t0 = time.perf_counter()
    retriever = build_retriever(store, s, llm, trace)
    docs = retriever.invoke(query, config={"callbacks": callbacks or []})
    # unique, copied (never mutate the stored Documents)
    seen, uniq = set(), []
    for d in docs:
        cid = d.metadata.get("chunk_id")
        if cid in seen or (s.doc_ids is not None and d.metadata.get("doc_id") not in s.doc_ids):
            continue
        seen.add(cid)
        uniq.append(Document(page_content=d.page_content, metadata=dict(d.metadata)))
    label = {"similarity": "Vector search", "mmr": "MMR search", "hybrid": "Hybrid BM25 + vector",
             "multi_query": "Multi-query expansion", "hyde": "HyDE search"}.get(s.mode, s.mode)
    trace.add(label, (time.perf_counter() - t0) * 1000, found=len(uniq), mode=s.mode)

    _score(store, query, uniq, s.doc_ids)
    if s.mode == "multi_query":  # union is unordered - rank it by blended score
        uniq.sort(key=lambda d: -(0.6 * (d.metadata["scores"]["vector"] or 0) + 0.4 * d.metadata["scores"]["keyword"]))
    uniq = uniq[: s.k]

    if s.compress and uniq:
        t1 = time.perf_counter()
        threshold = 0.5 if store.embed_info["backend"] == "fastembed" else 0.04
        pipeline = DocumentCompressorPipeline(transformers=[
            EmbeddingsRedundantFilter(embeddings=store.emb, similarity_threshold=0.97),
            EmbeddingsFilter(embeddings=store.emb, similarity_threshold=threshold),
        ])
        kept = list(pipeline.compress_documents(uniq, query))
        kept_ids = {d.metadata["chunk_id"] for d in kept}
        note = None
        if not kept_ids:
            kept_ids = {d.metadata["chunk_id"] for d in uniq[:2]}
            note = "filter removed everything - kept top 2"
        before = len(uniq)
        uniq = [d for d in uniq if d.metadata["chunk_id"] in kept_ids]
        trace.add("Contextual compression", (time.perf_counter() - t1) * 1000, before=before, after=len(uniq), note=note)

    for rank, d in enumerate(uniq, 1):
        d.metadata["rank"] = rank
    return uniq


def order_for_context(docs: list[Document], reorder: bool) -> list[Document]:
    """LongContextReorder puts the strongest chunks at the edges ("lost in the middle" fix)."""
    return list(LongContextReorder().transform_documents(docs)) if reorder and len(docs) > 2 else docs
