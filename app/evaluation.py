"""Retrieval Lab: synthesise a test set from your own chunks, then benchmark retrieval modes
(hit-rate@k, MRR, latency) side by side. No labelled data needed."""
import asyncio
import json
import random
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from . import config
from .llm import strip_think
from .retrieval import RetrievalSettings, retrieve
from .store import LibraryStore

QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Write ONE specific question that this passage answers and that a real user might ask. "
               "Use the passage's own concepts but not its exact sentence. Do not mention 'the passage' "
               "or 'the text'. Output only the question."),
    ("human", "Document: {title}\n\nPassage:\n{text}"),
])

TESTSET_PATH = config.DATA_DIR / "testset.json"


def load_testset() -> list[dict]:
    return json.loads(TESTSET_PATH.read_text()) if TESTSET_PATH.exists() else []


async def generate_testset(store: LibraryStore, llm: BaseChatModel, n: int, doc_ids: set[str] | None) -> list[dict]:
    pool = [c for c in store.scoped_chunks(doc_ids) if len(c.page_content) > 250]
    if not pool:
        raise ValueError("Need at least one indexed document with some substantial text.")
    random.seed(len(pool))
    picks = random.sample(pool, min(n, len(pool)))
    chain = QUESTION_PROMPT | llm | StrOutputParser()
    outs = await chain.abatch(
        [{"title": c.metadata["title"], "text": c.page_content[:1600]} for c in picks],
        config={"max_concurrency": 4},
        return_exceptions=True,
    )
    items = []
    for c, q in zip(picks, outs):
        if isinstance(q, Exception):
            continue
        q = strip_think(q).strip().strip('"')
        if q:
            items.append({"question": q, "chunk_id": c.metadata["chunk_id"], "title": c.metadata["title"],
                          "locator": c.metadata["locator"], "snippet": c.page_content[:220]})
    TESTSET_PATH.write_text(json.dumps(items, indent=1))
    return items


async def run_benchmark(store: LibraryStore, items: list[dict], modes: list[str], k: int, llm: BaseChatModel | None) -> dict:
    results = {}
    for mode in modes:
        s = RetrievalSettings(mode=mode, k=k)
        ranks, times = [], []
        for it in items:
            t0 = time.perf_counter()
            docs = await asyncio.to_thread(retrieve, store, s, it["question"], llm)
            times.append((time.perf_counter() - t0) * 1000)
            ids = [d.metadata["chunk_id"] for d in docs]
            ranks.append(ids.index(it["chunk_id"]) + 1 if it["chunk_id"] in ids else None)
        hits = [r for r in ranks if r]
        results[mode] = {
            "hit_rate": round(len(hits) / len(items), 3) if items else 0,
            "mrr": round(sum(1 / r for r in hits) / len(items), 3) if items else 0,
            "avg_ms": round(sum(times) / len(times)) if times else 0,
            "ranks": ranks,
        }
    return {"k": k, "n": len(items), "modes": results}
