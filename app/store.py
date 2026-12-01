"""Library store: document registry + FAISS vector store + BM25 keyword index.

Chunks are persisted as JSON so the FAISS index can always be rebuilt
(e.g. when the embedding backend changes or the index file is missing).
"""
import json
import logging
import re
import threading
import time
from pathlib import Path

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from . import config

log = logging.getLogger("marginalia.store")

_STOP = set(
    "a an the and or of to in on for with by is are was were be been it this that these those as at from "
    "what which who whom how why when where do does did can could should would will shall may might "
    "i me my we our you your he she they them their its into about than then so if not no".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


class LibraryStore:
    def __init__(self, embeddings, embed_info: dict):
        self.emb = embeddings
        self.embed_info = embed_info
        self.lock = threading.RLock()
        self.docs: dict[str, dict] = {}
        self.chunks: dict[str, Document] = {}
        self.vs: FAISS | None = None
        self.version = 0
        self._bm25: dict = {}
        self._load()

    # ---------- persistence ----------
    @property
    def _paths(self):
        d = config.DATA_DIR
        return d / "docs.json", d / "chunks.json", d / "index_meta.json"

    def _load(self):
        docs_p, chunks_p, meta_p = self._paths
        if docs_p.exists():
            self.docs = json.loads(docs_p.read_text())
            for d in self.docs.values():  # anything mid-flight when we died is not coming back
                if d.get("status") == "indexing":
                    d["status"] = "error"
                if d.get("brief_status") == "pending":
                    d["brief_status"] = "idle"
        if chunks_p.exists():
            for c in json.loads(chunks_p.read_text()):
                self.chunks[c["metadata"]["chunk_id"]] = Document(page_content=c["text"], metadata=c["metadata"])
        if not self.chunks:
            return
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        same_model = meta.get("model") == self.embed_info["model"]
        if same_model and (config.INDEX_DIR / "index.faiss").exists():
            try:
                self.vs = FAISS.load_local(str(config.INDEX_DIR), self.emb, allow_dangerous_deserialization=True)
                log.info("Loaded FAISS index with %d chunks", len(self.chunks))
                return
            except Exception as exc:
                log.warning("Index load failed (%s); rebuilding", exc)
        log.info("Rebuilding FAISS index for %d chunks", len(self.chunks))
        self._rebuild_index()
        self.save()

    def _rebuild_index(self):
        docs = list(self.chunks.values())
        self.vs = None
        if docs:
            self.vs = FAISS.from_documents(docs, self.emb, ids=[d.metadata["chunk_id"] for d in docs], normalize_L2=True)

    def save(self):
        with self.lock:
            docs_p, chunks_p, meta_p = self._paths
            docs_p.write_text(json.dumps(self.docs, indent=1))
            chunks_p.write_text(json.dumps([{"text": c.page_content, "metadata": c.metadata} for c in self.chunks.values()]))
            meta_p.write_text(json.dumps({"model": self.embed_info["model"], "saved": time.time()}))
            if self.vs is not None:
                self.vs.save_local(str(config.INDEX_DIR))
            else:
                for f in config.INDEX_DIR.glob("*"):
                    f.unlink(missing_ok=True)

    # ---------- registry ----------
    def register(self, meta: dict):
        with self.lock:
            self.docs[meta["id"]] = meta
            self.version += 1

    def update_doc(self, doc_id: str, **fields):
        with self.lock:
            if doc_id in self.docs:
                self.docs[doc_id].update(fields)

    def list_docs(self) -> list[dict]:
        with self.lock:
            return sorted(self.docs.values(), key=lambda d: d.get("created", 0), reverse=True)

    # ---------- indexing ----------
    def add_chunks(self, doc_id: str, chunks: list[Document]):
        if not chunks:
            raise ValueError("No extractable text found in this source.")
        texts = [c.page_content for c in chunks]
        vectors = self.emb.embed_documents(texts)  # slow part, outside the lock
        with self.lock:
            ids = [c.metadata["chunk_id"] for c in chunks]
            pairs = list(zip(texts, vectors))
            metas = [c.metadata for c in chunks]
            if self.vs is None:
                self.vs = FAISS.from_embeddings(pairs, self.emb, metadatas=metas, ids=ids, normalize_L2=True)
            else:
                self.vs.add_embeddings(pairs, metadatas=metas, ids=ids)
            for c in chunks:
                self.chunks[c.metadata["chunk_id"]] = c
            self.version += 1
            self._bm25.clear()

    def remove_chunks(self, doc_id: str):
        with self.lock:
            ids = [cid for cid, c in self.chunks.items() if c.metadata["doc_id"] == doc_id]
            for cid in ids:
                self.chunks.pop(cid, None)
            if ids and self.vs is not None:
                if self.chunks:
                    self.vs.delete(ids)
                else:
                    self.vs = None
            self.version += 1
            self._bm25.clear()

    def delete_doc(self, doc_id: str):
        with self.lock:
            self.remove_chunks(doc_id)
            meta = self.docs.pop(doc_id, None)
        if meta:
            for p in (config.RAW_DIR / f"{doc_id}.json", Path(meta.get("path") or "")):
                if p and p.is_file():
                    p.unlink(missing_ok=True)
        self.save()

    # ---------- raw pages (for re-chunking & the chunking studio) ----------
    @staticmethod
    def save_pages(doc_id: str, pages: list[Document]):
        (config.RAW_DIR / f"{doc_id}.json").write_text(
            json.dumps([{"text": p.page_content, "metadata": p.metadata} for p in pages])
        )

    @staticmethod
    def load_pages(doc_id: str) -> list[Document]:
        p = config.RAW_DIR / f"{doc_id}.json"
        if not p.exists():
            return []
        return [Document(page_content=x["text"], metadata=x["metadata"]) for x in json.loads(p.read_text())]

    # ---------- retrieval helpers ----------
    def ready_doc_ids(self) -> set[str]:
        with self.lock:
            return {d["id"] for d in self.docs.values() if d.get("status") == "ready"}

    def scoped_chunks(self, doc_ids: set[str] | None) -> list[Document]:
        with self.lock:
            return [c for c in self.chunks.values() if doc_ids is None or c.metadata["doc_id"] in doc_ids]

    def bm25(self, doc_ids: set[str] | None, k: int) -> BM25Retriever | None:
        key = (self.version, frozenset(doc_ids) if doc_ids else None)
        with self.lock:
            r = self._bm25.get(key)
            if r is None:
                docs = self.scoped_chunks(doc_ids)
                if not docs:
                    return None
                r = BM25Retriever.from_documents(docs, preprocess_func=tokenize)
                self._bm25 = {key: r}
            r.k = k
            return r

    def vector_for(self, chunk_ids: list[str]) -> dict[str, np.ndarray]:
        """Pull the stored (normalised) vectors back out of FAISS for score display."""
        out = {}
        with self.lock:
            if self.vs is None:
                return out
            rev = {v: k for k, v in self.vs.index_to_docstore_id.items()}
            for cid in chunk_ids:
                i = rev.get(cid)
                if i is not None:
                    out[cid] = self.vs.index.reconstruct(int(i))
        return out
