"""Embedding backends.

Primary: FastEmbed (ONNX bge-small, ~130 MB, no torch) -> fits Render free tier.
Fallback: a hashing embedder that needs no download, so the app never fails to boot.
"""
import hashlib
import logging
import math
import re

from langchain_core.embeddings import Embeddings

from . import config

log = logging.getLogger("marginalia.embeddings")
_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbeddings(Embeddings):
    """Hashed unigrams + bigrams, L2-normalised. Lexical-only, but deterministic and offline."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = _TOKEN.findall(text.lower())
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 9) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def load_embeddings() -> tuple[Embeddings, dict]:
    if config.EMBEDDINGS_BACKEND == "fastembed":
        try:
            from langchain_community.embeddings import FastEmbedEmbeddings

            emb = FastEmbedEmbeddings(
                model_name=config.EMBED_MODEL,
                cache_dir=str(config.EMBED_CACHE),
                batch_size=32,
                threads=2,
            )
            dim = len(emb.embed_query("warm up"))
            return emb, {"backend": "fastembed", "model": config.EMBED_MODEL, "dim": dim, "warning": None}
        except Exception as exc:  # network blocked, disk full, etc.
            log.warning("FastEmbed unavailable (%s) - using hashing fallback", exc)
            warning = f"Semantic model failed to load ({type(exc).__name__}); using keyword-hash embeddings."
    else:
        warning = None
    emb = HashingEmbeddings()
    return emb, {"backend": "hashing", "model": "hashing-768", "dim": emb.dim, "warning": warning}
