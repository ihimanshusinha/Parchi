"""Download the embedding model at build time so the first request isn't slow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402

try:
    from fastembed import TextEmbedding

    TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.EMBED_CACHE))
    print(f"Cached {config.EMBED_MODEL} in {config.EMBED_CACHE}")
except Exception as exc:  # never fail the build; the app falls back gracefully
    print(f"WARNING: could not prefetch embedding model: {exc}")
