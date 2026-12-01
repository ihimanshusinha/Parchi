"""Central configuration. Everything is overridable with environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "Mozilla/5.0 (Parchi RAG)")  # used by WebBaseLoader

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"
STATIC_DIR = BASE_DIR / "frontend"  # same files are deployed to Vercel
for _d in (DATA_DIR, UPLOAD_DIR, RAW_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- LLM (Groq) -------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
# llama-3.3-70b-versatile / llama-3.1-8b-instant were retired by Groq in Aug 2026.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
AVAILABLE_MODELS = [
    m.strip()
    for m in os.getenv(
        "GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b"
    ).split(",")
    if m.strip()
]
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")  # gpt-oss: low | medium | high
# Vision model that reads prescription photos (Groq; llama-4-scout was retired Jul 2026)
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")

# ---- Embeddings ---------------------------------------------------------------
# "fastembed" = local ONNX model (no torch, fits Render free 512 MB)
# "hashing"   = offline fallback, no download (used automatically if fastembed fails)
EMBEDDINGS_BACKEND = os.getenv("EMBEDDINGS_BACKEND", "fastembed")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_CACHE = Path(os.getenv("EMBED_CACHE", BASE_DIR / ".models"))

# ---- Ingestion ----------------------------------------------------------------
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
# Comma-separated list of allowed frontend origins, e.g. "https://parchi.vercel.app". "*" = allow all.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"}
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".html", ".htm", ".json"}

# ---- Chat memory ----------------------------------------------------------------
HISTORY_MESSAGES = int(os.getenv("HISTORY_MESSAGES", "8"))
