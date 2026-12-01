"""Parchi - understand your prescription. FastAPI app: prescription-slip reader (vision), medicine
knowledge base (RAG), streaming chat with sources, research agent and a retrieval lab."""
import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from . import config
from .chains import (NOT_FOUND, STYLES, SourceCollector, make_agent, make_answer_chain, make_brief,
                     make_condenser, make_post_answer, number_sources, trim_history)
from .slip import (decode_schedule, explain_slip, knowledge_documents, match_medicine, prepare_images, read_slip,
                   slip_text)
from .verify import check_numbers
from .embeddings import load_embeddings
from .evaluation import generate_testset, load_testset, run_benchmark
from .ingest import SPLITTERS, load_file, load_text, load_url, preview_chunks, split_documents
from .llm import MissingKey, ThinkFilter, UsageTracker, make_llm, resolve_key
from .retrieval import LLM_MODES, MODES, RetrievalSettings, RetrievalTrace, order_for_context, retrieve
from .store import LibraryStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("parchi")

S: dict = {}  # app state: store, sessions


@asynccontextmanager
async def lifespan(app: FastAPI):
    emb, info = await asyncio.to_thread(load_embeddings)
    log.info("Embeddings: %s", info)
    S["store"] = await asyncio.to_thread(LibraryStore, emb, info)
    S["sessions"] = {}
    S["slips"] = {}
    await _seed_reference()
    yield


BUILTIN_NAME = "Medicine reference (built-in)"


async def _seed_reference():
    """Index the bundled medicine reference once (and again whenever medicines.json changes)."""
    st = S["store"]
    docs = knowledge_documents()
    version = str(sum(len(d.page_content) for d in docs)) + f"-{len(docs)}"
    existing = [d for d in st.docs.values() if d.get("source") == "builtin"]
    if existing and existing[0].get("version") == version and existing[0].get("status") == "ready":
        return
    for d in existing:
        await asyncio.to_thread(st.delete_doc, d["id"])
    meta = _new_meta(BUILTIN_NAME, "reference", 0, source="builtin")
    meta["version"] = version
    st.register(meta)
    for n, d in enumerate(docs):
        d.metadata.update({"doc_id": meta["id"], "chunk_id": f"{meta['id']}:{n}", "seq": n})
    await asyncio.to_thread(st.add_chunks, meta["id"], docs)
    st.save_pages(meta["id"], docs)
    st.update_doc(meta["id"], status="ready", pages=len(docs), chunks=len(docs), chars=sum(len(d.page_content) for d in docs),
                  brief={"summary": f"Built-in reference covering {len(docs) - 1} common Indian medicines and prescription abbreviations.",
                         "topics": ["Medicines", "Generic names", "Side effects", "Abbreviations"], "questions": []},
                  brief_status="ready")
    await asyncio.to_thread(st.save)
    log.info("Seeded medicine reference: %d entries", len(docs))


app = FastAPI(title="Parchi - prescription reader", lifespan=lifespan)
# Frontend may be hosted separately (Vercel) -> allow cross-origin calls to the API.
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"],
                   allow_credentials=False)


def store() -> LibraryStore:
    return S["store"]


def friendly(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if isinstance(exc, MissingKey):
        return msg
    if "401" in low or "invalid api key" in low or "invalid_api_key" in low:
        return "Groq rejected the API key. Check it in Settings."
    if "429" in low or "rate limit" in low:
        return "Groq rate limit reached. Wait a few seconds and try again, or switch to a smaller model."
    if "model" in low and ("not found" in low or "decommissioned" in low or "does not exist" in low):
        return f"That Groq model is unavailable: {msg[:160]}"
    return f"{type(exc).__name__}: {msg[:300]}"


def ser(d: Document) -> dict:
    m = d.metadata
    return {"cite": m.get("cite"), "rank": m.get("rank"), "chunk_id": m["chunk_id"], "doc_id": m["doc_id"],
            "title": m.get("title"), "locator": m.get("locator"), "kind": m.get("kind"),
            "scores": m.get("scores", {}), "text": d.page_content}


# =============================================================== pages & health
@app.get("/api/health")
async def health():
    st = store()
    return {"ok": True, "embeddings": st.embed_info, "models": config.AVAILABLE_MODELS,
            "default_model": config.DEFAULT_MODEL, "fast_model": config.FAST_MODEL,
            "server_key": bool(config.GROQ_API_KEY), "docs": len(st.docs), "chunks": len(st.chunks),
            "modes": MODES, "styles": list(STYLES), "splitters": SPLITTERS,
            "defaults": {"chunk_size": config.DEFAULT_CHUNK_SIZE, "chunk_overlap": config.DEFAULT_CHUNK_OVERLAP},
            "vision_model": config.VISION_MODEL}


# =============================================================== library
async def _index(doc_id: str, pages: list[Document], splitter: str, size: int, overlap: int):
    st = store()
    chunks = split_documents(pages, doc_id, splitter, size, overlap)
    await asyncio.to_thread(st.add_chunks, doc_id, chunks)
    st.save_pages(doc_id, pages)
    st.update_doc(doc_id, status="ready", pages=len(pages), chunks=len(chunks),
                  chars=sum(len(p.page_content) for p in pages), splitter=splitter,
                  chunk_size=size, chunk_overlap=overlap, error=None)


async def _brief_task(doc_id: str, key: str):
    st = store()
    meta = st.docs.get(doc_id)
    if not meta:
        return
    st.update_doc(doc_id, brief_status="pending")
    try:
        chunks = sorted((c for c in st.chunks.values() if c.metadata["doc_id"] == doc_id), key=lambda c: c.metadata["seq"])
        brief = await make_brief(make_llm(key, fast=True, temperature=0.2), meta["name"], chunks)
        st.update_doc(doc_id, brief=brief, brief_status="ready")
    except Exception as exc:
        log.warning("Brief failed for %s: %s", doc_id, exc)
        st.update_doc(doc_id, brief_status="error", brief_error=friendly(exc))
    await asyncio.to_thread(st.save)


def _new_meta(name: str, kind: str, size: int, path: str | None = None, source: str | None = None) -> dict:
    return {"id": uuid.uuid4().hex[:10], "name": name, "kind": kind, "size": size, "created": time.time(),
            "status": "indexing", "chunks": 0, "pages": 0, "brief": None, "brief_status": "idle",
            "path": path, "source": source}


def _maybe_key(header_key: str | None) -> str | None:
    try:
        return resolve_key(header_key)
    except MissingKey:
        return None


async def _ingest(meta: dict, loader, splitter: str, size: int, overlap: int, bg: BackgroundTasks, key: str | None):
    st = store()
    st.register(meta)
    try:
        pages = await asyncio.to_thread(loader)
        if not pages:
            raise ValueError("No extractable text (scanned PDF or empty file?)")
        await _index(meta["id"], pages, splitter, size, overlap)
        if key:
            bg.add_task(_brief_task, meta["id"], key)
    except Exception as exc:
        log.exception("Ingest failed")
        st.update_doc(meta["id"], status="error", error=friendly(exc))
    return st.docs[meta["id"]]


@app.get("/api/documents")
async def list_documents():
    return store().list_docs()


@app.post("/api/documents/upload")
async def upload(bg: BackgroundTasks, files: list[UploadFile] = File(...),
                 splitter: str = Form("recursive"), chunk_size: int = Form(config.DEFAULT_CHUNK_SIZE),
                 chunk_overlap: int = Form(config.DEFAULT_CHUNK_OVERLAP),
                 x_groq_key: str | None = Header(None)):
    key = _maybe_key(x_groq_key)
    out = []
    for f in files:
        name = Path(f.filename or "upload").name
        ext = Path(name).suffix.lower()
        if ext not in config.ALLOWED_EXT:
            out.append({"name": name, "status": "error", "error": f"Unsupported type {ext}"})
            continue
        data = await f.read()
        if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
            out.append({"name": name, "status": "error", "error": f"File over {config.MAX_UPLOAD_MB} MB"})
            continue
        meta = _new_meta(name, ext.lstrip("."), len(data))
        path = config.UPLOAD_DIR / f"{meta['id']}{ext}"
        path.write_bytes(data)
        meta["path"] = str(path)
        use_splitter = "markdown" if (splitter == "recursive" and ext in (".md", ".markdown")) else splitter
        out.append(await _ingest(meta, lambda p=path, n=name: load_file(p, n), use_splitter,
                                 chunk_size, chunk_overlap, bg, key))
    await asyncio.to_thread(store().save)
    return out


class UrlIn(BaseModel):
    url: str


@app.post("/api/documents/url")
async def add_url(body: UrlIn, bg: BackgroundTasks, x_groq_key: str | None = Header(None)):
    url = body.url.strip()
    if not re.match(r"^https?://", url):
        raise HTTPException(400, "Enter a full http(s) URL")
    holder = {}

    def loader():
        title, docs = load_url(url)
        holder["title"] = title
        return docs

    meta = _new_meta(url, "web", 0, source=url)
    doc = await _ingest(meta, loader, "recursive", config.DEFAULT_CHUNK_SIZE, config.DEFAULT_CHUNK_OVERLAP, bg, _maybe_key(x_groq_key))
    if holder.get("title"):
        store().update_doc(meta["id"], name=holder["title"])
    await asyncio.to_thread(store().save)
    return store().docs[meta["id"]]


class TextIn(BaseModel):
    title: str = "Pasted note"
    text: str


@app.post("/api/documents/text")
async def add_text(body: TextIn, bg: BackgroundTasks, x_groq_key: str | None = Header(None)):
    if len(body.text.strip()) < 20:
        raise HTTPException(400, "Paste a bit more text (20+ characters).")
    title = body.title.strip() or "Pasted note"
    meta = _new_meta(title, "note", len(body.text))
    doc = await _ingest(meta, lambda: load_text(title, body.text), "markdown", config.DEFAULT_CHUNK_SIZE,
                        config.DEFAULT_CHUNK_OVERLAP, bg, _maybe_key(x_groq_key))
    await asyncio.to_thread(store().save)
    return doc


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    if doc_id not in store().docs:
        raise HTTPException(404, "Not found")
    await asyncio.to_thread(store().delete_doc, doc_id)
    return {"ok": True}


@app.get("/api/documents/{doc_id}/chunks")
async def doc_chunks(doc_id: str):
    st = store()
    chunks = sorted((c for c in st.chunks.values() if c.metadata["doc_id"] == doc_id), key=lambda c: c.metadata["seq"])
    return [{"seq": c.metadata["seq"], "locator": c.metadata.get("locator"), "chars": len(c.page_content),
             "text": c.page_content} for c in chunks]


@app.post("/api/documents/{doc_id}/brief")
async def regenerate_brief(doc_id: str, x_groq_key: str | None = Header(None)):
    if doc_id not in store().docs:
        raise HTTPException(404, "Not found")
    try:
        key = resolve_key(x_groq_key)
    except MissingKey as exc:
        raise HTTPException(401, str(exc))
    await _brief_task(doc_id, key)
    return store().docs[doc_id]


class RechunkIn(BaseModel):
    splitter: str = "recursive"
    chunk_size: int = Field(config.DEFAULT_CHUNK_SIZE, ge=150, le=4000)
    chunk_overlap: int = Field(config.DEFAULT_CHUNK_OVERLAP, ge=0, le=1000)


@app.post("/api/documents/{doc_id}/rechunk")
async def rechunk(doc_id: str, body: RechunkIn):
    st = store()
    if doc_id not in st.docs:
        raise HTTPException(404, "Not found")
    pages = st.load_pages(doc_id)
    if not pages:
        raise HTTPException(400, "Original text not available for this document.")
    st.remove_chunks(doc_id)
    st.update_doc(doc_id, status="indexing")
    try:
        await _index(doc_id, pages, body.splitter, body.chunk_size, body.chunk_overlap)
    except Exception as exc:
        st.update_doc(doc_id, status="error", error=friendly(exc))
    await asyncio.to_thread(st.save)
    return st.docs[doc_id]


class PreviewIn(BaseModel):
    doc_id: str | None = None
    text: str | None = None
    splitter: str = "recursive"
    chunk_size: int = Field(600, ge=100, le=4000)
    chunk_overlap: int = Field(100, ge=0, le=1000)


@app.post("/api/chunk-preview")
async def chunk_preview(body: PreviewIn):
    text = body.text or ""
    if body.doc_id:
        pages = store().load_pages(body.doc_id)
        text = "\n\n".join(p.page_content for p in pages)
    text = text[:12000]
    if not text.strip():
        raise HTTPException(400, "Nothing to chunk.")
    chunks = preview_chunks(text, body.splitter, body.chunk_size, body.chunk_overlap)
    return {"text": text, "chunks": chunks}


# =============================================================== chat
class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str
    mode: str = "hybrid"
    k: int = Field(6, ge=1, le=15)
    vector_weight: float = Field(0.55, ge=0, le=1)
    compress: bool = False
    reorder: bool = False
    doc_ids: list[str] | None = None
    style: str = "balanced"
    model: str | None = None
    verify: bool = True
    agent: bool = False
    lens: str | None = None
    lang: str = "en"


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/api/chat")
async def chat(body: ChatIn, x_groq_key: str | None = Header(None)):
    try:
        key = resolve_key(x_groq_key)
    except MissingKey as exc:
        return JSONResponse({"detail": str(exc)}, status_code=401)
    st = store()
    ready = st.ready_doc_ids()
    if not ready:
        return JSONResponse({"detail": "Your library is empty - add a document first."}, status_code=400)
    scope = (set(body.doc_ids) & ready) if body.doc_ids else None
    if scope is not None and not scope:
        scope = None
    model = body.model if body.model in config.AVAILABLE_MODELS else config.DEFAULT_MODEL
    style = STYLES.get(body.style, STYLES["balanced"])
    style += {"hi": " Reply in simple Hindi (Devanagari script).", "hinglish": " Reply in simple Hinglish (Hindi in Roman script)."}.get(body.lang, "")
    settings = RetrievalSettings(mode=body.mode if body.mode in MODES else "hybrid", k=body.k,
                                 vector_weight=body.vector_weight, compress=body.compress,
                                 reorder=body.reorder, doc_ids=scope)
    history = S["sessions"].setdefault(body.session_id, InMemoryChatMessageHistory())
    hist = trim_history(history.messages, config.HISTORY_MESSAGES)

    async def stream():
        t_start = time.perf_counter()
        usage = UsageTracker()
        cb = [usage]
        llm = make_llm(key, model=model)
        fast = make_llm(key, fast=True, temperature=0)
        answer, docs = "", []
        q = body.question.strip()
        try:
            if body.agent:
                collector = SourceCollector()
                executor = make_agent(llm, st, settings, collector, cb)
                tool_t0: dict = {}
                run_text: dict = {}
                yield sse("step", {"name": "Agent planning", "ms": 0, "model": model})
                async for ev in executor.astream_events({"input": q, "chat_history": hist, "style": style},
                                                        version="v2", config={"callbacks": cb}):
                    kind, rid = ev["event"], ev.get("run_id")
                    if kind == "on_tool_start":
                        tool_t0[rid] = time.perf_counter()
                        yield sse("step", {"name": f"Tool · {ev['name']}", "status": "running",
                                           "input": ev["data"].get("input"), "id": rid})
                    elif kind == "on_tool_end":
                        ms = (time.perf_counter() - tool_t0.pop(rid, time.perf_counter())) * 1000
                        yield sse("step", {"name": f"Tool · {ev['name']}", "status": "done", "ms": round(ms), "id": rid})
                        yield sse("sources", [ser(d) for d in collector.docs])
                    elif kind == "on_chat_model_stream":
                        c = ev["data"]["chunk"].content
                        if isinstance(c, str) and c:
                            run_text[rid] = run_text.get(rid, "") + c
                            yield sse("token", {"t": c})
                    elif kind == "on_chat_model_end":
                        out = ev["data"].get("output")
                        if getattr(out, "tool_calls", None):  # planning text, not the answer
                            if run_text.pop(rid, ""):
                                yield sse("reset", {})
                        else:
                            answer = run_text.get(rid, answer)
                answer = answer.strip()
                docs = collector.docs
                yield sse("step", {"name": "Agent answer", "ms": round((time.perf_counter() - t_start) * 1000), "model": model})
            else:
                t0 = time.perf_counter()
                standalone = await make_condenser(fast).ainvoke({"input": q, "chat_history": hist}, config={"callbacks": cb})
                standalone = standalone or q
                yield sse("step", {"name": "Query rewrite", "ms": round((time.perf_counter() - t0) * 1000),
                                   "query": standalone, "changed": standalone != q, "history": len(hist)})

                rtrace = RetrievalTrace()
                docs = await asyncio.to_thread(retrieve, st, settings, standalone,
                                               fast if settings.mode in LLM_MODES else None, rtrace, cb)
                for step in rtrace.steps:
                    extra = {}
                    if step.get("mode") == "multi_query":
                        extra["queries"] = rtrace.queries
                    if step.get("mode") == "hyde":
                        extra["hypothetical"] = rtrace.hypothetical
                    yield sse("step", {**step, **extra, "scope": len(scope) if scope else "all"})
                slipdoc = S["slips"].get(body.session_id)
                if slipdoc is not None:  # the user's own prescription is always in context
                    docs = [Document(page_content=slipdoc.page_content, metadata=dict(slipdoc.metadata))] + docs
                number_sources(docs)
                yield sse("sources", [ser(d) for d in docs])

                t1 = time.perf_counter()
                if not docs:
                    answer = f"{NOT_FOUND}. Nothing in the selected documents matched this question."
                    yield sse("token", {"t": answer})
                else:
                    ctx = order_for_context(docs, settings.reorder)
                    filt = ThinkFilter()
                    async for chunk in make_answer_chain(llm).astream(
                            {"context": ctx, "chat_history": hist, "input": q, "style": style}, config={"callbacks": cb}):
                        out = filt.feed(chunk)
                        if out:
                            answer += out
                            yield sse("token", {"t": out})
                    tail = filt.flush()
                    if tail:
                        answer += tail
                        yield sse("token", {"t": tail})
                    answer = answer.strip()
                yield sse("step", {"name": "Generate answer", "ms": round((time.perf_counter() - t1) * 1000),
                                   "model": model, "reordered": settings.reorder and len(docs) > 2, "context_chunks": len(docs)})

            history.add_user_message(q)
            history.add_ai_message(answer)
            n_src = len(docs)
            cited = sorted({int(n) for grp in re.findall(r"[\[【](\d{1,2}(?:\s*[,，]\s*\d{1,2})*)[\]】]", answer)
                            for n in re.split(r"[,，]", grp) if 0 < int(n) <= n_src})
            abstained = answer.lstrip().startswith(NOT_FOUND)
            yield sse("answer_meta", {"cited": cited, "abstained": abstained})
            if not abstained and docs:
                yield sse("numbers", check_numbers(answer, docs))

            t2 = time.perf_counter()
            post = await make_post_answer(fast, body.verify).ainvoke(
                {"answer": answer, "docs": docs, "question": q}, config={"callbacks": cb})
            g = post.get("grounding")
            if body.verify and g is not None:
                yield sse("step", {"name": "Grounding check", "ms": round((time.perf_counter() - t2) * 1000),
                                   "score": g.get("score") if isinstance(g, dict) else None})
            yield sse("grounding", g)
            f = post.get("followups")
            yield sse("followups", f if isinstance(f, list) else [])
            yield sse("done", {"usage": usage.summary(), "total_ms": round((time.perf_counter() - t_start) * 1000)})
        except Exception as exc:
            log.exception("chat failed")
            yield sse("error", {"message": friendly(exc)})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/sessions/{session_id}")
async def clear_session(session_id: str):
    S["sessions"].pop(session_id, None)
    S["slips"].pop(session_id, None)
    return {"ok": True}


class FeedbackIn(BaseModel):
    session_id: str
    question: str
    answer: str
    rating: int
    mode: str | None = None
    note: str | None = None


@app.post("/api/feedback")
async def feedback(body: FeedbackIn):
    with open(config.DATA_DIR / "feedback.jsonl", "a") as fh:
        fh.write(json.dumps({**body.model_dump(), "ts": time.time()}) + "\n")
    return {"ok": True}


# =============================================================== retrieval lab
class ProbeIn(BaseModel):
    query: str
    modes: list[str] = ["similarity", "mmr", "hybrid"]
    k: int = Field(5, ge=1, le=12)
    doc_ids: list[str] | None = None


@app.post("/api/probe")
async def probe(body: ProbeIn, x_groq_key: str | None = Header(None)):
    """Run the same query through several retrievers - no answer generation."""
    st = store()
    key = _maybe_key(x_groq_key)
    fast = make_llm(key, fast=True, temperature=0) if key else None
    scope = (set(body.doc_ids) & st.ready_doc_ids()) if body.doc_ids else None
    out = {}
    for mode in body.modes:
        if mode not in MODES:
            continue
        if mode in LLM_MODES and fast is None:
            out[mode] = {"error": "Needs a Groq key"}
            continue
        tr = RetrievalTrace()
        t0 = time.perf_counter()
        try:
            docs = await asyncio.to_thread(retrieve, st, RetrievalSettings(mode=mode, k=body.k, doc_ids=scope or None),
                                           body.query, fast, tr)
            out[mode] = {"ms": round((time.perf_counter() - t0) * 1000), "queries": tr.queries,
                         "hypothetical": tr.hypothetical, "results": [ser(d) for d in docs]}
        except Exception as exc:
            out[mode] = {"error": friendly(exc)}
    return out


class GenIn(BaseModel):
    n: int = Field(8, ge=3, le=25)
    doc_ids: list[str] | None = None


@app.get("/api/eval/testset")
async def get_testset():
    return load_testset()


@app.post("/api/eval/generate")
async def eval_generate(body: GenIn, x_groq_key: str | None = Header(None)):
    try:
        key = resolve_key(x_groq_key)
        scope = set(body.doc_ids) if body.doc_ids else None
        return await generate_testset(store(), make_llm(key, fast=True, temperature=0.4), body.n, scope)
    except MissingKey as exc:
        raise HTTPException(401, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, friendly(exc))


class RunIn(BaseModel):
    modes: list[str] = ["similarity", "mmr", "hybrid"]
    k: int = Field(5, ge=1, le=12)


@app.post("/api/eval/run")
async def eval_run(body: RunIn, x_groq_key: str | None = Header(None)):
    items = load_testset()
    live = set(store().chunks)
    items = [i for i in items if i["chunk_id"] in live]
    if not items:
        raise HTTPException(400, "Generate a test set first (it is cleared when its documents change).")
    modes = [m for m in body.modes if m in MODES]
    key = _maybe_key(x_groq_key)
    if any(m in LLM_MODES for m in modes) and not key:
        raise HTTPException(401, "Multi-query and HyDE need a Groq key.")
    fast = make_llm(key, fast=True, temperature=0) if key else None
    try:
        res = await run_benchmark(store(), items, modes, body.k, fast)
    except Exception as exc:
        raise HTTPException(502, friendly(exc))
    res["items"] = items
    return res


# =============================================================== prescription slip
LANGS = {"en": "simple English", "hi": "simple Hindi (Devanagari script)", "hinglish": "simple Hinglish (Hindi in Roman script)"}


@app.post("/api/slip")
async def read_prescription(files: list[UploadFile] = File(...), session_id: str = Form(...), note: str = Form(""),
                            lang: str = Form("en"), x_groq_key: str | None = Header(None)):
    """Read a prescription photo/PDF -> structured medicines -> schedule -> reference match -> explanation (SSE)."""
    try:
        key = resolve_key(x_groq_key)
    except MissingKey as exc:
        return JSONResponse({"detail": str(exc)}, status_code=401)
    urls: list[str] = []
    for f in files[:3]:
        data = await f.read()
        if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
            return JSONResponse({"detail": f"{f.filename} is over {config.MAX_UPLOAD_MB} MB"}, status_code=400)
        try:
            urls += await asyncio.to_thread(prepare_images, data, f.filename or "slip.jpg")
        except Exception as exc:
            msg = "HEIC photos aren't supported here - share the photo as JPG/PNG." if (f.filename or "").lower().endswith(".heic") else f"Couldn't open {f.filename}: {exc}"
            return JSONResponse({"detail": msg}, status_code=400)
    if not urls:
        return JSONResponse({"detail": "No image found."}, status_code=400)
    language = LANGS.get(lang, LANGS["en"])
    history = S["sessions"].setdefault(session_id, InMemoryChatMessageHistory())
    st = store()

    async def stream():
        t0 = time.perf_counter()
        usage = UsageTracker()
        cb = [usage]
        try:
            yield sse("step", {"name": "Reading handwriting", "status": "running", "id": "read", "model": config.VISION_MODEL})
            vision = make_llm(key, model=config.VISION_MODEL, temperature=0)
            read = await read_slip(vision, urls[:3], note.strip(), cb)
            yield sse("step", {"name": "Reading handwriting", "status": "done", "id": "read",
                               "ms": round((time.perf_counter() - t0) * 1000), "model": config.VISION_MODEL,
                               "legibility": read.legibility, "found": len(read.medicines)})
            meta = read.model_dump(exclude={"medicines"})
            if not read.is_prescription or not read.medicines:
                yield sse("slip", {"meta": meta, "items": []})
                yield sse("done", {"usage": usage.summary(), "total_ms": round((time.perf_counter() - t0) * 1000)})
                return

            t1 = time.perf_counter()
            items = []
            for m in read.medicines:
                md = m.model_dump()
                items.append({"read": md, "schedule": decode_schedule(md["dosage"], md["timing"], md["duration"], md["notes"]),
                              "match": match_medicine(md["likely_name"], md["name_as_written"], *md["alternatives"][:2])})
            yield sse("step", {"name": "Matching medicine names", "ms": round((time.perf_counter() - t1) * 1000),
                               "matched": sum(1 for i in items if i["match"]["status"] == "matched"), "total": len(items)})
            yield sse("slip", {"meta": meta, "items": items})

            t2 = time.perf_counter()
            passages, seen = [], set()
            for it in items:
                ref = it["match"].get("reference")
                q = f"{ref['brand']} {ref['generic']}" if ref else (it["read"]["likely_name"] or it["read"]["name_as_written"])
                for d in await asyncio.to_thread(retrieve, st, RetrievalSettings(mode="hybrid", k=2), q):
                    if d.metadata["chunk_id"] not in seen and len(passages) < 16:
                        seen.add(d.metadata["chunk_id"])
                        passages.append(d)
            number_sources(passages)
            yield sse("step", {"name": "Looking up medicine library", "ms": round((time.perf_counter() - t2) * 1000), "found": len(passages)})

            t3 = time.perf_counter()
            explanation = None
            try:
                explanation = await explain_slip(make_llm(key, temperature=0.1), read, items, passages, language, cb)
            except Exception as exc:
                log.warning("explain failed: %s", exc)
            yield sse("explain", {"summary": explanation.summary if explanation else "",
                                  "medicines": [e.model_dump() for e in explanation.medicines] if explanation else [],
                                  "sources": [ser(d) for d in passages]})
            yield sse("step", {"name": "Explaining in simple words", "ms": round((time.perf_counter() - t3) * 1000)})

            text = slip_text(read, items)
            S["slips"][session_id] = Document(
                page_content="The user's own prescription, read by AI from a photo (names may need confirming):\n" + text,
                metadata={"title": "Your prescription", "locator": "uploaded slip", "kind": "slip", "doc_id": "slip",
                          "chunk_id": f"slip:{session_id}"})
            history.add_user_message("I uploaded a photo of my prescription." + (f" Note: {note.strip()}" if note.strip() else ""))
            history.add_ai_message("I read your prescription. It contains:\n" + text)
            yield sse("done", {"usage": usage.summary(), "total_ms": round((time.perf_counter() - t0) * 1000)})
        except Exception as exc:
            log.exception("slip failed")
            yield sse("error", {"message": friendly(exc)})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# =============================================================== frontend (same-origin fallback)
# Mounted last so every /api route above wins. On Render this serves the UI too;
# on Vercel the same frontend/ folder is deployed on its own.
app.mount("/", StaticFiles(directory=config.STATIC_DIR, html=True), name="frontend")
