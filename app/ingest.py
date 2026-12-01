"""Document loaders + text splitters (LangChain document_loaders / text_splitters)."""
import json
import re
from pathlib import Path

from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from . import config

SPLITTERS = ("recursive", "character", "markdown")


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path, display_name: str) -> list[Document]:
    """Return one Document per page/section with uniform metadata."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(path)).load()
        kind = "pdf"
    elif ext == ".docx":
        docs = Docx2txtLoader(str(path)).load()
        kind = "docx"
    elif ext == ".csv":
        docs = CSVLoader(str(path), autodetect_encoding=True).load()
        kind = "csv"
    elif ext in (".html", ".htm"):
        docs = BSHTMLLoader(str(path), open_encoding="utf-8").load()
        kind = "html"
    elif ext == ".json":
        raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        docs = [Document(page_content=json.dumps(raw, indent=2, ensure_ascii=False))]
        kind = "json"
    else:
        docs = TextLoader(str(path), autodetect_encoding=True).load()
        kind = "md" if ext in (".md", ".markdown") else "txt"

    out = []
    for i, d in enumerate(docs):
        text = _clean(d.page_content)
        if not text:
            continue
        page = d.metadata.get("page")
        row = d.metadata.get("row")
        if page is not None:
            locator = f"p. {int(page) + 1}"
        elif row is not None:
            locator = f"row {int(row) + 1}"
        else:
            locator = f"part {i + 1}" if len(docs) > 1 else "full text"
        out.append(Document(page_content=text, metadata={"title": display_name, "kind": kind, "locator": locator, "part": i}))
    return out


def load_url(url: str) -> tuple[str, list[Document]]:
    loader = WebBaseLoader(url, header_template={"User-Agent": "Mozilla/5.0 (Parchi RAG)"}, raise_for_status=True)
    docs = loader.load()
    title = (docs[0].metadata.get("title") if docs else None) or url
    out = [
        Document(page_content=_clean(d.page_content), metadata={"title": title[:120], "kind": "web", "locator": url, "part": i})
        for i, d in enumerate(docs)
        if _clean(d.page_content)
    ]
    return title[:120], out


def load_text(title: str, text: str) -> list[Document]:
    text = _clean(text)
    return [Document(page_content=text, metadata={"title": title, "kind": "note", "locator": "pasted", "part": 0})] if text else []


def make_splitter(splitter: str, chunk_size: int, chunk_overlap: int):
    chunk_overlap = min(chunk_overlap, chunk_size // 2)
    if splitter == "character":
        return CharacterTextSplitter(separator="\n\n", chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True)
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )


def split_documents(pages: list[Document], doc_id: str, splitter: str = "recursive",
                    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
                    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP) -> list[Document]:
    base = make_splitter(splitter, chunk_size, chunk_overlap)
    chunks: list[Document] = []
    for page in pages:
        if splitter == "markdown" and page.metadata.get("kind") in ("md", "note", "txt"):
            md = MarkdownHeaderTextSplitter(
                headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
            )
            sections = md.split_text(page.page_content)
            for s in sections:
                parts = [s.metadata[h] for h in ("h1", "h2", "h3") if h in s.metadata]
                heading = " › ".join(parts[1:] if len(parts) > 1 else parts)  # drop the document title level
                s.metadata = {**page.metadata, **({"locator": heading} if heading else {})}
            pieces = base.split_documents(sections)
        else:
            pieces = base.split_documents([page])
        chunks.extend(pieces)

    for n, c in enumerate(chunks):
        c.metadata.update({"doc_id": doc_id, "chunk_id": f"{doc_id}:{n}", "seq": n})
    return chunks


def preview_chunks(text: str, splitter: str, chunk_size: int, chunk_overlap: int) -> list[dict]:
    """For the Chunking Studio: where each chunk starts/ends in the raw text."""
    sp = make_splitter("recursive" if splitter == "markdown" else splitter, chunk_size, chunk_overlap)
    docs = sp.create_documents([text])
    out = []
    for i, d in enumerate(docs):
        start = d.metadata.get("start_index", -1)
        out.append({"i": i, "start": start, "end": start + len(d.page_content) if start >= 0 else -1,
                    "chars": len(d.page_content), "text": d.page_content})
    return out
