"""Deterministic check: every material number in an answer must appear verbatim in a cited source."""
import re

from langchain_core.documents import Document

_CITE = re.compile(r"[\[【]\d{1,2}(?:\s*[,，]\s*\d{1,2})*[\]】]")
_NUM = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?%?")


def _norm(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def check_numbers(answer: str, docs: list[Document]) -> dict:
    """Every material number in the answer must appear verbatim in a source passage.
    Numbers that don't are flagged 'not verbatim' - they may be calculated, or hallucinated."""
    text = _CITE.sub(" ", answer)
    sources = {d.metadata.get("cite"): _norm(d.page_content) for d in docs}
    items, seen = [], set()
    for m in _NUM.finditer(text):
        raw = m.group().rstrip(",")
        core = raw.replace(",", "").replace("−", "-").lstrip("-").rstrip("%")
        if not core or core in seen:
            continue
        if "." not in core and len(core) < 3 and not raw.endswith("%"):
            continue  # small integers ("3 segments") are noise
        seen.add(core)
        pat = re.compile(rf"(?<![\d.]){re.escape(core)}(?![\d])")
        hits = sorted(n for n, t in sources.items() if n is not None and pat.search(t))
        items.append({"value": raw, "found": bool(hits), "sources": hits})
        if len(items) >= 24:
            break
    return {"checked": len(items), "found": sum(i["found"] for i in items), "items": items}
