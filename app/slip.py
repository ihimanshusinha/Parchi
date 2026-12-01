"""Prescription-slip understanding.

1. read_slip      - vision LLM (Groq) transcribes the slip into structured JSON
2. decode_schedule - deterministic decoder for 1-0-1 / BD / TDS / HS / SOS / AC / PC / "x 5 days"
3. match_medicine  - fuzzy match against the built-in medicine reference (catches look-alike names)
4. explain_slip    - RAG over the medicine knowledge base -> plain-language explanation with sources
"""
import base64
import difflib
import io
import json
import re
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .llm import astructured, strip_think

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"
MEDICINES: list[dict] = json.loads((KNOWLEDGE_DIR / "medicines.json").read_text(encoding="utf-8"))

ABBREVIATIONS = {
    "OD": "once a day", "QD": "once a day", "BD": "twice a day", "BID": "twice a day", "TDS": "three times a day",
    "TID": "three times a day", "QID": "four times a day", "HS": "at bedtime", "SOS": "only when needed",
    "PRN": "only when needed", "STAT": "immediately, once", "AC": "before food", "PC": "after food",
    "BBF": "before breakfast", "ABF": "after breakfast", "EMPTY STOMACH": "on an empty stomach",
    "TAB": "tablet", "CAP": "capsule", "SYP": "syrup", "SUSP": "suspension", "INJ": "injection",
    "OINT": "ointment", "GTT": "drops", "ML": "millilitre", "TSF": "teaspoon (5 ml)", "QOD": "every other day",
}


# ================================================================ 1. reading the slip
class SlipMedicine(BaseModel):
    name_as_written: str = Field(description="Exactly as written on the slip, e.g. 'Tab. Augmentin 625'")
    likely_name: str = Field("", description="Your best reading of the brand/generic name, without form prefix")
    strength: str = Field("", description="e.g. '625 mg', '40 mg', '5 ml'")
    form: str = Field("", description="Tablet, Capsule, Syrup, Injection, Drops, Cream, Inhaler, etc.")
    dosage: str = Field("", description="Dose pattern exactly as written, e.g. '1-0-1', 'BD', '1 tsf TDS', '½-0-½'")
    timing: str = Field("", description="Food timing as written, e.g. 'after food', 'AC', 'before breakfast'")
    duration: str = Field("", description="As written, e.g. 'x 5 days', '1 week', 'continue'")
    notes: str = Field("", description="Any other instruction for this medicine")
    confidence: Literal["high", "medium", "low"] = "medium"
    alternatives: list[str] = Field(default_factory=list, description="Other plausible readings if handwriting is unclear")


class SlipRead(BaseModel):
    is_prescription: bool = True
    doctor: str = ""
    clinic: str = ""
    patient: str = ""
    age_sex: str = ""
    date: str = ""
    diagnosis: str = ""
    medicines: list[SlipMedicine] = Field(default_factory=list)
    tests: list[str] = Field(default_factory=list, description="Lab tests / investigations advised")
    advice: list[str] = Field(default_factory=list, description="General advice: diet, rest, follow-up date")
    legibility: Literal["good", "fair", "poor"] = "fair"
    unreadable: list[str] = Field(default_factory=list, description="Parts you could not read")


VISION_SYSTEM = """You are an expert pharmacist reading a doctor's prescription (often handwritten, often from India).
Transcribe it faithfully into JSON. Rules:
- Read every medicine line (lines usually start with Tab., Cap., Syp., Inj., Oint., Drops, or the Rx symbol).
- Copy names, strengths and dose patterns exactly as written. Do NOT correct doses or add anything the slip does not say.
- `likely_name`: your best reading of the medicine name (Indian brand names are common, e.g. Pan 40, Dolo 650, Augmentin 625).
- If handwriting is unclear, set confidence to "low" and list other plausible readings in `alternatives`. Never guess silently.
- Dose patterns like 1-0-1 mean morning-afternoon-night. Keep them as written in `dosage`.
- If the image is not a prescription, set is_prescription to false and leave medicines empty.
- Leave unknown fields as empty strings. Do not include patient phone numbers or addresses.
Return ONLY a JSON object with keys: is_prescription, doctor, clinic, patient, age_sex, date, diagnosis,
medicines (list of {name_as_written, likely_name, strength, form, dosage, timing, duration, notes, confidence, alternatives}),
tests, advice, legibility ("good"|"fair"|"poor"), unreadable."""


def prepare_images(data: bytes, filename: str, max_side: int = 1600, max_pages: int = 3) -> list[str]:
    """Return JPEG data-URLs. Photos are downscaled; PDFs are rendered page by page."""
    from PIL import Image, ImageOps

    imgs = []
    if filename.lower().endswith(".pdf") or data[:4] == b"%PDF":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(data)
        for i in range(min(len(pdf), max_pages)):
            imgs.append(pdf[i].render(scale=2).to_pil())
    else:
        img = Image.open(io.BytesIO(data))
        imgs.append(ImageOps.exif_transpose(img))
    urls = []
    for im in imgs:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=86)
        urls.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
    return urls


def _parse_json(text: str) -> dict:
    text = strip_think(text).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("The vision model did not return readable JSON.")
        return json.loads(m.group(0))


async def read_slip(vision_llm: BaseChatModel, image_urls: list[str], note: str = "", callbacks=None) -> SlipRead:
    content = [{"type": "text", "text": "Read this prescription." + (f" Patient's note: {note}" if note else "")}]
    content += [{"type": "image_url", "image_url": {"url": u}} for u in image_urls[:3]]
    msgs = [SystemMessage(content=VISION_SYSTEM), HumanMessage(content=content)]
    try:
        out = await vision_llm.bind(response_format={"type": "json_object"}).ainvoke(msgs, config={"callbacks": callbacks or []})
    except Exception as exc:
        if "response_format" not in str(exc) and "json" not in str(exc).lower():
            raise
        out = await vision_llm.ainvoke(msgs, config={"callbacks": callbacks or []})
    raw = _parse_json(out.content if isinstance(out.content, str) else str(out.content))
    meds = []
    for m in raw.get("medicines") or []:
        if isinstance(m, dict):
            m = {k: ("" if v is None else v) for k, v in m.items()}
            if m.get("confidence") not in ("high", "medium", "low"):
                m["confidence"] = "medium"
            if not isinstance(m.get("alternatives"), list):
                m["alternatives"] = []
            meds.append(m)
    raw["medicines"] = meds
    for k in ("tests", "advice", "unreadable"):
        if not isinstance(raw.get(k), list):
            raw[k] = [raw[k]] if raw.get(k) else []
    if raw.get("legibility") not in ("good", "fair", "poor"):
        raw["legibility"] = "fair"
    clean = {k: ("" if v is None else v) for k, v in raw.items() if k in SlipRead.model_fields}
    return SlipRead.model_validate(clean)


# ================================================================ 2. schedule decoder
_FRACTIONS = {"½": 0.5, "1/2": 0.5, "¼": 0.25, "1/4": 0.25, "¾": 0.75, "3/4": 0.75}


def _num(tok: str) -> float:
    tok = tok.strip()
    if tok in _FRACTIONS:
        return _FRACTIONS[tok]
    try:
        return float(tok)
    except ValueError:
        return 0.0


def decode_schedule(dosage: str, timing: str = "", duration: str = "", notes: str = "") -> dict:
    """Turn prescription shorthand into plain words. Never invents a dose - only re-expresses what is written."""
    text = " ".join([dosage or "", timing or "", duration or "", notes or ""])
    up = text.upper()
    slots = {"morning": 0.0, "afternoon": 0.0, "evening": 0.0, "night": 0.0}
    known = False

    m = re.search(r"(?<![\d/])(½|¼|¾|\d(?:\.\d)?|1/2|1/4|3/4)\s*[-–—]\s*(½|¼|¾|\d(?:\.\d)?|1/2|1/4|3/4)\s*[-–—]\s*(½|¼|¾|\d(?:\.\d)?|1/2|1/4|3/4)(?:\s*[-–—]\s*(½|¼|¾|\d(?:\.\d)?|1/2|1/4|3/4))?", dosage or text)
    if m:
        vals = [_num(x) for x in m.groups() if x]
        if len(vals) == 4:  # morning-afternoon-evening-night
            slots = {"morning": vals[0], "afternoon": vals[1], "evening": vals[2], "night": vals[3]}
        else:
            slots = {"morning": vals[0], "afternoon": vals[1], "evening": 0, "night": vals[2]}
        known = True
    else:
        if re.search(r"\b(QID|QDS)\b", up) or re.search(r"\b(FOUR|4)\s*(TIMES|X)\b", up):
            slots = {"morning": 1, "afternoon": 1, "evening": 1, "night": 1}; known = True
        elif re.search(r"\b(TDS|TID)\b", up) or "THRICE" in up or re.search(r"\b(THREE|3)\s*(TIMES|X)\b", up):
            slots = {"morning": 1, "afternoon": 1, "evening": 0, "night": 1}; known = True
        elif re.search(r"\b(BD|BID)\b", up) or "TWICE" in up or re.search(r"\b(TWO|2)\s*TIMES\b", up):
            slots = {"morning": 1, "afternoon": 0, "evening": 0, "night": 1}; known = True
        elif re.search(r"\bHS\b", up) or "BEDTIME" in up or "AT NIGHT" in up:
            slots = {"morning": 0, "afternoon": 0, "evening": 0, "night": 1}; known = True
        elif re.search(r"\b(OD|QD)\b", up) or "ONCE A DAY" in up or "ONCE DAILY" in up:
            slots = {"morning": 1, "afternoon": 0, "evening": 0, "night": 0}; known = True

    as_needed = bool(re.search(r"\b(SOS|PRN)\b", up)) or "IF NEEDED" in up or "WHEN NEEDED" in up or "IF REQUIRED" in up
    stat = bool(re.search(r"\bSTAT\b", up))
    weekly = bool(re.search(r"\b(WEEKLY|ONCE A WEEK|EVERY WEEK|1\s*/\s*WEEK)\b", up))

    food = ""
    if re.search(r"\b(AC|BBF|BEFORE (FOOD|MEALS?|BREAKFAST))\b", up) or "EMPTY STOMACH" in up or "खाली पेट" in text or "खाने से पहले" in text:
        food = "Before food"
    elif re.search(r"\b(PC|ABF|AFTER (FOOD|MEALS?|BREAKFAST|LUNCH|DINNER))\b", up) or "खाने के बाद" in text:
        food = "After food"
    elif "WITH FOOD" in up or "WITH MEAL" in up:
        food = "With food"

    dur = ""
    dm = re.search(r"(?:X|×|FOR)?\s*(\d+)\s*(D|DAYS?|DAY|W|WKS?|WEEKS?|M|MONTHS?)\b", (duration or text).upper())
    if dm:
        n, unit = int(dm.group(1)), dm.group(2)
        unit = "day" if unit.startswith("D") else "week" if unit.startswith("W") else "month"
        dur = f"{n} {unit}{'s' if n != 1 else ''}"
    elif re.search(r"\b(CONTINUE|CONT\.?|LONG TERM|TO CONTINUE)\b", (duration or "").upper()):
        dur = "Continue until told to stop"

    per_day = sum(slots.values())
    fmt = lambda v: "½" if v == 0.5 else "¼" if v == 0.25 else "¾" if v == 0.75 else (str(int(v)) if float(v).is_integer() else str(v))
    parts = [f"{name.capitalize()}{'' if v == 1 else ' ×' + fmt(v)}" for name, v in slots.items() if v]
    if as_needed and not per_day:
        label = "Only when needed"
    elif stat:
        label = "One dose immediately"
    elif weekly and not m:
        label = "Once a week"
    elif parts:
        label = " · ".join(parts) + (" (only if needed)" if as_needed else "")
    else:
        label = ""
    return {"slots": {k: v for k, v in slots.items()}, "per_day": per_day, "label": label, "food": food,
            "duration": dur, "as_needed": as_needed, "weekly": weekly, "decoded": bool(label)}


# ================================================================ 3. fuzzy match vs reference
def _norm(name: str) -> str:
    name = name.lower()
    name = re.sub(r"\b(tab|tabs|tablet|cap|caps|capsule|syp|syrup|susp|inj|injection|oint|ointment|cream|gel|drops?|inhaler|rx)\b\.?", " ", name)
    name = re.sub(r"[^a-z0-9 ]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


_INDEX = []
for i, med in enumerate(MEDICINES):
    for n in [med["brand"], *med.get("aliases", [])]:
        _INDEX.append((_norm(n), re.sub(r"\d+", "", _norm(n)).strip(), i))


def match_medicine(*names: str) -> dict:
    """Best reference match + look-alikes. Scores use SequenceMatcher on normalised names."""
    best: dict[int, float] = {}
    for raw in names:
        q = _norm(raw or "")
        if not q:
            continue
        q_base = re.sub(r"\d+", "", q).strip()
        for full, base, idx in _INDEX:
            s = max(difflib.SequenceMatcher(None, q, full).ratio(),
                    difflib.SequenceMatcher(None, q_base, base).ratio() if q_base and base else 0)
            if q_base and base and (q_base == base or q_base.startswith(base + " ") or base.startswith(q_base + " ")):
                s = max(s, 0.93)
            best[idx] = max(best.get(idx, 0), s)
    ranked = sorted(best.items(), key=lambda x: -x[1])
    if not ranked or ranked[0][1] < 0.72:
        return {"status": "unknown", "score": round(ranked[0][1], 2) if ranked else 0, "reference": None, "lookalikes": []}
    top_i, top_s = ranked[0]
    looks = [MEDICINES[i]["brand"] for i, s in ranked[1:6] if s >= 0.72 and MEDICINES[i]["generic"] != MEDICINES[top_i]["generic"]][:2]
    status = "matched" if top_s >= 0.86 else "possible"
    return {"status": status, "score": round(top_s, 2), "reference": MEDICINES[top_i], "lookalikes": looks}


def knowledge_documents() -> list[Document]:
    """One Document per medicine + one for prescription abbreviations - the built-in reference library."""
    docs = []
    for m in MEDICINES:
        names = ", ".join([m["brand"], *m.get("aliases", [])])
        text = (f"{m['brand']} ({m['form']}) — generic: {m['generic']}. Also sold/written as: {names}.\n"
                f"Type: {m['class']}.\nCommonly used for: {m['uses']}\nCommon side effects: {m['side_effects']}\n"
                f"Important cautions: {m['cautions']}")
        docs.append(Document(page_content=text, metadata={"title": "Medicine reference", "kind": "reference", "locator": m["brand"], "part": 0}))
    abbr = "Prescription abbreviations and how to read them:\n" + "\n".join(f"- {k}: {v}" for k, v in ABBREVIATIONS.items()) + (
        "\n- Number patterns like 1-0-1 mean: morning-afternoon-night. 1-0-1 = one in the morning and one at night; "
        "1-1-1 = three times a day; 0-0-1 = only at night; ½ means half a tablet.\n"
        "- 'x 5 days' or '5d' means continue for 5 days. 'SOS' means take only if the symptom occurs.")
    docs.append(Document(page_content=abbr, metadata={"title": "Medicine reference", "kind": "reference", "locator": "Prescription abbreviations", "part": 0}))
    return docs


# ================================================================ 4. explanation (RAG)
class MedExplain(BaseModel):
    index: int = Field(description="1-based position of the medicine in the list")
    purpose: str = Field(description="What this medicine is commonly used for, in 1 simple sentence")
    how_to_take: str = Field(description="Restate ONLY what the slip says about dose/timing/duration, in plain words")
    side_effects: str = Field(description="Common side effects in simple words (from sources)")
    cautions: str = Field(description="1-2 most important cautions (from sources)")
    sources: list[int] = Field(default_factory=list)


class SlipExplain(BaseModel):
    summary: str = Field(description="2-3 sentence plain-language overview of the prescription")
    medicines: list[MedExplain] = Field(default_factory=list)


EXPLAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You explain a doctor's prescription to an ordinary patient in very simple words. Language: {lang}.\n"
     "Use ONLY the numbered reference passages for purpose, side effects and cautions, and cite passage numbers. "
     "For how_to_take, restate only what the slip says (the decoded schedule is given) - never suggest or change a dose. "
     "If a medicine has no matching passage, say the reference does not cover it and the pharmacist can explain. "
     "Do not diagnose. Keep each field short."),
    ("human", "Prescription:\n{slip}\n\nReference passages:\n{passages}"),
])


def slip_text(read: SlipRead, items: list[dict]) -> str:
    lines = []
    for k, label in (("doctor", "Doctor"), ("clinic", "Clinic"), ("date", "Date"), ("diagnosis", "Diagnosis")):
        if getattr(read, k):
            lines.append(f"{label}: {getattr(read, k)}")
    for i, it in enumerate(items, 1):
        m, sch, mt = it["read"], it["schedule"], it["match"]
        ref = mt.get("reference")
        ident = ""
        if ref and mt["status"] == "matched":
            ident = f" → identified as {ref['brand']} ({ref['generic']})"
        elif ref:
            ident = f" → possibly {ref['brand']} ({ref['generic']}) - name needs confirming"
        lines.append(f"{i}. {m['name_as_written']}{ident}. Written dose: {m['dosage'] or '-'} {m['timing']} {m['duration']}. "
                     f"Decoded: {sch['label'] or 'not decoded'}{', ' + sch['food'] if sch['food'] else ''}"
                     f"{', for ' + sch['duration'] if sch['duration'] else ''}. Reading confidence: {m['confidence']}.")
    if read.tests:
        lines.append("Tests advised: " + "; ".join(read.tests))
    if read.advice:
        lines.append("Advice: " + "; ".join(read.advice))
    return "\n".join(lines)


async def explain_slip(llm: BaseChatModel, read: SlipRead, items: list[dict], passages: list[Document], lang: str, callbacks=None) -> SlipExplain:
    block = "\n\n".join(f"[{d.metadata['cite']}] {d.metadata.get('locator', '')}\n{d.page_content[:900]}" for d in passages)
    return await astructured(llm, SlipExplain, EXPLAIN_PROMPT,
                             {"lang": lang, "slip": slip_text(read, items), "passages": block or "(none)"},
                             config={"callbacks": callbacks or []})
