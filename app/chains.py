"""Prompts and LCEL chains (medicine domain): query rewriting, grounded answering, verification,
follow-ups, document briefs and a tool-calling research agent."""
import ast
import operator
from typing import Literal

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .llm import astructured, strip_think
from .retrieval import RetrievalSettings, retrieve
from .store import LibraryStore

NOT_FOUND = "⚠ Not in sources"

STYLES = {
    "balanced": "Write a clear answer in 1-3 short paragraphs. Use a list only if the content is a list.",
    "brief": "Answer in at most 3 sentences.",
    "detailed": "Write a thorough, well-structured answer with short headings where helpful.",
    "bullets": "Answer as a tight bulleted list of key points.",
    "simple": "Explain like to an elderly person with no medical knowledge; define any medical word in brackets.",
    "memo": "Start with a one-line answer in bold, then short bullets.",
}

# ---------------------------------------------------------------- query rewriting
CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Given the conversation and a follow-up message, rewrite the follow-up into a standalone "
               "search question that contains every name and detail needed to understand it. "
               "If it is already standalone, return it unchanged. Output only the question."),
    MessagesPlaceholder("chat_history"),
    ("human", "Follow-up: {input}"),
])


def make_condenser(llm: BaseChatModel):
    """RunnableBranch: only call the LLM when there is history to resolve against."""
    return RunnableBranch(
        (lambda x: not x.get("chat_history"), RunnableLambda(lambda x: x["input"])),
        CONDENSE_PROMPT | llm | StrOutputParser() | RunnableLambda(lambda t: strip_think(t).strip().strip('"')),
    )


# ---------------------------------------------------------------- answering
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are Parchi, a friendly medicine helper that explains prescriptions and medicines to ordinary people "
     "in India. Answer using ONLY the numbered sources below (they may include the user's own prescription, "
     "read by AI, and a medicine reference library).\n"
     "Rules:\n"
     "1. Put a citation like [1] or [2][3] after every sentence that states a fact from the sources. Only use numbers that exist below.\n"
     "2. Use very simple words. Reply in the same language the user writes in (English, Hindi or Hinglish).\n"
     "3. Never prescribe, never suggest a new medicine, never change, start or stop a dose. For dose questions, restate "
     "exactly what the prescription says and tell them to confirm with their doctor or pharmacist.\n"
     "4. Never give overdose, lethal-dose or misuse information. If someone seems to be in distress or talks about "
     "self-harm, respond kindly and share the Tele-MANAS helpline 14416 (India) and emergency number 112.\n"
     "5. If symptoms sound serious (chest pain, breathing difficulty, swelling of face/lips, fainting, heavy bleeding, "
     "very high fever in a child, suspected overdose), tell them to seek emergency care right away (call 108/112).\n"
     "6. If a medicine name on the prescription was read with low confidence, say so and ask them to confirm the name with the pharmacist.\n"
     "7. If the sources do not contain the answer, start your reply with \"" + NOT_FOUND + ".\" and suggest asking their "
     "pharmacist or doctor. Never fill gaps with guesses.\n"
     "8. {style}\n\n"
     "<sources>\n{context}\n</sources>"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

DOCUMENT_PROMPT = PromptTemplate.from_template("[{cite}] {title} ({locator})\n{page_content}")


def make_answer_chain(llm: BaseChatModel):
    # create_stuff_documents_chain = prompt | llm | StrOutputParser with {context} filled from Documents
    return create_stuff_documents_chain(llm, ANSWER_PROMPT, document_prompt=DOCUMENT_PROMPT,
                                        document_separator="\n\n", output_parser=StrOutputParser())


def number_sources(docs: list[Document]) -> list[Document]:
    for i, d in enumerate(docs, 1):
        d.metadata["cite"] = i
    return docs


# ---------------------------------------------------------------- verification & follow-ups
class Claim(BaseModel):
    claim: str = Field(description="One atomic factual statement made in the answer")
    verdict: Literal["supported", "partial", "unsupported"]
    sources: list[int] = Field(default_factory=list, description="Source numbers that support it")


class GroundingReport(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


class FollowUps(BaseModel):
    questions: list[str] = Field(default_factory=list, description="3 short follow-up questions")


VERIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a strict fact-checker. Split the ANSWER into at most 8 atomic factual claims "
               "(skip pleasantries and statements that the sources lack information). For each, decide whether the "
               "SOURCES fully support it, partially support it, or do not support it, and list supporting source numbers."),
    ("human", "SOURCES:\n{context}\n\nANSWER:\n{answer}"),
])

FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Suggest 3 short follow-up questions an ordinary patient might ask next about these medicines (side effects, food, missed dose, what it is for). Each must be answerable from medicine information titled: {titles}. Max 10 words each. Same language as the question."),
    ("human", "Question: {question}\nAnswer: {answer}"),
])


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(DOCUMENT_PROMPT.format(page_content=d.page_content, **d.metadata) for d in docs)


def make_post_answer(llm: BaseChatModel, verify: bool):
    async def grounding(x):
        if not verify or x["answer"].startswith(NOT_FOUND) or not x["docs"]:
            return None
        rep = await astructured(llm, GroundingReport, VERIFY_PROMPT, {"context": format_context(x["docs"]), "answer": x["answer"]})
        claims = rep.claims[:8]
        if not claims:
            return None
        pts = sum(1.0 if c.verdict == "supported" else 0.5 if c.verdict == "partial" else 0.0 for c in claims)
        return {"score": round(pts / len(claims), 3), "claims": [c.model_dump() for c in claims]}

    async def followups(x):
        titles = ", ".join(sorted({d.metadata.get("title", "") for d in x["docs"]})) or "the user's documents"
        res = await astructured(llm, FollowUps, FOLLOWUP_PROMPT, {"titles": titles, "question": x["question"], "answer": x["answer"][:1500]})
        return [q.strip() for q in res.questions if q.strip()][:3]

    async def safe(fn, x):
        try:
            return await fn(x)
        except Exception as exc:
            return {"error": str(exc)[:200]}

    async def run_grounding(x):
        return await safe(grounding, x)

    async def run_followups(x):
        return await safe(followups, x)

    # RunnableParallel runs both branches concurrently on ainvoke
    return RunnableParallel(grounding=RunnableLambda(run_grounding), followups=RunnableLambda(run_followups))


# ---------------------------------------------------------------- document briefs
class DocBrief(BaseModel):
    summary: str = Field(description="2-3 simple sentences on what this document is and covers")
    topics: list[str] = Field(description="Up to 6 key topics, 1-3 words each")
    questions: list[str] = Field(description="4 simple questions a patient could ask about this document")


BRIEF_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You write a one-glance card for a medical document (drug leaflet, prescription, report) for an ordinary reader. Be factual and simple; do not give medical advice."),
    ("human", "Title: {title}\n\nExcerpts:\n{excerpts}"),
])


async def make_brief(llm: BaseChatModel, title: str, chunks: list[Document]) -> dict:
    n = len(chunks)
    picks = chunks if n <= 8 else [chunks[int(i * (n - 1) / 7)] for i in range(8)]  # spread across the doc
    excerpts = "\n---\n".join(c.page_content[:700] for c in picks)[:6500]
    brief = await astructured(llm, DocBrief, BRIEF_PROMPT, {"title": title, "excerpts": excerpts})
    return {"summary": brief.summary.strip(), "topics": brief.topics[:6], "questions": brief.questions[:4]}


# ---------------------------------------------------------------- research agent
AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are Parchi's medicine research agent. Search the medicine library (and the user's prescription, if any) "
     "several times with different queries when needed, list documents, and use calculate for any arithmetic "
     "(e.g. total tablets for a course). Cite passages with the [n] numbers returned by search_library. "
     "Never prescribe or change doses; for dose questions restate the prescription and advise confirming with a pharmacist. "
     "If the library lacks the answer, start with \"" + NOT_FOUND + ".\" {style}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_safe_eval(node.right)) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


class SourceCollector:
    """Gives every passage the agent sees a stable citation number."""

    def __init__(self):
        self.docs: list[Document] = []
        self._by_id: dict[str, int] = {}

    def add(self, d: Document) -> int:
        cid = d.metadata["chunk_id"]
        if cid not in self._by_id:
            d.metadata["cite"] = len(self.docs) + 1
            d.metadata["rank"] = d.metadata["cite"]
            self.docs.append(d)
            self._by_id[cid] = d.metadata["cite"]
        return self._by_id[cid]


def make_agent(llm: BaseChatModel, store: LibraryStore, settings: RetrievalSettings, collector: SourceCollector, callbacks: list):
    base = RetrievalSettings(mode="hybrid", k=min(settings.k, 5), doc_ids=settings.doc_ids, vector_weight=settings.vector_weight)

    @tool
    def search_library(query: str) -> str:
        """Search the medicine library and the user's prescription. Returns numbered passages; cite them as [n]."""
        docs = retrieve(store, base, query, callbacks=callbacks)
        if not docs:
            return "No matching passages."
        return "\n\n".join(f"[{collector.add(d)}] {d.metadata['title']} ({d.metadata['locator']})\n{d.page_content}" for d in docs)

    @tool
    def list_documents() -> str:
        """List the documents in the library with a one-line summary each."""
        docs = [d for d in store.list_docs() if d.get("status") == "ready"]
        if settings.doc_ids is not None:
            docs = [d for d in docs if d["id"] in settings.doc_ids]
        return "\n".join(f"- {d['name']} ({d['chunks']} chunks): {(d.get('brief') or {}).get('summary', '')}" for d in docs) or "Library is empty."

    @tool
    def calculate(expression: str) -> str:
        """Exact arithmetic, e.g. total tablets for a course '2 * 5'. Use plain numbers without units."""
        try:
            return str(round(_safe_eval(ast.parse(expression, mode="eval")), 6))
        except Exception as exc:
            return f"Error: {exc}"

    tools = [search_library, list_documents, calculate]
    agent = create_tool_calling_agent(llm, tools, AGENT_PROMPT)
    return AgentExecutor(agent=agent, tools=tools, max_iterations=6, handle_parsing_errors=True,
                         return_intermediate_steps=True)


def trim_history(messages: list[BaseMessage], n: int) -> list[BaseMessage]:
    from langchain_core.messages import trim_messages
    if not messages:
        return []
    return trim_messages(messages, strategy="last", token_counter=len, max_tokens=n, start_on="human", include_system=False)
