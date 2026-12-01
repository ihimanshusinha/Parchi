"""Groq chat models, LLM cache, usage callbacks and structured-output helper."""
import json
import re
import time
from typing import Any, Type, TypeVar

from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.globals import set_llm_cache
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import LLMResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel

from . import config

# Identical non-streaming prompts (multi-query expansions, briefs, eval questions) are served from cache.
set_llm_cache(InMemoryCache())

T = TypeVar("T", bound=BaseModel)


class MissingKey(Exception):
    pass


def resolve_key(header_key: str | None) -> str:
    key = (header_key or "").strip() or config.GROQ_API_KEY
    if not key:
        raise MissingKey("Add a Groq API key (top-right) or set GROQ_API_KEY on the server.")
    return key


def make_llm(api_key: str, model: str | None = None, temperature: float = 0.2, fast: bool = False) -> BaseChatModel:
    model = model or (config.FAST_MODEL if fast else config.DEFAULT_MODEL)
    kwargs: dict[str, Any] = {}
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low" if fast else config.REASONING_EFFORT
    elif "qwen" in model or "deepseek" in model:
        kwargs["reasoning_format"] = "hidden"
    return ChatGroq(model=model, api_key=api_key, temperature=temperature, max_retries=2, timeout=90, **kwargs)


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()


class ThinkFilter:
    """Streaming-safe removal of <think>...</think> blocks some models emit."""

    def __init__(self):
        self.buf = ""
        self.inside = False

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out = ""
        while True:
            if self.inside:
                end = self.buf.find("</think>")
                if end < 0:
                    self.buf = self.buf[-8:]
                    return out
                self.buf = self.buf[end + 8:]
                self.inside = False
            else:
                start = self.buf.find("<think>")
                if start < 0:
                    safe = len(self.buf) - 7  # keep a tail in case a tag is split
                    if safe > 0:
                        out += self.buf[:safe]
                        self.buf = self.buf[safe:]
                    return out
                out += self.buf[:start]
                self.buf = self.buf[start + 7:]
                self.inside = True

    def flush(self) -> str:
        rest = "" if self.inside else self.buf
        self.buf = ""
        return rest


class UsageTracker(BaseCallbackHandler):
    """Counts LLM calls, tokens and time across a whole request."""

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.models: set[str] = set()
        self._starts: dict = {}
        self.llm_ms = 0.0

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
        self._starts[run_id] = time.perf_counter()
        name = (kw.get("invocation_params") or {}).get("model") or (kw.get("metadata") or {}).get("ls_model_name")
        if name:
            self.models.add(name)

    def on_llm_end(self, response: LLMResult, *, run_id, **kw):
        self.calls += 1
        t0 = self._starts.pop(run_id, None)
        if t0:
            self.llm_ms += (time.perf_counter() - t0) * 1000
        for gens in response.generations:
            for g in gens:
                um = getattr(getattr(g, "message", None), "usage_metadata", None)
                if um:
                    self.input_tokens += um.get("input_tokens", 0)
                    self.output_tokens += um.get("output_tokens", 0)
                    return
        tu = (response.llm_output or {}).get("token_usage") or {}
        self.input_tokens += tu.get("prompt_tokens", 0)
        self.output_tokens += tu.get("completion_tokens", 0)

    def summary(self) -> dict:
        return {"llm_calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "models": sorted(self.models), "llm_ms": round(self.llm_ms)}


async def astructured(llm: BaseChatModel, schema: Type[T], prompt: ChatPromptTemplate, inputs: dict, config: dict | None = None) -> T:
    """Tool-calling structured output, falling back to a PydanticOutputParser + JSON repair."""
    try:
        chain = prompt | llm.with_structured_output(schema)
        result = await chain.ainvoke(inputs, config=config)
        if result is not None:
            return result
    except Exception:
        pass
    parser = PydanticOutputParser(pydantic_object=schema)
    msgs = (await prompt.ainvoke(inputs)).to_messages()
    msgs[-1].content += "\n\n" + parser.get_format_instructions()
    raw = await llm.ainvoke(msgs, config=config)
    text = strip_think(raw.content if isinstance(raw.content, str) else str(raw.content))
    try:
        return parser.parse(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return schema.model_validate(json.loads(m.group(0)))
