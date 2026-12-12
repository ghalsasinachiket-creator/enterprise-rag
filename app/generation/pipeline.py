"""The full RAG flow:

  question -> rewrite -> access-filtered retrieval -> re-rank -> relevance gate -> LLM answer (JSON)
           -> guardrail verification -> answer with verified page citations, or an abstention

The LLM only ever sees chunks the caller is cleared for (the access filter runs inside the vector search),
and nothing it says is returned unless the guardrails can verify it against those chunks.
"""
import logging
from dataclasses import dataclass, field

from app.auth import Principal
from app.llm import LLMClient, LLMResult
from app.retrieval.service import Retriever

from . import guardrails as g
from .prompts import ANSWER_SYSTEM, JSON_RETRY_NOTE, build_answer_prompt
from .rewrite import rewrite_query

log = logging.getLogger(__name__)
ABSTAIN_MESSAGE = "I couldn't find this in the documents you have access to."


class LLMUnavailable(Exception):
    """The answer model could not be reached (after retries)."""


@dataclass
class Citation:
    source_id: str
    quote: str
    source: str
    page: int | None
    location: str
    department: str
    access_tier: str


@dataclass
class RagResult:
    status: str                       # "answered" | "abstained"
    answer: str
    citations: list[Citation] = field(default_factory=list)
    abstain_reason: str | None = None
    rewritten_query: str = ""
    usage: dict = field(default_factory=dict)
    retrieved: list[dict] = field(default_factory=list)


def _location(meta: dict) -> str:
    if meta.get("page_number"):
        return f"p.{meta['page_number']}"
    if meta.get("row_start"):
        return f"rows {meta['row_start']}-{meta['row_end']}"
    return meta.get("section", "") or ""


class _Usage:
    def __init__(self) -> None:
        self.calls = self.prompt = self.completion = 0

    def add(self, r: LLMResult | None) -> None:
        if r is not None:
            self.calls += 1
            self.prompt += r.prompt_tokens
            self.completion += r.completion_tokens

    def as_dict(self) -> dict:
        return {"llm_calls": self.calls, "prompt_tokens": self.prompt, "completion_tokens": self.completion}


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient, rewrite_llm: LLMClient | None = None, *,
                 min_score: float = 0.0, rewrite_enabled: bool = True, max_history_turns: int = 6):
        self.retriever = retriever
        self.llm = llm
        self.rewrite_llm = rewrite_llm or llm
        self.min_score = min_score
        self.rewrite_enabled = rewrite_enabled
        self.max_history_turns = max_history_turns

    def answer(self, question: str, principal: Principal, *, history: list[tuple[str, str]] | None = None,
               departments: list[str] | None = None, date_from: int | None = None, date_to: int | None = None,
               top_k: int | None = None) -> RagResult:
        usage = _Usage()
        history = [(role, text[:1000]) for role, text in (history or [])][-self.max_history_turns:]

        # 1. rewrite (best effort)
        query = question
        if self.rewrite_enabled:
            query, rewrite_result = rewrite_query(self.rewrite_llm, question, history)
            usage.add(rewrite_result)

        # 2. retrieve + re-rank, with the caller's access filter
        ranked = self.retriever.retrieve(query, principal, departments=departments,
                                         date_from=date_from, date_to=date_to, top_k=top_k)
        retrieved = [{"source": r.hit.metadata["source"], "page": r.hit.metadata.get("page_number"),
                      "score": round(r.score, 4)} for r in ranked]

        def abstain(reason: str) -> RagResult:
            return RagResult("abstained", ABSTAIN_MESSAGE, [], reason, query, usage.as_dict(), retrieved)

        # 3. relevance gate: do not even call the answer model when nothing relevant was found
        if not ranked:
            return abstain(g.NO_RESULTS)
        relevant = [r for r in ranked if r.score >= self.min_score]
        if not relevant:
            return abstain(g.LOW_RELEVANCE)

        # 4. generate (JSON), with one retry if the reply is not parseable
        sources = {f"S{i}": r.hit.text for i, r in enumerate(relevant, start=1)}
        meta = {f"S{i}": r.hit.metadata for i, r in enumerate(relevant, start=1)}
        prompt = build_answer_prompt(question, sources)
        obj = None
        for attempt in range(2):
            try:
                result = self.llm.generate(prompt + (JSON_RETRY_NOTE if attempt else ""),
                                           system=ANSWER_SYSTEM, json_output=True)
            except Exception as exc:  # noqa: BLE001
                log.error("Answer model failed: %s", type(exc).__name__)
                raise LLMUnavailable from exc
            usage.add(result)
            try:
                obj = g.parse_model_json(result.text)
                break
            except ValueError:
                log.warning("Answer model returned invalid JSON (attempt %d)", attempt + 1)
        if obj is None:
            return abstain(g.BAD_MODEL_OUTPUT)

        # 5. verify in code
        try:
            answer, verified = g.verify(obj, sources, question)
        except g.GuardrailFailure as failure:
            log.info("Guardrail rejected the answer: %s", failure.reason)
            return abstain(failure.reason)

        citations = []
        for v in verified:
            m = meta[v.source_id]
            citations.append(Citation(v.source_id, v.quote, m["source"], m.get("page_number"), _location(m),
                                      m["department"], m["access_tier"]))
        return RagResult("answered", answer, citations, None, query, usage.as_dict(), retrieved)
