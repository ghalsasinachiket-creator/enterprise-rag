"""Test doubles for the LLM and the retriever."""
import re

from app.llm import LLMResult
from app.retrieval.reranker import RankedHit
from app.retrieval.vectorstore import Hit


class ScriptedLLM:
    """Replies come from a list (each item: str, Exception, or callable(prompt)->str). The last item repeats."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, prompt, *, system=None, json_output=False, max_output_tokens=None):
        self.calls.append({"prompt": prompt, "system": system, "json": json_output})
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        text = reply(prompt) if callable(reply) else reply
        return LLMResult(text=text, prompt_tokens=10, completion_tokens=5)

    @property
    def prompts(self):
        return [c["prompt"] for c in self.calls]


class FakeRetriever:
    def __init__(self, hits):
        self.hits, self.queries = hits, []

    def retrieve(self, query, principal, **kwargs):
        self.queries.append(query)
        return self.hits


def make_hit(text, *, score=0.9, source="finance/confidential/2025-03-09_budget.pdf", page=3,
             department="finance", tier="confidential", tier_level=2):
    return RankedHit(Hit("id-" + str(abs(hash(text)) % 10**6), score, text,
                         {"source": source, "page_number": page, "department": department,
                          "access_tier": tier, "tier_level": tier_level}), score)


def source_blocks(prompt: str) -> dict[str, str]:
    """Parse <source id="S1">...</source> blocks out of an answer prompt."""
    return {m.group(1): m.group(2) for m in re.finditer(r'<source id="(S\d+)">\n(.*?)\n</source>', prompt, re.DOTALL)}


def json_answer(answer, citations, answerable=True):
    import json
    return json.dumps({"answerable": answerable, "answer": answer,
                       "citations": [{"source_id": s, "quote": q} for s, q in citations]})
