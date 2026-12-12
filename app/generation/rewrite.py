"""Query rewriting: turn the user's question (plus optional chat history) into a standalone search query.

Rewriting only improves retrieval. It never affects access control, which is applied to whatever query results.
Any failure (LLM error, bad JSON, empty or oversized output) falls back to the original question.
"""
import logging

from app.llm import LLMClient, LLMResult

from .guardrails import parse_model_json
from .prompts import REWRITE_SYSTEM, build_rewrite_prompt

log = logging.getLogger(__name__)
MAX_QUERY_CHARS = 300


def rewrite_query(llm: LLMClient, question: str, history: list[tuple[str, str]]) -> tuple[str, LLMResult | None]:
    """Return (query_to_search_with, llm_result_or_None)."""
    result = None
    try:
        result = llm.generate(build_rewrite_prompt(question, history), system=REWRITE_SYSTEM, json_output=True)
        query = parse_model_json(result.text).get("query")
        if isinstance(query, str) and 0 < len(query.strip()) <= MAX_QUERY_CHARS:
            return query.strip(), result
        log.warning("Rewrite returned an unusable query; using the original")
    except Exception as exc:  # noqa: BLE001 - rewriting is best-effort
        log.warning("Query rewrite failed (%s); using the original query", type(exc).__name__)
    return question, result
