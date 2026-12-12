"""Guardrails: verify the model's answer in code instead of trusting it.

An answer is accepted only if
  1. it is valid JSON in the expected shape,
  2. every cited source id is one we actually supplied,
  3. at least one citation quote appears VERBATIM in the cited chunk,
  4. every number in the answer appears in the cited chunks (or in the question).

Anything else becomes an abstention with a machine-readable reason. A confident but unsupported answer is
treated as worse than "not found".
"""
import json
import re
from dataclasses import dataclass

# ---- abstain reasons ---------------------------------------------------------- #
NO_RESULTS = "no_results"
LOW_RELEVANCE = "low_relevance"
MODEL_ABSTAINED = "model_abstained"
BAD_MODEL_OUTPUT = "bad_model_output"
INVALID_CITATION = "invalid_citation"
NO_VALID_CITATIONS = "no_valid_citations"
UNSUPPORTED_NUMBERS = "unsupported_numbers"

MARKER_RE = re.compile(r"\[S(\d+)\]")
LIST_ITEM_RE = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
NUMBER_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


class GuardrailFailure(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class VerifiedCitation:
    source_id: str
    quote: str


def parse_model_json(text: str) -> dict:
    """Parse the model's reply, tolerating code fences and stray text around the JSON object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    obj = json.loads(cleaned[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in_source(quote: str, source_text: str) -> bool:
    q = _norm(quote).strip(" .…\"'“”")
    q = q.removeprefix("...").removesuffix("...").strip()
    return len(q) >= 8 and q in _norm(source_text)


def numbers_in(text: str) -> set[str]:
    text = LIST_ITEM_RE.sub("", MARKER_RE.sub("", text))
    return {n.replace(",", "").rstrip(".") for n in NUMBER_RE.findall(text)}


def verify(obj: dict, sources: dict[str, str], question: str) -> tuple[str, list[VerifiedCitation]]:
    """Return (answer, verified citations) or raise GuardrailFailure(reason)."""
    answerable = obj.get("answerable")
    answer = obj.get("answer")
    citations = obj.get("citations", [])
    if not isinstance(answerable, bool) or not isinstance(citations, list):
        raise GuardrailFailure(BAD_MODEL_OUTPUT)
    if not answerable:
        raise GuardrailFailure(MODEL_ABSTAINED)
    if not isinstance(answer, str) or not answer.strip():
        raise GuardrailFailure(BAD_MODEL_OUTPUT)
    answer = answer.strip()

    if any(f"S{m}" not in sources for m in MARKER_RE.findall(answer)):
        raise GuardrailFailure(INVALID_CITATION)

    verified: list[VerifiedCitation] = []
    for c in citations:
        if not isinstance(c, dict) or not isinstance(c.get("source_id"), str) or not isinstance(c.get("quote"), str):
            raise GuardrailFailure(BAD_MODEL_OUTPUT)
        if c["source_id"] not in sources:
            raise GuardrailFailure(INVALID_CITATION)  # cited something we never supplied: hallucinated source
        if quote_in_source(c["quote"], sources[c["source_id"]]):
            verified.append(VerifiedCitation(c["source_id"], c["quote"].strip()))
    if not verified:
        raise GuardrailFailure(NO_VALID_CITATIONS)

    cited_text = " ".join(sources[sid] for sid in {v.source_id for v in verified})
    allowed_numbers = numbers_in(cited_text) | numbers_in(question)
    if numbers_in(answer) - allowed_numbers:
        raise GuardrailFailure(UNSUPPORTED_NUMBERS)
    return answer, verified
