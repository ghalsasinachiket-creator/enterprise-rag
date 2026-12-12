"""Pick MIN_RERANK_SCORE using the REAL retriever and re-ranker.

    python -m scripts.calibrate_threshold

Stop the API server first (embedded Qdrant locks its folder). No LLM calls are made.

It measures the top re-rank score for
  - the 12 planted-fact questions, each asked by a user cleared exactly for that fact (should be HIGH), and
  - questions the documents cannot answer, asked by an all-access user (should be LOW),
then suggests the threshold that best separates the two groups.
"""
import json
from pathlib import Path

from app.auth import Principal
from app.config import get_settings
from app.retrieval.service import build_retriever

UNANSWERABLE = [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    "Who won the cricket world cup?",
    "What is the CEO's home address?",
    "What is the dental insurance coverage limit?",
    "What is the office wifi password?",
    "How many days of paid sabbatical do employees get?",
    "What is the company's carbon offset target for 2030?",
    "Which vendor supplies the office coffee machines?",
    "What is the interest rate on the company's bank loan?",
]


def choose_threshold(answerable: list[float], unanswerable: list[float]) -> tuple[float, float, float]:
    """Return (threshold, share of answerable kept, share of unanswerable rejected), maximising their average."""
    best = (0.0, 1.0, 0.0)
    best_value = -1.0
    for t in sorted(set(answerable + unanswerable)):
        kept = sum(s >= t for s in answerable) / len(answerable)
        rejected = sum(s < t for s in unanswerable) / len(unanswerable)
        value = kept + rejected
        if value > best_value + 1e-9:
            best, best_value = (t, kept, rejected), value
    return best


def main() -> None:
    retriever = build_retriever(get_settings())
    canaries = json.loads(Path("data/ground_truth/canaries.json").read_text())

    answerable = []
    print("\nAnswerable questions (user cleared for exactly that fact):")
    for c in canaries:
        user = Principal("calibration", "tester", (c["department"],), c["access_tier"])
        ranked = retriever.retrieve(c["question"], user)
        score = ranked[0].score if ranked else 0.0
        found = bool(ranked) and ranked[0].hit.metadata["source"] == c["source"]
        answerable.append(score)
        print(f"  {score:8.4f}  top hit is the right file: {str(found):5}  {c['question']}")

    everyone = Principal("calibration", "tester", ("*",), "confidential")
    unanswerable = []
    print("\nUnanswerable questions (all-access user):")
    for q in UNANSWERABLE:
        ranked = retriever.retrieve(q, everyone)
        score = ranked[0].score if ranked else 0.0
        unanswerable.append(score)
        print(f"  {score:8.4f}  {q}")

    t, kept, rejected = choose_threshold(answerable, unanswerable)
    print(f"\nanswerable:   min={min(answerable):.4f}  max={max(answerable):.4f}")
    print(f"unanswerable: min={min(unanswerable):.4f}  max={max(unanswerable):.4f}")
    print(f"\nSuggested threshold {t:.4f}: keeps {kept:.0%} of answerable, rejects {rejected:.0%} of unanswerable")
    if min(answerable) <= max(unanswerable):
        print("The groups overlap, so no threshold is perfect. The answer guardrails (verbatim quotes, number "
              "checks, 'not answerable') still apply after this gate; prefer a lower threshold to avoid "
              "wrongly refusing real questions.")
    print(f"\nAdd to .env:\nMIN_RERANK_SCORE={t:.4f}")


if __name__ == "__main__":
    main()
