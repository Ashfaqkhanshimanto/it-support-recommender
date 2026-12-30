"""Evaluate retrieval with held-out *questions*. Synthetic examples, not real-world proof."""
import argparse
import json
from pathlib import Path

from core import CountRecommender, load_guides, hit_at_k
from rag import OllamaClient, SemanticRetriever


def evaluate(retriever, questions):
    hits_1 = hits_3 = 0
    details = []
    for row in questions:
        picks = retriever.search(row["question"], top_k=3)
        hits_1 += hit_at_k(picks, row["expected_id"], 1)
        hits_3 += hit_at_k(picks, row["expected_id"], 3)
        details.append((row["question"], row["expected_id"], picks[0]["id"] if picks else "none"))
    n = len(questions)
    return {"n": n, "hit@1": hits_1/n, "hit@3": hits_3/n, "mistakes": [row for row in details if row[1] != row[2]]}


DATASETS = {"Starter questions": "test_queries.json", "Fresh paraphrases": "paraphrase_queries.json"}


def load_cases(label):
    return json.loads((Path(__file__).parent / "data" / DATASETS[label]).read_text(encoding="utf-8"))


def report(label, result):
    print(f"{label} | tests={result['n']} | Hit@1={result['hit@1']:.1%} | Hit@3={result['hit@3']:.1%}")
    for question, expected, predicted in result["mistakes"]:
        print(f"  {question} | expected={expected} predicted={predicted}")


def main():
    parser = argparse.ArgumentParser(description="Compare retrieval on fixed, hand-written queries.")
    parser.add_argument("--semantic", action="store_true", help="Also test all-minilm in local Ollama.")
    args = parser.parse_args()
    guides = load_guides()
    base = CountRecommender(guides)
    semantic = SemanticRetriever(guides, OllamaClient()) if args.semantic else None
    print("Hand-written sample queries. Retrieval results do not measure real-world performance or generation correctness.")
    for label in DATASETS:
        print(f"\n{label}:")
        cases = load_cases(label)
        report("CountVectorizer + cosine", evaluate(base, cases))
        if semantic:
            report("Ollama all-minilm + cosine", evaluate(semantic, cases))


if __name__ == "__main__":
    main()
