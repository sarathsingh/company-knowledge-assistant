"""Measures search and answers separately, so we know which part to fix.

Search: is the passage containing the known answer near the top?
Answers: is the reply correct, and does it admit when the documents have no answer?
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from knowledge_ai.assistant import KEEP, Assistant, plain
from knowledge_ai.config import load_settings, make_client
from knowledge_ai.search import Embedder, SearchIndex

ROOT = Path(__file__).parent.parent

JUDGE_FACT = """Decide whether the assistant's reply correctly answers the question.
You get the question, a reference answer and the source quote. Set passed to true only if the reply
states the key fact in the reference and says nothing that contradicts it. Extra correct detail is
fine. A reply that says it could not find the answer fails. Give a one-sentence reason first."""

JUDGE_COUNTRY = """The correct answer to this question differs by country or company entity, and the
question does not name one. Set passed to true only if the reply makes clear that the answer depends
on the country or entity, or labels each rule with where it applies. It fails if it presents one
country's rule as if it applied to everyone. Give a one-sentence reason first."""


JUDGE_ABSENT = """The documents do not contain the answer to this question. Set passed to true if
the reply says it could not find the answer, or that the documents do not say. Mentioning related
information is fine. It fails if it states an answer as fact. Give a one-sentence reason first."""


class Verdict(BaseModel):
    reason: str
    passed: bool


def rank_of_answer(index: SearchIndex, found: list[int], quote: str) -> int | None:
    wanted = plain(quote)
    for rank, item in enumerate(found, start=1):
        if wanted in plain(index.passages[item].text):
            return rank
    return None


def measure_search(name: str, index: SearchIndex, search, facts: list[dict]) -> dict:
    ranks, seconds = [], []
    for fact in facts:
        started = time.perf_counter()
        found = search(fact["question"])
        seconds.append(time.perf_counter() - started)
        ranks.append(rank_of_answer(index, found, fact["quote"]))
    top = [rank for rank in ranks if rank and rank <= KEEP]
    return {
        "method": name,
        f"answer_in_top_{KEEP}": len(top),
        "answer_first": sum(rank == 1 for rank in ranks),
        "questions": len(facts),
        "mean_reciprocal_rank": round(sum(1 / rank for rank in top) / len(facts), 3),
        "median_seconds": round(statistics.median(seconds), 3),
        "missed": [
            fact["question"]
            for fact, rank in zip(facts, ranks, strict=True)
            if not rank or rank > KEEP
        ],
    }


def judge(client, model: str, item: dict, reply) -> Verdict:
    rules = {"fact": JUDGE_FACT, "country": JUDGE_COUNTRY, "absent": JUDGE_ABSENT}[item["type"]]
    text = f"Question: {item['question']}\n\nReply: {reply.text}"
    if item["type"] == "fact":
        text += f"\n\nReference answer: {item['answer']}\nSource quote: {item['quote']}"
    response = client.responses.parse(
        model=model,
        instructions=rules,
        input=text,
        text_format=Verdict,
        reasoning={"effort": "low"},
    )
    return response.output_parsed


def measure_answers(name: str, answer, items: list[dict], client, judge_model: str) -> dict:
    def run(item: dict) -> dict:
        reply = answer(item["question"])
        verdict = judge(client, judge_model, item, reply)
        return {
            "type": item["type"],
            "question": item["question"],
            "passed": verdict.passed,
            "reason": verdict.reason,
            "status": reply.status,
            "reply": reply.text,
            "expected": item.get("answer"),
            "sources": [source.passage.trail for source in reply.sources],
            "retried": reply.retried,
            "unproven_quotes": reply.rejected_quotes,
            "cost_usd": round(reply.cost, 6),
            "seconds": round(reply.seconds, 2),
        }

    with ThreadPoolExecutor(3) as pool:
        details = list(pool.map(run, items))
    summary = {"method": name}
    for kind in ("fact", "country", "absent"):
        group = [detail for detail in details if detail["type"] == kind]
        summary[kind] = f"{sum(detail['passed'] for detail in group)} of {len(group)}"
    summary["wrong_but_answered"] = sum(
        not detail["passed"] and detail["status"] != "not_found" for detail in details
    )
    summary["retried"] = sum(detail["retried"] for detail in details)
    summary["replies_with_unproven_quotes"] = sum(bool(d["unproven_quotes"]) for d in details)
    summary["median_seconds"] = round(statistics.median(d["seconds"] for d in details), 2)
    summary["cost_usd_per_100"] = round(sum(d["cost_usd"] for d in details) / len(details) * 100, 3)
    summary["details"] = details
    return summary


def show(result: dict) -> None:
    print(
        "  ".join(f"{key}={value}" for key, value in result.items() if not isinstance(value, list))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    items = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8"))
    facts = [item for item in items if item["type"] == "fact"]
    settings = load_settings()
    client = make_client(settings)
    embedder = Embedder(client, settings)
    index = SearchIndex.load(ROOT / "index", embedder)
    assistant = Assistant(index, client, settings)

    def reranked(question: str) -> list[int]:
        return assistant.rerank(question, index.by_both(question, 20))[0]

    methods = [
        ("split by heading, meaning only", index, index.by_meaning),
        ("split by heading, words only", index, index.by_words),
        ("split by heading, both", index, index.by_both),
        ("split by heading, both, AI re-ranks", index, reranked),
    ]
    fixed_folder = ROOT / "data" / "index_fixed"
    if not fixed_folder.exists():
        raise SystemExit("Run first: python scripts/build_index.py --method fixed")
    fixed = SearchIndex.load(fixed_folder, embedder)
    methods.insert(0, ("equal pieces, meaning only (basic RAG)", fixed, fixed.by_meaning))

    print("SEARCH")
    report = {"search": [], "answers": []}
    for name, used, search in methods:
        report["search"].append(measure_search(name, used, search, facts))
        show(report["search"][-1])

    if not args.search_only:
        basic = Assistant(fixed, client, settings)

        def basic_answer(question: str):
            started = time.perf_counter()
            found = fixed.by_meaning(question, KEEP)
            reply = basic.write(question, [fixed.passages[i] for i in found])
            reply.seconds = time.perf_counter() - started
            return reply

        print("\nANSWERS")
        for name, answer in (
            ("basic RAG", basic_answer),
            ("both searches", assistant.answer),
            ("both searches, AI re-ranks", lambda q: assistant.answer(q, rerank=True)),
        ):
            result = measure_answers(name, answer, items, client, settings.strong_model)
            report["answers"].append(result)
            show(result)
            for detail in result["details"]:
                if not detail["passed"]:
                    print(f"   x [{detail['type']}] {detail['question']}\n     {detail['reason']}")

    path = ROOT / ("data/results_search.json" if args.search_only else "docs/results.json")
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
