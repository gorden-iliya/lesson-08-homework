import json
from pathlib import Path

from client import opensearch_client
from judges import completeness, context_relevance, faithfulness, refused, JudgeError
from planner import plan_subjects
from pipeline import ask
QUESTIONS = Path(__file__).resolve().parent / "data" / "eval_questions.jsonl"

TOP_K = 5
RETRIEVE_SAME_AS_TOP_K = 5
RETRIEVE_N_RERANK = 20

CONFIGS = [
    {"name": "baseline", "use_filter": False, "use_rerank": False, "retrieve_n": RETRIEVE_SAME_AS_TOP_K, "top_k": TOP_K},
    {"name": "+subject-filter", "use_filter": True, "use_rerank": False, "retrieve_n": RETRIEVE_SAME_AS_TOP_K, "top_k": TOP_K},
    {"name": "+rerank", "use_filter": False, "use_rerank": True, "retrieve_n": RETRIEVE_N_RERANK, "top_k": TOP_K},
    {"name": "+subject-filter-and-rerank", "use_filter": True, "use_rerank": True, "retrieve_n": RETRIEVE_N_RERANK, "top_k": TOP_K}
]

def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]

def score_or_none(qid: str, name: str, fn, *args) -> float | None:
    try:
        return fn(*args)[0]
    except JudgeError as e:
        print(f"    ! {name} failed for {qid}: {e}")
        return None

def evaluate(client, questions: list[dict]) -> dict:
    plans = {q["id"]: plan_subjects(q["question"]) for q in questions}

    results = {}
    for config in CONFIGS:
        agg = {"faithfulness": [], "context_relevance": [], "completeness": [], "refusal_ok": []}
        print(f"\n=== config: {config['name']} ===")
        for q in questions:
            res = ask(q["question"], q["audience"],
                      subjects=plans[q["id"]],
                      updated_after=q.get("updated_after"),
                      use_filter=config["use_filter"],
                      use_rerank=config["use_rerank"],
                      retrieve_n=config["retrieve_n"],
                      top_k=config["top_k"])
            contexts, ans = res["contexts"], res["answer"]
            texts = [c["text"] for c in contexts]
            if q["expect_refusal"]:
                ok = refused(ans)
                agg["refusal_ok"].append(1.0 if ok else 0.0)
                print(f"  {q['id']:20} refusal expected -> {'refused OK' if ok else 'ANSWERED (bad)'}")
            else:
                f = score_or_none(q["id"], "faithfulness", faithfulness, q["question"], texts, ans)
                r = score_or_none(q["id"], "context_relevance", context_relevance, q["question"], texts)
                c = score_or_none(q["id"], "completeness", completeness, q["question"], q["key_facts"], ans)
                agg["faithfulness"].append(f)
                agg["context_relevance"].append(r)
                agg["completeness"].append(c)
                print(f"  {q['id']:20} faith={fmt(f)} ctx_rel={fmt(r)} complete={fmt(c)}")
        results[config["name"]] = agg
    return results

def fmt(x: float | None) -> str:
    return " n/a" if x is None else f"{x:.2f}"

def mean(xs: list[float] | None) -> float | None:
    present = [x for x in xs if x is not None]
    return sum(present) / len(present) if present else None

def report(results: dict) -> None:
    print("\n" + "=" * 70)
    print("SUBJECT FILTER AND RERANKER — measured effect (averages over the question set)")
    print("\n" + "=" * 70)
    header = f"{'config':30} {'faithful':>9} {'ctx_rel':>9} {'complete':>9} {'refuse_ok':>10}"
    print(header)
    print("-" * len(header))
    for name, agg in results.items():
        print(f"{name:30} {fmt(mean(agg['faithfulness'])):>9} {fmt(mean(agg['context_relevance'])):>9} "
              f"{fmt(mean(agg['completeness'])):>9} {fmt(mean(agg['refusal_ok'])):>10}")
    print("\nRead it: the subject filter and rerank should lift ctx_rel (fewer off-topic chunks reach")
    print("the model). Watch complete — if the planner mis-plans a subject, the chunk with")
    print("a needed fact gets filtered out or reranked and the fact disappears from the answer.")

def main() -> None:
    client = opensearch_client()
    questions = load_questions()
    print(f"Evaluating {len(questions)} questions x {len(CONFIGS)} configs with 3 judges "
          "— this makes a lot of Nova calls (a few minutes).")
    report(evaluate(client, questions))

if __name__ == "__main__":
    main()