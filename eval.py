import json
from pathlib import Path

from client import opensearch_client
from judges import completeness, context_relevance, faithfulness, refused
from planner import plan_subjects
from retrieval import answer, retrieve

QUESTIONS = Path(__file__).resolve().parent / "data" / "eval_questions.jsonl"
TOP_K = 5

CONFIGS = [
    {"name": "baseline", "use_filter": False},
    {"name": "+subject-filter", "use_filter": True}
]

def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]

def evaluate(client, questions: list[dict]) -> dict:
    plans = {q["id"]: plan_subjects(q["question"]) for q in questions}

    results = {}
    for config in CONFIGS:
        agg = {"faithfulness": [], "context_relevance": [], "completeness": [], "refusal_ok": []}
        print(f"\n=== config: {config['name']} ===")
        for q in questions:
            subjects = plans[q["id"]] if config["use_filter"] else None
            contexts = retrieve(client, q["question"], q["audience"], subjects, TOP_K)
            ans = answer(q["question"], contexts)

            if q["expect_refusal"]:
                ok = refused(ans)
                agg["refusal_ok"].append(1.0 if ok else 0.0)
                print(f"  {q['id']:16} refusal expected -> {'refused OK' if ok else 'ANSWERED (bad)'}")
            else:
                f, _ = faithfulness(q["question"], contexts, ans)
                r, _ = context_relevance(q["question"], contexts)
                c,_ = completeness(q["question"], q["key_facts"], ans)
                agg["faithfulness"].append(f)
                agg["context_relevance"].append(r)
                agg["completeness"].append(c)
                print(f"  {q['id']:16} faith={f:.2f} ctx_rel={r:.2f} complete={c:.2f}")
        results[config["name"]] = agg
    return results

def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs  else float("nan")

def report(results: dict) -> None:
    print("\n" + "=" * 66)
    print("SUBJECT FILTER — measured effect (averages over the question set)")
    print("\n" + "=" * 66)
    header = f"{'config':18} {'faithful':>9} {'ctx_rel':>.9} {'complete':>9} {'refuse_ok':>10}"
    print(header)
    print("-" * len(header))
    for name, agg in results.items():
        print(f"{name:18} {mean(agg['faithfulness']):>9.2f} {mean(agg['context_relevance']):>9.2f} "
              f"{mean(agg['completeness']):>9.2f} {mean(agg['refusal_ok']):>10.2f}")
    print("\nRead it: the subject filter should lift ctx_rel (fewer off-topic chunks reach")
    print("the model). Watch complete — if the planner mis-plans a subject, the chunk with")
    print("a needed fact gets filtered out and the fact disappears from the answer.")

def main() -> None:
    client = opensearch_client()
    questions = load_questions()
    print(f"Evaluating {len(questions)} questions x {len(CONFIGS)} configs with 3 judges "
          "— this makes a lot of Nova calls (a few minutes).")
    report(evaluate(client, questions))

if __name__ == "__main__":
    main()