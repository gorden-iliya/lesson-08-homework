import json
import argparse
import retrieval
from rewrite import rewrite_query



from datetime import datetime
from pathlib import Path

from judges import completeness, context_relevance, faithfulness, refused, JudgeError
from planner import plan_subjects
from pipeline import ask

QUESTIONS = Path(__file__).resolve().parent / "data" / "eval_questions.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

TOP_K = 5
RETRIEVE_SAME_AS_TOP_K = 5
RETRIEVE_N_RERANK = 20

# Extra prompt rules, kept as named pieces so they can be combined below.
EXCEPTIONS_RULE = " When the context states conditions or exceptions, or what IS allowed, include them."
STRICT_RULE = (
    " If the question assumes something the context does not state - such as a named list, "
    "a specific number of items, or a term the context never uses - reply exactly: "
    "I don't have that information. Never rename, merge or extend other content from the "
    "context to fit the question."
)

PROMPTS = {
    "base": retrieval.SYSTEM,
    "calc": retrieval.SYSTEM + (
        " When the answer requires a calculation, show each step "
        "(base + per-year x years, then apply any cap) before the result."
    ),
    "exceptions": retrieval.SYSTEM + EXCEPTIONS_RULE,
    "strict": retrieval.SYSTEM + STRICT_RULE,
    # strict + exceptions: refuse false premises, but still include what IS allowed
    "strict-exc": retrieval.SYSTEM + STRICT_RULE + EXCEPTIONS_RULE,
}

CONFIGS = [
    {"name": "baseline", "use_filter": False, "use_rerank": False, "retrieve_n": RETRIEVE_SAME_AS_TOP_K, "top_k": TOP_K},
    {"name": "+subject-filter", "use_filter": True, "use_rerank": False, "retrieve_n": RETRIEVE_SAME_AS_TOP_K, "top_k": TOP_K},
    {"name": "+rerank", "use_filter": False, "use_rerank": True, "retrieve_n": RETRIEVE_N_RERANK, "top_k": TOP_K},
    {"name": "+subject-filter-and-rerank", "use_filter": True, "use_rerank": True, "retrieve_n": RETRIEVE_N_RERANK, "top_k": TOP_K},
    {"name": "+filter-rerank-rewrite", "use_filter": True, "use_rerank": True, "use_rewrite": True, "retrieve_n": RETRIEVE_N_RERANK, "top_k": TOP_K}
]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="?", default="run", help="run name, used in the results file")
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--retrieve-n", type=int, default=RETRIEVE_N_RERANK)
    p.add_argument("--min-score", type=float, default=retrieval.MIN_SCORE)
    p.add_argument("--prompt", choices=PROMPTS, default="base")
    p.add_argument("--configs", nargs="+",
                   default=[c["name"] for c in CONFIGS],
                   choices=[c["name"] for c in CONFIGS],
                   help="Which configs to run?")
    p.add_argument("--search", choices=["knn", "hybrid"], default="knn")
    p.add_argument("--bm25-weight", type=float, default=retrieval.BM25_WEIGHT)
    return p.parse_args()

def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]

def score_or_none(qid: str, name: str, fn, *args) -> tuple[float | None, str]:
    try:
        score, reason = fn(*args)
        return score, reason
    except JudgeError as e:
        print(f"    ! {name} failed for {qid}: {e}")
        return None, f"JUDGE FAILED: {e}"

def recall_at_k(contexts: list[dict], expected: list[str]) -> float:
    found = {c["source"] for c in contexts}
    return len(found & set(expected)) / len(expected)

def mrr(contexts: list[dict], expected: list[str]) -> float:
    for rank, c in enumerate(contexts, 1):
        if c["source"] in expected:
            return 1 / rank
    return 0.0

def evaluate(questions: list[dict], configs, log_path: Path) -> dict:
    plans = {q["id"]: plan_subjects(q["question"]) for q in questions}
    rewrites =({q["id"]: rewrite_query(q["question"]) for q in questions}
               if any(c.get("use_rewrite") for c in configs) else {})
    results = {}
    with log_path.open("w", encoding="utf-8") as log:
        for config in configs:
            agg = {"faithfulness": [], "context_relevance": [], "completeness": [], "refusal_ok": [],
                "recall": [], "mrr": []}
            print(f"\n=== config: {config['name']} ===")
            for q in questions:
                res = ask(q["question"], q["audience"],
                        subjects=plans[q["id"]],
                        updated_after=q.get("updated_after"),
                        use_filter=config["use_filter"],
                        use_rerank=config["use_rerank"],
                        retrieve_n=config["retrieve_n"],
                        use_rewrite=config.get("use_rewrite", False),
                        queries=rewrites.get(q["id"]),
                        top_k=config["top_k"])
                contexts, ans = res["contexts"], res["answer"]
                texts = [c["text"] for c in contexts]

                record = {
                    "config": config["name"], "id": q["id"], "type": q.get("type"),
                    "audience": q["audience"], "question": q["question"],
                    "subjects": res["subjects"], "updated_after": q.get("updated_after"),
                    "retrieved_sources": [c["source"] for c in res["retrieved"]],
                    "context_sources": [c["source"] for c in contexts],
                    "expected_source": q["expected_source"],
                    "queries": res["queries"],
                    "answer": ans
                }

                if q["expected_source"]:
                    record["recall"] = recall_at_k(contexts, q["expected_source"])
                    record["mrr"] = mrr(contexts, q["expected_source"])
                    agg["recall"].append(record["recall"])
                    agg["mrr"].append(record["mrr"])

                if q["expect_refusal"]:
                    ok = refused(ans)
                    record["refusal_ok"] = ok
                    agg["refusal_ok"].append(1.0 if ok else 0.0)
                    print(f"  {q['id']:20} refusal expected -> {'refused OK' if ok else 'ANSWERED (bad)'}")
                else:
                    f, f_why = score_or_none(q["id"], "faithfulness", faithfulness, q["question"], texts, ans)
                    r, r_why = score_or_none(q["id"], "context_relevance", context_relevance, q["question"], texts)
                    c, c_why = score_or_none(q["id"], "completeness", completeness, q["question"], q["key_facts"], ans)

                    record.update({
                        "faithfulness": f, "faithfulness_reason": f_why,
                        "context_relevance": r, "context_relevance_reason": r_why,
                        "completeness": c, "completeness_reason": c_why
                    })

                    agg["faithfulness"].append(f)
                    agg["context_relevance"].append(r)
                    agg["completeness"].append(c)
                    print(f"  {q['id']:20} rec={fmt(record.get('recall'))} "
                          f"faith={fmt(f)} ctx_rel={fmt(r)} complete={fmt(c)}")
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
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
    header = (f"{'config':30} {'recall':>7} {'mrr':>6} {'faithful':>9} {'ctx_rel':>9} "
              f"{'complete':>9} {'refuse_ok':>10}")
    print(header)
    print("-" * len(header))
    for name, agg in results.items():
        print(f"{name:30} {fmt(mean(agg['recall'])):>7} {fmt(mean(agg['mrr'])):>6} "
              f"{fmt(mean(agg['faithfulness'])):>9} {fmt(mean(agg['context_relevance'])):>9} "
              f"{fmt(mean(agg['completeness'])):>9} {fmt(mean(agg['refusal_ok'])):>10}")
    print("\nRead it: the subject filter and rerank should lift ctx_rel (fewer off-topic chunks reach")
    print("the model). Watch complete — if the planner mis-plans a subject, the chunk with")
    print("a needed fact gets filtered out or reranked and the fact disappears from the answer.")

def main() -> None:
    args = parse_args()

    retrieval.MIN_SCORE = args.min_score
    retrieval.SEARCH_MODE = args.search
    retrieval.SYSTEM = PROMPTS[args.prompt]
    retrieval.BM25_WEIGHT = args.bm25_weight
    configs = [dict(c, top_k=args.top_k, retrieve_n=args.retrieve_n if c["use_rerank"] else args.top_k)
               for c in CONFIGS if c["name"] in args.configs]

    run_name = args.name
    RESULTS_DIR.mkdir(exist_ok=True)
    log_path = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M}_{run_name}.jsonl"

    questions = load_questions()
    print(f"Evaluating {len(questions)} questions x {len(configs)} configs with 3 judges "
          "— this makes a lot of Nova calls (a few minutes).")
    report(evaluate(questions, configs, log_path))
    print(f"\nDetails written to {log_path}")

if __name__ == "__main__":
    main()