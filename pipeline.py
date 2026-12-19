from planner import plan_subjects
from retrieval import retrieve, answer
from rerank import rerank
from client import opensearch_client
from rewrite import rewrite_query, merge_ranked

import re

client = opensearch_client()

def ask(question: str, audience: str, *, subjects = None,  updated_after = None, use_filter: bool = True,
        use_rerank = True, retrieve_n = 20, top_k = 4, use_rewrite = False, queries: list[str] | None = None) -> dict:
    if not use_filter:
         subjects = None
    elif subjects is None:
        subjects = plan_subjects(question)
    if not use_rewrite:
        queries = [question]
    elif queries is None:
        queries = rewrite_query(question)
    per_query = [retrieve(client, q, audience, subjects, retrieve_n, updated_after) for q in queries]
    retrieved = merge_ranked(per_query, retrieve_n)
    top = rerank(question, retrieved, top_k) if (use_rerank and retrieved) else retrieved[:top_k]
    return {
            "question": question,
            "queries": queries,
            "audience": audience,
            "subjects": subjects,
            "updated_after": updated_after,
            "retrieved": retrieved,   # wide set, before rerank
            "contexts": top,          # what the model actually saw
            "answer": answer(question, top),
            }

def cited_sources(answer_text: str) -> set[str]:
    """File paths the answer cites, e.g. [handbook/severance.md]."""
    return set(re.findall(r"\[([\w\-]+/[\w\-.]+\.md)\]", answer_text))

def show(result: dict) -> None:
    print("=" * 72)
    print(f"Q: {result['question']}")
    print("=" * 72)

    access = "handbook only (audience=all)" if result["audience"] == "employee" else "handbook + manager_playbook"
    print(f"1. ACCESS FILTER   audience={result['audience']} -> {access}")
    print(f"2. PLANNED SUBJECTS {result['subjects'] or '(none - search everything)'}")
    if result["updated_after"]:
        print(f"   RECENCY FILTER  updated_after={result['updated_after']}")

    print(f"3. RETRIEVED       {len(result['retrieved'])} chunks from "
          f"{len({c['source'] for c in result['retrieved']})} files")
    corpora = {c['corpus'] for c in result['retrieved']}
    print(f"   corpora seen:   {sorted(corpora)}")

    print(f"4. RERANKED TOP-{len(result['contexts'])}")
    for i, c in enumerate(result["contexts"], 1):
        heading = c["text"].splitlines()[0][:60]
        print(f"   {i}. {c['source']:45} {c['last_updated']}  {heading}")

    print("5. ANSWER")
    for line in result["answer"].splitlines():
        print(f"   {line}")

    allowed = {c["source"] for c in result["contexts"]}
    cited = cited_sources(result["answer"])
    print(f"6. CITATIONS       cited={sorted(cited) or 'none'}")
    if cited - allowed:
        print(f"   !! cites files NOT in context: {sorted(cited - allowed)}")
    print()

def main() -> None:
    # Employee: access filter must keep manager_playbook out; answer cites the handbook.
    show(ask("If I've worked here for 3 years and get laid off, how much severance do I get?",
             audience="employee"))

    # Manager: playbook is visible; answer should cite manager_playbook files.
    show(ask("How often should I hold 1:1s with a brand-new report?",
             audience="manager"))

    # Recency: the only severance doc is from 2024, so the pipeline must refuse.
    show(ask("If I've worked here for 3 years and get laid off, how much severance do I get?",
             audience="employee", updated_after="2025-01-01"))


if __name__ == "__main__":
    main()