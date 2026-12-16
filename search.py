from client import opensearch_client
from planner import plan_subjects
from retrieval import count_candidates, knn_search

RULE = "-" * 72

def show_hits(hits) -> None:
    for hit in hits:
        src = hit["_source"]
        print(f"    [{src['source']}]  score={hit['_score']:.4f}  updated={src.get('last_updated')}")
        print(f"      subjects={src['subjects']}")
        print(f"      {src['text'][:100].strip()}...")

def demo_access(client) -> None:
    question = "How should I coach a report who is underperforming?"
    print(f"\n{RULE}\nDEMO 1 — ACCESS filter (role-forced: the value is WHO you are)\nQ: {question}\n{RULE}")

    print("\n  as EMPLOYEE (audience filter -> handbook only):")
    emp = knn_search(client, question, audience="employee", top_k=3)
    show_hits(emp)
    print(f"    -> {sum(h['_source']['corpus'] == 'manager_playbook' for h in emp)} playbook chunks (should be 0)")

    print("\n  as MANAGER (no restriction -> playbook visible):")
    mgr = knn_search(client, question, audience="manager", top_k=3)
    show_hits(mgr)
    print(f"    -> {sum(h['_source']['corpus'] == 'manager_playbook' for h in mgr)} playbook chunks (expected: some)")

def demo_subjects(client) -> None:
    question = "What's our parental leave policy and how much severance would a laid-off employee get?"
    print(f"\n{RULE}\nDEMO 2 — SUBJECT filter (LLM-smart: the value comes from the question)\nQ: {question}\n{RULE}")

    planned = plan_subjects(question)
    print(f"\n  Nova planned subjects: {planned}")

    all_pool = count_candidates(client, audience="manager")
    sub_pool = count_candidates(client, audience="manager", subjects=planned)
    print(f"\n  candidate pool WITHOUT subject filter: {all_pool} chunks")
    print(f"  candidate pool WITH    subject filter: {sub_pool} chunks   (k-NN now ranks only these)")

    print("\n  top-4 WITHOUT subject filter:")
    show_hits(knn_search(client, question, audience="manager", top_k=4))
    print("\n  top-4 WITH subject filter:")
    show_hits(knn_search(client, question, audience="manager", subjects=planned, top_k=4))

def demo_recency(client) -> None:
    question = "What are our benefits and time-off policies?"
    cutoff = "2026-01-01"
    print(f"\n{RULE}\nDEMO 3 — RECENCY filter (user-flexible: the value is a date the user picks)\n"
        f"Q: {question}\n  user asks for documents updated on/after {cutoff}\n{RULE}")

    all_pool = count_candidates(client, audience="employee")
    recent_pool = count_candidates(client, audience="employee", updated_after=cutoff)
    print(f"\n  candidate pool WITHOUT recency filter: {all_pool} chunks")
    print(f"  candidate pool updated >= {cutoff}:      {recent_pool} chunks")

    print("\n  top-4 WITHOUT recency filter (note the older `updated=` dates):")
    show_hits(knn_search(client, question, audience="employee", top_k=4))
    print(f"\n  top-4 WITH recency filter (all updated >= {cutoff}):")
    show_hits(knn_search(client, question, audience="employee", top_k=4, updated_after=cutoff))

def demo_access(client) -> None:
    question = "How should I coach a report who is underperforming?"
    print(f"\n{RULE}\nDEMO 1 — ACCESS filter (role-forced: the value is WHO you are)\nQ: {question}\n{RULE}")

    print("\n  as EMPLOYEE (audience filter -> handbook only):")
    emp = knn_search(client, question, audience="employee", top_k=3)
    show_hits(emp)
    print(f"    -> {sum(h['_source']['corpus'] == 'manager_playbook' for h in emp)} playbook chunks (should be 0)")

    print("\n  as MANAGER (no restriction -> playbook visible):")
    mgr = knn_search(client, question, audience="manager", top_k=3)
    show_hits(mgr)
    print(f"    -> {sum(h['_source']['corpus'] == 'manager_playbook' for h in mgr)} playbook chunks (expected: some)")

def main() -> None:
    client = opensearch_client()
    demo_access(client)
    demo_subjects(client)
    demo_recency(client)
    print(f"\n{RULE}\nQualitative view done. For the MEASURED effect of the subject filter, run:")
    print("  python lesson-08-homework/eval.py")

if __name__ == "__main__":
    main()