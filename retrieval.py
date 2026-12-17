import os

from client import INDEX_NAME, TOP_K, bedrock, embed_text

MODEL_ID = os.environ["BEDROCK_MODEL_ID"]
MIN_SCORE = 1.15


SYSTEM = (
    "You are NovaOps assistant. Answer the question using ONLY the provided context chunks. "
    "After every claim, cite the chunk's full source path exactly as written in its source attribute, "
    "e.g. [handbook/severance.md]. Never cite chunk numbers or shortened file names. "
    "If the context does not contain the answer, reply exactly: I don't have that information. "
    "Cite only the fine(s) that actually state that specific claim - do not list every file in the context. "
    "do not use outside knowledge or guess."

)

def access_filter(audience: str) -> list:
    return [{"term": {"audience": "all"}}] if audience == "employee" else []

def subject_terms(subjects: list | None) -> list:
    return [{"terms": {"subjects": subjects}}] if subjects else [] 

def recency_range(updated_after: str | None) -> list:
    return [{"range": {"last_updated": {"gte": updated_after}}}] if updated_after else []

def build_filter(audience: str, subjects: list | None, updated_after: str | None = None) -> dict | None:
    must = access_filter(audience) + subject_terms(subjects) + recency_range(updated_after)
    return {"bool": {"must": must}} if must else None

def knn_search(client, query: str, audience: str, subjects: list | None = None,
               top_k: int = TOP_K, updated_after: str | None = None) -> list[dict]:
    knn = {"vector": embed_text(query), "k": top_k}
    filt = build_filter(audience, subjects, updated_after)
    if filt:
        knn["filter"] = filt
    body = {
        "size": top_k,
        "query": {"knn": {"vector": knn}},
        "_source": ["text", "source", "corpus", "audience", "subjects", "last_updated"],
    }
    hits = client.search(index=INDEX_NAME, body=body)["hits"]["hits"]
    return [h for h in hits if h["_score"] > MIN_SCORE]

def count_candidates(client, audience: str, subjects: list | None = None,
                     updated_after: str | None = None) -> int:
    filt = build_filter(audience, subjects, updated_after) or {"match_all": {}}
    return client.count(index=INDEX_NAME, body={"query": filt})["count"]

def retrieve(client, query: str, audience: str, subjects: list | None = None,
             top_k: int = TOP_K, updated_after: str | None = None) -> list[dict]:
    return [hit["_source"] for hit in knn_search(client, query, audience, subjects, top_k, updated_after)]

def answer(question: str, contexts: list[dict]) -> str:
    if not contexts:
        return "I don't have that information."
    ctx = "\n\n".join(f'<chunk source="{c["source"]}">\n{c["text"]}\n</chunk>' for c in contexts)
    prompt = (f"Context:\n{ctx}\n\nQuestion: {question}\n\nAnswer using only the context above. "
                "When the answer requires a calculation, show each step "
                "(base + per-year x years, then apply any cap) before stating the result."
              )
    resp = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": SYSTEM}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 1000, "temperature": 0.0},
    )
    return resp["output"]["message"]["content"][0]["text"]