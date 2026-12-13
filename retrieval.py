import os

from client import INDEX_NAME, TOP_K, bedrock, embed_text

MODEL_ID = os.environ["BEDROCK_MODEL_ID"]

SYSTEM = (
    "You are NovaOps assistant. Answer the question using ONLY the provided "
    "context chunks. If the context does not contain the answer, say so plainly - "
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
    return client.search(index=INDEX_NAME, body=body)["hits"]["hits"]

def count_candidates(client, audience: str, subjects: list | None = None,
                     updated_after: str | None = None) -> int:
    filt = build_filter(audience, subjects, updated_after) or {"match_all": {}}
    return client.count(index=INDEX_NAME, body={"query": filt})["count"]

def retrieve(client, query: str, audience: str, subjects: list | None = None,
             top_k: int = TOP_K, updated_after: str | None = None) -> list[str]:
    return [hit["_source"]["text"] for hit in knn_search(client, query, audience, subjects, top_k, updated_after)]

def answer(question: str, contexts: list[str]) -> str:
    ctx = "\n\n".join(f"[chunk {i + 1}]\n{c}" for i, c in enumerate(contexts))
    prompt = f"Context:\n{ctx}\n\nQuestion: {question}\n\nAnswer using only the context above."
    resp = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": SYSTEM}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 1000, "temperature": 0.2},
    )
    return resp["output"]["message"]["content"][0]["text"]