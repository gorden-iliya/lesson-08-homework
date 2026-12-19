import os

import boto3
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())
MODEL_ID = os.environ["BEDROCK_MODEL_ID"]
bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))

_SUBMIT_QUERIES_TOOL = {
    "toolSpec": {
        "name": "submit_queries",
        "description": "Submit the focused search queries that replace the user's question.",
        "inputSchema": {
            "json": {
                "type": "object", "additionalProperties": False, "required": ["queries"],
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 2,
                        "description": "One focused query, or two if the question has two separate parts."
                    }
                }
            }
        }
    }
}

def rewrite_query(question:str) -> list[str]:
    try:
        resp = bedrock.converse(
            modelId = MODEL_ID,
            messages = [
                {"role": "user", "content": [
                    {
                        "text": (
                            "Rewrite into the formal wording a policy document would use. "
                            "Keep every concrete detail, such as numbers and names. "
                            "Do not change the meaning or the circumstances (for example laid off vs. quit). "
                            "Prefer the plain words a handbook would use over legalistic phrasing. "
                            "If the question has two separate parts, return two queries. Otherwise return one.\n\n"
                            f"Question: {question}"
                        )
                    }
                ]}
            ],
            toolConfig = {"tools": [_SUBMIT_QUERIES_TOOL], "toolChoice": {"tool": {"name": "submit_queries"}}},
            inferenceConfig = {"temperature": 0.0}
        )
        for block in resp["output"]["message"]["content"]:
            if "toolUse" in block:
                queries = [q.strip() for q in block["toolUse"]["input"].get("queries", []) if q.strip()]
                if queries:
                    return queries[:2]
    except Exception as e:
        print(f"rewrite_query failed ({e}); using original question")

    return [question]

'''
Each query gives its own ranked list, best first. You want one list that:
1. gives every query a fair share, so the first query doesn't fill all the slots
2. contains each chunk once, because two queries often find the same chunk
3. is capped at limit.
'''
def merge_ranked(lists: list[list[dict]], limit: int) -> list[dict]:
    merged, seen = [], set()
    longest = max((len(l) for l in lists), default=0)
    for rank in range(longest):     # rank 0 = best from each list. it sets a[0], b[0], a[1], b[1],....
        for l in lists:             # take that rank from every query's list
            if rank < len(l):       # lists can be different lengths
                c = l[rank]
                key = (c["source"], c["text"])
                if key not in seen: # same chunk from two queries -> keep once
                    seen.add(key)
                    merged.append(c)
    return merged[:limit]