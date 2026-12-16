import os
from client import bedrock

MODEL_ID = os.environ["BEDROCK_MODEL_ID"]


_RERANK_TOOL = {
    "toolSpec": {
        "name": "submit_rerank",
        "description": "Submit the chunk numbers ordered from most to least useful",
        "inputSchema": {
            "json": {
                "type": "object",
                "additionalProperties": False,
                "required": ["order"],
                "properties": {
                    "order": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "A list of integers representing order chunk numbers, best first, each exactly once. e.g: [3, 1, 5]"
                    }
                }
            }
        }
    }
}


'''
<role>          one line: who you are
<purpose>       why this step exists / what depends on it
<input>         what you will receive and how it's labeled
<task>          what to do with it
<rules>         boundaries, ranges, definitions (absolute, concrete)
<edge cases>    what to do when input is empty / nothing relevant / ties
<output>        exact format + one example
<never>         what you must not do (don't answer, don't explain, don't invent IDs)
'''
RERANK_SYSTEM = (
    "role: you are a relevance reranker.\n"
    "purpose: The top-ranked chunks become the only context for answering the question.\n"
    "input: 1. the context, consisting of numbered text chunks. 2. a question.\n"
    "task: rerank the numbered chunks in the context by how useful is the chunk element for answering the input question.\n"
    "rules: the most useful answer must be the first and the least useful must be at the bottom of the list. a chunk that answers part of the question ranks above an unrelated one. \n"
    "output: call submit_rerank with the chunk numbers, best first.\n"
    "edge cases: If two chunks are equally useful keep their original order.\n"
    "never: do not answer the question, do not explain, do not repeat a number, do not use a number that is not used in the input."
)

def rerank(question: str, contexts: list[dict], top_k: int) -> list[dict]:
    ctx = "\n\n".join(f"[chunk {i + 1}]\n{c['text']}" for i, c in enumerate(contexts))
    prompt = (f"Context:\n{ctx}\n\nQuestion: {question}\n\n "
             "Rank the context chunks only according to how each chunk answers the question")
    resp = bedrock.converse(
        modelId = MODEL_ID,
        system = [{"text":RERANK_SYSTEM}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"temperature": 0.0},
        toolConfig={"tools": [_RERANK_TOOL], "toolChoice": {"tool": {"name": "submit_rerank"}}}
    )
    order = []
    for block in resp["output"]["message"]["content"]:
        if "toolUse" in block:
            order = block["toolUse"]["input"].get("order", [])
            break
    
    seen, ranked = set(), []
    for o in order:
        if isinstance(o, int) and 1 <= o <= len(contexts) and o not in seen:
            seen.add(o)
            ranked.append(contexts[o - 1])
    ranked += [c for i, c in enumerate(contexts) if i + 1 not in seen]
    return ranked[:top_k]

