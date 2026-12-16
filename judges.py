import os

import boto3
from dotenv import find_dotenv, load_dotenv
from botocore.exceptions import ClientError

MAX_ATTEMPTS = 2

class JudgeError(RuntimeError):
    """The judge gave no usable score after retrying - not a real 0.0."""

load_dotenv(find_dotenv())
MODEL_ID = os.environ["BEDROCK_MODEL_ID"]
bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))

_SCORE_TOOL = {
    "toolSpec": {
        "name": "submit_score",
        "description": "Submit the evaluation score for the answer under review.",
        "inputSchema": {
            "json": {
                "type": "object", "additionalProperties": False,
                "required": ["score", "reason"],
                "properties": {
                    "score": {"type": "number", "description": "A value from 0.0 (worst) to 1.0 (best), per the rubric."},
                    "reason": {"type": "string", "description": "One short sentence justifying the score."},
                }
            }
        }
    }
}

def _call_judge_once(rubric: str, user_message: str) -> tuple[float, str]:
    resp = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": rubric}],
        messages=[{"role": "user", "content": [{"text": user_message}]}],
        toolConfig={"tools": [_SCORE_TOOL], "toolChoice": {"tool": {"name": "submit_score"}}},
        inferenceConfig={"temperature": 0.0}
    )
    for block in resp["output"]["message"]["content"]:
        if "toolUse" in block:
            result = block["toolUse"]["input"]
            if "score" not in result:
                raise JudgeError(f"tool call has no score: {result!r:.200}")
            score = max(0.0, min(1.0, float(result.get("score", 0.0))))
            return score, result.get("reason", "")
    raise JudgeError(f"no tool call (stopReason={resp.get('stopReason')})")

def _run_judge(rubric:str, sections: list[tuple[str, str]]) -> tuple[float, str]:
    user_message = "\n\n".join(f"### {label}\n{body}" for label, body in sections)
    last_err = None
    for _ in range(MAX_ATTEMPTS):
        try:
            return _call_judge_once(rubric, user_message)
        except (JudgeError, ClientError) as e:
            last_err = e
    raise JudgeError(f"judge failed after {MAX_ATTEMPTS} attempts: {last_err}") from last_err

FAITHFULNESS_RUBRIC = (
    "You are a strict RAG evaluator scoring FAITHFULNESS - whether the ANSWER is "
    "grounded in the retrieved CONTEXT.\n" \
    " 1.0 = every claim in the answer is supported by the context.\n"
    " 0.0 = the answer states claims the context does not support.\n"
    "Judge support by the CONTEXT only; ignore whether a claim happens to be true "
    "in the real world."
)

CONTEXT_RELEVANCE_RUBRIC = (
    "You are a strict RAG evaluator scoring CONTEXT RELEVANCE - the PROPORTION of "
    "retrieved chunks that are on-topic for QUESTION.\n"
    "Label each numbered chunk independently as relevant (it helps answer the "
    "question) or not, then:\n"
    " score = (number of relevant chunks) / (total number of chunks).\n"
    "IMPORTANT: do NOT score by whether the answer is present. An off-topic chunk "
    "MUST lower the score even if OTHER chunks already fully answered the question. "
    "Example: 2 on-topic and 1 off-topic chunk = 0.67, never 1.0."
)

COMPLETENESS_RUBRIC = (
    "You are a strict RAG evaluator scoring COMPLETENESS - whether the ANSWER "
    "includes the facts the QUESTION requires.\n"
    " score = the fraction of the REQUIRED FACTS that the answer actually states.\n"
    " 1.0 = all the required facts present, 0.0 = none. Each missing required fact "
    "lowers the score."
)

def faithfulness(question: str, contexts: list[str], answer: str) -> tuple[float, str]:
    return _run_judge(FAITHFULNESS_RUBRIC, [
        ("QUESTION", question),
        ("CONTEXT", "\n\n".join(contexts)),
        ("ANSWER", answer)
    ])

def context_relevance(question: str, contexts: list[str]) -> tuple[float, str]:
    numbered = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return _run_judge(CONTEXT_RELEVANCE_RUBRIC, [
        ("QUESTION", question),
        ("RETRIEVED CHUNKS", numbered)
    ])

def completeness(question: str, key_facts: list, answer: str) -> tuple[float, str]:
    facts = "\n".join(f"- {fact}" for fact in key_facts)
    return _run_judge(COMPLETENESS_RUBRIC, [
        ("QUESTION", question),
        ("REQUIRED FACTS", facts),
        ("ANSWER", answer)
    ])

def refused(answer: str) -> bool:
    lowered = answer.lower()
    cues = [
        "don't have", "do not have", "isn't in", "is not in", "not in the context",
        "no information", "not available", "cannot answer", "can't answer",
        "unable to", "does not contain", "doesn't contain", "not provided",
        "does not include", "cannot provide", "can't provide", "no relevant"
    ]
    return any(cue in lowered for cue in cues)