import os

import boto3
from dotenv import find_dotenv, load_dotenv

from subjects import SUBJECTS

load_dotenv(find_dotenv())
MODEL_ID = os.environ["BEDROCK_MODEL_ID"]
bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))

_PLAN_TOOL = {
    "toolSpec": {
        "name": "pick_subjects",
        "description": "Pick the subjects worth searching to answer the user's question",
        "inputSchema": {
            "json": {
                "type": "object", "additionalProperties": False, "required": ["subjects"],
                "properties": {"subjects": {
                        "type": "array",
                        "description": (
                            "Every subject that could plausibly hold the answer - include an extra "
                            "rather than risk missing one. Return an EMPTY list if the question is "
                            "broad or you can't confidently map it: that searches everything."
                        ),
                        "items": {"type": "string", "enum": SUBJECTS}
                }}
        }},
    }
}

def plan_subjects(question: str) -> list[str]:
    resp = bedrock.converse(
        modelId = MODEL_ID,
        messages=[{"role": "user", "content": [{"text": 
            "Which subjects should we search to answer this question? Include every "
            "subject that could plausibly hold the answer; return an empty list if the "
            f"question is broad or you can't map it confidently.\n\nQuestion: {question}"
        }]}],
        toolConfig={"tools": [_PLAN_TOOL], "toolChoice": {"tool": {"name": "pick_subjects"}}}
    )
    for block in resp["output"]["message"]["content"]:
        if "toolUse" in block:
            picked = block["toolUse"]["input"].get("subjects", [])
            return list(dict.fromkeys(s for s in picked if s in SUBJECTS))
    return []