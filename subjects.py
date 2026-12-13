import json
import os
from pathlib import Path

import boto3
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

REGION = os.environ.get("AWS_REGION", "us-east-1")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID")
bedrock = boto3.client("bedrock-runtime", region_name=REGION)

CACHE_FILE = Path(__file__).resolve().parent / "subjects.json"

SUBJECTS = [
    "pay_and_benefits",
    "time_off_and_leave",
    "severance_and_termination",
    "hiring_and_onboarding",
    "careers_titles_and_promotions",
    "performance_and_feedback",
    "managing_people",
    "devices_security_and_systems",
    "company_culture_and_norms",
]

_TAG_TOOL = {
    "toolSpec": {
        "name": "tag_subjects",
        "description": "Record the subjects this internal document covers.",
        "inputSchema": {"json": {
            "type": "object", "additionalProperties": False, "required": ["subjects"],
            "properties": {"subjects": {
                "type": "array",
                "description": "Every subject the article substantially covers (1-3 is typical).",
                "items": {"type": "string", "enum": SUBJECTS}
            }}
        }}
    }
}

def tag_article(text: str) -> list[str]:
    resp = bedrock.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text":
            "Classify this internal document by subject. Pick every subject it "
            "substantially covers from the allowed list.\n\n" + text[:6000]}]}],
        toolConfig={"tools": [_TAG_TOOL], "toolChoice": {"tool": {"name": "tag_subjects"}}},
    )
    for block in resp["output"]["message"]["content"]:
        if "toolUse" in block:
            picked = block["toolUse"]["input"].get("subjects", [])
            return list(dict.fromkeys(s for s in picked if s in SUBJECTS))
    return []

def load_or_tag(articles: dict[str, str]) -> dict[str, list[str]]:
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    changed = False
    for key, text in articles.items():
        if key not in cache:
            cache[key] = tag_article(text)
            print(f"  tagged {key}: {', '.join(cache[key]) or '(none)'}")
            changed = True
    if changed:
        CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return cache