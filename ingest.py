import time
from pathlib import Path

from opensearchpy import helpers

from client import INDEX_NAME, embed_text, opensearch_client
from subjects import load_or_tag
from chunkers.doc_chunker import DocChunker

DATA_DIR = Path(__file__).resolve().parent / "data"

def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = {}
    for line in parts[1].strip().splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta, parts[2].lstrip("\n")

def load_documents_with_metadata() -> list[dict]:
    documents = []
    for corpus_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        for path in sorted(corpus_dir.glob("*.md")):
            meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
            documents.append({
                "key":f"{corpus_dir.name}/{path.name}",
                "corpus": meta.get("corpus", corpus_dir.name),
                "audience": meta.get("audience", "all"),
                "last_updated": meta.get("last_updated"),
                "source": f"{corpus_dir.name}/{path.name}",
                "text": body,
            })
    return documents

def wait_until_indexed(client, expected:int, timeout:int = 30) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if client.count(index=INDEX_NAME)["count"] >= expected:
                return
        except Exception:
            pass
        time.sleep(2)
    print("  (still finalizing — documents may take a few more seconds to appear)")

def build_records(documents: list[dict], tags: dict) -> list[dict]:
    records = []
    chunker = DocChunker()
    for doc in documents:
        for chunk in chunker.chunk(doc["text"]):
            records.append({
                "text": chunk,
                "source": doc["source"],
                "corpus": doc["corpus"],
                "audience": doc["audience"],
                "subjects": tags[doc["key"]],
                "last_updated": doc["last_updated"],
            })
    return records

def embed_records(records: list[dict]) -> None:
    for i, rec in enumerate(records, start=1):
        rec["vector"] = embed_text(rec["text"])
        if i % 25 == 0 or i == len(records):
            print(f"  embedded {i}/{len(records)}")

def index_records(client, records: list[dict]) -> None:
    actions = [{"_index": INDEX_NAME, "_source": rec} for rec in records]
    helpers.bulk(client, actions)
    wait_until_indexed(client, len(records))
    print(f"Indexed {len(records)} chunks (audience + subjects + last_updated) into '{INDEX_NAME}'.")

def main() -> None:
    client = opensearch_client()
    documents = load_documents_with_metadata()
    print(f"Tagging {len(documents)} documents with subjects (cached after the first run)...")
    tags = load_or_tag({d["key"]: d["text"] for d in documents})
    records = build_records(documents, tags)
    print(f"Built {len(records)} chunks. Embedding + indexing...")
    embed_records(records)
    index_records(client, records)
    print("Next:  python lesson-08-homework/search.py")

if __name__ == "__main__":
    main()