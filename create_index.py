import sys

from client import EMBED_DIM, INDEX_NAME, opensearch_client

INDEX_BODY = {
    "settings": { "index": { "knn": True }},
    "mappings": {
        "properties": {
                "vector": {
                    "type": "knn_vector",
                    "dimension": EMBED_DIM,
                    "method": {"name": "hnsw", "space_type": "innerproduct"}
                },
                "text": {"type":"text"},
                "source": {"type": "keyword"},
                "corpus": {"type": "keyword"},
                "audience": {"type": "keyword"},
                "subjects": {"type": "keyword"},
                "last_updated": {"type": "date", "format": "yyyy-MM-dd"}
        }
    }
}

def main() -> None:
    client = opensearch_client()
    if client.indices.exists(index=INDEX_NAME):
        count = client.count(index=INDEX_NAME)["count"]
        print(f"⚠  Index '{INDEX_NAME}' already exists ({count} docs indexed).")
        print("   Continuing DELETES it and recreates it with the metadata fields.")
        if sys.stdin.isatty():
            try:
                input("   Press enter to proceed, or Ctrl+C to cancel...")
            except KeyboardInterrupt:
                print("\n   Cancelled — index left untouched.")
                raise SystemExit(0)
        client.indices.delete(index=INDEX_NAME)
        print(f"   Deleted '{INDEX_NAME}'.")
    client.indices.create(index=INDEX_NAME, body=INDEX_BODY)
    print(f"Created index '{INDEX_NAME}' (HNSW + audience + subjects).")
    print("Next:  python lesson-08-homework/ingest.py")

if __name__ == "__main__":
    main()