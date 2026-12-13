import json
import os

import boto3
from dotenv import find_dotenv, load_dotenv
from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection

load_dotenv(find_dotenv())

REGION = os.environ.get("AWS_REGION", "us-east-1")
INDEX_NAME = "novaops-kb2"
EMBED_DIM = 1024
TOP_K = 4

bedrock = boto3.client("bedrock-runtime", region_name=REGION)
EMBEDDING_MODEL_ID = os.environ.get("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")

def embed_text(text: str) -> list[float]:
    resp = bedrock.invoke_model(
        modelId = EMBEDDING_MODEL_ID,
        body = json.dumps({"inputText": text, "dimensions": EMBED_DIM, "normalize": True})
    )
    return json.loads(resp["body"].read())["embedding"]

def _aoss_session() -> boto3.Session:
    key = os.environ.get("OPENSEARCH_AWS_ACCESS_KEY_ID")
    secret = os.environ.get("OPENSEARCH_AWS_SECRET_ACCESS_KEY")
    if key and secret:
        return boto3.Session(
            aws_access_key_id=key, aws_secret_access_key=secret, region_name=REGION
        )
    return boto3.Session(region_name=REGION)

def resolve_endpoint() -> str:
    override = os.environ.get("OPENSEARCH_ENDPOINT")
    if override:
        return override
    name = os.environ.get("OPENSEARCH_COLLECTION")
    if not name:
        raise SystemExit("Set OPENSEARCH_COLLECTION in .env (see 00-aws-setup.md).")
    aoss = _aoss_session().client("opensearchserverless")
    details = aoss.batch_get_collection(names=[name]).get("collectionDetails", [])
    if not details:
        raise SystemExit(
            f"Collection '{name}' not found. Create it in the console "
            "(00-aws-setup.md, Step 2)."
        )
    endpoint = details[0].get("collectionEndpoint")
    if not endpoint:
        raise SystemExit(f"Collection '{name}' is {details[0].get('status')} - wait for ACTIVE.")
    return endpoint

def opensearch_client() -> OpenSearch:
    host = resolve_endpoint().replace("https://", "").replace("http://", "").strip("/")
    credentials = _aoss_session().get_credentials()
    auth = AWSV4SignerAuth(credentials, REGION, "aoss")
    return OpenSearch(
        hosts = [{"host": host, "port": 443}],
        http_auth = auth,
        use_ssl = True,
        verify_certs = True,
        connection_class = RequestsHttpConnection,
        pool_maxsize = 20,
        timeout=120,
        max_retries=3,
        retry_on_timeout=True
    )