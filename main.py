import os
import json
import glob
from dataclasses import dataclass
from typing import List, Dict, Any

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from shibudb_client import ShibuDbClient
import requests

AI_HUB_URL = os.getenv("AI_HUB_URL")
AI_HUB_API_KEY = os.getenv("AI_HUB_API_KEY")
_EMBEDDER = None

load_dotenv()


# -----------------------------
# Config
# -----------------------------
SHIBU_HOST = os.getenv("SHIBU_HOST", "localhost")
SHIBU_PORT = int(os.getenv("SHIBU_PORT", "4444"))
SHIBU_USER = os.getenv("SHIBU_USER", "admin")
SHIBU_PASS = os.getenv("SHIBU_PASS", "admin")

VECTOR_SPACE = "rag_vectors"
CHUNK_SPACE = "rag_chunks"

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

DOCS_DIR = os.getenv("DOCS_DIR", "./docs")
TOP_K = int(os.getenv("TOP_K", "5"))


# -----------------------------
# Data model
# -----------------------------
@dataclass
class Chunk:
    chunk_id: int
    text: str
    source: str
    chunk_index: int


# -----------------------------
# Chunking
# -----------------------------
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """
    Simple character-based chunking.
    Good enough for first PoC.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(end - overlap, 0)

    return chunks


def load_documents(docs_dir: str) -> List[Chunk]:
    files = glob.glob(os.path.join(docs_dir, "**", "*"), recursive=True)
    supported = [f for f in files if os.path.isfile(f) and f.endswith((".txt", ".md"))]

    all_chunks: List[Chunk] = []
    chunk_id = 1

    for path in supported:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        chunks = chunk_text(content)
        for idx, ch in enumerate(chunks):
            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=ch,
                    source=os.path.relpath(path, docs_dir),
                    chunk_index=idx,
                )
            )
            chunk_id += 1

    return all_chunks


# -----------------------------
# ShibuDB helpers
# -----------------------------
def get_client() -> ShibuDbClient:
    client = ShibuDbClient(SHIBU_HOST, SHIBU_PORT)
    client.authenticate(SHIBU_USER, SHIBU_PASS)
    return client


def ensure_spaces(client: ShibuDbClient, dimension: int) -> None:
    """
    Try to create spaces. Ignore errors if they already exist.
    """
    try:
        client.create_space(VECTOR_SPACE, "vector", dimension=dimension, index_type="Flat", metric="L2")
    except Exception:
        pass

    try:
        client.create_space(CHUNK_SPACE, "key-value")
    except Exception:
        pass


def store_chunk_payload(client: ShibuDbClient, chunk: Chunk) -> None:
    client.use_space(CHUNK_SPACE)
    payload = {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "chunk_index": chunk.chunk_index,
    }
    client.put(str(chunk.chunk_id), json.dumps(payload))


def store_vector(client: ShibuDbClient, chunk_id: int, vector: List[float]) -> None:
    client.use_space(VECTOR_SPACE)
    client.insert_vector(chunk_id, vector)


def fetch_chunk_payload(client: ShibuDbClient, chunk_id: int) -> Dict[str, Any]:
    client.use_space(CHUNK_SPACE)
    result = client.get(str(chunk_id))

    raw_value = result.get("value") or result.get("data") or result.get("message")

    if isinstance(raw_value, dict):
        return raw_value

    if isinstance(raw_value, str):
        try:
            parsed = json.loads(raw_value)
            if isinstance(parsed, dict):
                return parsed
            return {
                "chunk_id": chunk_id,
                "text": str(parsed),
                "source": "unknown",
                "chunk_index": -1,
            }
        except json.JSONDecodeError:
            return {
                "chunk_id": chunk_id,
                "text": raw_value,
                "source": "unknown",
                "chunk_index": -1,
            }

    return {
        "chunk_id": chunk_id,
        "text": "",
        "source": "unknown",
        "chunk_index": -1,
    }


# -----------------------------
# Embeddings
# -----------------------------
def get_embedder():
    global _EMBEDDER

    if _EMBEDDER is not None:
        return _EMBEDDER

    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    # Expand path like ~/models/...
    local_path = os.path.expanduser(
        os.getenv("EMBED_MODEL", "~/models/all-MiniLM-L6-v2")
    )

    # Check if model already exists
    if os.path.exists(local_path) and os.listdir(local_path):
        print(f"Loading embedder from local path: {local_path}")
        _EMBEDDER = SentenceTransformer(local_path, local_files_only=True)
        return _EMBEDDER

    # Otherwise download and save
    print(f"Model not found at {local_path}")
    print(f"Downloading model: {model_name}")

    model = SentenceTransformer(model_name)

    # Ensure directory exists
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    print(f"Saving model to: {local_path}")
    model.save(local_path)

    # Reload from local path (clean state)
    _EMBEDDER = SentenceTransformer(local_path, local_files_only=True)

    return _EMBEDDER


def embed_texts(model, texts: List[str]) -> List[List[float]]:
    embeddings = model.encode(texts, normalize_embeddings=True)
    return [emb.tolist() for emb in embeddings]


def embed_query(model, text: str) -> List[float]:
    emb = model.encode([text], normalize_embeddings=True)[0]
    return emb.tolist()


# -----------------------------
# Indexing
# -----------------------------
def index_documents():
    print("Loading embedder...")
    embedder = get_embedder()
    dim = embedder.get_sentence_embedding_dimension()

    print(f"Embedding dimension: {dim}")

    chunks = load_documents(DOCS_DIR)
    print(f"Loaded {len(chunks)} chunks")

    if not chunks:
        print("No documents found.")
        return

    texts = [c.text for c in chunks]
    vectors = embed_texts(embedder, texts)

    with get_client() as client:
        ensure_spaces(client, dim)

        for chunk, vector in zip(chunks, vectors):
            store_vector(client, chunk.chunk_id, vector)
            store_chunk_payload(client, chunk)
            print(f"Indexed chunk_id={chunk.chunk_id} source={chunk.source} chunk={chunk.chunk_index}")

    print("Indexing complete.")


# -----------------------------
# Search
# -----------------------------
def parse_search_results(results: Dict[str, Any]) -> List[int]:
    """
    Parse search results returned by ShibuDB.
    Expected shape:
    {
        "message": '[{"id": 141, "distance": 0.956469}, ...]',
        "status": "OK"
    }
    """
    raw = results.get("message", [])

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            print("Failed to parse search results message:", raw)
            return []

    if not isinstance(raw, list):
        return []

    ids = []
    for item in raw:
        if isinstance(item, dict) and "id" in item:
            ids.append(int(item["id"]))

    return ids


def search_chunks(query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
    embedder = get_embedder()
    query_vector = embed_query(embedder, query)

    with get_client() as client:
        client.use_space(VECTOR_SPACE)
        results = client.search_topk(query_vector, k=k)
        print("Raw search results:", results)

        ids = parse_search_results(results)
        print("Parsed IDs:", ids)

        payloads = []
        for chunk_id in ids:
            payload = fetch_chunk_payload(client, chunk_id)
            payloads.append(payload)

        return payloads


# -----------------------------
# LLM answer generation
# -----------------------------
def build_context(retrieved_chunks: List[Dict[str, Any]]) -> str:
    parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        parts.append(
            f"[Chunk {i} | source={chunk.get('source')} | chunk_index={chunk.get('chunk_index')}]\n"
            f"{chunk.get('text', '')}"
        )
    return "\n\n".join(parts)


def answer_query(query: str):
    chunks = search_chunks(query, k=TOP_K)

    if not chunks:
        print("No relevant chunks found.")
        return

    context = build_context(chunks)

    prompt = f"""
You are a helpful assistant answering strictly from the provided context.

Rules:
- Use only the context below.
- If the answer is not in the context, say you could not find it.
- Mention the source file names you used.

User question:
{query}

Context:
{context}
"""

    print("AI HUB API starting")

    response = requests.post(
        AI_HUB_URL,
        headers={
            "Authorization": f"Bearer {AI_HUB_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENAI_MODEL,  # or "gpt-4o"
            "messages": [
                {"role": "system", "content": "Answer only from retrieved context."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        },
        timeout=60,
    )

    if response.status_code != 200:
        print("Error from AI Hub:", response.text)
        return

    data = response.json()

    # Match OpenAI-like response
    answer = (
        data.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "")
    )

    print("\n=== Retrieved Chunks ===")
    for c in chunks:
        print(f"- source={c.get('source')} chunk_index={c.get('chunk_index')} chunk_id={c.get('chunk_id')}")

    print("\n=== Answer ===")
    print(answer)


# -----------------------------
# Main CLI
# -----------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ShibuDB RAG PoC")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="Index documents from DOCS_DIR")

    ask_parser = sub.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("query", type=str, help="User question")

    search_parser = sub.add_parser("search", help="Only retrieve chunks")
    search_parser.add_argument("query", type=str, help="User question")

    args = parser.parse_args()

    if args.command == "index":
        index_documents()
    elif args.command == "ask":
        answer_query(args.query)
    elif args.command == "search":
        chunks = search_chunks(args.query)
        print(json.dumps(chunks, indent=2))