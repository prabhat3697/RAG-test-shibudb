import os
import json
import glob
import hashlib
import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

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

VECTOR_SPACE = "rag_vectors_flat_InnerProduct"
CHUNK_SPACE = "rag_chunks_flat_InnerProduct"
DOC_SPACE = "rag_docs_flat_InnerProduct"

# VECTOR_SPACE = "rag_vectors_flat_InnerProduct"
# CHUNK_SPACE = "rag_chunks_flat_InnerProduct"
# DOC_SPACE = "rag_docs_flat_InnerProduct"

# VECTOR_SPACE = "rag_vectors_HNSW32_InnerProduct"
# CHUNK_SPACE = "rag_chunks_HNSW32_InnerProduct"
# DOC_SPACE = "rag_docs_HNSW32_InnerProduct"

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

DOCS_DIR = os.getenv("DOCS_DIR", "./docs")
TOP_K = int(os.getenv("TOP_K", "5"))

MCP_URL = os.getenv("MCP_URL", "https://mcp.atlassian.com/v1/mcp")  # e.g. http://localhost:8080/mcp (JSON-RPC over HTTP)
CONFLUENCE_SPACE_KEY = os.getenv("CONFLUENCE_SPACE_KEY")
CONFLUENCE_LIST_TOOL = os.getenv("CONFLUENCE_LIST_TOOL", "conf_ls_pages")
CONFLUENCE_GET_TOOL = os.getenv("CONFLUENCE_GET_TOOL", "get_page_content")
CONFLUENCE_BASE_URL = os.getenv("CONFLUENCE_BASE_URL")  # optional, for servers that return relative URLs


# -----------------------------
# Data model
# -----------------------------
@dataclass
class Chunk:
    chunk_id: int
    text: str
    source: str  # human-friendly source label
    chunk_index: int
    doc_id: str
    source_type: str  # "local" | "confluence"
    title: Optional[str] = None
    url: Optional[str] = None


@dataclass
class Document:
    doc_id: str
    source_type: str  # "local" | "confluence"
    title: str
    url: Optional[str]
    last_updated: Optional[str]  # ISO-ish string, if available
    text: str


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


def _stable_chunk_id(doc_id: str, chunk_index: int) -> int:
    """
    Deterministic numeric ID for ShibuDB vector space.
    Keep it stable across re-indexing so we can delete/upsert per document.
    """
    payload = f"{doc_id}:::{chunk_index}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    # Reduce to a positive 31-bit integer (ShibuDB examples typically use ints).
    n = int.from_bytes(digest[:8], "big") % 2147483647
    return n if n != 0 else 1


def load_local_documents(docs_dir: str) -> List[Document]:
    files = glob.glob(os.path.join(docs_dir, "**", "*"), recursive=True)
    supported = [f for f in files if os.path.isfile(f) and f.endswith((".txt", ".md", ".pdf"))]

    docs: List[Document] = []
    for path in sorted(supported):
        if path.lower().endswith(".pdf"):
            try:
                from pypdf import PdfReader
            except Exception as e:
                raise RuntimeError(
                    "PDF support requires the 'pypdf' package. "
                    "Install it with: pip install pypdf"
                ) from e

            reader = PdfReader(path)
            parts: List[str] = []
            for page in reader.pages:
                txt = page.extract_text() or ""
                if txt.strip():
                    parts.append(txt)
            content = "\n\n".join(parts)
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        rel = os.path.relpath(path, docs_dir)
        docs.append(
            Document(
                doc_id=f"local:{rel}",
                source_type="local",
                title=rel,
                url=None,
                last_updated=None,
                text=content,
            )
        )
    return docs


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
        client.create_space(VECTOR_SPACE, "vector", dimension=dimension, index_type="Flat", metric="InnerProduct")
    except Exception:
        pass

    try:
        client.create_space(CHUNK_SPACE, "key-value")
    except Exception:
        pass

    try:
        client.create_space(DOC_SPACE, "key-value")
    except Exception:
        pass


def _delete_vector(client: ShibuDbClient, vector_id: int) -> Dict[str, Any]:
    """
    The python client doesn't currently expose DELETE_VECTOR, so we send the query directly.
    """
    query = {
        "type": "DELETE_VECTOR",
        "key": str(vector_id),
        "space": client.current_space,
        "user": client.current_user.get("username", "") if getattr(client, "current_user", None) else "",
    }
    return client._send_query(query)  # noqa: SLF001 (library doesn't expose delete_vector)


def store_chunk_payload(client: ShibuDbClient, chunk: Chunk) -> None:
    client.use_space(CHUNK_SPACE)
    payload = {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "chunk_index": chunk.chunk_index,
        "doc_id": chunk.doc_id,
        "source_type": chunk.source_type,
        "title": chunk.title,
        "url": chunk.url,
    }
    client.put(str(chunk.chunk_id), json.dumps(payload))


def store_vector(client: ShibuDbClient, chunk_id: int, vector: List[float]) -> None:
    client.use_space(VECTOR_SPACE)
    client.insert_vector(chunk_id, vector)


def store_document_record(
    client: ShibuDbClient,
    doc: Document,
    chunk_ids: List[int],
) -> None:
    client.use_space(DOC_SPACE)
    record = {
        "doc_id": doc.doc_id,
        "source_type": doc.source_type,
        "title": doc.title,
        "url": doc.url,
        "last_updated": doc.last_updated,
        "chunk_ids": chunk_ids,
        "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    client.put(doc.doc_id, json.dumps(record))


def fetch_document_record(client: ShibuDbClient, doc_id: str) -> Optional[Dict[str, Any]]:
    client.use_space(DOC_SPACE)
    result = client.get(doc_id)
    raw_value = result.get("value") or result.get("data") or result.get("message")
    if not raw_value:
        return None
    if isinstance(raw_value, dict):
        return raw_value
    if isinstance(raw_value, str):
        try:
            parsed = json.loads(raw_value)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def delete_existing_document_index(client: ShibuDbClient, doc_id: str) -> None:
    existing = fetch_document_record(client, doc_id)
    if not existing:
        return

    chunk_ids = existing.get("chunk_ids") or []
    if not isinstance(chunk_ids, list):
        chunk_ids = []

    client.use_space(VECTOR_SPACE)
    for cid in chunk_ids:
        try:
            _delete_vector(client, int(cid))
        except Exception as e:
            print(f"Warning: failed to delete vector id={cid} for doc_id={doc_id}: {e}")

    client.use_space(CHUNK_SPACE)
    for cid in chunk_ids:
        try:
            client.delete(str(int(cid)))
        except Exception as e:
            print(f"Warning: failed to delete chunk payload id={cid} for doc_id={doc_id}: {e}")

    client.use_space(DOC_SPACE)
    try:
        client.delete(doc_id)
    except Exception as e:
        print(f"Warning: failed to delete doc record doc_id={doc_id}: {e}")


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
        "doc_id": "unknown",
        "source_type": "unknown",
        "title": None,
        "url": None,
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
def _index_documents(docs: List[Document]) -> None:
    print("Loading embedder...")
    embedder = get_embedder()
    dim = embedder.get_sentence_embedding_dimension()

    print(f"Embedding dimension: {dim}")

    if not docs:
        print("No documents found.")
        return

    with get_client() as client:
        ensure_spaces(client, dim)

        for doc in docs:
            chunks_text = chunk_text(doc.text)
            if not chunks_text:
                continue

            chunk_ids = [_stable_chunk_id(doc.doc_id, idx) for idx in range(len(chunks_text))]

            # Per-document reindex: delete only this document's previously indexed vectors/chunks.
            delete_existing_document_index(client, doc.doc_id)

            vectors = embed_texts(embedder, chunks_text)
            for idx, (cid, text, vector) in enumerate(zip(chunk_ids, chunks_text, vectors)):
                chunk = Chunk(
                    chunk_id=cid,
                    text=text,
                    source=doc.title,
                    chunk_index=idx,
                    doc_id=doc.doc_id,
                    source_type=doc.source_type,
                    title=doc.title,
                    url=doc.url,
                )
                store_vector(client, chunk.chunk_id, vector)
                store_chunk_payload(client, chunk)

            store_document_record(client, doc, chunk_ids)
            print(f"Indexed doc_id={doc.doc_id} chunks={len(chunk_ids)} title={doc.title}")

    print("Indexing complete.")


def index_local_documents() -> None:
    docs = load_local_documents(DOCS_DIR)
    print(f"Loaded {len(docs)} local documents")
    _index_documents(docs)


# -----------------------------
# MCP helpers (JSON-RPC over HTTP)
# -----------------------------
def _mcp_rpc(method: str, params: Optional[Dict[str, Any]] = None) -> Any:
    if not MCP_URL:
        raise RuntimeError("MCP_URL is not set. Set MCP_URL to your MCP server HTTP endpoint.")
    payload: Dict[str, Any] = {"jsonrpc": "2.0", "id": int(time.time() * 1000), "method": method}
    if params is not None:
        payload["params"] = params
    resp = requests.post(MCP_URL, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"MCP error: {data['error']}")
    return data.get("result")


def mcp_tools_list() -> Any:
    return _mcp_rpc("tools/list", {})


def mcp_tools_call(name: str, arguments: Dict[str, Any]) -> Any:
    return _mcp_rpc("tools/call", {"name": name, "arguments": arguments})


def _normalize_confluence_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return url
    if url.startswith("http://") or url.startswith("https://"):
        return url
    if CONFLUENCE_BASE_URL:
        return CONFLUENCE_BASE_URL.rstrip("/") + "/" + url.lstrip("/")
    return url


def _extract_text_from_mcp_content(result: Any) -> str:
    """
    MCP tool results typically return {"content":[{"type":"text","text":"..."}], ...}
    Some servers may return plain strings or dicts with body fields.
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    texts.append(item.get("text", ""))
            joined = "\n".join(t for t in texts if t)
            if joined.strip():
                return joined
        for key in ("text", "body", "content", "page", "data"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val
        if "result" in result:
            return _extract_text_from_mcp_content(result["result"])
    return ""


def load_confluence_documents_via_mcp(
    space_key: str,
    limit: int = 50,
    title: Optional[str] = None,
    cursor: Optional[str] = None,
) -> Tuple[List[Document], Optional[str]]:
    """
    Fetch a page list + page bodies via MCP tools.
    Tool contracts vary a bit across servers; we normalize the fields we need.
    """
    args: Dict[str, Any] = {"spaceKey": space_key, "limit": limit}
    if title:
        args["title"] = title
    if cursor:
        args["cursor"] = cursor

    listing = mcp_tools_call(CONFLUENCE_LIST_TOOL, args)
    listing_text = _extract_text_from_mcp_content(listing)
    listing_payload = None
    if listing_text.strip().startswith("{") or listing_text.strip().startswith("["):
        try:
            listing_payload = json.loads(listing_text)
        except Exception:
            listing_payload = listing
    else:
        listing_payload = listing

    pages: List[Dict[str, Any]] = []
    next_cursor: Optional[str] = None

    if isinstance(listing_payload, dict):
        for key in ("pages", "results", "data", "items"):
            if isinstance(listing_payload.get(key), list):
                pages = listing_payload[key]
                break
        next_cursor = listing_payload.get("nextCursor") or listing_payload.get("cursor") or listing_payload.get("next_cursor")
    elif isinstance(listing_payload, list):
        pages = listing_payload

    docs: List[Document] = []
    for p in pages:
        if not isinstance(p, dict):
            continue
        page_id = str(p.get("id") or p.get("pageId") or p.get("page_id") or "").strip()
        page_title = str(p.get("title") or "").strip()
        page_url = _normalize_confluence_url(p.get("url") or p.get("link") or p.get("_links", {}).get("webui") if isinstance(p.get("_links"), dict) else None)
        last_updated = p.get("lastUpdated") or p.get("last_updated") or p.get("modifiedAt") or p.get("modified_at")

        if not page_id:
            continue

        content_result = mcp_tools_call(CONFLUENCE_GET_TOOL, {"space_key": space_key, "page_id": page_id})
        page_text = _extract_text_from_mcp_content(content_result)

        docs.append(
            Document(
                doc_id=f"confluence:{space_key}:{page_id}",
                source_type="confluence",
                title=page_title or f"{space_key}:{page_id}",
                url=page_url,
                last_updated=str(last_updated) if last_updated is not None else None,
                text=page_text,
            )
        )

    return docs, next_cursor


def index_confluence_documents(space_key: str, limit: int = 50, title: Optional[str] = None, max_pages: int = 250) -> None:
    if not space_key:
        raise RuntimeError("space_key is required for Confluence indexing.")
    all_docs: List[Document] = []
    cursor: Optional[str] = None

    while len(all_docs) < max_pages:
        batch, cursor = load_confluence_documents_via_mcp(space_key=space_key, limit=min(limit, max_pages - len(all_docs)), title=title, cursor=cursor)
        if not batch:
            break
        all_docs.extend(batch)
        if not cursor:
            break

    print(f"Loaded {len(all_docs)} confluence documents (space={space_key})")
    _index_documents(all_docs)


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
        url = chunk.get("url")
        url_part = f" | url={url}" if url else ""
        parts.append(
            f"[Chunk {i} | source={chunk.get('source')} | chunk_index={chunk.get('chunk_index')}{url_part}]\n"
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
- If the answer is not in the context, say what you found regarding that if found.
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

    sub.add_parser("index", help="Index local documents from DOCS_DIR")

    conf_parser = sub.add_parser("index-confluence", help="Index Confluence documents via MCP server")
    conf_parser.add_argument("--space-key", type=str, default=CONFLUENCE_SPACE_KEY, help="Confluence space key")
    conf_parser.add_argument("--limit", type=int, default=50, help="Batch size per MCP list call")
    conf_parser.add_argument("--max-pages", type=int, default=250, help="Max pages to index in total")
    conf_parser.add_argument("--title", type=str, default=None, help="Optional title filter")

    ask_parser = sub.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("query", type=str, help="User question")

    search_parser = sub.add_parser("search", help="Only retrieve chunks")
    search_parser.add_argument("query", type=str, help="User question")

    args = parser.parse_args()

    if args.command == "index":
        index_local_documents()
    elif args.command == "index-confluence":
        index_confluence_documents(space_key=args.space_key, limit=args.limit, title=args.title, max_pages=args.max_pages)
    elif args.command == "ask":
        answer_query(args.query)
    elif args.command == "search":
        chunks = search_chunks(args.query)
        print(json.dumps(chunks, indent=2))