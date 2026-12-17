"""Lightweight HTTP client for Qdrant vector indexing & Ollama dense embeddings."""

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333").rstrip("/")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama:11434").rstrip("/")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def collection_name_for_model(model_filename: str) -> str:
    """Map a .joblib filename to a deterministic valid Qdrant collection name."""
    base = re.sub(r"[^a-zA-Z0-9_]", "_", model_filename.lower())
    return f"rag_{base}"[:120]


def _http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 10.0,
) -> Tuple[int, Any]:
    data = None
    headers: Dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="ignore")
        return exc.code, raw
    except Exception as exc:
        return 0, str(exc)


def is_qdrant_ready() -> bool:
    """Check whether Qdrant service is reachable and ready."""
    try:
        req = urllib.request.Request(f"{QDRANT_URL}/readyz", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def embed_texts(
    texts: List[str],
    model: Optional[str] = None,
    batch_size: int = 32,
) -> Optional[List[List[float]]]:
    """Generate dense embeddings via Ollama /api/embed in batches."""
    if not texts:
        return []
    target_model = model or OLLAMA_EMBED_MODEL
    all_vectors: List[List[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        status, body = _http_json(
            "POST",
            f"{OLLAMA_URL}/api/embed",
            {"model": target_model, "input": batch},
            timeout=60.0,
        )
        if status != 200 or not isinstance(body, dict):
            return None
        vectors = body.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(batch):
            return None
        all_vectors.extend(vectors)

    return all_vectors


def delete_collection(model_filename: str) -> None:
    """Remove Qdrant collection associated with a model if present."""
    if not model_filename or not is_qdrant_ready():
        return
    col = collection_name_for_model(model_filename)
    _http_json("DELETE", f"{QDRANT_URL}/collections/{col}", timeout=5.0)


def index_documents_to_qdrant(
    model_filename: str,
    docs: List[Dict[str, Any]],
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[bool, int]:
    """Embed and upsert document chunks into Qdrant. Returns (indexed_ok, point_count)."""
    if not docs or not is_qdrant_ready():
        return False, 0

    col = collection_name_for_model(model_filename)
    batch_size = 32
    first_texts = [d["text"] for d in docs[:batch_size]]
    first_vecs = embed_texts(first_texts, batch_size=batch_size)
    if not first_vecs:
        return False, 0

    dim = len(first_vecs[0])
    # Recreate collection cleanly so doc IDs stay 1:1 with the .joblib index
    _http_json("DELETE", f"{QDRANT_URL}/collections/{col}", timeout=5.0)
    status, _ = _http_json(
        "PUT",
        f"{QDRANT_URL}/collections/{col}",
        {"vectors": {"size": dim, "distance": "Cosine"}},
        timeout=10.0,
    )
    if status not in (200, 201):
        return False, 0

    def _upsert_batch(start_idx: int, vectors: List[List[float]]) -> bool:
        points = []
        for offset, vec in enumerate(vectors):
            item = docs[start_idx + offset]
            doc_id = int(item["doc_id"])
            points.append({
                "id": doc_id,
                "vector": vec,
                "payload": {
                    "doc_id": doc_id,
                    "text": item["text"],
                    "source": item.get("source", model_filename),
                    "page": item.get("page"),
                    "chunk_idx": item.get("chunk_idx", 0),
                    "date": item.get("date", ""),
                    "category": item.get("category", ""),
                },
            })
        st, _ = _http_json(
            "PUT",
            f"{QDRANT_URL}/collections/{col}/points?wait=true",
            {"points": points},
            timeout=30.0,
        )
        return st in (200, 201)

    if not _upsert_batch(0, first_vecs):
        return False, 0

    total = len(docs)
    indexed = len(first_vecs)
    if progress_cb:
        progress_cb(indexed, total)

    for start in range(batch_size, total, batch_size):
        chunk_docs = docs[start : start + batch_size]
        vecs = embed_texts([d["text"] for d in chunk_docs], batch_size=batch_size)
        if not vecs or not _upsert_batch(start, vecs):
            return False, indexed
        indexed += len(vecs)
        if progress_cb:
            progress_cb(indexed, total)

    return True, indexed


def search_qdrant(
    model_filename: str,
    query_text: str,
    top_k: int = 20,
    source_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query Qdrant for dense semantic nearest neighbors."""
    if not query_text.strip() or not is_qdrant_ready():
        return []

    vecs = embed_texts([query_text], batch_size=1)
    if not vecs:
        return []

    col = collection_name_for_model(model_filename)
    payload: Dict[str, Any] = {
        "vector": vecs[0],
        "limit": max(1, int(top_k)),
        "with_payload": True,
    }
    if source_filter and source_filter.strip():
        payload["filter"] = {
            "must": [{"key": "source", "match": {"value": source_filter.strip()}}]
        }

    status, body = _http_json(
        "POST",
        f"{QDRANT_URL}/collections/{col}/points/search",
        payload,
        timeout=10.0,
    )
    if status != 200 or not isinstance(body, dict):
        return []

    hits = []
    for pt in body.get("result", []):
        pl = pt.get("payload") or {}
        doc_id = pl.get("doc_id") or pt.get("id")
        if doc_id is None:
            continue
        hits.append({
            "doc_id": int(doc_id),
            "score": float(pt.get("score", 0.0)),
            "text": pl.get("text", ""),
            "metadata": {
                "source": pl.get("source", model_filename),
                "page": pl.get("page"),
                "date": pl.get("date", ""),
                "category": pl.get("category", ""),
            },
        })
    return hits
