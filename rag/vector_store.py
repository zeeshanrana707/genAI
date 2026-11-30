"""Per-User Isolated Semantic RAG Engine using ChromaDB.

Provides tenant-isolated vector storage under `data/users/<user_id>_vectors/`
with sentence-aware sliding-window chunking, page citation preservation,
and low-latency semantic similarity retrieval via local ONNX all-MiniLM-L6-v2.
"""

import re
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import chromadb

USERS_DIR = Path(__file__).resolve().parent.parent / "data" / "users"
USERS_DIR.mkdir(parents=True, exist_ok=True)

_CLIENT_CACHE: Dict[str, chromadb.PersistentClient] = {}
_CACHE_LOCK = threading.RLock()


def _clean_tenant_id(user_id: Optional[str]) -> str:
    if not user_id or str(user_id).strip() in ("", "guest", "undefined", "null"):
        return "guest"
    return re.sub(r"[^a-zA-Z0-9_\-]", "", str(user_id).strip()) or "guest"


def _get_user_collection(user_id: Optional[str]):
    """Retrieve or lazily open user's isolated persistent ChromaDB collection."""
    clean_id = _clean_tenant_id(user_id)
    vector_dir = USERS_DIR / f"{clean_id}_vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)

    with _CACHE_LOCK:
        client = _CLIENT_CACHE.get(clean_id)
        if client is None:
            client = chromadb.PersistentClient(path=str(vector_dir))
            _CLIENT_CACHE[clean_id] = client

    return client.get_or_create_collection(
        name="uploaded_papers_rag",
        metadata={"hnsw:space": "cosine", "tenant_id": clean_id},
    )


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = 900,
    overlap: int = 150,
) -> List[str]:
    """Split text into coherent overlapping chunks respecting paragraph & sentence bounds."""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on double newline, then newline, then sentence boundary
            para_break = cleaned.rfind("\n\n", start + chunk_size // 2, end)
            sent_break = max(
                cleaned.rfind(". ", start + chunk_size // 2, end),
                cleaned.rfind(".\n", start + chunk_size // 2, end),
            )
            space_break = cleaned.rfind(" ", start + chunk_size // 2, end)
            if para_break != -1:
                end = para_break + 2
            elif sent_break != -1:
                end = sent_break + 1
            elif space_break != -1:
                end = space_break

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def index_paper_pages(
    user_id: Optional[str],
    paper_id: str,
    filename: str,
    pages: List[Tuple[int, str]],
) -> int:
    """Chunk page-extracted PDF text and upsert embeddings into user's isolated Chroma collection."""
    collection = _get_user_collection(user_id)

    # Clear existing chunks if re-indexing the same paper_id
    try:
        collection.delete(where={"paper_id": paper_id})
    except Exception:
        pass

    docs: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []

    global_chunk_idx = 0
    for page_num, page_text in pages:
        for local_idx, chunk in enumerate(chunk_text_with_overlap(page_text)):
            docs.append(chunk)
            metadatas.append(
                {
                    "paper_id": paper_id,
                    "filename": filename,
                    "page": int(page_num),
                    "chunk_index": global_chunk_idx,
                }
            )
            ids.append(f"{paper_id}_p{page_num}_c{local_idx}_{global_chunk_idx}")
            global_chunk_idx += 1

    if not docs:
        return 0

    # Batch upserts in slices of 64 for smooth memory usage
    batch_size = 64
    for i in range(0, len(docs), batch_size):
        collection.upsert(
            documents=docs[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
            ids=ids[i : i + batch_size],
        )

    print(
        f"[VectorRAG] Indexed {len(docs)} semantic chunks for '{filename}' "
        f"(paper_id={paper_id}, tenant={_clean_tenant_id(user_id)})"
    )
    return len(docs)


def ensure_paper_indexed(
    user_id: Optional[str],
    paper_id: str,
    filename: str,
    full_text: str,
) -> int:
    """Ensure an already-saved SQLite paper has vectors indexed in ChromaDB."""
    collection = _get_user_collection(user_id)
    try:
        existing = collection.get(where={"paper_id": paper_id}, limit=1)
        if existing and existing.get("ids"):
            return len(existing["ids"])
    except Exception:
        pass

    # Parse synthetic page breaks if stored with page markers, else split into virtual pages
    pages: List[Tuple[int, str]] = []
    if "--- Page " in (full_text or ""):
        parts = re.split(r"--- Page (\d+) ---", full_text)
        for idx in range(1, len(parts) - 1, 2):
            try:
                pnum = int(parts[idx])
                pages.append((pnum, parts[idx + 1]))
            except Exception:
                continue
    if not pages and full_text:
        pages = [(1, full_text)]

    return index_paper_pages(user_id=user_id, paper_id=paper_id, filename=filename, pages=pages)


def retrieve_relevant_passages(
    user_id: Optional[str],
    query: str,
    paper_ids: Optional[List[str]] = None,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Query user's isolated ChromaDB collection for top-K semantically matching paper excerpts."""
    if not query or not query.strip():
        return []

    collection = _get_user_collection(user_id)
    try:
        total_count = collection.count()
    except Exception:
        total_count = 0

    if total_count == 0:
        return []

    where_filter: Optional[Dict[str, Any]] = None
    if paper_ids:
        clean_pids = [p.strip() for p in paper_ids if p and p.strip()]
        if len(clean_pids) == 1:
            where_filter = {"paper_id": clean_pids[0]}
        elif len(clean_pids) > 1:
            where_filter = {"paper_id": {"$in": clean_pids}}

    n_results = min(max(1, top_k), total_count)
    try:
        results = collection.query(
            query_texts=[query.strip()],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        # Fallback if filtered count is smaller than n_results or filter syntax issue
        print(f"[VectorRAG] Query notice ({exc}), retrying unfiltered tenant lookup...")
        results = collection.query(
            query_texts=[query.strip()],
            n_results=min(max(1, top_k), total_count),
            include=["documents", "metadatas", "distances"],
        )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    passages: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        if paper_ids and meta.get("paper_id") not in paper_ids:
            continue
        # Convert cosine distance (0 = exact match, 2 = opposite) into intuitive 0..1 similarity
        similarity = max(0.0, min(1.0, round(1.0 - float(dist), 4)))
        passages.append(
            {
                "paper_id": meta.get("paper_id", ""),
                "filename": meta.get("filename", "Document"),
                "page": meta.get("page", 1),
                "chunk_index": meta.get("chunk_index", 0),
                "score": similarity,
                "text": doc,
            }
        )

    return passages


def delete_paper_vectors(user_id: Optional[str], paper_id: str) -> None:
    """Remove all indexed vector chunks for a deleted document from user's ChromaDB collection."""
    try:
        collection = _get_user_collection(user_id)
        collection.delete(where={"paper_id": paper_id})
    except Exception as exc:
        print(f"[VectorRAG] Delete vector warning for paper {paper_id}: {exc}")


def get_user_vector_stats(user_id: Optional[str]) -> Dict[str, Any]:
    """Return telemetry metrics for a user's isolated vector store."""
    try:
        collection = _get_user_collection(user_id)
        count = collection.count()
        return {
            "engine": "ChromaDB (all-MiniLM-L6-v2 ONNX)",
            "tenant_id": _clean_tenant_id(user_id),
            "total_chunks": count,
            "vector_dir": str(USERS_DIR / f"{_clean_tenant_id(user_id)}_vectors"),
            "status": "ready",
        }
    except Exception as exc:
        return {
            "engine": "ChromaDB",
            "tenant_id": _clean_tenant_id(user_id),
            "total_chunks": 0,
            "status": f"error: {exc}",
        }
