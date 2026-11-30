"""Semantic Vector RAG Package powered by ChromaDB & ONNX Embeddings."""

from rag.vector_store import (
    index_paper_pages,
    ensure_paper_indexed,
    retrieve_relevant_passages,
    delete_paper_vectors,
    get_user_vector_stats,
)

__all__ = [
    "index_paper_pages",
    "ensure_paper_indexed",
    "retrieve_relevant_passages",
    "delete_paper_vectors",
    "get_user_vector_stats",
]
