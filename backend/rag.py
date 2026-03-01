"""RAG module: chunking, embedding, and vector store for the knowledge base."""

import os
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Default paths
FAQ_PATH = Path(__file__).resolve().parent.parent / "faq.txt"
CHROMA_PATH = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "faq"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 3

_embedding_model = None
_chroma_client = None
_collection = None


def _get_embedding_model() -> SentenceTransformer:
    """Lazy-load the embedding model."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _get_collection():
    """Lazy-load ChromaDB client and collection."""
    global _chroma_client, _collection
    if _chroma_client is None:
        CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    # First try splitting by double newlines (paragraphs)
    paragraphs = re.split(r"\n\n+", text.strip())
    chunks = []
    current = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            current.append(para)
            combined = " ".join(current)
            if len(combined) >= chunk_size:
                chunks.append(combined)
                # Keep overlap
                words = combined.split()
                overlap_words = words[-overlap // 5 :] if len(words) > overlap // 5 else []
                current = [" ".join(overlap_words)] if overlap_words else []
        else:
            # Split long paragraph by chunk_size
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunk = para[start:end]
                chunks.append(chunk)
                start = end - overlap

    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if c.strip()]


def init_rag() -> None:
    """Load faq.txt, chunk, embed, and store in ChromaDB. Call on application startup."""
    if not FAQ_PATH.exists():
        raise FileNotFoundError(f"FAQ file not found: {FAQ_PATH}")

    with open(FAQ_PATH, encoding="utf-8") as f:
        text = f.read()

    chunks = _chunk_text(text)
    if not chunks:
        return

    model = _get_embedding_model()
    collection = _get_collection()

    # Check if already populated (idempotent)
    existing = collection.count()
    if existing > 0:
        return

    embeddings = model.encode(chunks).tolist()
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
    )


def query_rag(user_query: str, top_k: int = TOP_K) -> str:
    """Retrieve relevant chunks from the knowledge base for the user query.

    Args:
        user_query: The user's question.
        top_k: Number of chunks to retrieve.

    Returns:
        Concatenated context string from relevant chunks, or empty string if none.
    """
    collection = _get_collection()
    if collection.count() == 0:
        return ""

    model = _get_embedding_model()
    query_embedding = model.encode([user_query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents"],
    )

    docs = results["documents"][0] if results["documents"] else []
    return "\n\n".join(docs) if docs else ""
