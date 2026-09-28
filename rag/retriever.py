
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np
import os

# -------------------------------
# Load embedding model
# -------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# -------------------------------
# Load FAISS index
# -------------------------------

INDEX_PATH = "rag/medical_index.faiss"
CHUNKS_PATH = "rag/chunks.pkl"

if not os.path.exists(INDEX_PATH):
    raise FileNotFoundError(
        f"FAISS index not found: {INDEX_PATH}"
    )

if not os.path.exists(CHUNKS_PATH):
    raise FileNotFoundError(
        f"Chunks file not found: {CHUNKS_PATH}"
    )

index = faiss.read_index(INDEX_PATH)

with open(CHUNKS_PATH, "rb") as f:
    chunks = pickle.load(f)


# -------------------------------
# Retrieve relevant documents
# -------------------------------

def retrieve_context(query, k=5):

    if not query or not query.strip():
        return []

    # Do not request more results than the index contains
    k = min(k, index.ntotal)

    if k == 0:
        return []

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    # Search FAISS
    distances, indices = index.search(
        query_embedding,
        k
    )

    results = []

    for distance, idx in zip(
        distances[0], indices[0]
    ):

        # FAISS may return -1 when no result exists
        if idx < 0 or idx >= len(chunks):
            continue

        chunk = chunks[idx]

        # Support old format: plain text strings
        if isinstance(chunk, str):

            results.append({
                "text": chunk,
                "source": "Unknown",
                "page": None,
                "score": float(distance)
            })

        # Support new format: metadata dictionaries
        elif isinstance(chunk, dict):

            results.append({
                "text": chunk.get("text", ""),
                "source": chunk.get(
                    "source", "Unknown"
                ),
                "page": chunk.get("page"),
                "score": float(distance)
            })

    return results


# -------------------------------
# Return context for Gemini
# -------------------------------

def retrieve(query, k=5):

    results = retrieve_context(query, k)

    context = []

    for result in results:

        source = result["source"]
        page = result["page"]
        text = result["text"]

        citation = f"Source: {source}"

        if page is not None:
            citation += f", Page: {page}"

        context.append(
            f"{citation}\n{text}"
        )

    return "\n\n".join(context)