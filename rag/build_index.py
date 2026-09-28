
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os
from pathlib import Path
from pypdf import PdfReader

# -------------------------------
# Paths
# -------------------------------

DATA_DIR = Path("data")

INDEX_PATH = "rag/medical_index.faiss"
CHUNKS_PATH = "rag/chunks.pkl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# -------------------------------
# Embedding model
# -------------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# -------------------------------
# Text chunking
# -------------------------------

def split_text(text):

    text = text.strip()

    chunks = []
    start = 0

    while start < len(text):

        end = min(
            start + CHUNK_SIZE,
            len(text)
        )

        if end < len(text):

            boundary = text.rfind(
                " ", start, end
            )

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(
            end - CHUNK_OVERLAP,
            start + 1
        )

    return chunks


# -------------------------------
# Read TXT
# -------------------------------

def read_txt(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as f:

        return f.read()


# -------------------------------
# Read PDF
# -------------------------------

def read_pdf(file_path):

    reader = PdfReader(file_path)

    pages = []

    for page_num, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        if text.strip():

            pages.append({
                "text": text,
                "page": page_num
            })

    return pages


# -------------------------------
# Load all documents
# -------------------------------

def load_documents():

    all_chunks = []

    files = list(DATA_DIR.rglob("*.txt"))
    files += list(DATA_DIR.rglob("*.pdf"))

    if not files:

        raise ValueError(
            "No TXT or PDF files found in data/raw"
        )

    for file_path in files:

        print("Reading:", file_path)

        if file_path.suffix.lower() == ".txt":

            text = read_txt(file_path)

            for chunk in split_text(text):

                all_chunks.append({
                    "text": chunk,
                    "source": file_path.name,
                    "page": None
                })

        elif file_path.suffix.lower() == ".pdf":

            pages = read_pdf(file_path)

            for page_data in pages:

                for chunk in split_text(
                    page_data["text"]
                ):

                    all_chunks.append({
                        "text": chunk,
                        "source": file_path.name,
                        "page": page_data["page"]
                    })

    return all_chunks


# -------------------------------
# Build FAISS index
# -------------------------------

def build_index():

    os.makedirs("rag", exist_ok=True)

    chunks = load_documents()

    if not chunks:

        raise ValueError(
            "No readable text found"
        )

    print("Total chunks:", len(chunks))

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(embeddings)

    faiss.write_index(
        index,
        INDEX_PATH
    )

    with open(
        CHUNKS_PATH,
        "wb"
    ) as f:

        pickle.dump(
            chunks,
            f
        )

    print("Index created successfully!")
    print("Total vectors:", index.ntotal)


if __name__ == "__main__":
    build_index()