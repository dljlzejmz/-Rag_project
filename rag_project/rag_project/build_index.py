"""
Builds the vector index from data/company_handbook.txt and saves it to
data/index.pkl. Run this once before querying.
"""
from src.chunking import chunk_text
from src.document_loader import load_document
from src.vector_store import VectorStore

DOC_PATH = "data/company_handbook.txt"
INDEX_PATH = "data/index.pkl"


def main():
    text = load_document(DOC_PATH)
    chunks = chunk_text(text, source="company_handbook.txt", chunk_size=400, overlap=80)
    print(f"Split document into {len(chunks)} chunks.")

    store = VectorStore()
    store.add(chunks)
    store.save(INDEX_PATH)
    print(f"Saved index with {len(store)} chunks to {INDEX_PATH}")


if __name__ == "__main__":
    main()
