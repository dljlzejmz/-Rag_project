"""
Interactive command-line chat over the indexed document.

Usage:
    python build_index.py      # once, or whenever the source doc changes
    export OPENAI_API_KEY=sk-...
    python cli.py
"""
from src.rag import answer_question
from src.vector_store import VectorStore

INDEX_PATH = "data/index.pkl"


def main():
    try:
        store = VectorStore.load(INDEX_PATH)
    except FileNotFoundError:
        print(f"No index found at {INDEX_PATH}. Run `python build_index.py` first.")
        return

    print(f"Loaded {len(store)} chunks. Ask a question (Ctrl+C to quit).\n")

    while True:
        try:
            question = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not question:
            continue

        try:
            answer = answer_question(question, store, top_k=3)
            print(f"\n{answer}\n")
        except RuntimeError as e:
            print(f"\n[Error] {e}\n")


if __name__ == "__main__":
    main()
