"""
The retrieval-augmented generation pipeline:

    question --> retrieve top-k chunks --> build grounded prompt --> LLM --> answer

Keeping `build_prompt` as a standalone function (rather than inlining it
into `answer_question`) makes the prompt itself unit-testable without
needing an API key or network access.
"""
import os
from typing import List, Optional

from .vector_store import VectorStore, SearchResult

SYSTEM_INSTRUCTIONS = (
    "You are a helpful assistant that answers questions using ONLY the "
    "provided context. If the answer is not contained in the context, "
    "say you don't know instead of guessing."
)


def build_prompt(question: str, results: List[SearchResult]) -> str:
    if not results:
        context = "(no relevant context found)"
    else:
        context = "\n\n".join(
            f"[Source: {r.chunk.source}, chunk {r.chunk.id}]\n{r.chunk.text}"
            for r in results
        )

    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above, and cite which source each "
        "fact comes from."
    )


def answer_question(
    question: str,
    store: VectorStore,
    top_k: int = 3,
    client: Optional[object] = None,
) -> str:
    """
    Runs the full RAG pipeline. `client` is an OpenAI-compatible client;
    if omitted, one is created from the OPENAI_API_KEY environment
    variable at call time (not at import time), so this module stays
    importable and testable without any key set.
    """
    results = store.search(question, top_k=top_k)
    prompt = build_prompt(question, results)

    if client is None:
        client = _default_client()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


def _default_client():
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError("pip install openai") from e

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the OPENAI_API_KEY environment variable to call the LLM.")
    return OpenAI(api_key=api_key)
