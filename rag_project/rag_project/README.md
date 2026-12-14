# RAG Document Q&A

A retrieval-augmented generation (RAG) chatbot that answers questions grounded
in a source document (PDF or text), instead of relying on an LLM's parametric
memory — so answers are traceable back to the exact source chunk.

## How it works

```
document --> chunk (with overlap) --> index (TF-IDF) --> retrieve top-k --> build grounded prompt --> LLM
```

1. **`src/chunking.py`** splits the source document into overlapping chunks
   so answers near a chunk boundary aren't lost.
2. **`src/vector_store.py`** indexes chunks and retrieves the most relevant
   ones for a query using TF-IDF + cosine similarity.
3. **`src/rag.py`** builds a prompt that forces the LLM to answer only from
   the retrieved context, and cite which chunk each fact came from.

## Why TF-IDF instead of neural embeddings

This project uses scikit-learn's `TfidfVectorizer` instead of a neural
embedding model (e.g. `sentence-transformers`) so the **entire retrieval
pipeline can be built, run, and unit-tested with zero internet access and no
API key or GPU** — every result below is from an actual run, not a
description of expected behavior.

The trade-off is real and worth knowing for an interview: TF-IDF is a
**lexical** method — it matches on shared words, not meaning. In testing,
asking *"Can I work from home?"* failed to retrieve the handbook's "Remote
Work" section, because that section never uses the word "home." A neural
embedding model would catch that paraphrase.

**To upgrade to semantic search**, swap the body of `VectorStore` to use
`sentence-transformers` (e.g. `all-MiniLM-L6-v2`) for `.encode()` instead of
`TfidfVectorizer.fit_transform()`, and store dense vectors instead of a
sparse matrix. The `add()` / `search()` / `save()` / `load()` interface used
by the rest of the app does not need to change.

## Actual results from this run

Indexed a 5-section sample employee handbook (`data/company_handbook.txt`)
into 5 chunks. Retrieval test (`top_k=2`, cosine similarity score shown):

| Question | Top match (score) |
|---|---|
| "How many vacation days do employees get?" | Vacation Policy section (0.662) ✅ |
| "What is the parental leave policy?" | Parental Leave section (0.496) ✅ |
| "Can I work from home?" | Wrong section (0.220) ❌ — see limitation above |

15/15 unit tests pass, covering chunk boundaries and overlap correctness,
empty/zero-score edge cases, save/load round-tripping, and prompt
construction (`tests/`).

## Project structure

```
src/
  chunking.py          # overlapping text chunker
  document_loader.py   # PDF / text ingestion
  vector_store.py       # TF-IDF index + cosine similarity search
  rag.py                 # prompt construction + LLM call
data/
  company_handbook.txt  # sample source document
build_index.py          # one-off script: document -> data/index.pkl
cli.py                  # interactive Q&A chat loop
tests/                  # unit tests (no API key needed)
```

## How to run

```bash
pip install -r requirements.txt
python build_index.py          # indexes data/company_handbook.txt
python -m unittest discover -s tests -v   # runs with no API key needed

export OPENAI_API_KEY=sk-...   # needed only for the next step
python cli.py                  # ask questions interactively
```

To use your own document, drop a `.pdf` or `.txt` file in `data/`, point
`DOC_PATH` in `build_index.py` at it, and re-run `build_index.py`.
