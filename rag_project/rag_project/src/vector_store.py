"""
A small, dependency-light vector store.

It uses TF-IDF (via scikit-learn) instead of a neural embedding model so
the whole pipeline can be built, tested, and demoed with zero internet
access and no API key. The retrieval *interface* (add / search / save /
load) is identical to what you'd use with real embeddings, so swapping
the backend later (see README) does not change any calling code.
"""
import pickle
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self):
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = None
        self._chunks: List[Chunk] = []
        self._fitted = False

    def add(self, chunks: List[Chunk]) -> None:
        """Index a batch of chunks. Re-fits the vectorizer on the full
        corpus, which is correct for TF-IDF (document frequencies must
        reflect the whole collection) and is cheap at this scale."""
        self._chunks.extend(chunks)
        texts = [c.text for c in self._chunks]
        self._matrix = self._vectorizer.fit_transform(texts)
        self._fitted = True

    def search(self, query: str, top_k: int = 3) -> List[SearchResult]:
        if not self._fitted or not self._chunks:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix)[0]

        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(chunk=self._chunks[i], score=float(scores[i]))
            for i in ranked_idx
            if scores[i] > 0  # drop chunks with zero lexical overlap
        ]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {"chunks": self._chunks, "vectorizer": self._vectorizer, "matrix": self._matrix},
                f,
            )

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        store = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        store._chunks = data["chunks"]
        store._vectorizer = data["vectorizer"]
        store._matrix = data["matrix"]
        store._fitted = True
        return store

    def __len__(self) -> int:
        return len(self._chunks)
