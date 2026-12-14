import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunking import Chunk
from src.vector_store import VectorStore


def make_chunks():
    return [
        Chunk(id=0, text="The vacation policy grants 18 days per year.", source="doc", start_char=0),
        Chunk(id=1, text="Employees can work remotely three days a week.", source="doc", start_char=50),
        Chunk(id=2, text="Parental leave lasts sixteen weeks and is paid.", source="doc", start_char=100),
    ]


class TestVectorStore(unittest.TestCase):
    def test_empty_store_returns_no_results(self):
        store = VectorStore()
        self.assertEqual(store.search("vacation"), [])

    def test_search_returns_most_relevant_chunk_first(self):
        store = VectorStore()
        store.add(make_chunks())

        results = store.search("How many vacation days do I get?", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertIn("vacation", results[0].chunk.text.lower())

    def test_top_k_limits_number_of_results(self):
        store = VectorStore()
        store.add(make_chunks())

        results = store.search("policy", top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_zero_score_chunks_are_excluded(self):
        store = VectorStore()
        store.add(make_chunks())

        # A query with no lexical overlap with any chunk should return nothing.
        results = store.search("xyzzyquux", top_k=3)
        self.assertEqual(results, [])

    def test_save_and_load_round_trip(self):
        store = VectorStore()
        store.add(make_chunks())

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.pkl")
            store.save(path)
            loaded = VectorStore.load(path)

            self.assertEqual(len(loaded), len(store))
            results = loaded.search("parental leave", top_k=1)
            self.assertIn("leave", results[0].chunk.text.lower())


if __name__ == "__main__":
    unittest.main()
