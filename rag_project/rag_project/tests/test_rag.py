import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunking import Chunk
from src.rag import build_prompt
from src.vector_store import SearchResult


class TestBuildPrompt(unittest.TestCase):
    def test_prompt_includes_question(self):
        prompt = build_prompt("What is the vacation policy?", [])
        self.assertIn("What is the vacation policy?", prompt)

    def test_prompt_with_no_results_says_so(self):
        prompt = build_prompt("anything", [])
        self.assertIn("no relevant context found", prompt)

    def test_prompt_includes_chunk_text_and_source(self):
        chunk = Chunk(id=0, text="18 days of paid vacation.", source="handbook.txt", start_char=0)
        result = SearchResult(chunk=chunk, score=0.9)

        prompt = build_prompt("vacation?", [result])
        self.assertIn("18 days of paid vacation.", prompt)
        self.assertIn("handbook.txt", prompt)

    def test_prompt_asks_model_to_cite_sources(self):
        prompt = build_prompt("q", [])
        self.assertIn("cite", prompt.lower())


if __name__ == "__main__":
    unittest.main()
