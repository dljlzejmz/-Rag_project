import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunking import chunk_text


class TestChunking(unittest.TestCase):
    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text(""), [])

    def test_short_text_returns_single_chunk(self):
        chunks = chunk_text("This is a short sentence.", chunk_size=500, overlap=100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "This is a short sentence.")

    def test_long_text_splits_into_multiple_chunks(self):
        text = " ".join([f"word{i}" for i in range(500)])
        chunks = chunk_text(text, chunk_size=200, overlap=40)
        self.assertGreater(len(chunks), 1)

    def test_consecutive_chunks_overlap(self):
        text = " ".join([f"word{i}" for i in range(500)])
        chunks = chunk_text(text, chunk_size=200, overlap=40)

        # The last word of chunk[0] must reappear somewhere in chunk[1]
        # (the whole point of overlap: no word is lost between chunks),
        # and chunk[1] must start strictly before chunk[0] ends.
        last_word_of_first = chunks[0].text.split()[-1]
        self.assertIn(last_word_of_first, chunks[1].text.split())

        first_word_of_second = chunks[1].text.split()[0]
        self.assertIn(first_word_of_second, chunks[0].text.split())

    def test_rejects_invalid_chunk_overlap_combination(self):
        with self.assertRaises(ValueError):
            chunk_text("some text", chunk_size=100, overlap=100)

    def test_source_and_id_are_recorded(self):
        chunks = chunk_text("hello world", source="my_doc.txt")
        self.assertEqual(chunks[0].source, "my_doc.txt")
        self.assertEqual(chunks[0].id, 0)


if __name__ == "__main__":
    unittest.main()
