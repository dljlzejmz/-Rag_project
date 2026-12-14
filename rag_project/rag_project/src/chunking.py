"""
Splits raw document text into overlapping chunks suitable for retrieval.

Overlap matters: without it, a sentence that gets cut exactly at a chunk
boundary loses context on both sides, and the retriever may fail to find
the answer even though it exists in the source document.
"""
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    start_char: int


def chunk_text(
    text: str,
    source: str = "document",
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[Chunk]:
    """
    Split `text` into chunks of roughly `chunk_size` characters, with
    `overlap` characters repeated between consecutive chunks.

    Splitting is done on whitespace boundaries (never mid-word) to keep
    chunks readable and to avoid breaking tokens that might matter for
    retrieval.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    words = text.split()
    if not words:
        return []

    chunks: List[Chunk] = []
    current_words: List[str] = []
    current_len = 0
    char_cursor = 0
    chunk_id = 0

    i = 0
    while i < len(words):
        word = words[i]
        current_words.append(word)
        current_len += len(word) + 1  # +1 for the space

        if current_len >= chunk_size or i == len(words) - 1:
            chunk_str = " ".join(current_words)
            chunks.append(
                Chunk(id=chunk_id, text=chunk_str, source=source, start_char=char_cursor)
            )
            chunk_id += 1
            char_cursor += len(chunk_str) + 1

            # Step back by roughly `overlap` characters worth of words so
            # the next chunk repeats the tail of this one.
            overlap_words = []
            overlap_len = 0
            j = len(current_words) - 1
            while j >= 0 and overlap_len < overlap:
                overlap_words.insert(0, current_words[j])
                overlap_len += len(current_words[j]) + 1
                j -= 1

            current_words = overlap_words
            current_len = overlap_len

        i += 1

    return chunks
