"""
Loads source documents (PDF or plain text) into raw text, ready for chunking.
"""
import os


def load_document(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        return _load_pdf(path)
    elif ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _load_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError(
            "Reading PDFs requires the 'pypdf' package: pip install pypdf"
        ) from e

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)
