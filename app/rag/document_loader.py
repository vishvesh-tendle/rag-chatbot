"""Document loading and light cleaning (notebook 02)."""
import io
import re
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md", ".csv", ".docx"}


def clean_text(text: str) -> str:
    """Normalise whitespace only. Don't strip headings or punctuation (notebook 02, part H)."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def load_bytes(data: bytes, filename: str, extra_metadata: dict | None = None) -> list[Document]:
    """Turn an uploaded file into LangChain Documents (text + flat metadata)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED)}")

    base = {"source": Path(filename).name, "file_type": ext.lstrip("."), **(extra_metadata or {})}

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        docs = [
            Document(page_content=clean_text(p.extract_text() or ""), metadata={**base, "page": i + 1})
            for i, p in enumerate(reader.pages)
        ]
    elif ext in {".txt", ".md"}:
        text = data.decode("utf-8", errors="replace")
        docs = [Document(page_content=clean_text(text), metadata=base)]
    elif ext == ".csv":
        df = pd.read_csv(io.BytesIO(data))
        docs = [
            Document(
                page_content="\n".join(f"{col}: {row[col]}" for col in df.columns),
                metadata={**base, "row": int(i)},
            )
            for i, row in df.iterrows()
        ]
    else:  # .docx
        from docx import Document as DocxDocument

        word = DocxDocument(io.BytesIO(data))
        text = "\n\n".join(p.text for p in word.paragraphs if p.text.strip())
        docs = [Document(page_content=clean_text(text), metadata=base)]

    # Drop empty pages. Scanned PDFs extract as empty text (notebook 02, section 11).
    return [d for d in docs if d.page_content]


def load_path(path: str | Path, extra_metadata: dict | None = None) -> list[Document]:
    p = Path(path)
    return load_bytes(p.read_bytes(), p.name, extra_metadata)


def inspect_documents(docs: list[Document]) -> dict:
    """Quick sanity numbers to check before chunking (notebook 02, part G)."""
    lengths = [len(d.page_content) for d in docs]
    return {
        "documents": len(docs),
        "min_chars": min(lengths, default=0),
        "max_chars": max(lengths, default=0),
        "avg_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0,
    }
