import pytest

from app.rag.document_loader import clean_text, inspect_documents, load_bytes
from tests.conftest import make_docx, make_pdf


def test_txt_is_cleaned_and_has_metadata():
    docs = load_bytes(b"Title\n\n\n\nBody   with    spaces", "note.txt")
    assert len(docs) == 1
    assert docs[0].page_content == "Title\n\nBody with spaces"
    assert docs[0].metadata == {"source": "note.txt", "file_type": "txt"}


def test_markdown_loads_like_text():
    assert load_bytes(b"# Heading\n\nText", "readme.md")[0].page_content.startswith("# Heading")


def test_pdf_one_document_per_page_with_page_numbers():
    docs = load_bytes(make_pdf(["First page text", "Second page text"]), "report.pdf")
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "First page text" in docs[0].page_content


def test_csv_one_document_per_row():
    docs = load_bytes(b"product,department\nAnalytics Pro,Analytics\nCRM Cloud,Sales\n", "p.csv")
    assert len(docs) == 2
    assert docs[1].page_content == "product: CRM Cloud\ndepartment: Sales"
    assert docs[1].metadata["row"] == 1


def test_docx_paragraphs_are_extracted():
    docs = load_bytes(make_docx(["Leave policy", "24 days per year"]), "policy.docx")
    assert "24 days per year" in docs[0].page_content


def test_empty_documents_are_dropped():
    assert load_bytes(b"   \n\n  ", "blank.txt") == []


def test_unsupported_type_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        load_bytes(b"x", "program.exe")


def test_inspect_and_clean_helpers():
    assert clean_text("a\n\n\n\nb") == "a\n\nb"
    docs = load_bytes(b"hello", "a.txt")
    assert inspect_documents(docs)["documents"] == 1
