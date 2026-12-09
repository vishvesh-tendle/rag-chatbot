from app.llm.prompts import NO_ANSWER
from app.rag.context_injection import build_prompt, format_context
from app.rag.rag_pipeline import answer
from app.models.chunk import RetrievedChunk


def test_answer_uses_retrieved_context_and_returns_sources(indexed_samples):
    res = answer("How many days of paid annual leave do employees get?", k=2)
    assert "24 days" in res.answer  # the stub LLM echoes the context it was given
    assert res.sources and res.sources[0].metadata["source"] == "leave_policy.txt"


def test_no_relevant_chunks_gives_the_dont_know_answer_without_calling_the_llm(indexed_samples, monkeypatch):
    from app.llm import client

    def boom():
        raise AssertionError("LLM must not be called when nothing was retrieved")

    monkeypatch.setattr(client, "get_chat_model", boom)
    res = answer("How many days of annual leave?", threshold=0.99)
    assert res.answer == NO_ANSWER and res.sources == []


def test_context_has_numbered_sources_and_page_labels():
    chunks = [
        RetrievedChunk(id="a:0", document_id="a", content="Alpha text", similarity=0.9,
                       metadata={"source": "a.pdf", "page": 3}),
        RetrievedChunk(id="b:0", document_id="b", content="Beta text", similarity=0.8,
                       metadata={"source": "b.txt"}),
    ]
    context = format_context(chunks)
    assert "[Source 1: a.pdf, page 3]\nAlpha text" in context
    assert "[Source 2: b.txt]\nBeta text" in context


def test_prompt_contains_grounding_rule_context_and_question():
    chunk = RetrievedChunk(id="a:0", document_id="a", content="Alpha text", similarity=0.9,
                           metadata={"source": "a.txt"})
    text = build_prompt("What is alpha?", [chunk]).to_string()
    assert NO_ANSWER in text and "Alpha text" in text and "What is alpha?" in text
