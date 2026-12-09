import streamlit as st

import api_client

FALLBACK = {"top_k": 3, "threshold": 0.0, "chunk_size": 500, "chunk_overlap": 50}


def init_state() -> None:
    """Seed the RAG settings once per browser session, using the backend's defaults."""
    if "initialised" in st.session_state:
        return
    defaults = dict(FALLBACK)
    try:
        defaults.update(api_client.health().get("defaults", {}))
    except Exception:
        pass
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("messages", [])
    st.session_state["initialised"] = True


def render_sidebar() -> None:
    init_state()
    with st.sidebar:
        st.subheader("Status")
        try:
            h = api_client.health()
        except Exception:
            st.error("Backend offline. Start it with:\n\n`uvicorn app.api.main:app --port 8000`")
            return

        st.caption(f"Documents: {h['documents']} · Chunks: {h['chunks']}")
        st.caption(f"Embeddings: {h['embedding_model']}")
        if h["llm_configured"]:
            st.caption(f"Chat model: {h['chat_model']}")
        else:
            st.warning("No LLM configured. Set OPENAI_API_KEY (or LLM_BASE_URL) in .env.")
        st.caption(f"Top-K {st.session_state.top_k} · threshold {st.session_state.threshold:.2f}")
