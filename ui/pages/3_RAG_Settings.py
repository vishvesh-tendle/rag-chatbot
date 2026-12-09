import streamlit as st

from components.sidebar import render_sidebar

st.set_page_config(page_title="Settings · RAG Chatbot", page_icon="⚙️", layout="wide")
render_sidebar()
st.title("RAG settings")

st.subheader("Retrieval")
st.session_state.top_k = st.slider("Top-K chunks", 1, 10, int(st.session_state.top_k))
st.session_state.threshold = st.slider(
    "Minimum cosine similarity", 0.0, 1.0, float(st.session_state.threshold), 0.05
)
st.caption(
    "A higher K raises recall but adds noise. Pick the threshold by checking real questions "
    "against your own documents, not by guessing."
)

st.subheader("Chunking (applies to new uploads)")
st.session_state.chunk_size = int(
    st.number_input("Chunk size (characters)", 100, 4000, int(st.session_state.chunk_size), 50)
)
max_overlap = st.session_state.chunk_size - 1
st.session_state.chunk_overlap = int(
    st.number_input(
        "Chunk overlap (characters)", 0, max_overlap,
        min(int(st.session_state.chunk_overlap), max_overlap), 10,
    )
)
st.caption("Changing chunking only affects documents uploaded afterwards; re-upload older ones to re-chunk.")
