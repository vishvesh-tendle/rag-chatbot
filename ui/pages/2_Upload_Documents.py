import streamlit as st

import api_client
from components.file_uploader import render_uploader
from components.sidebar import render_sidebar

st.set_page_config(page_title="Upload · RAG Chatbot", page_icon="📄", layout="wide")
render_sidebar()
st.title("Upload documents")
st.caption(
    f"Chunk size {st.session_state.chunk_size}, overlap {st.session_state.chunk_overlap} "
    "(change these in RAG Settings; they apply to new uploads)."
)
render_uploader()

st.subheader("Indexed documents")
try:
    docs = api_client.list_documents()
except Exception as exc:
    docs = []
    st.error(f"Could not load documents: {exc}")

if not docs:
    st.info("No documents yet. Upload one above to get started.")

for d in docs:
    c1, c2, c3 = st.columns([5, 2, 1])
    c1.write(d["filename"])
    c2.write(f"{d['chunk_count']} chunks")
    if c3.button("Delete", key=d["id"]):
        try:
            api_client.delete_document(d["id"])
        except Exception as exc:
            st.error(str(exc))
        st.rerun()
