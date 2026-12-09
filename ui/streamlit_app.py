import streamlit as st

from components.sidebar import render_sidebar

st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")
render_sidebar()

st.title("RAG Chatbot")
st.markdown(
    "Ask questions about your own documents. Everything is stored on this machine.\n\n"
    "1. **Upload Documents**: add PDF, TXT, Markdown, CSV or DOCX files.\n"
    "2. **Chat**: ask a question; answers cite the retrieved chunks.\n"
    "3. **RAG Settings**: tune Top-K, the similarity threshold and chunking."
)
