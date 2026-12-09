import streamlit as st

import api_client
from components.chat_message import render_message
from components.sidebar import render_sidebar

st.set_page_config(page_title="Chat · RAG Chatbot", page_icon="💬", layout="wide")
render_sidebar()
st.title("Chat")

for msg in st.session_state.messages:
    render_message(msg)

if question := st.chat_input("Ask about your documents"):
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.spinner("Retrieving and answering..."):
        try:
            res = api_client.ask(question, st.session_state.top_k, st.session_state.threshold)
            bot = {"role": "assistant", "content": res["answer"], "sources": res["sources"]}
        except Exception as exc:
            bot = {"role": "assistant", "content": f"Error: {exc}"}
    st.session_state.messages.append(bot)
    render_message(bot)

if st.session_state.messages and st.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()
