import streamlit as st


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        sources = msg.get("sources") or []
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for i, s in enumerate(sources, start=1):
                    meta = s["metadata"]
                    page = f", page {meta['page']}" if meta.get("page") else ""
                    st.markdown(
                        f"**[Source {i}] {meta.get('source', 'unknown')}{page}** "
                        f"· similarity {s['similarity']:.3f}"
                    )
                    st.caption(s["content"][:600])
