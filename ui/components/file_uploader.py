import streamlit as st

import api_client

TYPES = ["pdf", "txt", "md", "csv", "docx"]


def render_uploader() -> None:
    files = st.file_uploader(
        "PDF, TXT, MD, CSV or DOCX",
        type=TYPES,
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.get('uploader_nonce', 0)}",
    )
    if files and st.button("Upload and index", type="primary"):
        ok = 0
        for f in files:
            with st.spinner(f"Indexing {f.name}..."):
                try:
                    res = api_client.upload(
                        f.name, f.getvalue(),
                        st.session_state.chunk_size, st.session_state.chunk_overlap,
                    )
                    st.success(f"{f.name}: {res['chunks_created']} chunks")
                    ok += 1
                except Exception as exc:
                    st.error(f"{f.name}: {exc}")
        if ok:
            # Clear the uploader so the same files aren't re-sent on the next rerun.
            st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
