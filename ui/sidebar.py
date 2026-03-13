import os
import tempfile
import streamlit as st
from rag.pipeline import ingest_document, remove_document as pipeline_remove
from ui.state import add_document, remove_document, get_documents


SUPPORTED_TYPES = ["pdf", "txt", "md", "docx"]


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Documents")

        # File upload
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            key="file_uploader",
        )

        if uploaded_files:
            for uf in uploaded_files:
                ext = uf.name.rsplit(".", 1)[-1].lower()
                with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
                    tmp.write(uf.read())
                    tmp_path = tmp.name
                try:
                    with st.spinner(f"Ingesting {uf.name}…"):
                        doc = ingest_document(
                            source=tmp_path,
                            source_name=uf.name,
                            source_type=ext,
                            size_bytes=uf.size,
                        )
                    add_document(doc)
                    st.success(f"Added: {uf.name} ({doc.num_chunks} chunks)")
                except Exception as e:
                    st.error(f"Failed to ingest {uf.name}: {e}")
                finally:
                    os.unlink(tmp_path)

        st.divider()

        # URL input
        url = st.text_input("Or paste a URL", placeholder="https://example.com/page")
        if st.button("Ingest URL") and url.strip():
            with st.spinner(f"Fetching {url}…"):
                try:
                    doc = ingest_document(
                        source=url.strip(),
                        source_name=url.strip(),
                        source_type="url",
                        size_bytes=len(url),
                    )
                    add_document(doc)
                    st.success(f"Added URL ({doc.num_chunks} chunks)")
                except Exception as e:
                    st.error(f"Failed to ingest URL: {e}")

        st.divider()

        # Document list + delete
        docs = get_documents()
        if docs:
            st.subheader("Ingested documents")
            for doc in docs:
                col1, col2 = st.columns([4, 1])
                col1.write(f"**{doc.source_name}**")
                col1.caption(f"{doc.source_type} · {doc.num_chunks} chunks")
                if col2.button("🗑", key=f"del_{doc.doc_id}"):
                    pipeline_remove(doc.doc_id)
                    remove_document(doc.doc_id)
                    st.rerun()
        else:
            st.info("No documents ingested yet.")
