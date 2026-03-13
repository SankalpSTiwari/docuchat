import streamlit as st
from rag.models import Citation
from rag.pipeline import answer_query
from ui.state import add_message, get_messages, get_documents


def render_chat() -> None:
    messages = get_messages()

    # Display history
    for msg in messages:
        with st.chat_message(msg.role):
            st.markdown(msg.content)

    # Input
    query = st.chat_input("Ask a question about your documents…")
    if query:
        docs = get_documents()
        if not docs:
            st.warning("Please ingest at least one document first.")
            return

        # Show user message
        with st.chat_message("user"):
            st.markdown(query)
        add_message("user", query)

        # Stream assistant response
        with st.chat_message("assistant"):
            stream, citations = answer_query(query, get_messages()[:-1])  # exclude just-added user msg
            response_text = st.write_stream(stream)
            add_message("assistant", response_text)

            # Show citations
            if citations:
                with st.expander(f"Sources ({len(citations)})"):
                    for i, c in enumerate(citations, 1):
                        st.markdown(f"**[{i}] {c.source_name}** (chunk {c.chunk_index}, score {c.score:.2f})")
                        st.caption(c.text[:300] + ("…" if len(c.text) > 300 else ""))
                        if i < len(citations):
                            st.divider()
