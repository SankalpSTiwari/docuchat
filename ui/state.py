import streamlit as st
from rag.models import ChatMessage, DocumentMeta


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages: list[ChatMessage] = []
    if "documents" not in st.session_state:
        st.session_state.documents: list[DocumentMeta] = []


def add_message(role: str, content: str) -> None:
    st.session_state.messages.append(ChatMessage(role=role, content=content))


def add_document(doc: DocumentMeta) -> None:
    # Avoid duplicates
    existing_ids = {d.doc_id for d in st.session_state.documents}
    if doc.doc_id not in existing_ids:
        st.session_state.documents.append(doc)


def remove_document(doc_id: str) -> None:
    st.session_state.documents = [
        d for d in st.session_state.documents if d.doc_id != doc_id
    ]


def get_messages() -> list[ChatMessage]:
    return st.session_state.get("messages", [])


def get_documents() -> list[DocumentMeta]:
    return st.session_state.get("documents", [])
