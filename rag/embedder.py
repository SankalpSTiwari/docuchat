import streamlit as st
from chromadb import EmbeddingFunction, Documents, Embeddings
from sentence_transformers import SentenceTransformer
from rag.config import get_settings


class SentenceTransformerEF(EmbeddingFunction):
    def __init__(self, model_name: str):
        self._model = SentenceTransformer(model_name)

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = self._model.encode(list(input), show_progress_bar=False)
        return embeddings.tolist()


@st.cache_resource
def get_embedding_function() -> SentenceTransformerEF:
    settings = get_settings()
    return SentenceTransformerEF(settings.embedding_model)
