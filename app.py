import streamlit as st
from ui.state import init_state
from ui.sidebar import render_sidebar
from ui.chat import render_chat


def main() -> None:
    st.set_page_config(
        page_title="DocuChat",
        page_icon="📚",
        layout="wide",
    )
    st.title("📚 DocuChat")
    st.caption("Upload documents or paste URLs, then ask questions.")

    init_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
