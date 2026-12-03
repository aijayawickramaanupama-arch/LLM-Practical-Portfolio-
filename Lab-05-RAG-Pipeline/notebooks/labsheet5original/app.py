import tempfile
from pathlib import Path

import streamlit as st

from rag_pipeline import UniversityRAG


st.set_page_config(
    page_title="NSBM Student AI Assistant",
    page_icon=":mortar_board:",
    layout="wide",
)

st.title("🎓 NSBM Student AI Assistant")
st.caption("Retrieval-Augmented Generation for NSBM PDF documents")


@st.cache_resource
def get_rag() -> UniversityRAG:
    return UniversityRAG()


rag = get_rag()

with st.sidebar:
    st.header("Documents")
    uploaded_pdfs = st.file_uploader(
        "Upload one or more PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Index uploaded PDFs", type="primary", use_container_width=True):
        if not uploaded_pdfs:
            st.warning("Choose at least one PDF.")
        else:
            total_chunks = 0
            with tempfile.TemporaryDirectory() as temp_dir:
                for uploaded_pdf in uploaded_pdfs:
                    temp_path = Path(temp_dir) / uploaded_pdf.name
                    temp_path.write_bytes(uploaded_pdf.getbuffer())
                    try:
                        total_chunks += rag.ingest_pdf(str(temp_path))
                        st.success(f"Indexed {uploaded_pdf.name}")
                    except Exception as exc:
                        st.error(f"Could not index {uploaded_pdf.name}: {exc}")
            st.session_state["rag_indexed"] = True
            st.info(f"{total_chunks} text chunks indexed.")

    st.divider()
    if st.button("Clear all indexed documents", use_container_width=True):
        rag.reset()
        st.session_state["rag_indexed"] = False
        st.session_state["messages"] = []
        st.success("Document index cleared.")

    st.metric("Indexed text chunks", rag.count_documents())

    top_k = st.slider("Documents to retrieve", min_value=1, max_value=10, value=5)
    retrieval_mode = st.radio(
        "Retrieval architecture",
        options=["Enhanced hybrid RAG", "Baseline dense RAG"],
        index=0,
    )


if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View source passages"):
                for source in message["sources"]:
                    source_name = source.metadata.get("source", "Unknown")
                    page = source.metadata.get("page")
                    label = f"{source_name}, page {page + 1}" if isinstance(page, int) else source_name
                    st.markdown(f"**{label}**")
                    st.write(source.page_content)

question = st.chat_input("Ask a question about the uploaded PDFs")
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):
            mode = "hybrid" if retrieval_mode == "Enhanced hybrid RAG" else "baseline"
            answer, sources = rag.ask(question, k=top_k, mode=mode)
        st.markdown(answer)
        if sources:
            with st.expander("View source passages"):
                for source in sources:
                    source_name = source.metadata.get("source", "Unknown")
                    page = source.metadata.get("page")
                    label = f"{source_name}, page {page + 1}" if isinstance(page, int) else source_name
                    st.markdown(f"**{label}**")
                    st.write(source.page_content)

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
