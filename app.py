"""Streamlit UI: upload a PDF, ask a question, get an answer with its sources.

Run with:  streamlit run app.py
"""
import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from rag.chain import ask, build_chain
from rag.index import build_index
from rag.ingest import ingest_pdf
from rag.rerank import reranking_retriever

st.set_page_config(page_title="PDF table Q&A")
st.title("Ask a PDF with tables")


@st.cache_resource(show_spinner="Reading and indexing the PDF...")
def prepare(name, data):
    """Ingest and index an uploaded PDF once; Streamlit caches the result by file content."""
    path = Path(tempfile.mkdtemp()) / name
    path.write_bytes(data)
    chunks = ingest_pdf(path)
    if not chunks:
        return None, 0
    collection = "upload-" + hashlib.md5(data).hexdigest()[:12]
    store = build_index(chunks, collection=collection, persist_dir=None)  # in memory
    return build_chain(reranking_retriever(store)), len(chunks)


def show(text):
    st.markdown(text.replace("$", "\\$"))  # keep Streamlit from reading $...$ as LaTeX


uploaded = st.file_uploader("PDF file", type="pdf")
if uploaded:
    chain, n_chunks = prepare(uploaded.name, uploaded.getvalue())
    if chain is None:
        st.error("No text could be extracted from this PDF.")
        st.stop()
    st.caption(f"{uploaded.name}: {n_chunks} chunks indexed")

    question = st.text_input("Question")
    if question:
        with st.spinner("Retrieving, reranking and answering..."):
            answer, sources = ask(chain, question)
        st.subheader("Answer")
        show(answer)
        st.subheader("Sources")
        for doc in sources:
            meta = doc.metadata
            table = f" · {meta['table_id']}" if meta["table_id"] else ""
            label = f"{meta['chunk_id']} · page {meta['page']}{table} · rerank score {meta['rerank_score']:.2f}"
            with st.expander(label):
                show(doc.page_content)
