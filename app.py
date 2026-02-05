# app.py
import streamlit as st
from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="Personal Knowledge Base RAG")

st.title("📚 Personal Knowledge Base RAG")

@st.cache_resource
def load_rag():
    rag = RAGPipeline()
    rag.ingest()
    return rag

rag = load_rag()

question = st.text_input("Ask a question about your documents:")

if question:
    with st.spinner("Thinking..."):
        answer, sources = rag.query(question)

    st.subheader("🧠 Answer")
    st.write(answer)

    st.subheader("📌 Sources")
    seen = set()
    for s in sources:
        meta = s["metadata"]
        source_key = f"{meta['source']}_page_{meta['page']}"
        if source_key not in seen:
            seen.add(source_key)
            doc_type = meta.get("doc_type", "unknown")
            st.write(f"- **{meta['source']}** (page {meta['page']}) [{doc_type}]")
