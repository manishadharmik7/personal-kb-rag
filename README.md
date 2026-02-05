# Personal Knowledge Base RAG

Chat with your own PDFs using an advanced RAG pipeline. Runs fully local with open-source HuggingFace models — zero API cost.

## Tech Stack

Python 3.12 | LangChain | ChromaDB | HuggingFace Transformers | Streamlit

## Project Structure

```
personal-kb-rag/

data/
├── pdf/
├── vectorstore/

src/
├── loaders.py
├── text_splitter.py
├── embeddings.py
├── vectorstore.py
├── retriever.py
├── llm_answer.py
├── rag_pipeline.py

.env
app.py
requirements.txt
```

## How It Works

1. **Ingest** — PDFs are loaded, auto-classified by type (resume, book, paper, etc.) using filename heuristics + zero-shot ML (bart-large-mnli), then chunked and stored in ChromaDB with metadata.
2. **Query** — User question is classified by intent. Person/resume queries route to resume documents; others use zero-shot classification or fallback to unfiltered search.
3. **Retrieve** — Metadata-filtered similarity search with unfiltered fallback as safety net.
4. **Answer** — Flan-T5 generates a concise, context-only answer with source citations.

## Key Features

- Hybrid document classification (filename patterns + zero-shot ML)
- Intent-based query routing with dynamic person name detection
- Metadata-filtered retrieval with graceful fallback
- Hallucination control via strict context-only prompting
- Source attribution (filename, page, document type)

## Setup & Run

```bash
git clone https://github.com/<your-username>/personal-kb-rag.git
cd personal-kb-rag
uv sync # or: pip install -r requirements.txt
# Place PDFs in data/pdf/
streamlit run app.py
```

## Limitations

- ChromaDB is in-memory (re-ingests on restart)
- Flan-T5-base 512-token context window limits chunk size
- PDF only (no Word/HTML/text)
- No conversational memory
