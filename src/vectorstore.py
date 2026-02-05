# src/vectorstore.py
from rag_pipeline import RAGPipeline

rag = RAGPipeline()

# Run ONCE (comment after first run)
rag.ingest()

question = "List skills mentioned in Manisha's resume"
answer, sources = rag.query(question)

print("\n🧠 FINAL ANSWER:\n")
print(answer)

print("\n📌 SOURCES USED:")
for s in sources:
    m = s["metadata"]
    print(f"- {m['source']} (page {m['page']})")
