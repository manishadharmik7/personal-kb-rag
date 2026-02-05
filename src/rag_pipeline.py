# src/rag_pipeline.py
import chromadb
from src.loaders import load_and_classify_documents
from src.text_splitter import split_documents
from src.query_classifier import classify_query
from src.llm_answer import generate_answer


class RAGPipeline:
    def __init__(self):
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name="PersonalKnowledgeBaseRAG"
        )

    def ingest(self):
        documents = load_and_classify_documents()
        chunks = split_documents(documents)

        self.collection.add(
            documents=[doc.page_content for doc in chunks],
            metadatas=[doc.metadata for doc in chunks],
            ids=[str(i) for i in range(len(chunks))]
        )

        print(f"✅ Ingested {len(chunks)} chunks")

    def query(self, question: str, n_results: int = 5):
        doc_type = classify_query(question)

        if doc_type:
            # Primary: filtered search by document type
            filtered_results = self.collection.query(
                query_texts=[question],
                n_results=n_results,
                where={"doc_type": doc_type},
                include=["documents", "metadatas", "distances"]
            )

            # Fallback: unfiltered search (safety net if classifier is wrong)
            unfiltered_results = self.collection.query(
                query_texts=[question],
                n_results=3,
                include=["documents", "metadatas", "distances"]
            )

            # Merge: prioritize filtered results, fill remaining with unfiltered
            retrieved_docs = []
            seen_ids = set()

            for results in [filtered_results, unfiltered_results]:
                if not results["documents"] or not results["documents"][0]:
                    continue
                for i in range(len(results["documents"][0])):
                    doc_id = results["ids"][0][i]
                    if doc_id not in seen_ids and len(retrieved_docs) < n_results:
                        seen_ids.add(doc_id)
                        retrieved_docs.append({
                            "document": results["documents"][0][i],
                            "metadata": results["metadatas"][0][i]
                        })
        else:
            # No confident classification — search all documents
            results = self.collection.query(
                query_texts=[question],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            retrieved_docs = []
            if results["documents"] and results["documents"][0]:
                for i in range(len(results["documents"][0])):
                    retrieved_docs.append({
                        "document": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i]
                    })

        answer = generate_answer(question, retrieved_docs)
        return answer, retrieved_docs
