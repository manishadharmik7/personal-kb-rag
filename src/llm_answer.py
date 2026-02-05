# src/llm_answer.py
import os
from transformers import pipeline

qa_llm = pipeline(
    task="text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=256,
    device=-1
)


def generate_answer(question: str, retrieved_docs: list):
    if not retrieved_docs:
        return "❌ I could not find relevant information."

    context_blocks = []
    for doc in retrieved_docs:
        meta = doc["metadata"]
        source = os.path.basename(meta.get("source", "unknown"))
        page = meta.get("page", "N/A")
        # Truncate each chunk to save tokens for flan-t5's 512-token context window
        content = doc["document"][:400]
        block = f"[{source}, page {page}]: {content}"
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    prompt = f"""Extract ONLY the specific answer to the question. Be concise. Do NOT copy the entire context. Do NOT include names, emails, phone numbers, or addresses unless asked. Cite sources as [filename, page N]. If unknown, say "I don't know".

Context:
{context}

Question: {question}

Concise answer:"""

    response = qa_llm(prompt)[0]["generated_text"]
    return response.strip()
