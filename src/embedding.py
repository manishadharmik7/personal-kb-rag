# #embedding.py

# from langchain_huggingface import HuggingFaceEmbeddings
# from text_splitter import chunks

# # Initialize HuggingFace Embeddings
# embedding = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",encode_kwargs={"normalize_embeddings": True})

# # Query embedding
# query_vector = embedding.embed_query("What skills does Manisha have?")

# # Document embeddings
# texts = [doc.page_content for doc in chunks]
# doc_vectors = embedding.embed_documents(texts)

# print("Query vector length:", len(query_vector))
# print("Total document embeddings:", len(doc_vectors))
