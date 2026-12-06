
from rag_pipeline import (
    load_embedding_model,
    split_text_into_chunks,
    create_embeddings,
    create_vector_store,
    search_similar_chunks
)

# Controlled test documents
pages = [
    {
        "text": "Artificial intelligence helps computers perform tasks. Machine learning allows systems to learn from data.",
        "source": "ai.pdf",
        "page": 1,
        "document_id": "doc1"
    },
    {
        "text": "Retrieval augmented generation retrieves relevant information from documents. FAISS performs vector similarity search.",
        "source": "rag.pdf",
        "page": 2,
        "document_id": "doc2"
    },
    {
        "text": "Python is a popular programming language used for software development.",
        "source": "python.pdf",
        "page": 3,
        "document_id": "doc3"
    }
]

print("\n1. Creating chunks...")
chunks = split_text_into_chunks(pages)

print("Total chunks:", len(chunks))

print("\n2. Creating embeddings...")
model, embeddings = create_embeddings(chunks)

print("Embedding shape:", embeddings.shape)

print("\n3. Creating FAISS index...")
index = create_vector_store(embeddings)

for position, chunk in enumerate(chunks):
    chunk["embedding_id"] = position

print("FAISS vectors:", index.ntotal)

print("\n4. Testing semantic retrieval...")

query = "How does RAG find information in documents?"

results = search_similar_chunks(
    query=query,
    embedding_model=model,
    index=index,
    chunks=chunks,
    top_k=3
)

print("\nQUERY:", query)
print("\nRETRIEVED RESULTS:", len(results))

for result in results:
    print("\n-----------------------------")
    print("Document:", result["source"])
    print("Document ID:", result["document_id"])
    print("Page:", result["page"])
    print("Similarity:", round(result["score"], 4))
    print("Retrieval rank:", result["retrieval_rank"])
    print("FAISS ID:", result["faiss_id"])
    print("Text:", result["text"])

print("\nRETRIEVAL TEST COMPLETED")


print("\n5. Testing document-level filtering...")

filtered_results = search_similar_chunks(
    query="How does RAG find information in documents?",
    embedding_model=model,
    index=index,
    chunks=chunks,
    top_k=3,
    document_id_filter=["doc1"]
)

print("Filtered results:", len(filtered_results))

for result in filtered_results:
    print("\nDocument:", result["source"])
    print("Document ID:", result["document_id"])
    print("Page:", result["page"])
    print("Text:", result["text"])

assert all(
    result["document_id"] == "doc1"
    for result in filtered_results
)

print("\nDOCUMENT FILTER TEST PASSED")

print("\n6. Testing source-level filtering...")

source_results = search_similar_chunks(
    query="How does RAG find information in documents?",
    embedding_model=model,
    index=index,
    chunks=chunks,
    top_k=3,
    source_filter=["rag.pdf"]
)

print("Source filtered results:", len(source_results))

for result in source_results:
    print("\nSource:", result["source"])
    print("Document ID:", result["document_id"])
    print("Page:", result["page"])
    print("Similarity:", round(result["score"], 4))
    print("Text:", result["text"])

assert len(source_results) == 1
assert source_results[0]["source"] == "rag.pdf"

print("\nSOURCE FILTER TEST PASSED")
print("\n7. Testing combined filtering...")

combined_results = search_similar_chunks(
    query="How does RAG find information in documents?",
    embedding_model=model,
    index=index,
    chunks=chunks,
    top_k=3,
    source_filter=["rag.pdf"],
    document_id_filter=["doc2"]
)

print("Combined filtered results:", len(combined_results))

for result in combined_results:
    print("Source:", result["source"])
    print("Document ID:", result["document_id"])
    print("Page:", result["page"])

assert len(combined_results) == 1
assert combined_results[0]["source"] == "rag.pdf"
assert combined_results[0]["document_id"] == "doc2"

print("\nCOMBINED FILTER TEST PASSED")