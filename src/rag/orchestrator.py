from typing import List, Dict, Any
from src.chunking.splitter import RecursiveTextSplitter, DocumentChunk
from src.vector_store.store import VectorStore


class RAGPipeline:
    """End-to-End Retrieval-Augmented Generation Orchestrator."""

    def __init__(self, chunk_size: int = 200, chunk_overlap: int = 40):
        self.splitter = RecursiveTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.vector_store = VectorStore()

    def ingest_document(self, text: str, source_name: str = "doc_01.txt"):
        chunks = self.splitter.split_text(text, source_doc=source_name)
        self.vector_store.add_chunks(chunks)

    def query(self, user_query: str, top_k: int = 2) -> Dict[str, Any]:
        results = self.vector_store.similarity_search(user_query, top_k=top_k)

        context_texts = [chunk.text for chunk, score in results]
        joined_context = "\n---\n".join(context_texts)

        prompt_payload = f"""System: You are an enterprise AI assistant. Answer the user prompt strictly using the retrieved context below.

Retrieved Context:
{joined_context}

User Question: {user_query}
Answer:"""

        return {
            "query": user_query,
            "prompt_payload": prompt_payload,
            "retrieved_chunks": [
                {"text": chunk.text, "score": score, "source": chunk.source_doc}
                for chunk, score in results
            ],
            "synthesized_response": f"Based on retrieved sources [{results[0][0].source_doc}]: {results[0][0].text[:120]}..." if results else "No context found."
        }
