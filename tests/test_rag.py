import pytest
from src.chunking.splitter import RecursiveTextSplitter
from src.vector_store.store import VectorStore
from src.rag.orchestrator import RAGPipeline
from src.evaluation.rag_eval import RAGEvaluator


def test_text_splitter():
    splitter = RecursiveTextSplitter(chunk_size=100, chunk_overlap=20)
    sample_text = "Python is an interpreted high-level general-purpose programming language. Python design philosophy emphasizes code readability with its notable use of significant indentation. Its language constructs and object-oriented approach aim to help programmers write clear logical code for small and large scale projects."
    chunks = splitter.split_text(sample_text, source_doc="python_info.txt")
    assert len(chunks) > 0
    assert chunks[0].source_doc == "python_info.txt"


def test_vector_store_search():
    splitter = RecursiveTextSplitter(chunk_size=100, chunk_overlap=20)
    doc1 = "PyTorch is an open source machine learning library based on the Torch library used for computer vision and natural language processing."
    doc2 = "PostgreSQL is a powerful open source object-relational database system with over 30 years of active development."

    chunks = splitter.split_text(doc1, "torch.txt") + splitter.split_text(doc2, "postgres.txt")

    vstore = VectorStore()
    vstore.add_chunks(chunks)

    results = vstore.similarity_search("neural networks PyTorch machine learning", top_k=1)
    assert len(results) == 1
    assert results[0][0].source_doc == "torch.txt"


def test_rag_pipeline_and_evaluator():
    pipeline = RAGPipeline(chunk_size=150, chunk_overlap=30)
    pipeline.ingest_document(
        "Generative AI models and RAG architectures combine document retrieval with large language models to provide grounded answers.",
        source_name="rag_overview.txt"
    )

    output = pipeline.query("How do RAG architectures provide answers?")
    assert "prompt_payload" in output
    assert len(output["retrieved_chunks"]) > 0

    evaluator = RAGEvaluator()
    eval_metrics = evaluator.evaluate_rag_run(output)
    assert eval_metrics["context_precision"] >= 0.0
    assert eval_metrics["num_retrieved_chunks"] > 0
