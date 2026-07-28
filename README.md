# Enterprise RAG Architecture & Vector Search Engine

![GenAI](https://img.shields.io/badge/GenAI-LLMs%20%26%20RAG-purple.svg)
![Vector DB](https://img.shields.io/badge/Vector%20Search-Cosine%20Similarity-blue.svg)
![Evaluation](https://img.shields.io/badge/Metrics-RAGAS%20Precision-green.svg)
![Build](https://img.shields.io/badge/Build-Passing-brightgreen.svg)

## 📌 Problem Overview
Large Language Models (LLMs) often suffer from hallucinations and lack domain-specific private context. This project delivers an enterprise-grade **Retrieval-Augmented Generation (RAG)** engine featuring **recursive document chunking**, an **in-memory vector database** with cosine similarity search, prompt synthesis, and RAGAS-inspired context relevance evaluation.

---

## 🛠️ Key Technologies
- **GenAI & RAG Architecture**: Document ingestion, context grounding, prompt payload assembly.
- **Semantic Vector Indexing**: TF-IDF & Cosine Similarity vector store for top-K document retrieval.
- **Recursive Chunking Engine**: Word-bounded sliding window text splitting with positional metadata.
- **RAG Evaluation Framework**: Automated context precision and top-retrieval similarity metrics.

---

## 📐 RAG Architecture Diagram

```text
+------------------------+     +-------------------------------+     +---------------------------+
| Raw Document Ingestion | --> | Recursive Text Splitter       | --> | In-Memory Vector Store    |
| (.txt / PDF content)   |     | (Sliding window & metadata)   |     | (Cosine Similarity Index) |
+------------------------+     +-------------------------------+     +---------------------------+
                                                                                   |
                                                                                   v
+------------------------+     +-------------------------------+     +---------------------------+
| Synthesized LLM Prompt | <-- | Prompt Synthesis Orchestrator | <-- | Top-K Vector Retriever    |
| & Context Evaluation   |     | (Grounded Context Assembly)   |     | (Query Semantic Search)   |
+------------------------+     +-------------------------------+     +---------------------------+
```

---

## 🚀 Quickstart Guide

### 1. Clone & Install
```bash
git clone https://github.com/palomabasfer/rag-vector-search-engine.git
cd rag-vector-search-engine
pip install -r requirements.txt
pip install -e .
```

### 2. Run Tests
```bash
pytest
```

---

## 👤 Author
**Paloma Bas Fernández** — Double Degree in Mathematics & Computer Engineering (University of Seville)  
[GitHub Profile](https://github.com/palomabasfer)
