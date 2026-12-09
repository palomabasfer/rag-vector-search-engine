import json
import zlib

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from rag_vector_engine.app.server import create_app  # noqa: E402
from rag_vector_engine.config import Config  # noqa: E402
from rag_vector_engine.data import (  # noqa: E402
    TOPICS,
    load_scifact,  # noqa: E402
    topic_corpus,
)
from rag_vector_engine.embeddings import scifact_chunks  # noqa: E402

DIM = 64


class HashEmbedder:
    """Deterministic bag-of-words embedding: enough to exercise the app without a model."""

    name = "hash"

    def encode(self, texts, batch_size=64):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, zlib.crc32(word.encode()) % DIM] += 1
        return out


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    raw = root / "data" / "raw" / "scifact"
    (raw / "qrels").mkdir(parents=True)
    texts, topic = topic_corpus(per_topic=12)
    docs = [
        {"_id": f"d{i}", "title": f"Paper {i}", "text": t + ". " + t} for i, t in enumerate(texts)
    ]
    (raw / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in docs))
    queries = [{"_id": f"q{i}", "text": TOPICS[i]} for i in range(4)]
    (raw / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    lines = ["query-id\tcorpus-id\tscore"]
    lines += [f"q{t}\td{i}\t1" for i, t in enumerate(topic)]
    (raw / "qrels" / "test.tsv").write_text("\n".join(lines))
    embedder = HashEmbedder()
    cache = root / "data" / "embeddings"
    cache.mkdir(parents=True)
    full = [d["title"] + ". " + d["text"] for d in docs]
    np.save(cache / "scifact_docs.npy", embedder.encode(full))
    np.save(cache / "scifact_queries.npy", embedder.encode([q["text"] for q in queries]))
    config = Config(data_dir=str(root / "data"))
    data = load_scifact(root / "data" / "raw")
    chunks = scifact_chunks(config, data)
    np.save(cache / "scifact_chunks.npy", embedder.encode([c.text for c in chunks]))
    (root / "results").mkdir()
    (root / "results" / "summary.json").write_text(json.dumps({"retrieval": {"k": 10}}))
    (root / "test.yaml").write_text("hnsw_ef_construction: 40\n")
    app = create_app(root, root / "test.yaml", embedder=embedder)
    return TestClient(app)


def test_static_pages_are_served_without_caching(client):
    page = client.get("/")
    assert page.status_code == 200 and "VectorLens" in page.text
    assert page.headers["cache-control"] == "no-cache"
    assert client.get("/core.js").status_code == 200


def test_meta_results_and_status(client):
    assert len(client.get("/api/meta").json()["methods"]) == 5
    assert client.get("/api/results").json()["retrieval"]["k"] == 10
    status = client.get("/api/status").json()
    assert status["documents"] == 48 and status["layers"][0] == 48


def test_search_runs_every_method_and_marks_relevant_documents(client):
    example = client.get("/api/examples").json()["items"][1]
    body = {"query": example["text"], "k": 5, "example": example["id"]}
    data = client.post("/api/search", json=body).json()
    assert set(data["runs"]) == {"bm25", "dense", "hnsw", "hybrid", "prf"}
    assert data["relevant_total"] == 12
    for run in data["runs"].values():
        assert len(run["results"]) == 5 and run["milliseconds"] >= 0
        assert any(hit["relevant"] for hit in run["results"])
    # a node can be scored once per layer, so slightly more than 48 is possible
    assert data["runs"]["hnsw"]["distance_computations"] <= 60


def test_free_text_search_has_no_ground_truth(client):
    data = client.post("/api/search", json={"query": "protein folding residue", "k": 3}).json()
    assert data["relevant_total"] is None
    assert all(hit["relevant"] is None for hit in data["runs"]["dense"]["results"])


def test_empty_query_is_a_clear_error(client):
    response = client.post("/api/search", json={"query": "  ", "k": 3})
    assert response.status_code == 400 and "Write a question" in response.json()["detail"]


def test_graph_returns_a_path_with_positions(client):
    data = client.post("/api/graph", json={"query": "galaxy redshift telescope", "ef": 20}).json()
    assert data["steps"] and data["steps"][0][0] == data["max_level"]
    assert str(data["entry"]) in data["points"]
    assert all(str(node) in data["points"] for _, node in data["steps"])
    assert 0 <= data["recall"] <= 1
    assert client.get("/api/background").json()["points"]


def test_ask_cites_passages(client):
    data = client.post("/api/ask", json={"question": "insulin glucose diabetes", "k": 3}).json()
    assert 0 < len(data["passages"]) <= 3
    assert data["extract"] and data["chunks"] >= 48
    assert data["passages"][0]["sentence"] in data["passages"][0]["text"]


def test_document_lookup(client):
    assert client.get("/api/document/3").json()["title"] == "Paper 3"
    assert client.get("/api/document/9999").status_code == 400
