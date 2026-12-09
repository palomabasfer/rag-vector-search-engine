from pathlib import Path

import numpy as np

from rag_vector_engine.benchmark import (
    _write,
    is_done,
    run_all,
    run_ann,
    run_retrieval,
    run_scaling,
)
from rag_vector_engine.config import load_config
from rag_vector_engine.data import TOPICS, gaussian_mixture, topic_corpus
from rag_vector_engine.evaluation import relevance_by_index

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_configs_load():
    for name in ("benchmark", "smoke"):
        load_config(ROOT / "configs" / f"{name}.yaml")


def test_unknown_config_keys_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("top_kk: 3\n")
    try:
        load_config(path)
    except ValueError as error:
        assert "top_kk" in str(error)
    else:
        raise AssertionError("expected a ValueError")


def test_retrieval_experiment_on_a_toy_corpus():
    config = load_config(ROOT / "configs" / "smoke.yaml")
    texts, topic = topic_corpus()
    queries = list(TOPICS)
    qrels = {f"q{t}": {f"d{i}": 1 for i in np.flatnonzero(topic == t)} for t in range(4)}
    relevance = relevance_by_index(qrels, list(qrels), [f"d{i}" for i in range(len(texts))])
    centres = np.eye(4, 16)
    doc_vectors = centres[topic] + 0.05 * np.random.default_rng(1).standard_normal((len(texts), 16))
    result = run_retrieval(
        config, texts, queries, relevance, doc_vectors, centres, hnsw_ef=(100, 200)
    )
    assert result["summary"]["bm25"]["ndcg"]["mean"] > 0.6
    assert result["summary"]["dense"]["ndcg"]["mean"] > 0.9
    assert "dense_hnsw_ef100" in result["summary"] and "hybrid" in result["summary"]
    assert all(0 <= r["p_adjusted"] <= 1 for r in result["paired"])
    assert len(result["per_query"]["bm25"]["ndcg"]) == 4


def test_ann_and_scaling_experiments_and_resumability(tmp_path):
    config = load_config(ROOT / "configs" / "smoke.yaml")
    data = gaussian_mixture(600, 16, clusters=8, spread=0.8, seed=0)
    result = run_ann(config, {"toy": (data[:500], data[500:])})
    methods = {r["method"] for r in result["records"]}
    assert methods == {"flat", "ivf", "hnsw"}
    assert all(0 <= r["recall"] <= 1 for r in result["records"])
    assert next(r for r in result["records"] if r["method"] == "flat")["recall"] == 1.0

    scaling = run_scaling(config)
    assert [r["n"] for r in scaling["records"]] == [500, 1000]
    assert all(r["distance_computations"] < r["n"] for r in scaling["records"])

    import dataclasses

    config = dataclasses.replace(config, results_dir=str(tmp_path))
    assert not is_done(config, "ann")
    _write(config, "ann", result)
    assert is_done(config, "ann")
    assert not is_done(dataclasses.replace(config, ann_k=5), "ann")


def test_smoke_run_writes_every_result_file_once(tmp_path):
    import dataclasses
    import json

    config = dataclasses.replace(
        load_config(ROOT / "configs" / "smoke.yaml"), results_dir=str(tmp_path)
    )
    run_all(config)
    names = {p.stem for p in tmp_path.glob("*.json")}
    assert names == {"retrieval", "ann", "scaling"}
    stamp = (tmp_path / "ann.json").stat().st_mtime_ns
    run_all(config)  # nothing to do: the fingerprint matches
    assert (tmp_path / "ann.json").stat().st_mtime_ns == stamp
    assert json.loads((tmp_path / "ann.json").read_text())["fingerprint"] == config.fingerprint()
