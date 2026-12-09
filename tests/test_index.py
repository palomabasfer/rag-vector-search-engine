import numpy as np
import pytest

from rag_vector_engine.evaluation import ann_recall
from rag_vector_engine.index import FlatIndex, HNSWIndex, IVFIndex, normalise


@pytest.fixture(scope="module")
def built(vectors):
    index = HNSWIndex(M=12, ef_construction=80, seed=0)
    index.add(vectors)
    return index


def brute_force(vectors, queries, k):
    scores = normalise(queries) @ normalise(vectors).T
    return np.argsort(-scores, axis=1)[:, :k]


def test_flat_matches_brute_force(vectors, queries):
    flat = FlatIndex()
    flat.add(vectors)
    result = flat.search(queries, 10)
    np.testing.assert_array_equal(result.ids, brute_force(vectors, queries, 10))
    assert np.all(np.diff(result.similarity, axis=1) <= 1e-6)
    assert np.all(result.distance_computations == len(vectors))


def test_hnsw_structure_obeys_the_rules(built, vectors):
    built.check_invariants()
    sizes = built.layer_sizes()
    assert sizes[0] == len(vectors)
    assert all(a >= b for a, b in zip(sizes, sizes[1:])), "upper layers must be sparser"
    assert built.degree_stats()["max"] <= built.M0


def test_hnsw_recall_grows_with_ef_and_reaches_exact(built, vectors, queries):
    truth = brute_force(vectors, queries, 10)
    recalls = [
        ann_recall(built.search(queries, 10, ef_search=ef).ids, truth).mean()
        for ef in (10, 40, 400)
    ]
    assert recalls[0] <= recalls[1] <= recalls[2] + 1e-9
    assert recalls[1] > 0.85
    assert recalls[2] > 0.98


def test_hnsw_does_less_work_than_a_scan(built, vectors, queries):
    result = built.search(queries, 10, ef_search=20)
    assert 0 < result.distance_computations.mean() < len(vectors) / 3


def test_hnsw_finds_a_stored_vector_first(built, vectors):
    result = built.search(vectors[[5, 400, 900]], 3, ef_search=50)
    np.testing.assert_array_equal(result.ids[:, 0], [5, 400, 900])
    np.testing.assert_allclose(result.similarity[:, 0], 1.0, atol=1e-5)


def test_hnsw_is_deterministic_and_incremental(vectors, queries):
    whole = HNSWIndex(M=8, ef_construction=40, seed=3)
    whole.add(vectors[:300])
    parts = HNSWIndex(M=8, ef_construction=40, seed=3)
    parts.add(vectors[:100])
    parts.add(vectors[100:300])
    a, b = whole.search(queries, 5), parts.search(queries, 5)
    np.testing.assert_array_equal(a.ids, b.ids)
    assert whole.levels == parts.levels


def test_hnsw_save_and_load_round_trip(built, queries, tmp_path):
    built.save(tmp_path / "index.npz")
    loaded = HNSWIndex.load(tmp_path / "index.npz")
    loaded.check_invariants()
    np.testing.assert_array_equal(built.search(queries, 10).ids, loaded.search(queries, 10).ids)


def test_hnsw_trace_starts_in_the_top_layer(built, queries):
    result = built.search(queries[:2], 5, trace=True)
    assert result.traces[0][0][0] == built.max_level
    assert result.traces[0][-1][0] == 0


def test_hnsw_handles_tiny_and_duplicate_inputs():
    index = HNSWIndex(M=4)
    index.add(np.ones((1, 8)))
    assert index.search(np.ones((1, 8)), 3).ids[0].tolist() == [0, -1, -1]
    index.add(np.ones((20, 8)))  # identical vectors must not break the graph
    index.check_invariants()


def test_ivf_scanning_every_list_is_exact(vectors, queries):
    ivf = IVFIndex(n_lists=16, seed=0)
    ivf.add(vectors)
    truth = brute_force(vectors, queries, 10)
    found = ivf.search(queries, 10, n_probe=16).ids
    np.testing.assert_array_equal(found, truth)


def test_ivf_trades_recall_for_work(vectors, queries):
    ivf = IVFIndex(n_lists=32, seed=0)
    ivf.add(vectors)
    truth = brute_force(vectors, queries, 10)
    few, many = ivf.search(queries, 10, n_probe=1), ivf.search(queries, 10, n_probe=8)
    assert few.distance_computations.mean() < many.distance_computations.mean() < len(vectors)
    assert ann_recall(few.ids, truth).mean() <= ann_recall(many.ids, truth).mean()
