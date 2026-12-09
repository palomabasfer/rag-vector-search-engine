import numpy as np
import pytest

from rag_vector_engine.evaluation import (
    average_precision,
    benjamini_hochberg,
    bootstrap_mean,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
    relevance_by_index,
)

RANKED = np.array([[3, 1, 2], [5, 6, 7], [0, 1, 2]])
RELEVANCE = [{1: 1, 9: 1}, {7: 2}, {}]


def test_metrics_match_hand_computed_values():
    ideal = 1 + 1 / np.log2(3)
    np.testing.assert_allclose(ndcg_at_k(RANKED, RELEVANCE, 3), [1 / np.log2(3) / ideal, 0.5, 0])
    np.testing.assert_allclose(recall_at_k(RANKED, RELEVANCE, 3), [0.5, 1, 0])
    np.testing.assert_allclose(mrr_at_k(RANKED, RELEVANCE, 3), [0.5, 1 / 3, 0])
    np.testing.assert_allclose(precision_at_k(RANKED, RELEVANCE, 3), [1 / 3, 1 / 3, 0])
    np.testing.assert_allclose(average_precision(RANKED, RELEVANCE, 3), [0.25, 1 / 3, 0])


def test_a_perfect_ranking_scores_one():
    ranked, relevance = np.array([[4, 8, 1]]), [{4: 2, 8: 1}]
    assert ndcg_at_k(ranked, relevance, 3)[0] == pytest.approx(1.0)
    assert mrr_at_k(ranked, relevance, 3)[0] == 1.0


def test_results_beyond_k_do_not_count():
    assert mrr_at_k(np.array([[0, 1, 2, 3]]), [{3: 1}], k=3)[0] == 0


def test_qrels_are_mapped_to_document_positions():
    qrels = {"q1": {"d2": 1, "d9": 1, "d1": 0}}
    assert relevance_by_index(qrels, ["q1"], ["d1", "d2", "d3"]) == [{1: 1}]


def test_bootstrap_interval_contains_the_mean_and_shrinks_with_data():
    rng = np.random.default_rng(0)
    small, large = rng.random(30), rng.random(3000)
    mean, low, high = bootstrap_mean(small)
    assert low <= mean <= high
    _, low2, high2 = bootstrap_mean(large)
    assert high2 - low2 < high - low


def test_paired_bootstrap_detects_a_real_difference_only():
    rng = np.random.default_rng(0)
    base = rng.random(200)
    assert paired_bootstrap(base + 0.2, base)[3] < 0.01
    assert paired_bootstrap(base + rng.normal(0, 0.01, 200), base)[3] > 0.05


def test_benjamini_hochberg_is_monotone_and_bounded():
    adjusted = benjamini_hochberg([0.001, 0.04, 0.03, 0.5])
    assert adjusted[0] == pytest.approx(0.004)
    assert all(0 <= p <= 1 for p in adjusted)
    assert adjusted[2] <= adjusted[1] + 1e-12
