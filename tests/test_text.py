import numpy as np

from rag_vector_engine.retrieval import reciprocal_rank_fusion, rocchio_expand
from rag_vector_engine.text import BM25Index, chunk_document, tokenize


def test_tokenizer_drops_stop_words_and_plurals():
    assert tokenize("The cells of the studies") == ["cell", "study"]


def test_bm25_ranks_the_matching_document_first():
    texts = [
        "insulin regulates glucose in the blood",
        "graph indexes speed up nearest neighbour search",
        "glucose and insulin signalling in diabetes",
    ]
    bm25 = BM25Index()
    bm25.add(texts)
    ids, scores = bm25.search(["nearest neighbour graph", "insulin glucose diabetes"], 3)
    assert ids[0, 0] == 1
    assert ids[1, 0] == 2 and ids[1, 1] == 0
    assert np.all(scores >= 0)


def test_bm25_unknown_terms_score_zero_and_idf_is_not_negative():
    bm25 = BM25Index()
    bm25.add(["alpha beta", "alpha gamma", "alpha delta"])  # "alpha" is in every document
    assert bm25.scores(["zzz"]).sum() == 0
    assert bm25.weights.min() >= 0


def test_bm25_prefers_the_shorter_document_for_equal_term_counts():
    bm25 = BM25Index()
    bm25.add(["needle " + "filler " * 50, "needle filler"])
    ids, _ = bm25.search(["needle"], 2)
    assert ids[0].tolist() == [1, 0]


SAMPLE = " ".join(f"Sentence number {i} talks about topic {i % 3}." for i in range(30))


def test_chunks_respect_the_limit_and_keep_offsets():
    chunks = chunk_document(SAMPLE, document=7, max_words=30, overlap_words=8)
    assert len(chunks) > 3
    for chunk in chunks:
        assert len(chunk.text.split()) <= 30
        assert SAMPLE[chunk.start : chunk.end] == chunk.text
        assert chunk.document == 7
    assert chunks[0].start == 0 and chunks[-1].end == len(SAMPLE)


def test_consecutive_chunks_overlap_and_nothing_is_lost():
    chunks = chunk_document(SAMPLE, max_words=30, overlap_words=8)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:]))
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start, chunk.end))
    sentence_chars = {i for i, c in enumerate(SAMPLE) if not c.isspace()}
    assert sentence_chars <= covered


def test_a_very_long_sentence_is_cut_at_word_boundaries():
    text = "word " * 100 + "end."
    chunks = chunk_document(text, max_words=30, overlap_words=0)
    assert all(len(c.text.split()) <= 30 for c in chunks)
    assert "".join("".join(c.text.split()) for c in chunks) == "".join(text.split())


def test_reciprocal_rank_fusion_rewards_agreement():
    first = np.array([[10, 11, 12, 13]])
    second = np.array([[12, 10, 99, 98]])
    ids, scores = reciprocal_rank_fusion([first, second], 3, rrf_k=60)
    assert ids[0].tolist() == [10, 12, 11]
    assert scores[0, 0] == 1 / 61 + 1 / 62


def test_rocchio_moves_the_query_towards_the_feedback_documents():
    documents = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0]])
    documents /= np.linalg.norm(documents, axis=1, keepdims=True)
    query = np.array([[0.6, 0.8]])
    expanded = rocchio_expand(query, documents, np.array([[0, 1]]), feedback=2, beta=1.0)
    assert expanded[0, 0] > query[0, 0] / np.linalg.norm(query)
