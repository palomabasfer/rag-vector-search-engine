from rag_vector_engine.data import TOPICS, topic_corpus
from rag_vector_engine.rag import RAGPipeline
from rag_vector_engine.text import LSAEmbedder


def build():
    texts, topic = topic_corpus(per_topic=20)
    embedder = LSAEmbedder(8).fit(texts)
    pipeline = RAGPipeline(embedder, max_words=10, overlap_words=2, M=6, ef_construction=40)
    pipeline.add_documents(texts, [f"doc {i}" for i in range(len(texts))])
    return pipeline, topic


def test_question_returns_cited_passages_from_the_right_topic():
    pipeline, topic = build()
    answer = pipeline.ask("graph neighbour search index", k=4)
    assert 0 < len(answer.passages) <= 4
    assert all(topic[p.document] == 1 for p in answer.passages)
    assert len({p.document for p in answer.passages}) == len(answer.passages)
    assert "[1]" in answer.extract and answer.notes["mode"] == "extractive"


def test_passages_point_back_into_the_source_text():
    pipeline, _ = build()
    for passage in pipeline.ask(TOPICS[0]).passages:
        assert passage.start < passage.end
        assert passage.best_sentence in passage.text


def test_a_saved_graph_can_be_reattached(tmp_path):
    from rag_vector_engine.index import HNSWIndex

    pipeline, _ = build()
    pipeline.hnsw.save(tmp_path / "g.npz")
    texts, topic = topic_corpus(per_topic=20)
    again = RAGPipeline(pipeline.embedder, max_words=10, overlap_words=2, M=6, ef_construction=40)
    again.add_documents(texts, graph=HNSWIndex.load(tmp_path / "g.npz"))
    first = pipeline.ask("graph neighbour search index", k=3)
    second = again.ask("graph neighbour search index", k=3)
    assert [p.document for p in first.passages] == [p.document for p in second.passages]
