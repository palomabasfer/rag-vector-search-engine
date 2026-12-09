from .newsgroups import load_newsgroups
from .scifact import Corpus, SciFact, download_scifact, load_scifact
from .synthetic import TOPICS, gaussian_mixture, topic_corpus

__all__ = [
    "TOPICS",
    "Corpus",
    "SciFact",
    "download_scifact",
    "gaussian_mixture",
    "load_newsgroups",
    "load_scifact",
    "topic_corpus",
]
