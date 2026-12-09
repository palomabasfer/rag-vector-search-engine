"""Embed SciFact and 20 Newsgroups with the configured model (about 15 minutes on a laptop CPU)."""

import argparse
import logging

from rag_vector_engine.config import load_config
from rag_vector_engine.embeddings import embed_all, embed_chunks

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    embedded = embed_all(load_config(args.config))
    print("SciFact", embedded.scifact_docs.shape, "20NG", embedded.newsgroups.shape)
    print("chunks", embed_chunks(load_config(args.config)).shape)
