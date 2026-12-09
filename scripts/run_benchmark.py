"""Run the experiments. Use --smoke for a quick synthetic check; finished steps are skipped."""

import argparse
import logging

from rag_vector_engine.benchmark import run_all
from rag_vector_engine.config import load_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", choices=["retrieval", "ann", "scaling"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config("configs/smoke.yaml" if args.smoke else args.config)
    embedded = None
    if not args.smoke:
        from rag_vector_engine.embeddings import load_cached

        embedded = load_cached(config)
    run_all(config, embedded, args.only, args.force)
