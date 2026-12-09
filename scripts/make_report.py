"""Rebuild tables, figures and the README results block from results/*.json."""

import argparse

from rag_vector_engine.config import load_config
from rag_vector_engine.report import build_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args()
    build_report(load_config(args.config), args.readme)
