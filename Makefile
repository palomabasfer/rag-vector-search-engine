PY ?= python
export PYTHONPATH := src

.PHONY: install data embed benchmark report app test lint smoke clean

install:
	$(PY) -m pip install -e ".[dev,app]"

data:  ## download SciFact (2.8 MB) and 20 Newsgroups (14 MB), checksum-verified
	$(PY) -c "from rag_vector_engine.data import download_scifact; download_scifact('data/raw')"
	$(PY) -m rag_vector_engine.data.newsgroups data/raw

embed:  ## MiniLM embeddings of both corpora and the RAG chunks (needs `pip install -e .[neural]`)
	$(PY) scripts/embed.py

benchmark:  ## the three experiments; finished steps are skipped
	$(PY) scripts/run_benchmark.py

report:  ## tables, figures and the README results block
	$(PY) scripts/make_report.py

app:
	$(PY) -m rag_vector_engine.app

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

smoke:  ## whole pipeline on synthetic data in about a minute
	$(PY) scripts/run_benchmark.py --smoke --force
	$(PY) scripts/make_report.py --config configs/smoke.yaml --readme ""

clean:
	rm -rf results/smoke .pytest_cache .ruff_cache
