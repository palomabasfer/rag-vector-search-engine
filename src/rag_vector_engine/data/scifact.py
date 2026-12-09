"""SciFact (BEIR version): 5,183 scientific abstracts with claims as queries and relevance labels.

Source: https://github.com/beir-cellar/beir (CC BY-NC 2.0 data from the SciFact authors).
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


@dataclass
class Corpus:
    ids: list[str]
    titles: list[str]
    texts: list[str]

    def __len__(self) -> int:
        return len(self.ids)

    def document(self, index: int) -> str:
        """Title and abstract as one string, the unit that is indexed."""
        title = self.titles[index]
        return f"{title}. {self.texts[index]}" if title else self.texts[index]


@dataclass
class SciFact:
    corpus: Corpus
    query_ids: list[str]
    queries: list[str]
    # qrels[query_id] -> {doc_id: relevance grade}
    qrels: dict[str, dict[str, int]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_scifact(root: str | Path) -> Path:
    """Download and unpack SciFact (2.8 MB), verifying the archive checksum."""
    root = Path(root)
    target = root / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "scifact.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.replace(archive)
    if _sha256(archive) != SHA256:
        raise RuntimeError(f"Checksum mismatch for {archive}; delete it and download again.")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(root)
    return target


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_scifact(root: str | Path, split: str = "test") -> SciFact:
    """Corpus plus the queries that have relevance judgements in `split`."""
    base = download_scifact(root)
    rows = _read_jsonl(base / "corpus.jsonl")
    corpus = Corpus(
        ids=[r["_id"] for r in rows],
        titles=[r.get("title", "") for r in rows],
        texts=[r.get("text", "") for r in rows],
    )
    qrels: dict[str, dict[str, int]] = {}
    with open(base / "qrels" / f"{split}.tsv", encoding="utf-8") as handle:
        next(handle)  # header
        for line in handle:
            query_id, doc_id, grade = line.rstrip("\n").split("\t")
            qrels.setdefault(query_id, {})[doc_id] = int(grade)
    text = {r["_id"]: r["text"] for r in _read_jsonl(base / "queries.jsonl")}
    query_ids = [q for q in qrels if q in text]
    return SciFact(corpus, query_ids, [text[q] for q in query_ids], qrels)
