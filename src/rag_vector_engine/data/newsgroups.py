"""20 Newsgroups: about 18,800 posts, used as a larger real corpus for approximate-NN tests."""

from __future__ import annotations

import json
from pathlib import Path


def load_newsgroups(root: str | Path, min_words: int = 20) -> tuple[list[str], list[int]]:
    """Texts and topic labels, with headers, footers and quoted replies removed.

    scikit-learn downloads the archive once (14 MB) and checks its checksum. The cleaned posts
    are then kept in a JSON-lines file, so later runs do not need scikit-learn at all.
    """
    cache = Path(root) / "newsgroups.jsonl"
    if cache.exists():
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
        return [r["text"] for r in rows], [r["label"] for r in rows]

    from sklearn.datasets import fetch_20newsgroups

    bunch = fetch_20newsgroups(
        data_home=str(Path(root) / "sklearn"),
        subset="all",
        remove=("headers", "footers", "quotes"),
        random_state=0,
        shuffle=True,
    )
    pairs = [
        (t.strip(), int(y)) for t, y in zip(bunch.data, bunch.target) if len(t.split()) >= min_words
    ]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as handle:
        for text, label in pairs:
            handle.write(json.dumps({"text": text, "label": label}) + "\n")
    return [t for t, _ in pairs], [y for _, y in pairs]


if __name__ == "__main__":  # python -m rag_vector_engine.data.newsgroups data/raw
    import sys

    texts, _ = load_newsgroups(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    print(f"{len(texts)} posts")
