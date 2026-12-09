"""Hierarchical Navigable Small World graphs (Malkov and Yashunin, 2018), written from scratch.

The graph has several layers. Every vector lives in layer 0; each vector is promoted to the layer
above with probability 1/M, so upper layers are sparse "highways". A query descends greedily
through the sparse layers to land near the answer, then runs a best-first search with a beam of
`ef` candidates in the dense bottom layer.

This follows the reference algorithm (and the choices of the widely used hnswlib): neighbours are
chosen with the diversity heuristic of Algorithm 4, new vertices keep M links, and a vertex may
hold up to M links in upper layers and 2M in layer 0.

Written for clarity in NumPy, so it is slower than compiled implementations. Every search
therefore also reports how many vectors it compared the query with, which does not depend on the
speed of the code.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .base import SearchResult, normalise

EMPTY = np.empty(0, dtype=np.int32)


class HNSWIndex:
    name = "hnsw"

    def __init__(
        self,
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: int = 0,
    ) -> None:
        if M < 2:
            raise ValueError("M must be at least 2")
        self.M, self.M0 = M, 2 * M
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._level_scale = 1.0 / math.log(M)

        self.vectors = np.empty((0, 0), dtype=np.float32)  # capacity rows, `count` filled
        self.count = 0
        self.levels: list[int] = []
        self.graph: list[dict[int, np.ndarray]] = []  # graph[layer][node] -> neighbour ids
        self.entry = -1
        self.max_level = -1

        self._stamp = np.zeros(0, dtype=np.int32)  # visited marks, reset by bumping `_epoch`
        self._epoch = 0
        self._work = 0  # distance computations since the counter was last read
        self._trace: list | None = None

    # ------------------------------------------------------------------ basics

    def __len__(self) -> int:
        return self.count

    def memory_bytes(self) -> int:
        links = sum(a.nbytes for layer in self.graph for a in layer.values())
        return int(self.vectors[: self.count].nbytes + links)

    def _distance(self, query: np.ndarray, ids) -> np.ndarray:
        """Cosine distance (1 - similarity) from `query` to the stored vectors `ids`."""
        ids = np.atleast_1d(ids)
        self._work += len(ids)
        return 1.0 - self.vectors[ids] @ query

    def _reserve(self, extra: int, dim: int) -> None:
        needed = self.count + extra
        if self.vectors.shape[0] >= needed:
            return
        capacity = max(needed, 2 * self.vectors.shape[0], 1024)
        grown = np.zeros((capacity, dim), dtype=np.float32)
        if self.count:
            grown[: self.count] = self.vectors[: self.count]
        self.vectors = grown
        stamp = np.zeros(capacity, dtype=np.int32)
        stamp[: len(self._stamp)] = self._stamp
        self._stamp = stamp

    # ------------------------------------------------------------ graph search

    def _search_layer(self, query, entries, ef, layer):
        """Best-first search in one layer (Algorithm 2). Returns [(distance, id)] best first."""
        self._epoch += 1
        epoch, stamp = self._epoch, self._stamp
        candidates: list[tuple[float, int]] = []  # min-heap on distance
        found: list[tuple[float, int]] = []  # max-heap on distance, holds the best `ef`
        for dist, node in entries:
            stamp[node] = epoch
            heapq.heappush(candidates, (dist, node))
            heapq.heappush(found, (-dist, node))
        while len(found) > ef:
            heapq.heappop(found)

        neighbours_of = self.graph[layer]
        while candidates:
            dist, node = heapq.heappop(candidates)
            if len(found) >= ef and dist > -found[0][0]:
                break  # the closest open candidate is worse than everything we keep
            if self._trace is not None:
                self._trace.append((layer, node))
            links = neighbours_of[node]
            if not len(links):
                continue
            fresh = links[stamp[links] != epoch]
            if not len(fresh):
                continue
            stamp[fresh] = epoch
            for d, other in zip(self._distance(query, fresh).tolist(), fresh.tolist()):
                if len(found) < ef or d < -found[0][0]:
                    heapq.heappush(candidates, (d, other))
                    heapq.heappush(found, (-d, other))
                    if len(found) > ef:
                        heapq.heappop(found)
        return sorted((-neg, node) for neg, node in found)

    def _select_neighbours(self, candidates, m):
        """Diversity heuristic (Algorithm 4).

        Walk the candidates from closest to farthest and keep one only if it is closer to the
        query than to every neighbour kept so far. This spreads links in different directions
        instead of piling them into the densest cluster.
        """
        chosen: list[int] = []
        for dist, node in candidates:
            if len(chosen) >= m:
                break
            if chosen:
                to_chosen = 1.0 - self.vectors[chosen] @ self.vectors[node]
                self._work += len(chosen)
                if not np.all(dist < to_chosen):
                    continue
            chosen.append(node)
        return chosen

    # ------------------------------------------------------------ construction

    def add(self, vectors: np.ndarray) -> None:
        vectors = normalise(np.atleast_2d(vectors))
        self._reserve(len(vectors), vectors.shape[1])
        for vector in vectors:
            node = self.count
            self.vectors[node] = vector
            self.count += 1
            self._insert(node)

    def _insert(self, node: int) -> None:
        query = self.vectors[node]
        level = int(-math.log(1.0 - self._rng.random()) * self._level_scale)
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})
        for layer in range(level + 1):
            self.graph[layer][node] = EMPTY

        if self.entry < 0:
            self.entry, self.max_level = node, level
            return

        entries = [(float(self._distance(query, self.entry)[0]), self.entry)]
        for layer in range(self.max_level, level, -1):  # greedy descent through upper layers
            entries = self._search_layer(query, entries, 1, layer)[:1]
        for layer in range(min(self.max_level, level), -1, -1):
            found = self._search_layer(query, entries, self.ef_construction, layer)
            chosen = self._select_neighbours(found, self.M)
            self.graph[layer][node] = np.asarray(chosen, dtype=np.int32)
            limit = self.M0 if layer == 0 else self.M
            for other in chosen:
                self._link(layer, other, node, limit)
            entries = found
        if level > self.max_level:
            self.entry, self.max_level = node, level

    def _link(self, layer: int, node: int, new: int, limit: int) -> None:
        """Add the edge node -> new, pruning with the heuristic if node is over its limit."""
        links = np.append(self.graph[layer][node], np.int32(new))
        if len(links) > limit:
            distances = self._distance(self.vectors[node], links)
            ranked = sorted(zip(distances.tolist(), links.tolist()))
            links = np.asarray(self._select_neighbours(ranked, limit), dtype=np.int32)
        self.graph[layer][node] = links

    # ------------------------------------------------------------------ search

    def search(
        self, queries: np.ndarray, k: int, ef_search: int | None = None, trace: bool = False
    ) -> SearchResult:
        """Approximate k nearest neighbours. A larger `ef_search` trades speed for recall.

        With `trace=True`, `result.traces[i]` lists the (layer, node) pairs the search expanded
        for query i, in order. Used by the app to draw the path through the graph.
        """
        queries = normalise(np.atleast_2d(queries))
        ef = max(ef_search or self.ef_search, k)
        ids = np.full((len(queries), k), -1, dtype=np.int64)
        similarity = np.full((len(queries), k), -np.inf, dtype=np.float32)
        work = np.zeros(len(queries), dtype=np.int64)
        traces: list = []
        for row, query in enumerate(queries):
            self._work = 0
            self._trace = [] if trace else None
            entries = [(float(self._distance(query, self.entry)[0]), self.entry)]
            for layer in range(self.max_level, 0, -1):
                entries = self._search_layer(query, entries, 1, layer)[:1]
            found = self._search_layer(query, entries, ef, 0)[:k]
            ids[row, : len(found)] = [node for _, node in found]
            similarity[row, : len(found)] = [1.0 - dist for dist, _ in found]
            work[row] = self._work
            if trace:
                traces.append(self._trace)
        self._trace = None
        return SearchResult(ids, similarity, work, traces if trace else None)

    # ------------------------------------------------------------ introspection

    def layer_sizes(self) -> list[int]:
        return [len(layer) for layer in self.graph]

    def degree_stats(self) -> dict[str, float]:
        degrees = np.array([len(v) for v in self.graph[0].values()])
        return {"mean": float(degrees.mean()), "max": int(degrees.max()), "min": int(degrees.min())}

    def check_invariants(self) -> None:
        """Raise AssertionError if the structure violates the HNSW rules."""
        assert self.entry >= 0 and self.levels[self.entry] == self.max_level
        for layer, links in enumerate(self.graph):
            limit = self.M0 if layer == 0 else self.M
            for node, neighbours in links.items():
                assert self.levels[node] >= layer, "node present above its own level"
                assert len(neighbours) <= limit, "degree above the limit"
                assert node not in neighbours, "self loop"
                assert len(set(neighbours.tolist())) == len(neighbours), "duplicate edge"
                assert all(self.levels[n] >= layer for n in neighbours), "link leaves the layer"

    # ------------------------------------------------------------ persistence

    def save(self, path) -> None:
        arrays = {
            "vectors": self.vectors[: self.count],
            "levels": np.asarray(self.levels, dtype=np.int32),
            "params": np.asarray([self.M, self.ef_construction, self.ef_search, self.seed]),
            "entry": np.asarray([self.entry, self.max_level]),
        }
        for layer, links in enumerate(self.graph):
            nodes = np.fromiter(links.keys(), dtype=np.int64, count=len(links))
            lengths = np.fromiter((len(links[n]) for n in nodes), dtype=np.int64, count=len(nodes))
            arrays[f"nodes_{layer}"] = nodes
            arrays[f"indptr_{layer}"] = np.concatenate([[0], np.cumsum(lengths)])
            arrays[f"indices_{layer}"] = (
                np.concatenate([links[n] for n in nodes]) if len(nodes) else EMPTY
            )
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> HNSWIndex:
        with np.load(path) as data:
            m, ef_construction, ef_search, seed = (int(v) for v in data["params"])
            index = cls(m, ef_construction, ef_search, seed)
            index.vectors = np.ascontiguousarray(data["vectors"], dtype=np.float32)
            index.count = len(index.vectors)
            index._stamp = np.zeros(index.count, dtype=np.int32)
            index.levels = data["levels"].tolist()
            index.entry, index.max_level = (int(v) for v in data["entry"])
            for layer in range(index.max_level + 1):
                nodes, indptr = data[f"nodes_{layer}"], data[f"indptr_{layer}"]
                indices = data[f"indices_{layer}"].astype(np.int32)
                index.graph.append(
                    {int(n): indices[indptr[i] : indptr[i + 1]] for i, n in enumerate(nodes)}
                )
        # Continue the level sequence deterministically after reloading.
        index._rng = np.random.default_rng([seed, index.count])
        return index
