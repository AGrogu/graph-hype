import json
import math
from collections import defaultdict
from pathlib import Path

from graphrag_hype.knowledge_graph import entity_id
from graphrag_hype.retrieval import Chunk, SearchHit

MAX_SEEDS = 8
MAX_NEIGHBORS = 24
MAX_EXPANDED_NODES = 72


class GraphError(RuntimeError):
    pass


class GraphIndex:
    def __init__(self, chunks: list[Chunk], mentions: dict[str, list[int]], edges: list[dict]) -> None:
        self.chunks = chunks
        self.mentions = mentions
        links: dict[str, dict[str, float]] = defaultdict(dict)
        for edge in edges:
            left, right = edge["source"], edge["target"]
            strength = 1.0 if edge["relation"] == "co_occurs_with" else 1.3
            weight = strength * math.log1p(len(edge["chunks"]))
            links[left][right] = max(weight, links[left].get(right, 0.0))
            links[right][left] = max(weight, links[right].get(left, 0.0))

        self.neighbors = {}
        for node, targets in links.items():
            weighted = [
                (target, min(1.0, weight / math.sqrt(1 + len(links[target]))))
                for target, weight in targets.items()
            ]
            self.neighbors[node] = sorted(weighted, key=lambda pair: (-pair[1], pair[0]))[:MAX_NEIGHBORS]

    @classmethod
    def load(cls, path: Path, corpus_signature: str) -> "GraphIndex":
        try:
            graph = json.loads(path.read_text(encoding="utf-8"))
            if graph["version"] != 1 or graph["corpus_signature"] != corpus_signature:
                raise GraphError("Граф устарел. Выполните build-graph повторно.")
            chunks = [Chunk(**chunk) for chunk in graph["chunks"]]
            mentions = {node["id"]: node["chunks"] for node in graph["nodes"]}
            return cls(chunks, mentions, graph["edges"])
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise GraphError("Не удалось загрузить граф. Сначала выполните build-graph.") from error

    def rank(self, query: str, hops: int, limit: int | None = None) -> list[SearchHit]:
        terms = entity_id(query).split()
        phrases = {
            " ".join(terms[start:end])
            for start in range(len(terms))
            for end in range(start + 1, min(len(terms), start + 8) + 1)
        }
        matches = self.mentions.keys() & phrases
        seeds = sorted(matches, key=lambda node: (-len(node.split()), len(self.mentions[node]), node))
        frontier = {seed: 1.0 for seed in seeds[:MAX_SEEDS]}
        relevance = dict(frontier)
        for _ in range(hops):
            candidates: dict[str, float] = {}
            for node, score in frontier.items():
                for neighbor, weight in self.neighbors.get(node, ()):
                    candidate = score * 0.55 * weight
                    if candidate > relevance.get(neighbor, 0.0):
                        candidates[neighbor] = max(candidate, candidates.get(neighbor, 0.0))
            frontier = dict(sorted(candidates.items(), key=lambda item: (-item[1], item[0]))[:MAX_EXPANDED_NODES])
            if not frontier:
                break
            relevance.update(frontier)

        scores: dict[int, float] = defaultdict(float)
        for node, score in relevance.items():
            mentions = self.mentions[node]
            for chunk_number in mentions:
                scores[chunk_number] += score / math.log(2 + len(mentions))

        hits = []
        seen_urls = set()
        for chunk_number, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
            chunk = self.chunks[chunk_number]
            if chunk.url in seen_urls:
                continue
            seen_urls.add(chunk.url)
            hits.append(SearchHit(chunk, score))
            if len(hits) == limit:
                break
        return hits
