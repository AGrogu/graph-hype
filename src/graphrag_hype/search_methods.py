from collections import defaultdict
from collections.abc import Iterator

from graphrag_hype.graph_search import GraphIndex
from graphrag_hype.retrieval import SearchHit, VectorIndex, create_encoder, embed_questions

RRF_OFFSET = 60


def fuse(vector_hits: list[SearchHit], graph_hits: list[SearchHit]) -> list[SearchHit]:
    scores: dict[str, float] = defaultdict(float)
    representatives = {}
    for ranking in (vector_hits, graph_hits):
        for rank, hit in enumerate(ranking, start=1):
            url = hit.chunk.url
            scores[url] += 1 / (RRF_OFFSET + rank)
            if url not in representatives or rank < representatives[url][0]:
                representatives[url] = (rank, hit.chunk)
    return [
        SearchHit(representatives[url][1], score)
        for url, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]


class Retriever:
    def __init__(self, vector: VectorIndex | None, graph: GraphIndex | None, *, hops: int) -> None:
        self.vector = vector
        self.graph = graph
        self.hops = hops

    def rank_many(self, questions: list[str], limit: int | None = None) -> Iterator[list[SearchHit]]:
        embeddings = embed_questions(create_encoder(), questions) if self.vector else ()
        if self.vector is None:
            assert self.graph is not None
            for question in questions:
                yield self.graph.rank(question, hops=self.hops, limit=limit)
            return

        for question, embedding in zip(questions, embeddings, strict=True):
            if self.graph:
                vector_hits = self.vector.rank(embedding)
                graph_hits = self.graph.rank(question, hops=self.hops)
                yield fuse(vector_hits, graph_hits)[:limit]
            else:
                yield self.vector.rank(embedding, limit=limit)
