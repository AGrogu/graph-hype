import re
from collections.abc import Callable
from dataclasses import dataclass

from graphrag_hype.retrieval import SearchHit

WORD = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class ContextBlock:
    number: int
    url: str
    title: str
    excerpt: str

    def render(self) -> str:
        return f"[{self.number}] {self.title}\n{self.excerpt}"


@dataclass(frozen=True)
class PackedContext:
    blocks: tuple[ContextBlock, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(block.render() for block in self.blocks)

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(block.url for block in self.blocks)


def assemble_context(hits: list[SearchHit]) -> PackedContext:
    return PackedContext(tuple(
        ContextBlock(number, hit.chunk.url, hit.chunk.title, hit.chunk.text)
        for number, hit in enumerate(hits, start=1)
    ))


def assemble_compact_context(
    hits: list[SearchHit],
    word_budget: int,
    excerpt_selector: Callable[[SearchHit, int], str],
) -> PackedContext:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        quota = word_budget // (len(hits) - number + 1)
        title = f"[{number}] {hit.chunk.title}"
        body_budget = quota - len(title.split())
        if body_budget <= 0:
            continue
        excerpt = excerpt_selector(hit, body_budget)
        block = ContextBlock(number, hit.chunk.url, hit.chunk.title, excerpt)
        blocks.append(block)
        word_budget -= len(block.render().split())
    return PackedContext(tuple(blocks))
