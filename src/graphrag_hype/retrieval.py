import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from fastembed import TextEmbedding
from numpy.typing import NDArray

from graphrag_hype.dataset import Article

EMBEDDING_MODEL = "minishlab/potion-retrieval-32M"
MODEL_CACHE = Path("data/models")
DEFAULT_INDEX = Path("artifacts/vector-index.npz")
CHUNK_WORDS = 180
OVERLAP_WORDS = 35
BATCH_SIZE = 32


class VectorIndexError(RuntimeError):
    pass


@dataclass(frozen=True)
class Chunk:
    url: str
    title: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def build_chunks(articles: list[Article]) -> list[Chunk]:
    chunks = []
    for article in articles:
        words = article.body.split()
        for start in range(0, len(words), CHUNK_WORDS - OVERLAP_WORDS):
            end = start + CHUNK_WORDS
            chunks.append(Chunk(article.url, article.title, " ".join(words[start:end])))
            if end >= len(words):
                break
    return chunks


def corpus_signature(path: Path) -> str:
    with path.open("rb") as file:
        corpus_hash = hashlib.file_digest(file, "sha256").hexdigest()
    return f"{CHUNK_WORDS}:{OVERLAP_WORDS}:{corpus_hash}"


def vector_signature(path: Path) -> str:
    return f"{EMBEDDING_MODEL}:{corpus_signature(path)}"


def create_encoder(*, local_files_only: bool = False) -> TextEmbedding:
    return TextEmbedding(
        model_name=EMBEDDING_MODEL,
        cache_dir=str(MODEL_CACHE),
        local_files_only=local_files_only,
    )


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: NDArray[np.float32]) -> None:
        self.chunks = chunks
        self.vectors = vectors

    def rank(self, query_vector: NDArray[np.float32], limit: int | None = None) -> list[SearchHit]:
        scores = self.vectors @ query_vector
        hits = []
        seen_urls = set()
        for index in np.argsort(-scores, kind="stable"):
            chunk = self.chunks[index]
            if chunk.url in seen_urls:
                continue
            seen_urls.add(chunk.url)
            hits.append(SearchHit(chunk, float(scores[index])))
            if len(hits) == limit:
                break
        return hits

    def save(self, path: Path, signature: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
            temporary = Path(file.name)
        try:
            np.savez(temporary, vectors=self.vectors, signature=signature)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, chunks: list[Chunk], path: Path, signature: str) -> "VectorIndex":
        if not path.is_file():
            raise VectorIndexError("Индекс не найден. Сначала выполните build-index.")
        try:
            with np.load(path, allow_pickle=False) as archive:
                saved_signature = archive["signature"].item()
                vectors = archive["vectors"]
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            raise VectorIndexError("Не удалось прочитать индекс. Выполните build-index повторно.") from error
        if saved_signature != signature or vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise VectorIndexError("Индекс устарел. Выполните build-index повторно.")
        return cls(chunks, vectors)


def chunk_passage(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.text}"


def embed_chunks(encoder: TextEmbedding, chunks: list[Chunk]) -> VectorIndex:
    passages = [chunk_passage(chunk) for chunk in chunks]
    vectors = np.stack(list(encoder.passage_embed(passages, batch_size=BATCH_SIZE)))
    return VectorIndex(chunks, vectors)


def embed_questions(encoder: TextEmbedding, questions: list[str]) -> Iterator[NDArray[np.float32]]:
    return encoder.query_embed(questions, batch_size=BATCH_SIZE)
