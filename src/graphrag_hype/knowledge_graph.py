import json
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

from graphrag_hype.retrieval import Chunk

DEFAULT_GRAPH = Path("artifacts/knowledge-graph.json")
ENTITY_MODEL = "en_core_web_sm"
ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "DATE"}
OBJECT_ROLES = {"dobj", "obj", "attr", "oprd"}


@dataclass
class Entity:
    name: str
    category: str
    mentions: set[int] = field(default_factory=set)


def entity_id(name: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", name.casefold()))


def cached_graph_size(path: Path, signature: str) -> tuple[int, int] | None:
    try:
        graph = json.loads(path.read_text(encoding="utf-8"))
        if graph["version"] == 1 and graph["entity_model"] == ENTITY_MODEL and graph["corpus_signature"] == signature:
            return len(graph["nodes"]), len(graph["edges"])
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def extract_graph(chunks: list[Chunk]) -> tuple[dict[str, Entity], dict[tuple[str, str, str], set[int]]]:
    import spacy

    nlp = spacy.load(ENTITY_MODEL)
    entities: dict[str, Entity] = {}
    edges: dict[tuple[str, str, str], set[int]] = {}
    documents = nlp.pipe((chunk.text for chunk in chunks), batch_size=32)
    for chunk_number, document in enumerate(documents):
        names = {}
        for span in document.ents:
            if span.label_ not in ENTITY_TYPES:
                continue
            identifier = entity_id(span.text)
            if not identifier:
                continue
            names[span.start] = identifier
            node = entities.setdefault(identifier, Entity(span.text, span.label_))
            node.mentions.add(chunk_number)

        for sentence in document.sents:
            spans = [(names[span.start], span.root) for span in sentence.ents if span.start in names]
            for left, right in combinations(sorted({identifier for identifier, _ in spans}), 2):
                edges.setdefault((left, "co_occurs_with", right), set()).add(chunk_number)

            for source, subject in spans:
                if subject.dep_ != "nsubj":
                    continue
                predicate = subject.head
                if predicate.pos_ not in {"VERB", "AUX"}:
                    continue
                for target, obj in spans:
                    if source == target:
                        continue
                    if obj.head == predicate and obj.dep_ in OBJECT_ROLES:
                        relation = predicate.lemma_
                    elif obj.dep_ == "pobj" and obj.head.dep_ == "prep" and obj.head.head == predicate:
                        relation = f"{predicate.lemma_} {obj.head.lemma_}"
                    else:
                        continue
                    edges.setdefault((source, relation, target), set()).add(chunk_number)
    return entities, edges


def save_graph(path: Path, chunks: list[Chunk], signature: str) -> tuple[int, int]:
    entities, edges = extract_graph(chunks)
    graph = {
        "version": 1,
        "corpus_signature": signature,
        "entity_model": ENTITY_MODEL,
        "chunks": [{"url": chunk.url, "title": chunk.title, "text": chunk.text} for chunk in chunks],
        "nodes": [
            {"id": identifier, "name": entity.name, "type": entity.category, "chunks": sorted(entity.mentions)}
            for identifier, entity in sorted(entities.items())
        ],
        "edges": [
            {"source": source, "relation": relation, "target": target, "chunks": sorted(evidence)}
            for (source, relation, target), evidence in sorted(edges.items())
        ],
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(graph, file, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(entities), len(edges)
