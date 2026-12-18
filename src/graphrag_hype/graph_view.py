import json
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile

from graphrag_hype.graph_search import GraphError
from graphrag_hype.knowledge_graph import entity_id


def read_graph(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GraphError("Не удалось загрузить граф. Сначала выполните build-graph.") from error


def write_graph_view(output: Path, template_name: str, data: dict) -> None:
    template = files("graphrag_hype").joinpath("templates", template_name).read_text(encoding="utf-8")
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(template.replace("__GRAPH_DATA__", serialized), encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def export_graph_view(path: Path, center_name: str, output: Path, limit: int = 18) -> None:
    graph = read_graph(path)
    center_id = entity_id(center_name)
    nodes = {node["id"]: node for node in graph["nodes"]}
    if center_id not in nodes:
        raise GraphError(f"В графе нет сущности «{center_name}».")

    groups: dict[str, list[dict]] = {}
    for edge in graph["edges"]:
        if edge["source"] == center_id:
            neighbor = edge["target"]
        elif edge["target"] == center_id:
            neighbor = edge["source"]
        else:
            continue
        groups.setdefault(neighbor, []).append(edge)

    def evidence_count(edges: list[dict]) -> int:
        return len({index for edge in edges for index in edge["chunks"]})

    neighbors = []
    for identifier, edges in sorted(groups.items(), key=lambda item: (-evidence_count(item[1]), item[0]))[:limit]:
        chunk_numbers = sorted({index for edge in edges for index in edge["chunks"]})
        sources = {}
        for number in chunk_numbers:
            chunk = graph["chunks"][number]
            sources.setdefault(chunk["url"], chunk)
        neighbors.append({
            "name": nodes[identifier]["name"],
            "type": nodes[identifier]["type"],
            "relations": sorted({edge["relation"] for edge in edges}),
            "mentions": len(chunk_numbers),
            "sources": list(sources.values())[:6],
        })

    data = {"center": nodes[center_id]["name"], "neighbors": neighbors}
    write_graph_view(output, "graph.html", data)
