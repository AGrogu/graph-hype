from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from graphrag_hype.graph_search import GraphError
from graphrag_hype.graph_view import read_graph, write_graph_view

PALETTE = ("#89ddc5", "#aad9a2", "#87c9eb", "#ddb3ed", "#efbe8f", "#9caffe", "#70bcaa", "#d2d997")
MAX_GROUPS = 125


def connected_components(neighbors: list[set[int]]) -> list[list[int]]:
    seen = set()
    components = []
    for node in range(len(neighbors)):
        if node in seen:
            continue
        component = [node]
        seen.add(node)
        for current in component:
            unseen = neighbors[current] - seen
            component.extend(unseen)
            seen.update(unseen)
        components.append(component)
    return sorted(components, key=lambda group: (-len(group), group[0]))


def group_nodes(
    component: list[int], neighbors: list[set[int]], degrees: list[int], rng: np.random.Generator
) -> list[list[int]]:
    labels = list(range(len(neighbors)))
    volumes = degrees.copy()
    total = max(1, sum(degrees[node] for node in component))
    for _ in range(22):
        moved = False
        for node in rng.permutation(component).tolist():
            current = labels[node]
            degree = degrees[node]
            volumes[current] -= degree
            counts = Counter(labels[other] for other in neighbors[node])
            selected = max(
                (current, *counts),
                key=lambda label: counts[label] - volumes[label] * degree / total,
            )
            labels[node] = selected
            volumes[selected] += degree
            moved |= selected != current
        if not moved:
            break

    groups = defaultdict(list)
    for node in component:
        groups[labels[node]].append(node)
    largest = sorted(groups.values(), key=lambda group: (-len(group), min(group)))[:MAX_GROUPS]
    assignment = {node: number for number, group in enumerate(largest) for node in group}
    pending = deque(assignment)
    while pending:
        node = pending.popleft()
        number = assignment[node]
        for other in neighbors[node] - assignment.keys():
            assignment[other] = number
            largest[number].append(other)
            pending.append(other)
    return largest


def spiral(count: int) -> NDArray[np.float64]:
    steps = np.arange(count)
    angles = steps * np.pi * (3 - np.sqrt(5))
    return np.column_stack((np.cos(angles), np.sin(angles))) * np.sqrt(steps[:, None])


def group_centers(groups: list[list[int]], neighbors: list[set[int]]) -> NDArray[np.float64]:
    group_for = {node: index for index, group in enumerate(groups) for node in group}
    count = len(groups)
    radii = np.sqrt([len(group) for group in groups])
    coordinates = spiral(count) * (np.sqrt(len(group_for) / count) * 2.9)
    weights = np.zeros((count, count))
    for node, source in group_for.items():
        for other in neighbors[node]:
            weights[source, group_for[other]] += 1
    np.fill_diagonal(weights, 0)
    weights = np.sqrt(weights)
    normalizer = np.maximum(weights.sum(axis=1), 1)
    separation = 1.17 * (radii[:, None] + radii[None, :]) + 3
    for step in range(125):
        delta = coordinates[:, None, :] - coordinates[None, :, :]
        distance = np.maximum(np.linalg.norm(delta, axis=2), 1e-6)
        repulsion = np.einsum("ij,ijk->ik", np.maximum(separation - distance, 0) / distance, delta)
        attraction = -np.einsum("ij,ijk->ik", weights, delta) / normalizer[:, None]
        coordinates += (0.32 * repulsion + 0.065 * attraction - 0.006 * coordinates) / (1 + step / 150)
    return coordinates


def arrange_nodes(neighbors: list[set[int]]) -> tuple[NDArray[np.float64], list[int]]:
    main, *islands = connected_components(neighbors)
    rng = np.random.default_rng(42)
    degrees = [len(items) for items in neighbors]
    groups = group_nodes(sorted(main), neighbors, degrees, rng)
    centers = group_centers(groups, neighbors)
    coordinates = np.zeros((len(neighbors), 2))
    colors = [len(PALETTE) - 1] * len(neighbors)
    for index, group in enumerate(groups):
        ordered = sorted(group, key=lambda node: (-degrees[node], node))
        angle = rng.uniform(0, 2 * np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        coordinates[ordered] = spiral(len(ordered)) @ rotation + centers[index]
        for node in group:
            colors[node] = index % len(PALETTE)

    ring = np.linalg.norm(coordinates[main], axis=1).max() + 14
    angle = -np.pi
    for island in islands:
        span = 2 * np.sqrt(len(island)) + 1.9
        if angle + span / ring > np.pi:
            ring += 10
            angle = -np.pi
        middle = angle + span / (2 * ring)
        coordinates[island] = spiral(len(island)) * .85 + ring * np.array([np.cos(middle), np.sin(middle)])
        angle += span / ring
    return coordinates, colors


def full_graph_data(graph: dict) -> dict:
    nodes = graph["nodes"]
    if not nodes:
        raise GraphError("В графе нет сущностей для отображения.")
    identifiers = {node["id"]: index for index, node in enumerate(nodes)}
    neighbors = [set() for _ in nodes]
    chunks = graph["chunks"]
    relation_ids: dict[str, int] = {}
    article_ids: dict[str, int] = {}
    articles = []
    edges = []
    for edge in graph["edges"]:
        source = identifiers[edge["source"]]
        target = identifiers[edge["target"]]
        if source != target:
            neighbors[source].add(target)
            neighbors[target].add(source)
        relation = relation_ids.setdefault(edge["relation"], len(relation_ids))
        evidence = edge["chunks"]
        chunk = chunks[evidence[0]]
        url = chunk["url"]
        if url not in article_ids:
            article_ids[url] = len(articles)
            articles.append([chunk["title"], url])
        edges.append([source, target, relation, len(evidence), article_ids[url]])

    coordinates, colors = arrange_nodes(neighbors)
    positions = coordinates.round(2).tolist()
    return {
        "nodes": [
            [node["name"], node["type"], *positions[index], len(neighbors[index]), colors[index]]
            for index, node in enumerate(nodes)
        ],
        "edges": edges,
        "relations": list(relation_ids),
        "articles": articles,
        "palette": PALETTE,
    }


def export_full_graph_view(path: Path, output: Path) -> tuple[int, int]:
    if path.resolve() == output.resolve():
        raise GraphError("Укажите для визуализации путь, отличный от файла графа.")
    graph = read_graph(path)
    try:
        if graph["version"] != 1:
            raise GraphError("Граф устарел. Выполните build-graph повторно.")
        data = full_graph_data(graph)
    except (IndexError, KeyError, TypeError) as error:
        raise GraphError("Не удалось прочитать данные графа. Выполните build-graph повторно.") from error
    write_graph_view(output, "full_graph.html", data)
    return len(data["nodes"]), len(data["edges"])
