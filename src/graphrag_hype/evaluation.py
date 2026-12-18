from collections import defaultdict
from dataclasses import dataclass
from math import nextafter
from random import Random
from statistics import mean

from graphrag_hype.dataset import DatasetError, Question
from graphrag_hype.search_methods import Retriever

SPLIT_SEED = 42
DEV_FRACTION = 0.2
Confidence = tuple[bool, float | None]


@dataclass(frozen=True)
class QueryMetrics:
    recall: float
    hit: float
    reciprocal_rank: float


def get_split(questions: list[Question], split: str) -> list[Question]:
    groups = defaultdict(list)
    for question in questions:
        groups[question.question_type].append(question)

    shuffled = Random(SPLIT_SEED)
    selected = []
    for _, group in sorted(groups.items()):
        shuffled.shuffle(group)
        boundary = int(len(group) * DEV_FRACTION)
        selected.extend(group[:boundary] if split == "dev" else group[boundary:])
    return selected


def score_query(ranked_urls: list[str], relevant: frozenset[str], k: int) -> QueryMetrics:
    matches = len(relevant.intersection(ranked_urls[:k]))
    rank = next((i for i, url in enumerate(ranked_urls, start=1) if url in relevant), None)
    return QueryMetrics(matches / len(relevant), float(matches > 0), 1 / rank if rank else 0.0)


def summarize(results: list[QueryMetrics]) -> dict[str, int | float]:
    return {
        "questions": len(results),
        "recall": mean(result.recall for result in results),
        "hit": mean(result.hit for result in results),
        "reciprocal_rank": mean(result.reciprocal_rank for result in results),
    }


def refusal_metrics(observations: list[Confidence], threshold: float | None) -> dict:
    correct_refusals = false_refusals = answerable = unanswerable = 0
    for is_unanswerable, score in observations:
        refused = score is None or (threshold is not None and score < threshold)
        if is_unanswerable:
            unanswerable += 1
            correct_refusals += refused
        else:
            answerable += 1
            false_refusals += refused

    null_recall = correct_refusals / unanswerable if unanswerable else None
    answerable_recall = 1 - false_refusals / answerable if answerable else None
    return {
        "threshold": threshold,
        "null_recall": null_recall,
        "answerable_recall": answerable_recall,
        "balanced_accuracy": mean([null_recall, answerable_recall]) if answerable and unanswerable else None,
    }


def calibrate_refusal(observations: list[Confidence]) -> float | None:
    scores = sorted({score for _, score in observations if score is not None})
    classes = {is_unanswerable for is_unanswerable, _ in observations}
    if not scores or len(classes) != 2:
        return None

    thresholds = [*scores, nextafter(scores[-1], float("inf"))]
    return max(thresholds, key=lambda threshold: refusal_metrics(observations, threshold)["balanced_accuracy"])


def evaluate(
    retriever: Retriever,
    questions: list[Question],
    *,
    k: int,
    split: str,
    method: str,
) -> dict:
    dev = get_split(questions, "dev")
    selected = get_split(questions, split)
    if not any(question.evidence_urls for question in selected):
        raise DatasetError("В выбранной выборке нет вопросов с эталонными источниками.")
    combined = dev + selected if split == "test" else dev
    rankings = retriever.rank_many([question.text for question in combined])
    groups = defaultdict(list)
    scores = []
    calibration: list[Confidence] = []
    observations: list[Confidence] = []
    for number, (question, hits) in enumerate(zip(combined, rankings, strict=True)):
        confidence = (not question.evidence_urls, hits[0].score if hits else None)
        if number < len(dev):
            calibration.append(confidence)
            if split == "test":
                continue
        observations.append(confidence)
        if not question.evidence_urls:
            continue
        ranked_urls = [hit.chunk.url for hit in hits]
        result = score_query(ranked_urls, question.evidence_urls, k)
        scores.append(result)
        groups[question.question_type].append(result)
    return {
        "method": method,
        "split": split,
        "split_seed": SPLIT_SEED,
        "k": k,
        "overall": summarize(scores),
        "by_type": {kind: summarize(rows) for kind, rows in sorted(groups.items())},
        "without_evidence": len(selected) - len(scores),
        "refusal": refusal_metrics(observations, calibrate_refusal(calibration)),
    }
