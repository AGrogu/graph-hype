import os
from pathlib import Path
from statistics import mean

from graphrag_hype.evaluation import score_query, summarize
from graphrag_hype.experiment import REFUSAL, ExperimentError
from graphrag_hype.knowledge_graph import ENTITY_MODEL
from graphrag_hype.retrieval import EMBEDDING_MODEL, Chunk, chunk_passage, create_encoder
from graphrag_hype.search_methods import Retriever

METHOD_LABELS = {"vector": "Векторный", "graph": "Графовый", "hybrid": "Гибридный"}
METHOD_COLORS = {"vector": "#087f74", "graph": "#6b4bb6", "hybrid": "#c25b18"}


def indexing_usage(chunks: list[Chunk]) -> dict:
    import spacy

    tokenizer = spacy.load(ENTITY_MODEL).tokenizer
    graph_tokens = sum(len(doc) for doc in tokenizer.pipe(chunk.text for chunk in chunks))
    static_model = create_encoder(local_files_only=True).model
    embeddings = static_model.tokenizer.encode_batch_fast(
        [chunk_passage(chunk) for chunk in chunks],
        add_special_tokens=static_model.ADD_SPECIAL_TOKENS,
    )
    return {
        "chunks": len(chunks),
        "gateway_tokens": 0,
        "spacy_model": ENTITY_MODEL,
        "spacy_input_tokens": graph_tokens,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_input_tokens": sum(len(encoding.ids) for encoding in embeddings),
    }


def token_measurements(plan: dict, run: dict) -> list[dict]:
    questions = plan["questions"]
    answers = run["answers"]
    expected = {f"{question_id}/{row['id']}" for question_id in questions for row in plan["variants"]}
    missing = expected.difference(answers)
    if missing:
        raise ExperimentError(f"До полного сравнения осталось сохранить {len(missing)} ответов.")

    measured = []
    for variant in plan["variants"]:
        rows = [answers[f"{question_id}/{variant['id']}"] for question_id in questions]
        if any(row["input_tokens"] is None or row["output_tokens"] is None for row in rows):
            raise ExperimentError("Для сравнения поиска нужны данные о токенах всех конфигураций.")
        input_mean = mean(row["input_tokens"] for row in rows)
        output_mean = mean(row["output_tokens"] for row in rows)
        refusals = [
            row["text"].strip().rstrip(".").casefold() == REFUSAL.rstrip(".").casefold()
            for question, row in zip(questions.values(), rows, strict=True)
            if not question["evidence_urls"]
        ]
        measured.append({
            **variant,
            "questions": len(rows),
            "llm_requests": sum(row["gateway"] for row in rows),
            "null_accuracy": mean(refusals) if refusals else None,
            "mean_input_tokens": input_mean,
            "mean_output_tokens": output_mean,
            "mean_total_tokens": input_mean + output_mean,
        })
    return measured


def compare_search(plan: dict, run: dict, retrievers: dict[str, Retriever]) -> dict:
    questions = plan["questions"]
    texts = [question["text"] for question in questions.values()]
    k = plan["k"]
    measurements = token_measurements(plan, run)
    search_metrics = {}
    for method, retriever in retrievers.items():
        metrics = []
        candidates = retriever.rank_many(texts)
        for (question_id, question), hits in zip(questions.items(), candidates, strict=True):
            ranking = [hit.chunk.url for hit in hits]
            full = plan["cases"][question_id][f"{method}-full"]["source_urls"]
            if ranking[:k] != full:
                raise ExperimentError(f"Ранжирование {method} для {question_id} отличается от сохранённого плана.")
            if question["evidence_urls"]:
                metrics.append(score_query(ranking, frozenset(question["evidence_urls"]), k))
        if not metrics:
            raise ExperimentError("План должен содержать вопросы с эталонными источниками.")
        search_metrics[method] = summarize(metrics)

    return {
        "plan_id": run["plan_id"],
        "model": plan["model"],
        "split": plan["split"],
        "k": k,
        "questions": len(questions),
        "search_questions": sum(bool(q["evidence_urls"]) for q in questions.values()),
        "without_evidence": sum(not q["evidence_urls"] for q in questions.values()),
        "variants": [{**row, "search": search_metrics[row["method"]]} for row in measurements],
    }


def pareto_front(variants: list[dict], metric: str) -> list[dict]:
    front = []
    for point in variants:
        cost, score = point["mean_total_tokens"], point[metric]
        dominated = any(
            candidate["mean_total_tokens"] <= cost
            and candidate[metric] >= score
            and (candidate["mean_total_tokens"] < cost or candidate[metric] > score)
            for candidate in variants
        )
        if not dominated:
            front.append(point)
    return sorted(front, key=lambda point: point["mean_total_tokens"])


def plot_search_pareto(comparison: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    k = comparison["k"]
    variants = []
    for row in comparison["variants"]:
        if row["mean_total_tokens"] is None:
            raise ExperimentError("Для сравнения поиска нужны данные о токенах всех конфигураций.")
        variants.append({**row, **row["search"]})
    figure, panels = plt.subplots(1, 3, figsize=(14, 4.8), facecolor="#f5f7f6")
    figure.suptitle("Качество поиска и расход токенов", fontsize=18, fontweight="bold", color="#16312d")
    figure.text(
        0.5, 0.89,
        f"MultiHopRAG · {comparison['search_questions']} вопросов с источниками · {comparison['questions']} для токенов",
        ha="center", color="#4d6460",
    )
    metrics = (("recall", f"Recall@{k}"), ("reciprocal_rank", "MRR"), ("hit", f"Hit@{k}"))
    for axis, (metric, label) in zip(panels, metrics, strict=True):
        axis.set_facecolor("white")
        for point in variants:
            compact = point["word_budget"] is not None
            mode = f"{point['word_budget']} слов" if compact else "полный контекст"
            axis.scatter(
                point["mean_total_tokens"], point[metric], color=METHOD_COLORS[point["method"]],
                marker="s" if compact else "o", label=f"{METHOD_LABELS[point['method']]} · {mode}",
                s=66, edgecolors="white", linewidths=0.8, zorder=3,
            )
        front = pareto_front(variants, metric)
        axis.plot(
            [row["mean_total_tokens"] for row in front], [row[metric] for row in front],
            color="#38534d", linestyle="--", marker="o", markerfacecolor="none",
            markeredgewidth=1.2, markersize=12, label="Граница Парето", zorder=4,
        )
        axis.set_title(label, fontweight="bold", color="#16312d")
        axis.set_ylim(0, 1.055)
        axis.set_xlabel("Токены на вопрос")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=4, frameon=False, fontsize=9)
    figure.subplots_adjust(top=0.77, bottom=0.27, left=0.075, right=0.97, wspace=0.28)
    try:
        figure.savefig(output, dpi=180, facecolor=figure.get_facecolor())
    finally:
        plt.close(figure)
