import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

from graphrag_hype.transport import tls_context

DATASET_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG"
DATASET_REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
DATASET_DIR = Path("data/raw")
CORPUS_FILE = "corpus.json"
QUESTIONS_FILE = "MultiHopRAG.json"


class DatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Article:
    url: str
    title: str
    body: str


@dataclass(frozen=True)
class Question:
    text: str
    question_type: str
    answer: str
    evidence_urls: frozenset[str]


def read_records(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as file:
            records = json.load(file)
    except (OSError, ValueError) as error:
        raise DatasetError(f"Не удалось прочитать {path}.") from error
    if not isinstance(records, list) or not records or not all(isinstance(row, dict) for row in records):
        raise DatasetError(f"Ожидался непустой массив JSON-объектов в {path}.")
    return records


def read_string(row: dict, key: str, location: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{location}: поле {key} должно содержать текст.")
    return value.strip()


def load_articles(path: Path) -> list[Article]:
    articles = []
    for number, row in enumerate(read_records(path), start=1):
        location = f"{path}, статья {number}"
        articles.append(
            Article(
                url=read_string(row, "url", location),
                title=read_string(row, "title", location),
                body=read_string(row, "body", location),
            )
        )
    return articles


def load_questions(path: Path) -> list[Question]:
    questions = []
    for number, row in enumerate(read_records(path), start=1):
        location = f"{path}, вопрос {number}"
        evidence = row.get("evidence_list")
        if not isinstance(evidence, list) or not all(isinstance(item, dict) for item in evidence):
            raise DatasetError(f"{location}: поле evidence_list должно содержать массив объектов.")

        questions.append(
            Question(
                text=read_string(row, "query", location),
                question_type=read_string(row, "question_type", location),
                answer=read_string(row, "answer", location),
                evidence_urls=frozenset(read_string(item, "url", location) for item in evidence),
            )
        )
    return questions


def fetch_dataset(directory: Path = DATASET_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename, loader in ((CORPUS_FILE, load_articles), (QUESTIONS_FILE, load_questions)):
        destination = directory / filename
        if destination.exists():
            loader(destination)
            continue

        url = f"{DATASET_URL}/resolve/{DATASET_REVISION}/{filename}"
        with NamedTemporaryFile(dir=directory, suffix=".json", delete=False) as temporary:
            temporary_path = Path(temporary.name)

        try:
            with urlopen(url, timeout=30, context=tls_context()) as response, temporary_path.open("wb") as file:
                shutil.copyfileobj(response, file)
            loader(temporary_path)
            temporary_path.replace(destination)
        except (URLError, OSError) as error:
            raise DatasetError(f"Не удалось скачать {filename} с Hugging Face.") from error
        finally:
            temporary_path.unlink(missing_ok=True)


def describe_dataset(directory: Path = DATASET_DIR) -> list[str]:
    articles = load_articles(directory / CORPUS_FILE)
    questions = load_questions(directory / QUESTIONS_FILE)
    article_urls = {article.url for article in articles}
    evidence_urls = set().union(*(question.evidence_urls for question in questions))
    question_counts = Counter(question.question_type for question in questions)
    return [
        f"Статьи: {len(articles)}",
        f"Вопросы: {len(questions)}",
        *(f"  {kind}: {count}" for kind, count in sorted(question_counts.items())),
        f"Эталонные URL вне корпуса: {len(evidence_urls - article_urls)}",
    ]
