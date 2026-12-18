# GraphRAG · Команда «Хайп»

Практическая работа на [MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG). Сравнение векторного, графового и гибридного поиска по Recall@5, MRR, Hit@5 и расходу токенов.

[Отчёт для сдачи (PDF)](GraphRAG-Hype-report.pdf) · [Интерактивный граф](artifacts/graph.html) · [График Парето](artifacts/pareto-search-window.png)

## Запуск

Команды выполняются в терминале из корня проекта.

```bash
uv sync --no-editable
uv run --no-sync graphrag-hype fetch-data
uv run --no-sync graphrag-hype data-info
uv run --no-sync graphrag-hype build-index
uv run --no-sync graphrag-hype build-graph
uv run --no-sync graphrag-hype visualize-graph Microsoft
```

Корпус из 609 статей и вопросы загружаются в `data/raw/`. Построенные индексы сохраняются в `artifacts/` и используются повторно. В `knowledge-graph.json` узлы и связи ссылаются на подтверждающие фрагменты с URL статей. При индексации расход учебного шлюза составил 0 токенов. Локальные счётчики токенизаторов сведены в `artifacts/search-cost-window.json`.

Для генерации ответов заполните `LLM_API_KEY` в локальном `.env`. Шаблон находится в `.env.example`. Проверить ключ можно командой `uv run --no-sync graphrag-hype check-llm`.

## Весь граф в браузере

После клонирования установите зависимости командой `uv sync --no-editable`. Затем из корня проекта запустите:

```bash
uv run --no-sync graphrag-hype visualize-full-graph
```

При первом запуске команда скачает MultiHopRAG и построит граф знаний, если их ещё нет. Она сохранит интерактивную страницу в `artifacts/full-graph.html` и откроет её в браузере по умолчанию. В строке поиска можно найти сущность, выделить её связи и перейти к соседу. Ключ учебного шлюза для этой команды не нужен.

Чтобы только сохранить страницу, добавьте `--no-open`. Параметр `--output` меняет путь HTML-файла.

## Порядок защиты

1. Откройте [визуализацию графа](artifacts/graph.html) и выберите соседнюю сущность. Покажите связи, фрагменты-источники и [счётчики индексации](artifacts/search-cost-window.json).
2. Выполните два запроса ниже. Первый проверяет сравнение двух статей, второй проверяет отказ на вопросе без ответа. Команды выводят найденные источники, ответ и фактические токены. Сохранённые ответы есть в [журнале демонстрации](artifacts/defense-demo.json).
3. Покажите [сравнение на полном контрольном сплите](GraphRAG-Hype-report.pdf) и [график Парето](artifacts/pareto-search-window.png) по общей подвыборке. Объясните экономию при сокращении контекста и результат гибридного поиска.

```bash
uv run --no-sync graphrag-hype search --method graph --context-words 350 --answer "Did the 'Sport Grill' article attribute the winning penalty to Tessa Wullaert, while 'The Guardian' article credit Harry Kane with scoring his eighth league goal from a penalty?"

uv run --no-sync graphrag-hype search --method graph --context-words 350 --answer "Considering the environmental concerns highlighted by The Guardian and the economic impacts discussed by The Wall Street Journal, which single letter represents both the primary Great Lake at risk due to invasive carp species and the Great Lake bordering the state that could face significant financial consequences from disrupted fisheries?"
```

## Воспроизведение результатов

```bash
for method in vector graph hybrid; do
  uv run --no-sync graphrag-hype evaluate --method "$method" --split test -k 5
done

uv run --no-sync graphrag-hype prepare-generation
uv run --no-sync graphrag-hype run-generation
uv run --no-sync graphrag-hype compare-search-cost
```

На полном контрольном сплите оценены 1 805 вопросов с эталонными источниками и 241 вопрос без ответа. Из этого же сплита взяты по пять вопросов каждого типа для измерения токенов. На них сравниваются полный контекст и окно до 350 слов из найденных статей. Файлы `generation-window-plan.json` и `generation-window-answers.json` сохраняют условия и все 120 измерений. `run-generation` продолжает прерванный прогон со следующего случая. `compare-search-cost` пересчитывает график по сохранённым ответам локально.
