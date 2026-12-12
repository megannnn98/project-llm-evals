# DeepEval, урок 4. Тестирование RAG

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/04-rag.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/04-rag.ipynb) · [К модулю](index.md)

## Две половины RAG — две группы метрик

RAG-система состоит из двух частей: **поиск** (retriever) находит фрагменты документов, **генерация** (LLM) составляет по ним ответ. Плохой ответ может родиться в любой из них, и чинить их нужно по-разному. Если нужного факта не было среди найденных фрагментов, промпт тут не поможет: проблема в поиске. Если факт был найден, но модель его исказила, бесполезно менять индекс.

Поэтому метрики RAG в DeepEval делятся на две группы.

**Метрики поиска** оценивают `retrieval_context` — то, что нашёл retriever:

- `ContextualRecallMetric` — всё ли нужное для эталонного ответа нашлось. Требует `expected_output`.
- `ContextualPrecisionMetric` — стоят ли полезные фрагменты выше бесполезных. Тоже требует `expected_output`.
- `ContextualRelevancyMetric` — какая доля найденного вообще относится к вопросу.

**Метрики генерации** оценивают ответ:

- `FaithfulnessMetric` — не противоречит ли ответ найденным фрагментам. Главная метрика против галлюцинаций.
- `AnswerRelevancyMetric` — отвечает ли ответ на вопрос (знакома по уроку 1).

```python
# Подготовка: ставим пакеты, если их нет, и скачиваем общий модуль курса.
import importlib.metadata, os, pathlib, subprocess, sys, urllib.request, urllib.error
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

def installed_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

if installed_version("deepeval") != "4.3.7" or any(
    installed_version(pkg) is None for pkg in ("groq", "python-dotenv")
):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "deepeval==4.3.7", "groq", "python-dotenv"], check=True)

RAW = "https://raw.githubusercontent.com/megannnn98/project-llm-evals"
if not pathlib.Path("evals_ru.py").exists():
    # main после merge; временная ветка для проверки PR до merge.
    ref = os.getenv("COURSE_REF", "main")
    try:
        urllib.request.urlretrieve(f"{RAW}/{ref}/deepeval-course/evals_ru.py", "evals_ru.py")
    except urllib.error.HTTPError as exc:
        if exc.code != 404 or ref != "main":
            raise
        urllib.request.urlretrieve(f"{RAW}/deepeval-course/deepeval-course/evals_ru.py", "evals_ru.py")

from evals_ru import judge, app_llm, show
```

## Игрушечная база знаний и поиск

Возьмём вымышленную инструкцию к умному термостату и самый простой поиск — по совпадению слов. Он намеренно слабый: на нём хорошо видно, как метрики поиска ловят его промахи.

```python
import re

DOCS = [
    "Термостат «Теплик» поддерживает температуру от 5 до 30 градусов.",
    "Чтобы сбросить настройки «Теплика», удерживайте кнопку питания 10 секунд.",
    "«Теплик» подключается к Wi-Fi только в диапазоне 2,4 ГГц, сеть 5 ГГц не поддерживается.",
    "Батареек CR2032 в «Теплике» хватает примерно на год работы.",
    "Гарантия на «Теплик» — два года с даты покупки.",
    "Режим «Отпуск» держит в доме 12 градусов, пока вы в отъезде.",
    "Обновления прошивки «Теплик» скачивает автоматически по ночам.",
]

def words(text: str) -> set[str]:
    # Грубая нормализация: нижний регистр и первые 5 букв слова вместо настоящей лемматизации.
    return {w[:5] for w in re.findall(r"\w+", text.lower()) if len(w) > 2}

def retrieve(question: str, k: int = 2) -> list[str]:
    """Возвращает k документов с наибольшим числом общих «слов» с вопросом."""
    q = words(question)
    ranked = sorted(DOCS, key=lambda d: len(q & words(d)), reverse=True)
    return ranked[:k]

retrieve("Как сбросить настройки термостата?")
```

## Генерация ответа по найденному

```python
def rag_answer(question: str, context: list[str]) -> str:
    system = (
        "Ты помощник по термостату «Теплик». Отвечай только по фрагментам документации ниже. "
        "Если ответа во фрагментах нет, скажи, что не знаешь.\n\n" + "\n".join(f"- {c}" for c in context)
    )
    return app_llm(question, system=system, temperature=0)
```

## Тест-кейсы

Эталонные ответы (`expected_output`) нужны метрикам полноты и точности поиска: только сравнив с эталоном, судья понимает, какие факты вообще требовались.

```python
from deepeval.test_case import LLMTestCase

DATA = [
    ("Как сбросить настройки термостата?", "Удерживать кнопку питания 10 секунд."),
    ("Будет ли термостат работать с роутером на 5 ГГц?", "Нет, поддерживается только Wi-Fi 2,4 ГГц."),
    ("Какая температура будет дома, пока я в отпуске?", "12 градусов в режиме «Отпуск»."),
    ("Сколько проработают батарейки?", "Около года."),
]

def make_case(question: str, reference: str, k: int = 2) -> LLMTestCase:
    context = retrieve(question, k)
    return LLMTestCase(
        input=question,
        actual_output=rag_answer(question, context),
        expected_output=reference,
        retrieval_context=context,
    )

cases = [make_case(q, ref) for q, ref in DATA]
for c in cases:
    print(c.input, "→", c.retrieval_context)
```

Посмотрите на найденные фрагменты. Вопрос про роутер — слабое место нашего поиска. Документ про Wi-Fi набирает одно совпадение («ггц»), как и документ о температуре («термо») и документ о батарейках («работ»). При равных баллах стабильная сортировка сохраняет порядок списка: Wi-Fi попадает в выдачу вторым. При `k=1` его бы не нашли вовсе. Метрики поиска должны это заметить.

## Считаем метрики

```python
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig
from deepeval.metrics import (
    ContextualPrecisionMetric, ContextualRecallMetric, ContextualRelevancyMetric,
    FaithfulnessMetric, AnswerRelevancyMetric,
)

METRICS = [
    ContextualRecallMetric(model=judge, threshold=0.7),
    ContextualPrecisionMetric(model=judge, threshold=0.7),
    ContextualRelevancyMetric(model=judge, threshold=0.5),
    FaithfulnessMetric(model=judge, threshold=0.8),
    AnswerRelevancyMetric(model=judge, threshold=0.7),
]

result = evaluate(
    test_cases=cases, metrics=METRICS,
    async_config=AsyncConfig(max_concurrent=1, throttle_value=1),
    display_config=DisplayConfig(print_results=False, show_indicator=False),
)

for tr in result.test_results:
    print(tr.input)
    for md in tr.metrics_data:
        print(f"   {md.name:<28} {md.score:.2f}  {'✓' if md.success else '✗'}")
```

## Диагностика: где ломается

Сведём баллы в простое правило, тот же разбор, что в [уроке 1 основного курса](../lesson-01.md), только автоматический:

- низкий **recall** — нужного факта нет в найденном. Проблема поиска: индекс, разбиение на фрагменты, число `k`, сам алгоритм поиска;
- recall высокий, но низкая **faithfulness** — факт был, но модель его исказила или добавила лишнее. Проблема генерации: промпт, модель, температура;
- низкая **precision** при хорошем recall — нужное нашлось, но оказалось ниже мусора. Поможет переранжирование (reranker);
- низкая **contextual relevancy** — в контекст попадает много лишнего. Это раздувает промпт и сбивает модель.

```python
def diagnose(tr) -> str:
    s = {md.name: md.score for md in tr.metrics_data}
    if s["Contextual Recall"] < 0.7:
        return "поиск: нужного факта нет в найденном"
    if s["Faithfulness"] < 0.8:
        return "генерация: ответ расходится с найденным"
    if s["Contextual Precision"] < 0.7:
        return "ранжирование: полезное ниже бесполезного"
    return "ок"

for tr in result.test_results:
    print(f"{diagnose(tr):<45} {tr.input}")
```

## Эксперимент: больше фрагментов

Простейшее лечение плохого recall — брать больше документов. Посмотрим, что это даёт полноте и чего стоит точности и релевантности контекста.

```python
cases_k4 = [make_case(q, ref, k=4) for q, ref in DATA]
result_k4 = evaluate(
    test_cases=cases_k4, metrics=METRICS,
    async_config=AsyncConfig(max_concurrent=1, throttle_value=1),
    display_config=DisplayConfig(print_results=False, show_indicator=False),
)

def mean_scores(res):
    acc = {}
    for tr in res.test_results:
        for md in tr.metrics_data:
            acc.setdefault(md.name, []).append(md.score)
    return {name: sum(v) / len(v) for name, v in acc.items()}

base, wide = mean_scores(result), mean_scores(result_k4)
for name in base:
    print(f"{name:<28} k=2: {base[name]:.2f}   k=4: {wide[name]:.2f}")
```

Обычно recall растёт, а релевантность контекста падает: в контекст попадает больше лишнего. Это компромисс, и метрики позволяют увидеть его цифрами, а не на глаз.

## Детерминированные метрики поиска и цитирования

Если известны ID нужных документов, судья для оценки retrieval не нужен. Recall@K — доля найденных релевантных документов; MRR — среднее обратное место первого правильного документа; NDCG нормирует взвешенную релевантность по идеальному ранжированию.

```python
from math import log2

def retrieval_metrics(ranked_ids, relevant_ids, k):
    ranked = ranked_ids[:k]
    if not relevant_ids or k <= 0:
        raise ValueError("нужны релевантные документы и положительный k")
    if len(ranked) != len(set(ranked)):
        raise ValueError("дубликаты документов")
    hits = [int(doc in relevant_ids) for doc in ranked]
    dcg = sum(hit / log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(relevant_ids))))
    return {"Recall@K": sum(hits) / len(relevant_ids),
            "RR@K": next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0),
            "NDCG@K": dcg / ideal}

scores = retrieval_metrics(["d2", "d1", "d3"], {"d1"}, 2)
print(scores)
assert scores["Recall@K"] == 1 and scores["RR@K"] == 0.5
```

MRR — среднее RR по всем вопросам. Здесь NDCG использует бинарную релевантность. Для проверки цитат сначала валидируйте ID против retrieval_context, затем отдельно оценивайте, подтверждает ли цитируемый источник конкретный факт.

## Простыми словами

RAG ломается в двух местах, и у каждого свои метрики. Recall, precision и relevancy контекста оценивают поиск. Faithfulness и релевантность ответа оценивают генерацию. Сначала смотрите на recall: если нужного факта не нашлось, генерацию чинить бесполезно.

## Упражнение

1. Запустите тест-кейсы с `k=1` и посмотрите, на каких вопросах упадёт recall. Затем улучшите поиск (например, добавьте синонимы «роутер → Wi-Fi»), чтобы вопрос про 5 ГГц находил нужный документ первым.
2. Добавьте вопрос, ответа на который в документах нет. Какой ответ должен считаться правильным, и что покажет faithfulness?
3. Испортите промпт генерации (уберите «отвечай только по фрагментам») и посмотрите, как изменится faithfulness.

## Критерий освоения

Вы можете по баллам метрик определить, где ломается RAG — в поиске, ранжировании или генерации, и объяснить компромисс между полнотой и чистотой контекста.

[← Урок 3](03-prompty.md) · [Урок 5. Инструменты и агенты →](05-instrumenty.md)
