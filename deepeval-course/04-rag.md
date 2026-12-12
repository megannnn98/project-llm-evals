# DeepEval, урок 4. Тестирование RAG

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/04-rag.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/04-rag.ipynb) · [К модулю](index.md)

## Две половины RAG — две группы метрик

RAG-система состоит из двух частей: **поиск** (retriever) выуживает фрагменты документов, а **генерация** (LLM) лепит из них ответ. Плохой ответ может родиться в любой из частей, и чинить их надо по-разному. Нужного факта не было среди найденных фрагментов? Тогда промпт не поможет, виноват поиск. Факт нашёлся, но модель его исказила? Тогда бесполезно ковырять индекс. Не перепутай, где болит.

Поэтому метрики RAG в DeepEval тоже делятся на две группы.

**Метрики поиска** оценивают `retrieval_context`, то есть то, что нашёл retriever:

- `ContextualRecallMetric` — нашлось ли всё нужное для эталонного ответа. Требует `expected_output`.
- `ContextualPrecisionMetric` — стоят ли полезные фрагменты выше мусора. Тоже требует `expected_output`.
- `ContextualRelevancyMetric` — какая доля найденного вообще имеет отношение к вопросу.

**Метрики генерации** оценивают ответ:

- `FaithfulnessMetric` — не противоречит ли ответ найденным фрагментам. Главное оружие против галлюцинаций.
- `AnswerRelevancyMetric` — отвечает ли ответ на вопрос (старая знакомая из урока 1).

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

Возьмём вымышленную инструкцию к умному термостату и самый простой поиск — по совпадению слов. Он нарочно слабый: на нём отлично видно, как метрики ловят его промахи.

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

Эталонные ответы (`expected_output`) нужны метрикам полноты и точности поиска. Без эталона судья не поймёт, какие факты вообще требовались.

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

Погляди на найденные фрагменты. Вопрос про роутер — ахиллесова пята нашего поиска. Документ про Wi-Fi набирает одно совпадение («ггц»), и столько же набирают документ о температуре («термо») и документ о батарейках («работ»). При равных баллах стабильная сортировка оставляет порядок списка, и Wi-Fi попадает в выдачу вторым. При `k=1` его бы вообще не нашли. Метрики поиска обязаны это заметить, иначе они не метрики.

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

Сведём баллы в простое правило. Разбор тот же, что в [уроке 1 основного курса](../lesson-01.md), только автоматический:

- низкий **recall** — нужного факта нет в найденном. Виноват поиск: индекс, нарезка на фрагменты, число `k`, сам алгоритм;
- recall высокий, но **faithfulness** низкая — факт был, а модель его исказила или приврала. Виновата генерация: промпт, модель, температура;
- низкая **precision** при хорошем recall — нужное нашлось, но лежит под кучей мусора. Поможет переранжирование (reranker);
- низкая **contextual relevancy** — в контекст тащится слишком много лишнего. Промпт пухнет, модель путается.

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

Простейшее лекарство от плохого recall — брать больше документов. Глянем, что это даёт полноте и чего стоит точности и релевантности контекста. Бесплатный сыр, как всегда, только в мышеловке.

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

Обычно recall растёт, а релевантность контекста падает: лишнего в контексте становится больше. Это компромисс, и метрики показывают его цифрами, а не на глазок.

## Детерминированные метрики поиска и цитирования

Если ты знаешь ID нужных документов, судья для оценки retrieval не нужен вовсе, считай кодом. Recall@K — доля найденных релевантных документов. MRR — среднее обратное место первого правильного документа. NDCG нормирует взвешенную релевантность по идеальному ранжированию.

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

MRR — среднее RR по всем вопросам. NDCG у нас считается на бинарной релевантности. С цитатами делай в два приёма: сначала сверь ID с retrieval_context, и только потом отдельно проверь, подтверждает ли цитируемый источник конкретный факт.

## Простыми словами

RAG ломается в двух местах, и у каждого свои метрики. Recall, precision и relevancy контекста оценивают поиск. Faithfulness и релевантность ответа оценивают генерацию. Начинай с recall: если нужного факта не нашлось, генерацию чинить бесполезно.

## Упражнение

1. Запусти тест-кейсы с `k=1` и посмотри, на каких вопросах упадёт recall. Затем улучши поиск (например, добавь синонимы «роутер → Wi-Fi»), чтобы вопрос про 5 ГГц находил нужный документ первым.
2. Добавь вопрос, ответа на который в документах нет. Какой ответ считать правильным, и что покажет faithfulness?
3. Испорти промпт генерации (убери «отвечай только по фрагментам») и посмотри, как поедет faithfulness.

## Критерий освоения

Ты можешь по баллам метрик определить, где ломается RAG — в поиске, ранжировании или генерации, и объяснить компромисс между полнотой и чистотой контекста.

[← Урок 3](03-prompty.md) · [Урок 5. Инструменты и агенты →](05-instrumenty.md)
