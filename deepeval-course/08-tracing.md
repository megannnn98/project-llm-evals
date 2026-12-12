# DeepEval, урок 8. Агенты и трассировка

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/08-tracing.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/08-tracing.ipynb) · [К модулю](index.md)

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

## Зачем смотреть внутрь агента

В уроке 5 мы проверяли инструменты по итоговому списку вызовов. Но когда ответ неверный, мало знать, что всё плохо: надо понять, какой именно компонент сломался. Для этого есть trace и span. Trace — дерево одного исполнения, span — отдельный вызов функции внутри него. DeepEval умеет вешать метрики на span и оценивать ответ целиком. Как рентген вместо градусника.

```python
from deepeval.tracing import observe, update_current_span, update_current_trace
from deepeval.metrics import FaithfulnessMetric, TaskCompletionMetric
from deepeval.dataset import EvaluationDataset, Golden

faith = FaithfulnessMetric(model=judge, threshold=0.8)
completion = TaskCompletionMetric(model=judge, threshold=0.8)

@observe(type="retriever")
def retrieve(question):
    fragments = ["Гарантия на Теплик — два года с даты покупки."]
    update_current_span(input=question, output=fragments, retrieval_context=fragments)
    return fragments

@observe(type="llm", metrics=[faith])
def generate(question, fragments):
    answer = app_llm(question, system="Отвечай только по документам: " + " ".join(fragments))
    update_current_span(input=question, output=answer, retrieval_context=fragments)
    return answer

@observe(type="agent")
def agent(question):
    fragments = retrieve(question)
    answer = generate(question, fragments)
    update_current_trace(input=question, output=answer, retrieval_context=fragments)
    return answer
```

## Прогон по golden-примерам

`evals_iterator` связывает вызов приложения с golden. Метрика на trace оценивает задачу в целом, а метрика на span оценивает конкретно генератор. Faithfulness низкая, хотя нужный документ найден? Копай генератор. Задача не выполнена при хорошей faithfulness? Скорее всего, ответ неполный или агент сделал лишнее действие.

```python
dataset = EvaluationDataset(goldens=[
    Golden(input="Как долго действует гарантия?", expected_output="Два года с даты покупки.")
])
for golden in dataset.evals_iterator(metrics=[completion]):
    print(agent(golden.input))
```

Трассировка не отменяет тестов самого retriever. Его полноту можно проверять детерминированно по ID документов. И помни про приватность: на настоящих данных обезличивай содержимое trace заранее, ведь там лежат входы, выходы и аргументы инструментов.

## Простыми словами

Один тест говорит, что система ошиблась. Trace показывает, где именно.

## Упражнение

Подмени результат retrieve нерелевантным фрагментом, затем почини поиск и нарочно испорти генератор. Сравни, как в итоговых метриках выглядят причины ошибок.

## Критерий освоения

Ты умеешь связать golden с исполнением агента и объяснить разницу между оценкой trace и span.

[← Урок 7](07-ci.md) · [Далее →](09-traektorii.md)
