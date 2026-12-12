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

Урок 5 проверял инструменты по итоговому списку вызовов. Но если ответ неверен, полезно знать, какой именно компонент сломался. Trace — дерево одного исполнения, span — отдельный вызов функции внутри него. DeepEval умеет привязывать метрики к span и оценивать ответ целиком.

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

`evals_iterator` связывает вызов приложения с golden. Метрика на trace оценивает задачу в целом; метрика на span оценивает генератор. Если faithfulness низкая, но нужный документ найден, изучайте именно генератор. Если задача не выполнена при хорошей faithfulness, возможен неполный ответ или лишнее действие агента.

```python
dataset = EvaluationDataset(goldens=[
    Golden(input="Как долго действует гарантия?", expected_output="Два года с даты покупки.")
])
for golden in dataset.evals_iterator(metrics=[completion]):
    print(agent(golden.input))
```

Трассировка не заменяет тесты самого retriever. Его полноту можно проверять детерминированно по ID документов. При работе с настоящими данными предварительно обезличивайте содержимое trace: там могут быть входы, выходы и аргументы инструментов.

## Простыми словами

Один тест показывает, что система ошиблась. Trace помогает понять, где именно.

## Упражнение

Подмените результат retrieve нерелевантным фрагментом, затем исправьте поиск и намеренно испортите генератор. Сравните причины ошибок в итоговых метриках.

## Критерий освоения

Вы умеете связать golden с исполнением агента и объяснить разницу между оценкой trace и span.

[← Урок 7](07-ci.md) · [Далее →](09-traektorii.md)
