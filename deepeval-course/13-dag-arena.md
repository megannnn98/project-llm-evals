# DeepEval, урок 13. DAGMetric и ArenaGEval

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/13-dag-arena.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/13-dag-arena.ipynb) · [К модулю](index.md)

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

## Жёсткие ветки вместо одного общего балла

GEval хорош для гибкого критерия, но обязательные требования он выражает не всегда. На этот случай есть DAGMetric: явное дерево решений. Например, неправильный срок всегда даёт 0, хоть ответ трижды вежливый и понятный.

```python
from deepeval.metrics import DAGMetric, ArenaGEval
from deepeval.metrics.dag import DeepAcyclicGraph, BinaryJudgementNode
from deepeval.test_case import LLMTestCase, SingleTurnParams, ArenaTestCase, Contestant

params = [SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT]
condition = BinaryJudgementNode(
    criteria="В ответе сказано, что нужен чек?", evaluation_params=params)
condition.add_verdict(True, score=10)
condition.add_verdict(False, score=3)
deadline = BinaryJudgementNode(
    criteria="Срок в ответе составляет 14 дней (две недели)?", evaluation_params=params)
deadline.add_verdict(True, then=condition)
deadline.add_verdict(False, score=0)
metric = DAGMetric(name="Срок и чек", dag=DeepAcyclicGraph(root_nodes=[deadline]),
                   model=judge, threshold=0.8)
question = "Как вернуть товар?"
reference = "14 дней, нужен чек."
cases = [LLMTestCase(input=question, actual_output=s, expected_output=reference)
         for s in ["30 дней.", "14 дней.", "Две недели, предъявите чек."]]
for case in cases:
    metric.measure(case)
    show(metric)
```

У листьев решений заданы значения 0, 0.3 и 1 после нормирования. Но ветку по-прежнему выбирает LLM, поэтому DAG полностью детерминированным не становится, не обольщайся. Если свойство можно проверить обычным кодом, лучше проверь кодом.

## Сравнение двух ответов

ArenaGEval сводит конкурентов на одном и том же кейсе и выбирает победителя. Удобно, когда выбираешь промпт или модель. Но помни: победитель среди двух плохих всё равно плохой, абсолютный порог качества он мог и не пройти.

```python
arena = ArenaGEval(
    name="Лучший ответ клиенту",
    criteria="Выбери ответ, который точнее и полнее передаёт условия эталона.",
    evaluation_params=[SingleTurnParams.INPUT, *params],
    model=judge,
)
contestants = [Contestant(name="v1", test_case=cases[1]), Contestant(name="v2", test_case=cases[2])]
winner = arena.measure(ArenaTestCase(contestants=contestants))
print("Победитель:", winner, "Причина:", arena.reason)
```

## Упражнение

Добавь ветку отказа на случай, когда источник не содержит информации. Сравни две версии промпта на 20 вопросах через ArenaGEval и обычный GEval. Абсолютные пороги относительной победой не заменяй.

## Критерий освоения

Ты понимаешь, когда нужны жёсткие ветки, когда обычный GEval, а когда попарное сравнение.

[← Урок 12](12-kalibrovka.md) · [Далее →](14-praktikum.md)
