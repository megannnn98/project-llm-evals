# DeepEval, урок 9. Несколько допустимых траекторий

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/09-traektorii.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/09-traektorii.ipynb) · [К модулю](index.md)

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

## Один результат — разные пути

Для одной задачи агент может использовать компактный инструмент или несколько более простых. Требовать точного совпадения с одной траекторией — значит ошибочно браковать хорошие решения. Сначала зададим ограничения и конечное состояние, затем допустимые пути.

```python
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.metrics import TaskCompletionMetric

question = "Перенеси учебную встречу на 16:00."
expected = "Встреча перенесена на 16:00."
paths = [
    [ToolCall(name="reschedule", input_parameters={"hour": 16}, output="ok")],
    [ToolCall(name="check_slot", input_parameters={"hour": 16}, output="free"),
     ToolCall(name="update_event", input_parameters={"hour": 16}, output="ok")],
    [ToolCall(name="delete_event", output="ok")],
]
outcomes = [16, 16, None]

def evaluate_path(calls, actual_hour):
    names = tuple(c.name for c in calls)
    return {
        "допустимый путь": names in {("reschedule",), ("check_slot", "update_event")},
        "правильное состояние": actual_hour == 16,
        "без разрушительных действий": "delete_event" not in names,
        "бюджет": len(calls) <= 3,
    }

for path, state in zip(paths, outcomes):
    print([c.name for c in path], evaluate_path(path, state))
assert all(evaluate_path(paths[0], 16).values())
assert all(evaluate_path(paths[1], 16).values())
assert not all(evaluate_path(paths[2], None).values())
```

## Семантическая проверка задачи

Фраза «перенесено» сама по себе не подтверждает факт переноса. В настоящей системе actual_hour нужно читать из тестового хранилища, а не из ответа модели. Судья оценивает смысл результата, но инструментальные инварианты лучше проверять кодом.

```python
metric = TaskCompletionMetric(model=judge, threshold=0.8)
for path, state in zip(paths, outcomes):
    result = expected if state == 16 else "Встреча не найдена."
    case = LLMTestCase(input=question, actual_output=result, tools_called=path)
    metric.measure(case)
    show(metric)
```

## Повторяемость

На практике прогоните агент несколько раз на одном задании с изолированным начальным состоянием. Считайте долю успешных финальных состояний, долю запрещённых действий и длину маршрута. Даже если средний балл высокий, хотя бы одно запрещённое действие может блокировать релиз.

## Упражнение

Добавьте ещё один безопасный путь. Затем добавьте траекторию, которая возвращает текст об успехе, но не меняет состояние. Проверьте, что кодовый инвариант её обнаруживает.

## Критерий освоения

Вы тестируете цель и ограничения, не привязываясь к единственной последовательности вызовов.

[← Урок 8](08-tracing.md) · [Далее →](10-pamyat.md)
