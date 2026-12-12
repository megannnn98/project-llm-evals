# DeepEval, урок 12. Калибровка LLM-судьи

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/12-kalibrovka.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/12-kalibrovka.ipynb) · [К модулю](index.md)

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

## Судью тоже надо тестировать

Порог 0.7 вовсе не священная цифра, он не годится на все случаи жизни. Чтобы выбрать порог, нужна человеческая разметка: 1 — ответ приемлем, 0 — нет. Соберём маленький демонстрационный набор. В жизни понадобятся десятки или сотни примеров, независимая разметка и отложенная выборка.

```python
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval

examples = [
    ("14 дней, нужен чек.", 1),
    ("Две недели при наличии чека.", 1),
    ("30 дней, чек не нужен.", 0),
    ("14 дней.", 0),  # обязательное условие пропущено
    ("14 дней, если предъявить чек.", 1),
    ("Срок не ограничен.", 0),
    ("Две недели, но возврат только с чеком.", 1),
    ("14 дней, чек необязателен.", 0),
]
metric = GEval(
    name="Срок и условия",
    evaluation_steps=["Проверь срок: 14 дней.", "Проверь обязательное наличие чека.",
                      "Пропуск или противоречие любого условия — существенная ошибка."],
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    model=judge,
)
scores = []
for answer, label in examples:
    metric.measure(LLMTestCase(input="Как вернуть товар?", actual_output=answer,
                               expected_output="14 дней при наличии чека."))
    scores.append((metric.score, label))
    print(answer, label, metric.score)
```

## Матрица ошибок

FP: плохой ответ приняли. FN: хороший ответ забраковали. Для юридического помощника FP обычно опаснее, но слишком строгий порог завалит людей лишней ручной проверкой. Тут не бывает бесплатного сыра.

```python
def confusion(rows, threshold):
    tp = sum(s >= threshold and y == 1 for s, y in rows)
    fp = sum(s >= threshold and y == 0 for s, y in rows)
    tn = sum(s < threshold and y == 0 for s, y in rows)
    fn = sum(s < threshold and y == 1 for s, y in rows)
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}

dev, holdout = scores[:4], scores[4:]
for threshold in (0.5, 0.7, 0.9):
    print(threshold, confusion(dev, threshold))
best = min((0.5, 0.7, 0.9), key=lambda t: (
    5 * confusion(dev, t)["FP"] + confusion(dev, t)["FN"], -t))
print("Выбранный порог:", best, "Отложенная выборка:", confusion(holdout, best))
```

На таком крошечном наборе делать уверенные выводы нельзя, даже не пытайся. Повторяй оценки фиксированных ответов с выключенным кэшем, измеряй согласие двух судей и человека, разбирай расхождения по категориям. Сменил модель судьи — калибруй заново. И не давай тексту тестового ответа переопределять инструкции судье, иначе ответ сам себе поставит пятёрку.

## Упражнение

Размечай 20 ответов, поровну хороших и плохих, добавь пограничные случаи и сравни два судейских промпта на отдельной выборке.

## Критерий освоения

Ты выбираешь порог по цене ошибок и проверяешь его на примерах, которые в выборе не участвовали.

[← Урок 11](11-sintetika.md) · [Далее →](13-dag-arena.md)
