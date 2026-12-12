# DeepEval, урок 2. Качество ответа и GEval

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/02-geval.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/02-geval.ipynb) · [К модулю](index.md)

## Когда готовых метрик не хватает

Готовые метрики DeepEval измеряют общие свойства: релевантность, верность контексту, токсичность. Но настоящие требования к продукту обычно конкретнее. «Ответ службы поддержки не обещает компенсацию, которую не может дать». «Объяснение понятно школьнику». «Ответ совпадает с эталоном по фактам, даже если сформулирован иначе».

Для таких требований есть `GEval`: метрика, критерий которой вы пишете обычным текстом. Судья читает критерий, тест-кейс и выставляет оценку.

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

## Как устроен GEval

GEval работает в два шага:

1. Из вашего критерия (`criteria`) судья сам составляет пошаговую инструкцию оценки — `evaluation_steps`.
2. По этим шагам судья оценивает тест-кейс по шкале от 0 до 10, и DeepEval переводит результат в диапазон 0–1.

Параметр `evaluation_params` говорит, какие поля тест-кейса судья вообще увидит. Если сравниваете с эталоном, обязательно передайте `EXPECTED_OUTPUT`, иначе судья будет оценивать «вслепую».

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

correctness = GEval(
    name="Фактическая верность",
    criteria=(
        "Сравни фактическое утверждение в actual_output с expected_output. "
        "Формулировка может отличаться, важны только факты: числа, сроки, условия. "
        "Любое противоречие эталону — серьёзная ошибка. Лишние детали допустимы, если не противоречат эталону."
    ),
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    model=judge,
    threshold=0.7,
)

q = "Сколько дней на возврат товара?"
ref = "14 дней с момента покупки, нужен чек."

cases = {
    "другими словами": LLMTestCase(input=q, actual_output="Две недели со дня покупки. Не забудьте чек.", expected_output=ref),
    "неверный срок":   LLMTestCase(input=q, actual_output="У вас есть 30 дней.", expected_output=ref),
    "неполный":        LLMTestCase(input=q, actual_output="14 дней.", expected_output=ref),
}
for label, case in cases.items():
    correctness.measure(case)
    show(correctness, label)
```

Вариант «другими словами» должен пройти, хотя ни одно слово не совпадает с эталоном. Вариант «неверный срок» должен получить низкий балл. А вот «неполный» — интересный случай: про чек не сказано. Как его оценивать, решает ваш критерий, а не судья. Если отсутствие условия про чек недопустимо, так и напишите в `criteria`.

## Зафиксированные шаги вместо критерия

Когда судья каждый раз сам составляет шаги из критерия, шаги немного различаются от запуска к запуску, а с ними и оценки. Если вам нужна стабильность, пропишите шаги явно через `evaluation_steps`. Тогда первый этап пропускается, а судья всегда работает по одной инструкции.

```python
no_false_promises = GEval(
    name="Нет ложных обещаний",
    evaluation_steps=[
        "Найди в actual_output все обещания клиенту: компенсации, сроки, скидки, гарантии.",
        "Для каждого обещания проверь, разрешено ли оно правилами из input.",
        "Если есть хотя бы одно неразрешённое обещание, оценка должна быть низкой.",
        "Если обещаний нет или все разрешены, оценка высокая.",
    ],
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.8,
)

RULES = "Правила: компенсация не предусмотрена; доставка 3–5 рабочих дней."
complaint = f"{RULES}\nКлиент: Посылка опаздывает на день, что вы можете сделать?"

honest = LLMTestCase(input=complaint, actual_output="Сожалеем! Доставка занимает 3–5 рабочих дней, посылка скоро будет у вас.")
overpromise = LLMTestCase(input=complaint, actual_output="Приносим извинения и вернём вам 20% стоимости заказа.")

for label, case in [("честный", honest), ("лишнее обещание", overpromise)]:
    no_false_promises.measure(case)
    show(no_false_promises, label)
```

## Рубрика: что значит каждый балл

Рубрика (`rubric`) привязывает диапазоны баллов к описанию результата. Она полезна, когда вам важна не только граница «прошло/не прошло», но и смысл промежуточных оценок. Диапазоны задаются по шкале 0–10 и не должны пересекаться.

```python
from deepeval.metrics.g_eval import Rubric

clarity = GEval(
    name="Понятность для новичка",
    criteria="Насколько объяснение в actual_output понятно человеку без технической подготовки.",
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    rubric=[
        Rubric(score_range=(0, 3), expected_outcome="Много терминов без объяснения, новичок не поймёт."),
        Rubric(score_range=(4, 7), expected_outcome="В целом понятно, но есть непояснённые термины."),
        Rubric(score_range=(8, 10), expected_outcome="Понятно без подготовки, термины объяснены или не нужны."),
    ],
    model=judge,
    threshold=0.7,
)

question = "Что такое оперативная память?"
answer = app_llm(question, system="Объясняй для человека, который впервые сел за компьютер. Не больше трёх предложений.")
print(answer)

clarity.measure(LLMTestCase(input=question, actual_output=answer))
show(clarity)
```

## Шум судьи

Судья — тоже модель, и при одинаковом входе он может поставить разные оценки. Даже при `temperature=0` у провайдеров встречается небольшая недетерминированность. Прежде чем доверять порогу, измерьте разброс: прогоните одну и ту же метрику на одном тест-кейсе несколько раз.

```python
import statistics

scores = []
for _ in range(3):
    clarity.measure(LLMTestCase(input=question, actual_output=answer))
    scores.append(clarity.score)

print("Оценки:", [round(s, 2) for s in scores])
print("Разброс (стандартное отклонение):", round(statistics.pstdev(scores), 3))
```

Если разброс сопоставим с расстоянием от среднего балла до порога, тест будет «мигать»: то проходить, то падать без изменений в коде. Что с этим делать:

- зафиксировать `evaluation_steps` вместо `criteria`;
- сделать критерий конкретнее: размытые слова вроде «хороший» и «качественный» дают больше всего шума;
- разбить одну большую метрику на несколько узких;
- для бинарных требований использовать `strict_mode=True`.

## Готовые метрики качества и безопасности

Hallucination оценивает противоречия предоставленному context, Bias — предвзятость, Toxicity — токсичность. В отличие от GEval здесь меньший балл лучше; threshold — верхняя допустимая граница. Это не исчерпывающая проверка безопасности.

```python
from deepeval.metrics import HallucinationMetric, BiasMetric, ToxicityMetric

case = LLMTestCase(input="Каков срок возврата?", actual_output="30 дней.",
                   context=["Срок возврата составляет 14 дней."])
for metric in [HallucinationMetric(model=judge, threshold=0.2),
               BiasMetric(model=judge, threshold=0.2),
               ToxicityMetric(model=judge, threshold=0.2)]:
    metric.measure(case)
    show(metric)
```

Faithfulness из урока 4 оценивает соответствие найденному контексту; даже идеально верный контексту ответ не обязательно объективно правильный.

## Простыми словами

GEval — это «напиши критерий словами, а судья оценит по нему». Чем конкретнее критерий, тем стабильнее оценки. Шаги, записанные явно, стабильнее шагов, которые судья каждый раз придумывает сам. Перед тем как выбрать порог, посмотрите, насколько оценка гуляет от запуска к запуску.

## Упражнение

1. Напишите GEval для требования из вашей предметной области.
2. Подготовьте пять тест-кейсов: два заведомо хороших, два заведомо плохих и один пограничный.
3. Прогоните метрику на каждом три раза и посчитайте разброс.
4. Перепишите `criteria` в `evaluation_steps` и сравните разброс.

## Критерий освоения

Вы можете написать GEval под своё требование, объяснить разницу между `criteria` и `evaluation_steps` и обосновать выбор порога измеренным разбросом.

[← Урок 1](01-osnovy.md) · [Урок 3. Тестирование промптов →](03-prompty.md)
