# DeepEval, урок 2. Качество ответа и GEval

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/02-geval.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/02-geval.ipynb) · [К модулю](index.md)

## Когда готовых метрик не хватает

Готовые метрики DeepEval меряют общие вещи: релевантность, верность контексту, токсичность. А требования к живому продукту, как правило, куда конкретнее. «Служба поддержки не обещает компенсацию, которую не может дать». «Объяснение понятно школьнику». «Ответ совпадает с эталоном по фактам, хоть и сказан другими словами». Готовой кнопки на такое нет.

Зато есть `GEval`: метрика, критерий которой ты пишешь обычным человеческим текстом. Судья читает критерий, смотрит на тест-кейс и ставит оценку. Просто и мощно.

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

1. Из твоего критерия (`criteria`) судья сам сочиняет пошаговую инструкцию оценки — `evaluation_steps`.
2. По этим шагам он оценивает тест-кейс по шкале от 0 до 10, а DeepEval переводит результат в привычные 0–1.

Параметр `evaluation_params` говорит, какие поля тест-кейса судья вообще увидит. Сравниваешь с эталоном — обязательно передай `EXPECTED_OUTPUT`, иначе судья будет оценивать вслепую, как сапёр без щупа.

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

«Другими словами» должен пройти, хотя ни одно слово не совпало с эталоном. «Неверный срок» обязан получить низкий балл. А вот «неполный» — самый интересный: про чек ни слова. Как его оценивать, решает твой критерий, а не судья. Если без упоминания чека ответ не годится, так и напиши в `criteria`. Судья не телепат.

## Зафиксированные шаги вместо критерия

Когда судья каждый раз сам выводит шаги из критерия, шаги чуть-чуть гуляют от запуска к запуску, а вместе с ними гуляют и оценки. Нужна стабильность — пропиши шаги руками через `evaluation_steps`. Первый этап тогда пропускается, и судья всегда работает по одной и той же инструкции.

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

Рубрика (`rubric`) привязывает диапазоны баллов к описанию результата. Пригодится, когда важна не только граница «прошло/не прошло», но и смысл промежуточных оценок: что значит «5», а что «8». Диапазоны задаются по шкале 0–10 и не должны пересекаться.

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

Судья — такая же модель, как и все, и на одинаковый вход он может выдать разные оценки. Даже при `temperature=0` у провайдеров попадается небольшая недетерминированность. Поэтому, прежде чем верить порогу, измерь разброс: прогони одну и ту же метрику на одном тест-кейсе несколько раз.

```python
import statistics

scores = []
for _ in range(3):
    clarity.measure(LLMTestCase(input=question, actual_output=answer))
    scores.append(clarity.score)

print("Оценки:", [round(s, 2) for s in scores])
print("Разброс (стандартное отклонение):", round(statistics.pstdev(scores), 3))
```

Если разброс сопоставим с расстоянием от среднего балла до порога, тест начнёт «мигать»: то зелёный, то красный, а код не менялся. Знакомая картина, да? Что делать:

- зафиксировать `evaluation_steps` вместо `criteria`;
- сделать критерий конкретнее: размытые слова вроде «хороший» и «качественный» дают больше всего шума, гони их поганой метлой;
- разбить одну большую метрику на несколько узких;
- для бинарных требований использовать `strict_mode=True`.

## Готовые метрики качества и безопасности

Hallucination ловит противоречия предоставленному context, Bias — предвзятость, Toxicity — токсичность. Внимание, тут всё наоборот: в отличие от GEval меньший балл лучше, а threshold — это верхняя допустимая граница. И не думай, что это полная проверка безопасности. Это так, дозорный на вышке, а не вся оборона.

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

Faithfulness из урока 4 смотрит на соответствие найденному контексту. Но ответ, идеально верный контексту, совсем не обязан быть правдой: если в контексте чушь, верно пересказанная чушь всё равно чушь.

## Простыми словами

GEval — это «напиши критерий словами, а судья оценит по нему». Чем конкретнее критерий, тем стабильнее оценки. Шаги, записанные явно, стабильнее шагов, которые судья каждый раз придумывает на ходу. И прежде чем выбирать порог, посмотри, насколько оценка гуляет от запуска к запуску.

## Упражнение

1. Напиши GEval для требования из своей предметной области.
2. Подготовь пять тест-кейсов: два заведомо хороших, два заведомо плохих и один пограничный.
3. Прогони метрику на каждом три раза и посчитай разброс.
4. Перепиши `criteria` в `evaluation_steps` и сравни разброс. Стало лучше? Вот и ответ.

## Критерий освоения

Ты можешь написать GEval под своё требование, объяснить разницу между `criteria` и `evaluation_steps` и обосновать выбор порога измеренным разбросом, а не «на глаз».

[← Урок 1](01-osnovy.md) · [Урок 3. Тестирование промптов →](03-prompty.md)
