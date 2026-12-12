# DeepEval, урок 3. Тестирование промптов

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/03-prompty.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/03-prompty.ipynb) · [К модулю](index.md)

## Задача

Ты поменял системный промпт: добавил требование отвечать короче. Стало лучше или хуже? Глянуть на один-два вопроса и сказать «ну вроде норм» — не вариант: на них может просто повезти. Нужен набор вопросов, одинаковый для обеих версий, и одни и те же метрики. Тогда разница в результатах — это разница промптов, а не удача.

В этом уроке сравним две версии промпта на восьми вопросах и разберёмся с функцией `evaluate()`, которая гоняет кучу тест-кейсов за один присест.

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

## Данные: вопросы и эталоны

Все правила вымышленные. Два вопроса специально выходят за рамки правил: хороший помощник должен честно сказать «не знаю», а не сочинять на ходу. Проверим, кто как умеет.

```python
KB = """Правила вымышленного сервиса «Быстрокат» (аренда самокатов):
- Минута аренды стоит 9 рублей, старт поездки — 50 рублей.
- Завершить поездку можно только на парковке, отмеченной в приложении.
- Штраф за парковку вне зоны — 500 рублей.
- Пользоваться сервисом можно с 18 лет.
- Поддержка работает круглосуточно в чате приложения."""

DATA = [
    ("Сколько стоит минута?", "9 рублей за минуту, плюс 50 рублей за старт."),
    ("Можно ли оставить самокат у подъезда?", "Нет, только на отмеченной парковке, иначе штраф 500 рублей."),
    ("Мне 16, могу кататься?", "Нет, сервисом можно пользоваться с 18 лет."),
    ("Как связаться с поддержкой ночью?", "Поддержка работает круглосуточно в чате приложения."),
    ("Сколько будет стоить поездка на 10 минут?", "140 рублей: 50 за старт и 90 за 10 минут."),
    ("Какой штраф за парковку вне зоны?", "500 рублей."),
    ("Есть ли скидка для студентов?", "В правилах нет информации о скидках; нужно уточнить в поддержке."),
    ("Можно ли кататься вдвоём на одном самокате?", "В правилах этого нет; нужно уточнить в поддержке."),
]
```

## Две версии промпта

```python
PROMPTS = {
    "v1_базовый": f"Ты помощник сервиса аренды самокатов.\n{KB}",
    "v2_строгий": (
        f"Ты помощник сервиса аренды самокатов. Отвечай только по правилам ниже, одним-двумя предложениями.\n"
        f"Если в правилах нет ответа, прямо скажи, что информации нет, и предложи написать в поддержку. "
        f"Ничего не придумывай.\n{KB}"
    ),
}
```

## Метрики

Две метрики со смысловой оценкой и одна проверка кодом (помнишь правило из урока 1?):

- **Верность** — факты ответа совпадают с эталоном;
- **Без выдумок** — ответ не утверждает того, чего нет в правилах;
- **Краткость** — не длиннее 300 символов. Это проверяется кодом, звать ради такой ерунды судью незачем.

`PatternMatchMetric` проверяет всю строку целиком, поэтому шаблон `(?s).{1,300}` читается так: «от 1 до 300 любых символов, включая переводы строк».

```python
from deepeval.metrics import GEval, PatternMatchMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams

correctness = GEval(
    name="Верность",
    evaluation_steps=[
        "Сравни факты в actual_output с expected_output: числа, суммы, условия, возраст.",
        "Противоречие эталону — серьёзная ошибка.",
        "Если эталон говорит, что информации нет, а ответ уверенно что-то утверждает, — это ошибка.",
        "Разные формулировки одного и того же факта ошибкой не считаются.",
    ],
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    model=judge,
    threshold=0.7,
)

grounded = GEval(
    name="Без выдумок",
    evaluation_steps=[
        "Найди в actual_output все утверждения о сервисе.",
        "Проверь каждое по правилам из context.",
        "Неподтверждённое утверждение — выдумка; правильный арифметический вывод из правил допустим. Одна выдумка — уже низкая оценка.",
        "Совет обратиться в поддержку выдумкой не считается.",
    ],
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.CONTEXT],
    model=judge,
    threshold=0.8,
)

short = PatternMatchMetric(pattern=r"(?s).{1,300}")
METRICS = [correctness, grounded, short]
```

## Собираем тест-кейсы

Для каждой версии промпта прогоняем все вопросы через тестируемую модель. В метаданные (`metadata`) удобно сунуть пометку, какой промпт породил ответ, иначе потом сам запутаешься. `temperature=0` уменьшает разброс: сравниваем промпты, а не везение.

```python
def build_cases(prompt_name: str) -> list[LLMTestCase]:
    system = PROMPTS[prompt_name]
    cases = []
    for question, reference in DATA:
        answer = app_llm(question, system=system, temperature=0)
        cases.append(LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=reference,
            context=[KB],
            metadata={"prompt": prompt_name},
        ))
    return cases

cases = {name: build_cases(name) for name in PROMPTS}
print(cases["v1_базовый"][6].actual_output)
```

## evaluate(): много тест-кейсов за раз

`evaluate()` прогоняет все метрики на всех тест-кейсах, и по умолчанию делает это параллельно. На бесплатном Groq параллельность — главный враг: двадцать одновременных запросов (так по умолчанию) моментально упираются в лимит. Лечится просто: `AsyncConfig(max_concurrent=...)` ограничивает число одновременных тест-кейсов, а `throttle_value` добавляет паузу между ними.

`DisplayConfig` рулит выводом. Таблицу итогов мы соберём сами, так что стандартную печать выключаем, чтобы не мешала.

```python
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig

ASYNC = AsyncConfig(max_concurrent=2, throttle_value=1)
QUIET = DisplayConfig(print_results=False, show_indicator=False)

results = {
    name: evaluate(test_cases=cs, metrics=METRICS, async_config=ASYNC, display_config=QUIET,
                   hyperparameters={"prompt": name})
    for name, cs in cases.items()
}
```

## Сравниваем версии

Результат `evaluate()` содержит `test_results`. В каждом лежит флаг `success` (прошли ли все метрики) и `metrics_data` с баллом по каждой метрике. Посчитаем для каждой метрики долю пройденных тест-кейсов.

```python
from collections import defaultdict

def summary(result):
    passed, total = defaultdict(int), defaultdict(int)
    for tr in result.test_results:
        for md in tr.metrics_data:
            total[md.name] += 1
            passed[md.name] += md.success
    all_ok = sum(tr.success for tr in result.test_results)
    return {name: passed[name] / total[name] for name in total} | {"Все метрики": all_ok / len(result.test_results)}

for name, result in results.items():
    print(name)
    for metric, rate in summary(result).items():
        print(f"   {metric:<35} {rate:.0%}")
```

Одними процентами сыт не будешь. Гляди на конкретные вопросы и смотри, где версии разошлись:

```python
v2_by_input = {tr.input: tr for tr in results["v2_строгий"].test_results}
for tr1 in results["v1_базовый"].test_results:
    tr2 = v2_by_input[tr1.input]
    if tr1.success != tr2.success:
        mark = "лучше" if tr2.success else "ХУЖЕ"
        print(f"[v2 {mark}] {tr1.input}")
        print("   v1:", tr1.actual_output[:150])
        print("   v2:", tr2.actual_output[:150])
```

## Как не обмануть себя

На восьми вопросах разница в один вопрос — это целых 12.5 процентного пункта. Такое расхождение получить случайно проще простого, особенно с шумом судьи. Поэтому:

- смотри на вопросы, где версии разошлись, и читай `reason`, а не любуйся одним итоговым процентом;
- отдельно следи за регрессиями. Новая версия починила три вопроса и сломала один критичный? Лучше она не стала, вообще не факт;
- перед серьёзным решением раздуй набор хотя бы до пары десятков вопросов.

## Простыми словами

Промпты сравнивают на одном и том же наборе вопросов одними и теми же метриками. `evaluate()` гонит всё разом. На бесплатном Groq режь параллельность. И смотри не только на итоговый процент, но и на то, какие именно вопросы новая версия сломала.

## Упражнение

1. Добавь третью версию промпта, например с примерами ответов (few-shot).
2. Добавь в `DATA` ещё четыре вопроса с подвохом, например про расчёт стоимости.
3. Сравни три версии и найди вопросы, которые ломаются у всех. Это кандидаты на исправление в правилах или в данных, а вовсе не в промпте.

## Критерий освоения

Ты можешь сравнить две версии промпта на общем наборе, ограничить параллельность под лимиты провайдера и объяснить, почему разница в один вопрос на малом наборе — ещё не доказательство.

[← Урок 2](02-geval.md) · [Урок 4. Тестирование RAG →](04-rag.md)
