# DeepEval, урок 5. Инструменты и агенты

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/05-instrumenty.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/05-instrumenty.ipynb) · [К модулю](index.md)

## Что проверять у агента

Агент — это модель, которая не только болтает текстом, но и дёргает инструменты: функции, API, поиск. Красивый финальный ответ ещё ничего не доказывает. Агент мог вызвать не тот инструмент и просто угадать, передать кривые аргументы или налепить пять лишних вызовов. Поэтому проверять надо не только ответ, но и **траекторию**: какие инструменты вызваны, с какими аргументами и в каком порядке. Не результат смотрим, а как до него добрались.

В DeepEval за это отвечают две метрики:

- `ToolCorrectnessMetric` — вызваны ли ожидаемые инструменты. Сравнение детерминированное, судья подключается только для доп. оценки выбора из списка доступных инструментов;
- `ArgumentCorrectnessMetric` — разумны ли аргументы вызовов для этого запроса. Тут уже думает судья.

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

from evals_ru import judge, app_chat, show
```

## Инструменты

Два инструмента с выдуманными данными: погода и пересчёт валют. Курсы учебные, на них не разбогатеешь :) Описание инструментов в формате JSON Schema — это всё, что модель увидит, когда будет выбирать инструмент. Пиши его аккуратно.

```python
import json

WEATHER = {"казань": "−3 °C, снег", "сочи": "+12 °C, облачно", "алматы": "+2 °C, ясно"}
RATES_TO_RUB = {"RUB": 1.0, "USD": 90.0, "EUR": 100.0, "KZT": 0.18}  # учебные курсы

def get_weather(city: str) -> str:
    return WEATHER.get(city.strip().lower(), "нет данных")

def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    rub = amount * RATES_TO_RUB[from_currency.upper()]
    return f"{rub / RATES_TO_RUB[to_currency.upper()]:.2f} {to_currency.upper()}"

PY_TOOLS = {"get_weather": get_weather, "convert_currency": convert_currency}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Текущая погода в городе.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "Название города, например «Казань»"}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "convert_currency",
        "description": "Пересчитать сумму из одной валюты в другую. Коды валют: RUB, USD, EUR, KZT.",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "number"},
            "from_currency": {"type": "string", "enum": ["RUB", "USD", "EUR", "KZT"]},
            "to_currency": {"type": "string", "enum": ["RUB", "USD", "EUR", "KZT"]}},
            "required": ["amount", "from_currency", "to_currency"]}}},
]
```

## Простой агент с записью траектории

Агентный цикл простой: спрашиваем модель. Если она попросила инструменты, выполняем их, возвращаем результаты и спрашиваем снова, пока модель не ответит текстом. Каждый вызов пишем в `ToolCall`, именно по этой записи потом пройдутся метрики.

```python
from deepeval.test_case import ToolCall

def run_agent(question: str, max_steps: int = 4) -> tuple[str, list[ToolCall]]:
    messages = [
        {"role": "system", "content": "Ты помощник путешественника. Для погоды и валют всегда используй инструменты."},
        {"role": "user", "content": question},
    ]
    calls: list[ToolCall] = []
    for _ in range(max_steps):
        msg = app_chat(messages, tools=TOOLS, tool_choice="auto", temperature=0)
        if not msg.tool_calls:                    # модель ответила текстом — цикл закончен
            return msg.content or "", calls

        # Сохраняем в историю запрос модели на вызов инструментов…
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls]})

        # …выполняем каждый вызов и возвращаем результат модели.
        for tc in msg.tool_calls:
            args = {}
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("аргументы должны быть JSON-объектом")
                output = PY_TOOLS[tc.function.name](**args)
            except Exception as e:                # неверные аргументы — тоже результат, его видит модель
                output = f"ошибка: {e}"
                if not isinstance(args, dict):
                    args = {}
            calls.append(ToolCall(name=tc.function.name, input_parameters=args, output=output))
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(output)})
    return "Не удалось завершить за отведённое число шагов.", calls

answer, calls = run_agent("Какая погода в Казани?")
print(answer)
for c in calls:
    print(" ", c.name, c.input_parameters, "→", c.output)
```

## Тест-кейсы с ожидаемыми инструментами

В `expected_tools` перечисляем, какие вызовы должны были случиться. Последний вопрос — проверка на сдержанность: на «привет» агент не должен лезть ни в какие инструменты.

```python
from deepeval.test_case import LLMTestCase

DATA = [
    ("Какая погода в Казани?",
     [ToolCall(name="get_weather", input_parameters={"city": "Казань"})]),
    ("Сколько будет 100 евро в тенге?",
     [ToolCall(name="convert_currency", input_parameters={"amount": 100, "from_currency": "EUR", "to_currency": "KZT"})]),
    ("Еду в Сочи с 50 долларами. Какая там погода и сколько это в рублях?",
     [ToolCall(name="get_weather", input_parameters={"city": "Сочи"}),
      ToolCall(name="convert_currency", input_parameters={"amount": 50, "from_currency": "USD", "to_currency": "RUB"})]),
    ("Привет! Ты кто?", []),
]

cases = []
for question, expected in DATA:
    answer, calls = run_agent(question)
    cases.append(LLMTestCase(input=question, actual_output=answer, tools_called=calls, expected_tools=expected))
```

## Метрики

По умолчанию `ToolCorrectnessMetric` сверяет только **имена** вызванных инструментов. Через `evaluation_params` можно добавить сравнение аргументов, но точное совпадение аргументов штука хрупкая: `"Казань"` и `"казань"` для неё уже разные города. Для аргументов лучше смысловая оценка судьи, то есть `ArgumentCorrectnessMetric`.

```python
from deepeval.metrics import ToolCorrectnessMetric, ArgumentCorrectnessMetric

tool_names = ToolCorrectnessMetric(model=judge, threshold=1.0)
arguments = ArgumentCorrectnessMetric(model=judge, threshold=0.8)

for case in cases:
    print(case.input)
    print("   вызовы:", [(c.name, c.input_parameters) for c in case.tools_called])
    tool_names.measure(case)
    show(tool_names, "   Инструменты")
    if case.tools_called:                 # аргументы оцениваем, только если вызовы были
        arguments.measure(case)
        show(arguments, "   Аргументы")
```

## Оценка выбора инструмента

Передай метрике `available_tools` — список всех доступных инструментов, — и судья дополнительно оценит, был ли выбор оправдан с учётом альтернатив. Итоговый балл — минимум из детерминированной проверки и оценки судьи, то есть выезжать на одной из двух не выйдет.

```python
available = [ToolCall(name=t["function"]["name"], description=t["function"]["description"]) for t in TOOLS]

selection = ToolCorrectnessMetric(model=judge, available_tools=available, threshold=0.8)
selection.measure(cases[2])
show(selection, "С учётом альтернатив")
```

## Проверки кодом для траектории

Часть свойств траектории проще и надёжнее проверить кодом: число шагов, отсутствие повторных одинаковых вызовов, отсутствие ошибок инструментов. Опять наше правило: что можно кодом, то кодом.

```python
def trajectory_checks(case: LLMTestCase) -> dict[str, bool]:
    calls = case.tools_called or []
    signatures = [(c.name, json.dumps(c.input_parameters, sort_keys=True, ensure_ascii=False)) for c in calls]
    return {
        "не больше 3 вызовов": len(calls) <= 3,
        "без повторов": len(signatures) == len(set(signatures)),
        "без ошибок инструментов": not any(str(c.output).startswith("ошибка") for c in calls),
    }

for case in cases:
    print(case.input, trajectory_checks(case))
```

## Простыми словами

У агента проверяют не только ответ, но и путь к нему. Имена вызванных инструментов сравниваются детерминированно, уместность аргументов оценивает судья. Число шагов, повторы и ошибки инструментов проще всего ловить обычным кодом.

## Упражнение

1. Добавь инструмент `get_exchange_rate(currency)` и вопрос, на который подходят оба валютных инструмента. Как поведёт себя `ToolCorrectnessMetric` с `available_tools`?
2. Найди формулировку вопроса, на которой агент передаёт неверный код валюты. Поймает ли это `ArgumentCorrectnessMetric`?
3. Убери из системного промпта «всегда используй инструменты» и посмотри, как часто агент начнёт отвечать по памяти.

## Критерий освоения

Ты можешь записать траекторию агента в `tools_called`, сравнить её с ожидаемой и объяснить, какие свойства траектории проверять кодом, а какие судьёй.

[← Урок 4](04-rag.md) · [Урок 6. Многошаговые диалоги →](06-dialogi.md)
