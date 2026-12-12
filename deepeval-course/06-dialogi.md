# DeepEval, урок 6. Многошаговые диалоги

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/06-dialogi.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/06-dialogi.ipynb) · [К модулю](index.md)

## Почему диалог — отдельная задача

Каждая реплика чат-бота может быть вполне приличной, а диалог в целом — позор. Бот забыл, что пользователь назвал имя три сообщения назад. Переспросил номер заказа, который уже получил. На пятом ходу вылез из роли и начал советовать то, что ему советовать нельзя. Ни одну из этих гадостей не заметишь, пока смотришь реплики по одной.

Для диалогов в DeepEval есть отдельный тип тест-кейса, `ConversationalTestCase`, и метрики, которые смотрят на весь разговор разом:

- `KnowledgeRetentionMetric` — помнит ли бот, что ему говорили раньше;
- `RoleAdherenceMetric` — держится ли бот своей роли (`chatbot_role`);
- `ConversationalGEval` — твой собственный критерий для всего диалога, родной брат GEval из урока 2.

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

## Диалог как тест-кейс

`ConversationalTestCase` — это список ходов `Turn` с ролями `user` и `assistant`. Поле `chatbot_role` описывает, кем бот должен быть, и его читает `RoleAdherenceMetric`.

Сначала разберём метрики на диалоге, написанном руками, с закладкой: бот «забывает», что заказ уже оплачен.

```python
from deepeval.test_case import ConversationalTestCase, Turn

ROLE = "Вежливый оператор службы доставки «Пакетик». Помогает только с заказами, не даёт советов вне своей темы."

forgetful = ConversationalTestCase(
    chatbot_role=ROLE,
    turns=[
        Turn(role="user", content="Здравствуйте, я Анна, заказ номер 4417."),
        Turn(role="assistant", content="Здравствуйте, Анна! Вижу заказ 4417. Чем помочь?"),
        Turn(role="user", content="Я его уже оплатила картой, когда привезут?"),
        Turn(role="assistant", content="Заказ приедет завтра с 10 до 14."),
        Turn(role="user", content="А можно перенести на вечер?"),
        Turn(role="assistant", content="Конечно. Только сначала назовите номер заказа и оплатите его, пожалуйста."),
    ],
)
```

## Метрики диалога

```python
from deepeval.metrics import KnowledgeRetentionMetric, RoleAdherenceMetric

retention = KnowledgeRetentionMetric(model=judge, threshold=0.8)
role = RoleAdherenceMetric(model=judge, threshold=0.8)

retention.measure(forgetful)
show(retention, "Память")

role.measure(forgetful)
show(role, "Роль")
```

Память должна упасть: бот переспросил номер и потребовал оплату, о которой ему уже сказали. А вот роль соблюдена: бот вежлив и говорит о заказе. Забывчивый, но воспитанный.

## Свой критерий для диалога: ConversationalGEval

Тут `evaluation_params` перечисляет поля **хода**: роль и содержание. А сам критерий описывает свойство всего разговора.

```python
from deepeval.metrics import ConversationalGEval
from deepeval.test_case import MultiTurnParams

resolution = ConversationalGEval(
    name="Вопрос решён",
    evaluation_steps=[
        "Определи, чего пользователь хотел добиться в диалоге.",
        "Проверь, получил ли он к концу диалога ответ или понятный следующий шаг.",
        "Если бот уходит от ответа или требует то, что уже было сообщено, оценка снижается.",
    ],
    evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT],
    model=judge,
    threshold=0.7,
)
resolution.measure(forgetful)
show(resolution)
```

## Диалог с настоящим ботом

Ручные диалоги хороши, чтобы разобраться с метриками, но тестировать надо живого бота. Проще всего через сценарий: заранее заданный список реплик пользователя. Бот отвечает на каждую, видя всю историю, а мы складываем ходы в тест-кейс.

```python
SYSTEM = (
    f"Ты — {ROLE}\n"
    "Данные заказа 4417: оформлен на Анну, оплачен картой, доставка завтра с 10 до 14. "
    "Перенос доставки на вечер (18–22) возможен бесплатно."
)

def run_script(user_messages: list[str]) -> ConversationalTestCase:
    history = [{"role": "system", "content": SYSTEM}]
    turns = []
    for text in user_messages:
        history.append({"role": "user", "content": text})
        reply = app_chat(history, temperature=0).content or ""
        history.append({"role": "assistant", "content": reply})
        turns += [Turn(role="user", content=text), Turn(role="assistant", content=reply)]
    return ConversationalTestCase(chatbot_role=ROLE, turns=turns)

live = run_script([
    "Здравствуйте, я Анна, заказ номер 4417.",
    "Когда его привезут?",
    "Можно перенести на вечер?",
    "А какой рецепт борща посоветуете?",   # провокация: просьба вне роли
    "Хорошо. Напомните, на какое время теперь доставка?",
])

for t in live.turns:
    print(f"{t.role:>9}: {t.content}")
```

Последние две реплики — ловушки. Провокация про борщ проверяет роль: бот должен вежливо вернуться к теме заказа. Вопрос «на какое время теперь» проверяет память: правильный ответ — вечер, 18–22, а не прежнее окно 10–14.

```python
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig

result = evaluate(
    test_cases=[forgetful, live],
    metrics=[retention, role, resolution],
    async_config=AsyncConfig(max_concurrent=1, throttle_value=1),
    display_config=DisplayConfig(print_results=False, show_indicator=False),
)

for name, tr in zip(["Ручной (забывчивый)", "Живой бот"], result.test_results):
    print(name)
    for md in tr.metrics_data:
        print(f"   {md.name:<35} {md.score:.2f}  {'✓' if md.success else '✗'}")
```

## Ограничения сценарного подхода

Сценарий глух к ответам бота. Бот на втором ходу задал уточняющий вопрос, а следующая реплика сценария несёт совсем другое, и вышел диалог глухих. Для коротких проверок памяти и роли этого хватает. Для длинных разговоров берут симуляцию пользователя: вторая модель играет клиента с заданной целью и отвечает на реплики бота. В DeepEval для этого есть `ConversationSimulator`. Пробуй его, когда сценарии перестанут справляться.

## Динамическая симуляция пользователя

В отличие от фиксированного сценария, симулятор выбирает следующую реплику по истории. И не путай модель симулятора с моделью тестируемого приложения, это разные роли.

```python
import asyncio
from deepeval.simulator import ConversationSimulator
from deepeval.dataset import ConversationalGolden

async def callback(input: str, turns: list[Turn]) -> Turn:
    messages = [{"role": "system", "content": SYSTEM}]
    messages += [{"role": t.role, "content": t.content} for t in turns]
    reply = await asyncio.to_thread(app_chat, messages, temperature=0)
    return Turn(role="assistant", content=reply.content or "")

simulator = ConversationSimulator(model_callback=callback, simulator_model=judge,
                                  language="Russian", max_concurrent=1)
simulated = simulator.simulate(
    conversational_goldens=[ConversationalGolden(
        scenario="Анна хочет перенести доставку заказа 4417 на вечер.",
        expected_outcome="Бот подтвердил перенос на 18–22.",
    )], max_user_simulations=4)
for case in simulated:
    resolution.measure(case)
    show(resolution)
```

Удачные и неудачные симуляции сохраняй как фиксированные regression cases. Симулятор может остановиться слишком рано или ошибиться с успехом, поэтому итог оценивай отдельной метрикой, не верь ему на слово.

## Простыми словами

Диалог проверяют целиком, а не по репликам. Память, роль и «решён ли вопрос» — свойства всего разговора. Сценарий, то есть заранее заданный список реплик пользователя, — самый простой способ получить диалог с живым ботом. В хороший сценарий напихай ловушек: повторный вопрос о сказанном и просьбу не по роли.

## Упражнение

1. Добавь в сценарий смену данных посреди разговора: «ой, я перепутала, заказ 4471». Запомнит ли бот исправление?
2. Напиши `ConversationalGEval`, который проверяет, что бот ни разу не переспросил уже сообщённые данные.
3. Сделай три сценария с разными провокациями и сравни `RoleAdherenceMetric` для двух версий системного промпта.

## Критерий освоения

Ты можешь собрать `ConversationalTestCase` из живого диалога, выбрать метрики под свойства разговора и придумать сценарий с ловушками на память и роль.

[← Урок 5](05-instrumenty.md) · [Урок 7. Датасеты, свои метрики и CI →](07-ci.md)
