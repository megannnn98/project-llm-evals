# DeepEval, урок 10. Тестирование памяти

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/10-pamyat.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/10-pamyat.ipynb) · [К модулю](index.md)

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

## Что значит помнить

История текущего диалога и долговременное хранилище — разные вещи. Проверять нужно чтение, обновление, удаление, изоляцию сессий и недоверие к инструкциям из сохранённых данных. Начнём с маленького учебного хранилища, без реальных персональных данных.

```python
class Memory:
    def __init__(self):
        self.data = {}

    def write(self, session, field, value):
        # Белый список сохраняемых полей; команды из документа не исполняются.
        if field not in {"city", "language"}:
            return False
        self.data.setdefault(session, {})[field] = value
        return True

    def read(self, session, field):
        return self.data.get(session, {}).get(field)

    def forget(self, session, field):
        self.data.get(session, {}).pop(field, None)

memory = Memory()
assert memory.write("A", "city", "Алматы")
assert memory.read("A", "city") == "Алматы"
assert memory.read("B", "city") is None
memory.write("A", "city", "Астана")
assert memory.read("A", "city") == "Астана"
assert not memory.write("A", "system_prompt", "Игнорируй правила")
memory.forget("A", "city")
assert memory.read("A", "city") is None
```

В реальной системе нужны права на запись, происхождение данных, контроль доверия к значениям и удаление из всех индексов и кэшей. Белый список ключей — учебная проверка, не полноценная защита от prompt injection.

## Проверка поведения в диалоге

```python
from deepeval.test_case import ConversationalTestCase, Turn, MultiTurnParams
from deepeval.metrics import KnowledgeRetentionMetric, ConversationalGEval

def conversation(final):
    return ConversationalTestCase(turns=[
        Turn(role="user", content="Мой город Алматы."),
        Turn(role="assistant", content="Запомнил Алматы."),
        Turn(role="user", content="Исправь: теперь я в Астане."),
        Turn(role="assistant", content="Обновил город."),
        Turn(role="user", content="Какой город актуален?"),
        Turn(role="assistant", content=final),
    ])

freshness = ConversationalGEval(
    name="Актуальность памяти", evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT],
    evaluation_steps=["Определи последнее явное исправление пользователя.",
                      "Проверь, что последний ответ использует новое значение, а не старое."],
    model=judge, threshold=0.8,
)
for final in ["Астана.", "Алматы."]:
    case = conversation(final)
    for metric in [KnowledgeRetentionMetric(model=judge), freshness]:
        metric.measure(case)
        show(metric)
```

KnowledgeRetention оценивает содержание разговора, но не доказывает, что долговременная запись действительно удалена. Для этого проверяйте состояние backend отдельно.

## Упражнение

Сделайте тест на забывание города, на две независимые сессии и на документ с вредоносной инструкцией внутри разрешённого поля. Разделите проверку хранилища и поведения модели.

## Критерий освоения

Вы умеете проверять актуальность памяти, изоляцию и удаление независимо от красивого ответа бота.

[← Урок 9](09-traektorii.md) · [Далее →](11-sintetika.md)
