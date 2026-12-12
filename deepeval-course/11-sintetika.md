# DeepEval, урок 11. Синтетические датасеты

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/11-sintetika.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/11-sintetika.ipynb) · [К модулю](index.md)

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

## Откуда брать примеры

Нельзя оценить приложение только на вопросах, которыми его отлаживали. Синтетика помогает расширить покрытие, но созданные моделью эталоны требуют проверки человеком. Возьмём вымышленные документы, разобьём их на контексты и сгенерируем golden-примеры без отдельного embedding API.

```python
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import StylingConfig
from deepeval.dataset import EvaluationDataset

documents = {
    "policy.md": ["Срок возврата — 14 календарных дней.", "Для возврата необходимо предъявить чек."],
    "delivery.md": ["Доставка занимает 3–5 рабочих дней.", "Самовывоз бесплатный."],
}
synth = Synthesizer(
    model=judge, async_mode=False,
    styling_config=StylingConfig(
        scenario="Вопросы клиентов вымышленного магазина.",
        task="Составлять вопросы, ответы на которые следуют из предоставленных правил.",
        input_format="Вопрос на русском языке.",
        expected_output_format="Короткий ответ по документу на русском.",
    ),
)
goldens = synth.generate_goldens_from_contexts(
    contexts=list(documents.values()), source_files=list(documents),
    max_goldens_per_context=1, include_expected_output=True,
)
for golden in goldens:
    print(golden.input, "→", golden.expected_output, "|", golden.source_file)
```

Для большого набора файлов есть `generate_goldens_from_docs`: он сам выбирает контексты, требует дополнительные пакеты для разбора документов и embeddings. Передавайте свою embedding-модель вместо OpenAI, если у вас только Groq. См. [документацию генерации из документов](https://deepeval.com/docs/synthesizer-generate-from-docs).

### Опционально: генерация прямо из файлов с Ollama

Для запуска локально установите `chromadb langchain-core langchain-community langchain-text-splitters ollama`, поднимите Ollama и скачайте `nomic-embed-text` с помощью `ollama pull nomic-embed-text`. Этот необязательный блок оставлен выключенным по умолчанию: Groq используется только как судья и генератор, embeddings вычисляются локально.

```python
if os.getenv("RUN_FROM_DOCS") == "1":
    from deepeval.models import OllamaEmbeddingModel
    from deepeval.synthesizer.config import ContextConstructionConfig

    folder = pathlib.Path("data/synthetic_docs")
    folder.mkdir(parents=True, exist_ok=True)
    for name, fragments in documents.items():
        (folder / name).write_text("\n".join(fragments), encoding="utf-8")
    config = ContextConstructionConfig(
        embedder=OllamaEmbeddingModel(model="nomic-embed-text"),
        critic_model=judge, max_contexts_per_document=1,
    )
    from_docs = synth.generate_goldens_from_docs(
        document_paths=[str(folder / name) for name in documents],
        context_construction_config=config, max_goldens_per_context=1,
    )
    print("Кандидатов из файлов:", len(from_docs))
```

## Отбор и хранение

```python
# Машинная фильтрация — только предварительная, не подтверждение правильности.
unique = {}
for golden in goldens:
    key = golden.input.strip().casefold()
    if key and golden.expected_output and golden.context:
        unique.setdefault(key, golden)

candidate_dataset = EvaluationDataset(goldens=list(unique.values()))
if unique:
    print(candidate_dataset.save_as(file_type="json", directory="data", file_name="synthetic_candidates"))
```

Перед переносом в golden-набор: проверяем ответ по источнику, убираем дубликаты, добавляем сложные и безответные вопросы, разделяем dev и holdout по документам. Метрику, порог и промпт подбираем только на dev. Синтетику маркируем и отчёт по ней считаем отдельно от реальных обезличенных кейсов.

## Упражнение

Добавьте документы с конфликтующими правилами и проверьте, выявляет ли ручная проверка неоднозначные эталоны.

## Критерий освоения

Вы умеете генерировать, фильтровать и сохранять кандидатов, не принимая синтетический ответ за истину.

[← Урок 10](10-pamyat.md) · [Далее →](12-kalibrovka.md)
