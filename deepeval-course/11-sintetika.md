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

Нельзя оценивать приложение на тех же вопросах, на которых его отлаживали: оно их уже знает наизусть. Синтетика помогает расширить покрытие, но эталоны, которые сочинила модель, обязательно смотрит человек. Возьмём вымышленные документы, порежем их на контексты и нагенерим golden-примеры без отдельного embedding API.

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

Для большого набора файлов есть `generate_goldens_from_docs`: он сам выбирает контексты, но тянет дополнительные пакеты для разбора документов и embeddings. Если у тебя один Groq, подсунь свою embedding-модель вместо OpenAI. Подробности в [документации по генерации из документов](https://deepeval.com/docs/synthesizer-generate-from-docs).

### Опционально: генерация прямо из файлов с Ollama

Для локального запуска поставь `chromadb langchain-core langchain-community langchain-text-splitters ollama`, подними Ollama и скачай `nomic-embed-text` командой `ollama pull nomic-embed-text`. Блок необязательный и по умолчанию выключен. Groq здесь только судья и генератор, а embeddings считаются у тебя на машине.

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

Прежде чем тащить кандидатов в golden-набор: сверяем ответ с источником, выкидываем дубликаты, подмешиваем сложные и безответные вопросы, делим dev и holdout по документам. Метрику, порог и промпт подбираем только на dev, на holdout не подглядываем. Синтетику маркируем, а отчёт по ней считаем отдельно от реальных обезличенных кейсов.

## Упражнение

Добавь документы с конфликтующими правилами и проверь, замечает ли ручная проверка неоднозначные эталоны.

## Критерий освоения

Ты умеешь генерировать, фильтровать и сохранять кандидатов и не принимаешь синтетический ответ за истину.

[← Урок 10](10-pamyat.md) · [Далее →](12-kalibrovka.md)
