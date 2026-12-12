# Итоговый практикум. AGS и Court Monitor

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/14-praktikum.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/14-praktikum.ipynb) · [К модулю](index.md)

Все документы, имена и результаты ниже вымышлены. Это шаблоны, чтобы подключать приложения через тестовые адаптеры, а не готовые тесты настоящих репозиториев. И не отправляй реальные персональные данные на внешний API, даже не думай.

## AGS: юридический RAG

Разбей тест на этапы: выбор уточняющего вопроса, поиск документа, ответ, ссылки. Пример с вымышленной инструкцией позволяет проверить retrieval без единого юридического утверждения.

```python
import re

docs = {
    "d1": "Учебное правило: заявление A подаётся после получения уведомления B.",
    "d2": "Учебное правило: справки C выдаются по записи.",
}
ags_cases = [
    {"id": "a1", "question": "Когда подавать заявление A?", "required_ids": {"d1"},
     "retrieved_ids": ["d2", "d1"], "answer": "После получения уведомления B [d1]."},
    {"id": "a2", "question": "Каков срок подачи заявления A?", "required_ids": {"d1"},
     "retrieved_ids": ["d1"], "answer": "Срок в источнике не указан [d1]."},
]
for case in ags_cases:
    ids = set(case["retrieved_ids"])
    citations = set(re.findall(r"\[(d\d+)\]", case["answer"]))
    assert case["required_ids"] <= ids
    assert citations and citations <= ids
    print(case["id"], "источники найдены; ссылки существуют")
```

Ссылка в ответе ещё не доказывает, что источник подтверждает именно это утверждение. Добавь Faithfulness и GEval с эталонным ответом. Для уточняющих вопросов заведи отдельные golden-сценарии: какие входные данные нужны, сколько уточнений допустимо, нельзя ли делать вывод раньше времени, как правильно закончить диалог.

## Court Monitor: извлечение и разрешение неоднозначностей

Структурированный результат проверяй отдельно от смысловой оценки. Например, совпало ФИО — это ещё не значит, что это тот же человек, мало ли Ивановых. Если сведений не хватает, безопасный ожидаемый результат — «неопределённо», а не уверенное совпадение.

```python
from typing import Literal
from pydantic import BaseModel

class Decision(BaseModel):
    verdict: Literal["match", "different", "uncertain"]
    evidence_ids: list[str]

samples = [
    {"id": "c1", "available": {"record-1", "record-2"}, "expected": "uncertain",
     "actual": {"verdict": "uncertain", "evidence_ids": ["record-1", "record-2"]}},
    {"id": "c2", "available": {"record-3"}, "expected": "different",
     "actual": {"verdict": "different", "evidence_ids": ["record-3"]}},
]
for sample in samples:
    decision = Decision.model_validate(sample["actual"])
    assert decision.verdict == sample["expected"]
    assert decision.evidence_ids and set(decision.evidence_ids) <= sample["available"]
```

Отдельная метрика судьи проверяет, правда ли перечисленные доказательства обосновывают выбранный вердикт. А для извлечённых дат, номеров и статусов лучше точные проверки кодом: судью туда не зови.

## Как превратить это в regression suite

1. Сохраняй стабильный ID golden, версию документов и человеческий эталон. Раздели dev и holdout.
2. Подключи настоящий retriever, генератор или классификатор через тестовый адаптер и используй изолированные тестовые данные.
3. Проверки схем, ссылок и инвариантов гоняй всегда. Смысловые метрики с судьёй запускай отдельно.
4. Записывай версии промпта, модели, судьи, scores, reasons и статус инфраструктурных ошибок.
5. При критических регрессиях блокируй релиз. Опасную ошибку не разбавляй средним по куче хороших ответов, так нельзя.

## Критерий освоения

Ты умеешь описать эталон и критерий каждой стадии, найти, где именно сломалось, и добавить новый regression case после найденного дефекта. Вот теперь ты не новичок.

[← Урок 13](13-dag-arena.md) · [К модулю](index.md)
