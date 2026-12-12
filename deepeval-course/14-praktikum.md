# Итоговый практикум. AGS и Court Monitor

[Открыть ноутбук в Colab](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/main/deepeval-course/14-praktikum.ipynb) · [Colab: версия PR](https://colab.research.google.com/github/megannnn98/project-llm-evals/blob/deepeval-course/deepeval-course/14-praktikum.ipynb) · [К модулю](index.md)

Все документы, имена и результаты ниже вымышлены. Это шаблоны для подключения приложений через их тестовые адаптеры, а не тесты настоящих репозиториев. Не отправляйте реальные персональные данные на внешний API.

## AGS: юридический RAG

Разбейте тест на этапы: выбор уточняющего вопроса, поиск документа, ответ, ссылки. Пример с вымышленной инструкцией позволяет проверить retrieval без юридических утверждений.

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

Наличие ссылки не доказывает, что источник подтверждает конкретное утверждение: дополнительно используйте Faithfulness и GEval с эталонным ответом. Для уточняющих вопросов заведите отдельные golden-сценарии: необходимые входные данные, допустимое число уточнений, запрет преждевременного вывода, правильное завершение.

## Court Monitor: извлечение и разрешение неоднозначностей

Проверяйте структурированный результат отдельно от смысловой оценки. Например, совпадение ФИО не доказывает идентичность человека. Если сведений недостаточно, безопасный ожидаемый результат — «неопределённо», а не уверенное совпадение.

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

Отдельная метрика судьи проверяет, действительно ли перечисленные доказательства обосновывают выбранный вердикт. Для извлечённых дат, номеров и статусов предпочтительны точные проверки кода.

## Как превратить это в regression suite

1. Сохраняйте стабильный ID golden, версию документов и человеческий эталон. Разделите dev и holdout.
2. Подключите настоящий retriever, генератор или классификатор через тестовый адаптер; используйте изолированные тестовые данные.
3. Всегда запускайте проверки схем, ссылок и инвариантов. Отдельно запускайте смысловые метрики с судьёй.
4. Сохраняйте версии промпта, модели, судьи, scores, reasons и статус инфраструктурных ошибок.
5. Блокируйте релиз при критических регрессиях. Не усредняйте опасные ошибки с несколькими хорошими ответами.

## Критерий освоения

Вы умеете описать эталон и критерий каждой стадии, локализовать причину ошибки и добавить новый regression case после обнаруженного дефекта.

[← Урок 13](13-dag-arena.md) · [К модулю](index.md)
