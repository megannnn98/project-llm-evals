# Модуль «DeepEval на практике»

[← Все курсы Academy](https://github.com/megannnn98-academy)

Практический модуль курса [LLM Evals](../README.md): учимся тестировать LLM-приложения и агентов с помощью [DeepEval](https://github.com/confident-ai/deepeval). Примеры крутятся на [Groq](https://console.groq.com): одна модель изображает тестируемое приложение, другая, посильнее, сидит в судьях.

Каждый урок — это страница, которую можно просто читать, и ноутбук, который можно запустить в Colab или у себя на машине. Читай, запускай, ломай.

## Уроки

1. [Основы: тест-кейс, метрика, судья](01-osnovy.md). Проверки кодом и проверки судьёй, адаптер Groq, первая метрика.
2. [Качество ответа и GEval](02-geval.md). Свои критерии, явные шаги оценки, рубрика, шум судьи.
3. [Тестирование промптов](03-prompty.md). Сравнение версий промпта на общем наборе, `evaluate()`, лимиты Groq.
4. [Тестирование RAG](04-rag.md). Метрики поиска и генерации, диагностика «где ломается».
5. [Инструменты и агенты](05-instrumenty.md). Траектория агента, `ToolCorrectnessMetric`, `ArgumentCorrectnessMetric`.
6. [Многошаговые диалоги](06-dialogi.md). Память, роль, свой критерий для всего разговора.
7. [Датасеты, свои метрики и CI](07-ci.md). Golden-примеры, своя метрика, pytest и GitHub Actions.

8. [Агенты и трассировка](08-tracing.md). Trace, span, компонентные метрики.
9. [Несколько допустимых траекторий](09-traektorii.md). Инварианты и конечное состояние.
10. [Тестирование памяти](10-pamyat.md). Обновление, удаление, изоляция и poisoning.
11. [Синтетические датасеты](11-sintetika.md). Synthesizer, фильтрация и holdout.
12. [Калибровка LLM-судьи](12-kalibrovka.md). Разметка, ошибки FP/FN и подбор порога.
13. [DAGMetric и ArenaGEval](13-dag-arena.md). Ветвление и сравнение конкурентов.

[Итоговый практикум: AGS и Court Monitor](14-praktikum.md) — применение к юридическому RAG и извлечению структурированных данных.

## Как запустить

**В Colab.** Жми ссылку «Открыть ноутбук в Colab» в начале урока, добавляй секрет `GROQ_API_KEY` (значок ключа на левой панели) и гони ячейки по порядку. Пока PR не влит, бери [ноутбуки из ветки deepeval-course](https://github.com/megannnn98/project-llm-evals/tree/deepeval-course/deepeval-course): открой нужный файл в Colab, выбрав эту ветку. Хочешь проверить другую ветку — задай COURSE_REF до первой ячейки.

**Локально:**

```text
git clone https://github.com/megannnn98/project-llm-evals
cd project-llm-evals/deepeval-course
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=gsk_..." > .env
jupyter lab
```

Модели меняются переменными окружения `APP_MODEL` (по умолчанию `llama-3.1-8b-instant`) и `JUDGE_MODEL` (по умолчанию `llama-3.3-70b-versatile`). DeepEval прибит гвоздями к версии 4.3.7. Какие модели доступны и сколько бесплатных запросов дадут, решает провайдер, не мы. Оценки настоящего Groq проверяй со своим ключом: офлайн-тесты про качество судьи ничего не скажут.

## Проверки без API-ключа

```text
python -m pytest -q tests
```

Офлайн-тесты проверяют JSON-контракт адаптера на заглушках, повтор запроса, синхронизацию Markdown с ноутбуками и кодовые метрики. Хочешь прогнать на живой модели — задай ключ и запусти `deepeval test run examples/test_app.py`. Офлайн-часть крутится ещё и в GitHub Actions.

Поправил страницу — обнови ноутбук через `jupytext --to ipynb NN-topic.md`. И не оставляй в ячейках API-ключи, чужие данные и вывод с секретами. Потом будет мучительно больно.

## Файлы

- `evals_ru.py` — общий модуль: адаптер-судья `GroqJudge`, вызов тестируемой модели `app_llm`, печать результата `show`.
- `NN-*.md` — страницы уроков; ноутбуки `NN-*.ipynb` собраны из них с помощью [jupytext](https://jupytext.readthedocs.io).
- `examples/` — регрессионные тесты pytest, golden-датасет и пример workflow GitHub Actions к уроку 7.

## Благодарности

Структура тем модуля навеяна бесплатным курсом SharadhaAI [«Testing LLM Apps & Agents with DeepEval»](https://learn.sharadhaai.com/deepeval/00-foundations/). Тексты, примеры и код этого модуля написаны заново.
