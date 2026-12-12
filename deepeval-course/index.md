# Модуль «DeepEval на практике»

[← Все курсы Academy](https://github.com/megannnn98-academy)

Практический модуль курса [LLM Evals](../README.md) о тестировании LLM-приложений и агентов с помощью [DeepEval](https://github.com/confident-ai/deepeval). Основные примеры используют [Groq](https://console.groq.com): одна модель играет роль тестируемого приложения, другая, более сильная, выступает судьёй.

Каждый урок — это страница, которую можно читать здесь, и ноутбук, который можно запустить в Colab или локально.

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

**В Colab.** Откройте ссылку «Открыть ноутбук в Colab» в начале урока, добавьте секрет `GROQ_API_KEY` (значок ключа на левой панели) и выполните ячейки по порядку. До слияния PR используйте [ноутбуки из ветки deepeval-course](https://github.com/megannnn98/project-llm-evals/tree/deepeval-course/deepeval-course); откройте нужный файл в Colab, выбрав эту ветку. Для проверки иной ветки задайте COURSE_REF до первой ячейки.

**Локально:**

```text
git clone https://github.com/megannnn98/project-llm-evals
cd project-llm-evals/deepeval-course
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=gsk_..." > .env
jupyter lab
```

Модели меняются переменными окружения `APP_MODEL` (по умолчанию `llama-3.1-8b-instant`) и `JUDGE_MODEL` (по умолчанию `llama-3.3-70b-versatile`). Зависимость DeepEval зафиксирована на 4.3.7. Доступность моделей и бесплатные квоты зависят от провайдера. Оценки реального Groq отдельно проверяются с вашим ключом; офлайн-проверки не подтверждают качество судьи.

## Проверки без API-ключа

```text
python -m pytest -q tests
```

Офлайн-тесты проверяют JSON-контракт адаптера с заглушками, повтор запроса, синхронизацию Markdown и ноутбуков, а также кодовые метрики. Для прогона с реальной моделью задайте ключ и выполните `deepeval test run examples/test_app.py`. Офлайн-проверки запускаются также в GitHub Actions.

После изменения страницы обновите ноутбук через `jupytext --to ipynb NN-topic.md`. Не сохраняйте API-ключи, пользовательские данные и выводы с секретами в ячейках.

## Файлы

- `evals_ru.py` — общий модуль: адаптер-судья `GroqJudge`, вызов тестируемой модели `app_llm`, печать результата `show`.
- `NN-*.md` — страницы уроков; ноутбуки `NN-*.ipynb` собраны из них с помощью [jupytext](https://jupytext.readthedocs.io).
- `examples/` — регрессионные тесты pytest, golden-датасет и пример workflow GitHub Actions к уроку 7.

## Благодарности

Структура тем модуля навеяна бесплатным курсом SharadhaAI [«Testing LLM Apps & Agents with DeepEval»](https://learn.sharadhaai.com/deepeval/00-foundations/). Тексты, примеры и код этого модуля написаны заново.
