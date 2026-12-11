# Модуль «DeepEval на практике»

Практический модуль курса [LLM Evals](../README.md) о тестировании LLM-приложений и агентов с помощью [DeepEval](https://github.com/confident-ai/deepeval). Все примеры работают на бесплатном [Groq](https://console.groq.com): одна модель играет роль тестируемого приложения, другая, более сильная, выступает судьёй.

Каждый урок — это страница, которую можно читать здесь, и ноутбук, который можно запустить в Colab или локально.

## Уроки

1. [Основы: тест-кейс, метрика, судья](01-osnovy.md). Проверки кодом и проверки судьёй, адаптер Groq, первая метрика.
2. [Качество ответа и GEval](02-geval.md). Свои критерии, явные шаги оценки, рубрика, шум судьи.
3. [Тестирование промптов](03-prompty.md). Сравнение версий промпта на общем наборе, `evaluate()`, лимиты Groq.
4. [Тестирование RAG](04-rag.md). Метрики поиска и генерации, диагностика «где ломается».
5. [Инструменты и агенты](05-instrumenty.md). Траектория агента, `ToolCorrectnessMetric`, `ArgumentCorrectnessMetric`.
6. [Многошаговые диалоги](06-dialogi.md). Память, роль, свой критерий для всего разговора.
7. [Датасеты, свои метрики и CI](07-ci.md). Golden-примеры, своя метрика, pytest и GitHub Actions.

## Как запустить

**В Colab.** Откройте ссылку «Открыть ноутбук в Colab» в начале урока, добавьте секрет `GROQ_API_KEY` (значок ключа на левой панели) и выполните ячейки по порядку.

**Локально:**

```text
git clone https://github.com/megannnn98/project-llm-evals
cd project-llm-evals/deepeval-course
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=gsk_..." > .env
jupyter lab
```

Модели меняются переменными окружения `APP_MODEL` (по умолчанию `llama-3.1-8b-instant`) и `JUDGE_MODEL` (по умолчанию `llama-3.3-70b-versatile`). Код проверен на DeepEval 4.3.7.

## Файлы

- `evals_ru.py` — общий модуль: адаптер-судья `GroqJudge`, вызов тестируемой модели `app_llm`, печать результата `show`.
- `NN-*.md` — страницы уроков; ноутбуки `NN-*.ipynb` собраны из них с помощью [jupytext](https://jupytext.readthedocs.io).
- `examples/` — регрессионные тесты pytest, golden-датасет и пример workflow GitHub Actions к уроку 7.

## Благодарности

Структура тем модуля навеяна бесплатным курсом SharadhaAI [«Testing LLM Apps & Agents with DeepEval»](https://learn.sharadhaai.com/deepeval/00-foundations/). Тексты, примеры и код этого модуля написаны заново.
