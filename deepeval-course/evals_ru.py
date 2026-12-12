"""Общие помощники модуля «DeepEval на практике».

Здесь три вещи:

* ``GroqJudge`` — адаптер, через который любая метрика DeepEval использует
  модель на Groq как судью (LLM-as-a-judge);
* ``app_llm`` — вызов «тестируемого приложения», то есть модели, чьи ответы
  мы оцениваем;
* ``show`` — печать результата метрики одной строкой.

Модуль импортируется из каждого ноутбука: ``from evals_ru import judge, app_llm, show``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import sys
from typing import Any, Optional, Type

import groq
from groq import AsyncGroq, Groq
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv

# DeepEval по умолчанию отправляет анонимную телеметрию. В учебном курсе она не нужна.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
load_dotenv()

from deepeval.models import DeepEvalBaseLLM

# Две разные модели — сознательное решение (см. урок 1).
# Судья должен быть сильнее проверяемой модели, иначе он пропустит её ошибки.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile")
APP_MODEL = os.getenv("APP_MODEL", "llama-3.1-8b-instant")

# Ошибки, которые имеет смысл повторить: лимит запросов (429), сеть, сбой на стороне Groq (5xx).
# Ошибку 400 (например, слишком длинный промпт) повторять бесполезно — она пробрасывается сразу.
RETRYABLE = (groq.RateLimitError, groq.APIConnectionError, groq.InternalServerError)


def get_api_key() -> str:
    """Ищет ключ Groq: переменная окружения → файл .env → секреты Colab → ввод вручную."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:  # файл .env рядом с ноутбуком
        from dotenv import load_dotenv

        load_dotenv()
        key = os.getenv("GROQ_API_KEY")
    except ImportError:
        pass
    if not key:
        try:  # Google Colab: значок ключа слева → секрет GROQ_API_KEY
            from google.colab import userdata  # type: ignore

            key = userdata.get("GROQ_API_KEY")
        except Exception:
            pass
    if not key:
        if os.getenv("CI") or not (sys.stdin.isatty() or "ipykernel" in sys.modules):
            raise RuntimeError("Укажите GROQ_API_KEY в окружении или .env.")
        from getpass import getpass

        key = getpass("Ключ Groq (https://console.groq.com/keys): ").strip()
    if not key:
        raise RuntimeError("Пустой GROQ_API_KEY.")
    os.environ["GROQ_API_KEY"] = key
    return key


def _backoff(attempt: int) -> float:
    """Экспоненциальная пауза: 1, 2, 4, 8, 16, 30, 30… секунд."""
    return min(2**attempt, 30)


class GroqJudge(DeepEvalBaseLLM):
    """Модель на Groq в роли судьи для любых метрик DeepEval.

    Метрика вызывает ``generate(prompt, schema=PydanticКласс)`` и ждёт либо экземпляр
    этого класса при наличии schema, иначе строку. JSON-режим Groq гарантирует только синтаксически
    правильный JSON, но не соответствие схеме. Поэтому мы:

    1. добавляем JSON Schema прямо в текст промпта — модель видит, какие поля нужны;
    2. включаем ``response_format={"type": "json_object"}``;
    3. проверяем ответ pydantic-ом; несоответствие схеме — ошибка оценки,
       а не низкий балл приложения.
    """

    def __init__(self, model: str = JUDGE_MODEL, temperature: float = 0.0, max_retries: int = 6):
        self.model_name = model
        self.temperature = temperature  # 0 — минимум случайности в оценках
        self.max_retries = max_retries
        self._async_client: Optional[AsyncGroq] = None
        super().__init__(model)  # базовый класс вызовет load_model() и сохранит клиент в self.model

    def load_model(self) -> Groq:
        return Groq(api_key=get_api_key(), max_retries=0)

    @property
    def async_client(self) -> AsyncGroq:
        # Асинхронный клиент создаём один раз и переиспользуем:
        # DeepEval запускает метрики параллельно, и новый клиент на каждый вызов — лишние соединения.
        if self._async_client is None:
            self._async_client = AsyncGroq(api_key=get_api_key(), max_retries=0)
        return self._async_client

    # ---------- подготовка запроса и разбор ответа ----------

    def _request(self, prompt: str, schema: Optional[Type[BaseModel]]) -> dict:
        if schema is not None:
            prompt += (
                "\n\nВерни ТОЛЬКО один JSON-объект (без markdown и пояснений), "
                "соответствующий этой JSON-схеме.\nJSON_SCHEMA::"
                + json.dumps(schema.model_json_schema(), ensure_ascii=False)
            )
        kwargs: dict[str, Any] = dict(
            model=self.model_name,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    @staticmethod
    def _parse(text: str, schema: Optional[Type[BaseModel]]):
        if schema is None:
            return text
        # Сначала пробуем ответ как есть, затем вытаскиваем JSON-объект из текста:
        # модели иногда заворачивают его в ```json … ``` или добавляют пояснение.
        candidates = [text or ""]
        start, end = (text or "").find("{"), (text or "").rfind("}")
        if 0 <= start < end:
            candidates.append(text[start : end + 1])
        for candidate in candidates:
            try:
                return schema.model_validate_json(candidate)
            except ValidationError:
                continue
        # Не подошло ни одно — это ошибка оценки, а не низкий балл приложения.
        raise ValueError("Ответ судьи не соответствует ожидаемой JSON-схеме")

    # ---------- интерфейс DeepEvalBaseLLM ----------

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        for attempt in range(self.max_retries):
            try:
                out = self.model.chat.completions.create(**self._request(prompt, schema))
                return self._parse(out.choices[0].message.content, schema)
            except RETRYABLE as exc:
                if attempt + 1 == self.max_retries:
                    raise RuntimeError("Groq: исчерпаны попытки запроса") from exc
                time.sleep(_backoff(attempt))
        raise RuntimeError("Groq не отвечает или упирается в лимиты. Уменьшите параллельность или подождите минуту.")

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        for attempt in range(self.max_retries):
            try:
                out = await self.async_client.chat.completions.create(**self._request(prompt, schema))
                return self._parse(out.choices[0].message.content, schema)
            except RETRYABLE as exc:
                if attempt + 1 == self.max_retries:
                    raise RuntimeError("Groq: исчерпаны попытки запроса") from exc
                await asyncio.sleep(_backoff(attempt))
        raise RuntimeError("Groq не отвечает или упирается в лимиты. Уменьшите параллельность или подождите минуту.")

    def get_model_name(self) -> str:
        return f"Groq/{self.model_name}"


# Один общий судья на весь курс: передавайте его в каждую метрику как model=judge.
judge = GroqJudge()

# Отдельный клиент для тестируемого приложения.
_app_client = Groq(api_key=get_api_key(), max_retries=0)


def app_chat(messages: list[dict], model: str = APP_MODEL, **kwargs):
    """Низкоуровневый вызов тестируемой модели. Возвращает объект сообщения целиком
    (нужно, например, чтобы достать tool_calls в уроке 5)."""
    for attempt in range(6):
        try:
            r = _app_client.chat.completions.create(model=model, messages=messages, **kwargs)
            return r.choices[0].message
        except RETRYABLE as exc:
            if attempt == 5:
                raise RuntimeError("Groq: исчерпаны попытки запроса") from exc
            time.sleep(_backoff(attempt))
    raise RuntimeError("Groq не отвечает или упирается в лимиты.")


def app_llm(user: str, system: Optional[str] = None, model: str = APP_MODEL, **kwargs) -> str:
    """Вызывает проверяемую модель (не судью!) и возвращает текст ответа."""
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return app_chat(messages, model=model, **kwargs).content or ""


def show(metric, label: Optional[str] = None) -> None:
    """Печатает результат уже посчитанной метрики одной строкой."""
    name = label or getattr(metric, "__name__", metric.__class__.__name__)
    score = "—" if metric.score is None else f"{metric.score:.2f}"
    print(f"{name:<30} балл={score}  прошла={metric.is_successful()}  причина={metric.reason}")
