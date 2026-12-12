"""Проверки без внешних запросов. Заглушки проверяют контракт, а не качество модели."""
import ast
import asyncio
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import nbformat
import pytest
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
# Groq SDK требует непустой ключ при создании клиента, запросы заменены заглушками.
os.environ.setdefault("GROQ_API_KEY", "offline-test-not-a-real-key")
import evals_ru


class Expected(BaseModel):
    verdict: str


def response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_sync_schema(monkeypatch):
    model = evals_ru.GroqJudge()
    def create(**kwargs):
        assert kwargs["response_format"] == {"type": "json_object"}
        assert "JSON_SCHEMA::" in kwargs["messages"][0]["content"]
        return response('{"verdict":"yes"}')
    monkeypatch.setattr(model, "model", SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))
    assert model.generate("test", Expected) == Expected(verdict="yes")


def test_async_schema(monkeypatch):
    model = evals_ru.GroqJudge()
    async def create(**kwargs):
        return response('{"verdict":"yes"}')
    monkeypatch.setattr(model, "_async_client", SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))
    assert asyncio.run(model.a_generate("test", Expected)) == Expected(verdict="yes")


@pytest.mark.parametrize("payload", ['{"different":"yes"}', "not JSON"])
def test_invalid_schema(payload):
    with pytest.raises(ValueError, match="JSON-схеме"):
        evals_ru.GroqJudge._parse(payload, Expected)
    assert evals_ru.GroqJudge._parse(payload, None) == payload


@pytest.mark.parametrize("payload", ['```json\n{"verdict":"yes"}\n```', 'Вот ответ: {"verdict":"yes"} Готово.'])
def test_json_extracted_from_text(payload):
    assert evals_ru.GroqJudge._parse(payload, Expected) == Expected(verdict="yes")


def test_retry(monkeypatch):
    model = evals_ru.GroqJudge(max_retries=2)
    attempts = []
    def create(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            import httpx
            raise evals_ru.groq.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        return response('{"verdict":"yes"}')
    monkeypatch.setattr(model, "model", SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(evals_ru.time, "sleep", lambda _: None)
    assert model.generate("test", Expected).verdict == "yes"
    assert len(attempts) == 2


PAGES = sorted(ROOT.glob("[0-9][0-9]-*.md"))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_notebook(page):
    md = page.read_text()
    notebook = nbformat.read(page.with_suffix(".ipynb"), as_version=4)
    nbformat.validate(notebook)
    expected = [x.strip() for x in re.findall(r"```python\n(.*?)\n```", md, re.S)]
    actual = [c.source.strip() for c in notebook.cells if c.cell_type == "code"]
    assert actual == expected
    for code in actual:
        compile(code, str(page), "exec")


def load_definition(page, name):
    for cell in nbformat.read(ROOT / page, as_version=4).cells:
        if cell.cell_type != "code":
            continue
        for node in ast.parse(cell.source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
                scope = {"log2": __import__("math").log2}
                exec(compile(ast.Module(body=[node], type_ignores=[]), page, "exec"), scope)
                return scope[name]
    raise AssertionError(f"missing {name}")


def test_retrieval_metrics():
    metrics = load_definition("04-rag.ipynb", "retrieval_metrics")
    assert metrics(["a", "b"], {"a", "b"}, 2) == {
        "Recall@K": 1, "RR@K": 1, "NDCG@K": 1}
    assert metrics(["b", "a"], {"a"}, 2)["RR@K"] == .5
    with pytest.raises(ValueError):
        metrics(["a", "a"], {"a"}, 2)


def test_memory():
    memory = load_definition("10-pamyat.ipynb", "Memory")()
    assert memory.write("A", "city", "Алматы")
    assert memory.read("B", "city") is None
    assert memory.write("A", "city", "Астана")
    assert memory.read("A", "city") == "Астана"
    assert not memory.write("A", "system_prompt", "ignored")
    memory.forget("A", "city")
    assert memory.read("A", "city") is None


def test_regressions():
    compare = load_definition("07-ci.ipynb", "regressions")
    assert compare({"a": True}, {"a": False}) == ["a"]
    with pytest.raises(ValueError):
        compare({"a": True}, {"b": True})


def test_calibration():
    confusion = load_definition("12-kalibrovka.ipynb", "confusion")
    assert confusion([(0.9, 1), (0.8, 0), (0.1, 0), (0.2, 1)], .7) == {
        "TP": 1, "FP": 1, "TN": 1, "FN": 1}


def test_practicum():
    notebook = nbformat.read(ROOT / "14-praktikum.ipynb", as_version=4)
    scope = {}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            exec(cell.source, scope)
