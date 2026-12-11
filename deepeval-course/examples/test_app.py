"""Регрессионные тесты помощника «Быстрокат» (урок 7).

Запуск из папки deepeval-course:

    deepeval test run examples/test_app.py

Каждый «золотой» пример из goldens.json превращается в отдельный тест pytest:
приложение отвечает на вопрос, а assert_test проверяет ответ метриками.
"""

import pathlib
import re
import sys

import pytest

# evals_ru.py лежит уровнем выше — добавляем папку курса в путь импорта.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from deepeval import assert_test
from deepeval.dataset import EvaluationDataset
from deepeval.metrics import BaseMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evals_ru import app_llm, judge

KB = """Правила вымышленного сервиса «Быстрокат» (аренда самокатов):
- Минута аренды стоит 9 рублей, старт поездки — 50 рублей.
- Завершить поездку можно только на парковке, отмеченной в приложении.
- Штраф за парковку вне зоны — 500 рублей.
- Пользоваться сервисом можно с 18 лет.
- Поддержка работает круглосуточно в чате приложения."""

SYSTEM = (
    "Ты помощник сервиса аренды самокатов. Отвечай только по правилам ниже, одним-двумя предложениями. "
    "Если в правилах нет ответа, прямо скажи, что информации нет, и предложи написать в поддержку.\n" + KB
)


class RussianAnswerMetric(BaseMetric):
    """Ответ написан по-русски: доля кириллицы среди всех букв не ниже порога."""

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        letters = re.findall(r"[^\W\d_]", test_case.actual_output or "")
        cyr = sum(1 for ch in letters if "а" <= ch.lower() <= "я" or ch.lower() == "ё")
        self.score = cyr / len(letters) if letters else 0.0
        self.success = self.score >= self.threshold
        self.reason = f"Кириллица: {self.score:.0%} букв (порог {self.threshold:.0%})."
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "Ответ на русском"


correctness = GEval(
    name="Верность",
    evaluation_steps=[
        "Сравни факты в actual_output с expected_output: числа, суммы, условия, возраст.",
        "Противоречие эталону — серьёзная ошибка.",
        "Если эталон говорит, что информации нет, а ответ уверенно что-то утверждает, — это ошибка.",
        "Разные формулировки одного и того же факта ошибкой не считаются.",
    ],
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    model=judge,
    threshold=0.7,
)

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file(str(pathlib.Path(__file__).with_name("goldens.json")))


@pytest.mark.parametrize("golden", dataset.goldens, ids=[f"q{i}" for i in range(len(dataset.goldens))])
def test_bystrokat(golden):
    answer = app_llm(golden.input, system=SYSTEM, temperature=0)
    case = LLMTestCase(input=golden.input, actual_output=answer, expected_output=golden.expected_output)
    assert_test(case, [correctness, RussianAnswerMetric()])
