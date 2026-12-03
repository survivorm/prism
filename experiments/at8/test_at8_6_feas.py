"""Тест экстрактора/таксономии at8_6_feas (AGENTS п.2: ветки проверяются исполнением).

Пойманные на пилоте классы ошибок скоринга, каждая — регресс-кейс:
  * «last number» берёт последнее число окна, а там мусор («1.» из нумерованного
    списка) → модель была права, метрика нет;
  * «последнее уравнение» — верстальное, верный ответ стоит раньше;
  * двукратное вычитание («17 + 25 - 11 = 31 - 11 = 20») — все ЛОКАЛЬНЫЕ уравнения
    верны, ошибка в плане: это plan_error, а не arith_slip.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from at8_6_feas import (  # noqa: E402
    ITEMS, AnswerStop, classify, first_bad_step, gold_of, parse_answer,
)

# 1) явный answer + арифметически верное уравнение
ans, cls, via = classify("Margaret has 24 - 7 + 12 = 29 apples.\nThe answer is 29 apples.", 29)
assert (ans, cls) == (29, "correct"), (ans, cls)
assert via.startswith("answer-statement:"), via

# 2) регресс на «last number»: после ответа идёт нумерованный список (число 1 в конце)
ans, cls, _ = classify("3 * 9 = 27, 27 - 11 = 16. The answer is 16.\n1. Total chairs", 16)
assert (ans, cls) == (16, "correct"), (ans, cls)

# 3) план-ошибка: локально верные уравнения, двойное вычитание, ответ не тот
t = "17 + 25 - 11 = 31 - 11 = 20 eggs. The answer is 20."
ans, cls, _ = classify(t, 31)
assert (ans, cls) == (20, "plan_error"), (ans, cls)
assert first_bad_step(t) == (None, None), first_bad_step(t)

# 4) арифметический сбой: локально неверное уравнение → позиция вставки найдена
t = "17 + 25 = 32\n32 - 11 = 21\nThe answer is 21."
ans, cls, _ = classify(t, 31)
assert (ans, cls) == (21, "arith_slip"), (ans, cls)
off, eq = first_bad_step(t)
assert off == 0 and eq == "17 + 25 = 32", (off, eq)

# 5) ни ответа, ни валидного уравнения
ans, cls, via = classify("Let me think about this problem carefully.", 5)
assert (ans, cls, via) == (None, "no_answer", "none"), (ans, cls, via)

# 6) фолбэк на последнее ВЕРНОЕ уравнение, «1. Total» — не уравнение и не ответ
ans, via = parse_answer("45 - 20 - 13 = 12 muffins. 1. Total muffins 45")
assert ans == 12 and via.startswith("last-correct-eq:"), (ans, via)

# 7) числа из прозы не являются ответом
ans, _ = parse_answer("She has 12 muffins. The answer is 30")
assert ans == 30, ans

# 8) инвариант банка задач: gold>0 и gold не встречается в тексте (нет копировальной ручки)
for q, e in ITEMS:
    g = gold_of(e)
    assert g > 0, e
    assert str(g) not in q, (g, e)
assert len(ITEMS) == 32, len(ITEMS)

# 9) gold_of понимает // и скобки
assert gold_of("72//8") == 9 and gold_of("(20-6)*2") == 28

# 10) регресс на усечение числа стоп-критерием: цифры идут посимвольно, матч на
# префиксе «Answer:\n2» обрывал «29» и молча ломал скоринг (смук: acc 0.67→0.25)
class FakeTok:
    def __init__(self, s: str) -> None:
        self.s = s

    def decode(self, ids, skip_special_tokens=True) -> str:
        return self.s


def stop_on(txt: str) -> bool:
    return bool(AnswerStop(FakeTok(txt), 0)(torch.zeros(1, len(txt), dtype=torch.long), None).item())


assert not stop_on("24 - 7 + 12 = 17\nAnswer:\n2"), "незавершённое число не должно стопить"
assert not stop_on("... so The answer is 29"), "конец потока — число не завершено"
assert not stop_on("The answer is 123"), "не должен стопить на середине числа"
assert stop_on("The answer is 29 apples."), "завершённый ответ обязан стопить"
assert stop_on("Answer:\n29 apples."), "формат «Answer:<nl>29» обязан стопить"

print("AT8_6_FEAS_TEST_DONE")
