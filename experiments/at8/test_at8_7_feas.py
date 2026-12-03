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
    ITEMS, AnswerStop, classify, eq_visibility, error_position, find_eqs, first_bad_step,
    gold_of, inter_eq_gold, is_usable, n_steps, novel_operands, norm_math, parse_answer,
    position_key,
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

# 11) тот же гард на стороне ЭКСТРАКТОРА (REVIEW R1 #4): число в самом конце
# недоверенной генерации (умерла по бюджету/EOS) может быть обрезано посреди цифр
assert parse_answer("She computes. The answer is 2", trust_tail=False)[0] is None
assert parse_answer("She computes. The answer is 2", trust_tail=False)[1].startswith(
    "answer-tail-ambiguous")
assert parse_answer("She computes. The answer is 2", trust_tail=True)[0] == 2
assert parse_answer("The answer is 29 apples. Then a long tail.")[0] == 29
# усечение уравнения: «= 8» вместо «= 88» не должно становиться спасшим ответом
assert parse_answer("50 - 6*7 = 8", trust_tail=False)[0] is None
assert classify("17 + 25 = 32\nThe answer is 3", 31, trust_tail=False)[1] == "no_answer"

# 12) матчер r1.1: единицы и LaTeX видимы, проза — нет (REVIEW R1 #1)
assert find_eqs("40 pencils - 50 pencils = -10 pencils."), "уравнение с единицами"
assert find_eqs(r"5 \times 8 = 40"), "LaTeX-умножение"
assert find_eqs("3 rows * 9 chairs = 27 chairs"), "единицы с обеих сторон"
assert not find_eqs("Total chairs remaining = 3 rows of 9 chairs."), "проза ≠ уравнение"
assert not find_eqs("To find out how many muffins are left? 1. Total chairs"), "список ≠ ур-е"
assert len(norm_math(r"a $5 \times 8 = 40$ b")) == len(r"a $5 \times 8 = 40$ b"), \
    "нормализация обязана сохранять длину (иначе offset'ы врнут)"
# место считается по «=», а разбирается только вычислимое: LHS «a + 3» не вычислим →
# n_seg=2, n_eq=1 — ровно то метрика и обязана показывать
# метрика видимости: единица счёта — строка; строка «прочитана», если хотя бы одно
# уравнение в ней разобрано (цепочка «Total seats = 4 * 8 = 32» — ОДНО место)
assert eq_visibility("a + 3 = 4") == (1, 0), "невычислимый LHS — место есть, не прочитано"
assert eq_visibility("Total seats = 4 * 8 = 32") == (1, 1), "цепочка = одно место"
assert eq_visibility("a + 3 = 4\n40 pencils - 50 pencils = -10 pencils.") == (2, 1)
assert eq_visibility(r"$$54 \text{ roses} - 17 \text{ roses} = 37 \text{ roses}$$") == (1, 1)

# 13) error_position — три ветки, и у план-ошибки позиция ЕСТЬ (REVIEW R1 #2)
assert error_position("17 + 25 = 32\nso The answer is 21")[0] == "bad_eq"
plan = "40 + 15 + 22 = 77 apples.\nAnswer: 77 apples"          # все ур-я верны, план дурацкий
rule, off, ref = error_position(plan)
assert (rule, ref) == ("before_answer", "Answer: 77") and plan.startswith("40 + 15")
assert off == plan.index("Answer"), "позиция = начало оператора ответа"
assert error_position("let me think about it")[0] == "end_of_text"

# 14) страты и ловушка intermediate==gold (REVIEW R1 #6, #7)
assert n_steps("15*6") == 1 and n_steps("30-3*5") == 2 and n_steps("45-12+7-9") == 3
assert inter_eq_gold("30-3*5", 15), "3*5=15 — реальная подоперация равна gold"
assert not inter_eq_gold("15*6", 90), "однореакционная: единственное ур-е = всё решение"
assert not inter_eq_gold("96-39", 57)
assert classify("3 * 5 = 15", 15, trust_tail=False)[1] == "no_answer", \
    "на недоверенном хвосте обрывок не даёт ложного correct"

# 15) novel_operands ловит «число неоткуда» (i=1 канона: 50 при данных 40 и 9) и честно
# срабатывает на законных числах из слов задачи (dozen=12) — поэтому он ДИАГНОСТИКА
hits = novel_operands("Tom bought 40 pencils and gave 9 away.", "40 - 50 = -10 pencils")
assert hits and hits[0][1] == 50, hits
assert novel_operands("Sara has 3 sheets of 5 stickers.", "3 * 5 = 15") == []
assert novel_operands("Grandma baked 3 dozen muffins.", "3 * 12 = 36"), "dozen→12 — известный ложный класс"

# 16) position_key — позиция сопоставима между разными генерациями (char_offset — нет)
assert position_key("40 + 15 + 22 = 77.\nAnswer: 77 apples") == ("before_answer", 1)
assert position_key("Answer: 77 apples") == ("before_answer", 0)
assert position_key("17 + 25 = 32\nso The answer is 21") == ("bad_eq", 0)

# 17) годность задачи — одно правило на скрипт и на реанализ
assert is_usable(0, 3, 4) and is_usable(0, 4, 4)
assert not is_usable(1, 4, 4), "спасённая ошибка не годится"
assert not is_usable(0, 2, 4), "гуляющая позиция не годится"
assert not is_usable(None, None, 0), "без сэмплов утверждать нечего"

print("AT8_6_FEAS_TEST_DONE")
