"""Тест экстрактора/таксономии at8_7_feas (AGENTS п.2: ветки проверяются исполнением).

Пойманные на пилоте классы ошибок скоринга, каждая — регресс-кейс:
  * «last number» берёт последнее число окна, а там мусор («1.» из нумерованного
    списка) → модель была права, метрика нет;
  * «последнее уравнение» — верстальное, верный ответ стоит раньше;
  * двукратное вычитание («17 + 25 - 11 = 31 - 11 = 20») — под машиной r1.1 все
    ЛОКАЛЬНЫЕ уравнения верны (проверяется первое звено) → plan_error; под цепочным
    правилом r1.2 (блок 18) та же запись — arith_slip (31 ≠ 20). Оба вектора —
    осознанные (AUDIT R2 MAJOR-1).

(03.12 переименовано с at8_6: имя AT8_6 занято T8.4 = LoRA-лестницей.)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from at8_7_feas import (  # noqa: E402
    ITEMS, AnswerStop, chain_stats, classify, classify_chain, error_position,
    error_position_chain, eq_visibility, find_chain_eqs, find_eqs, first_bad_chain,
    first_bad_step, gold_of, inter_eq_gold, is_usable, n_steps, novel_operands,
    norm_math, parse_answer, position_key, position_key_chain,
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

# 18) цепочный разбор r1.2 (AUDIT R2 MAJOR-1): ровно три канон-текста + два края
# (конвертация единиц и rate с «/» — НЕ уравнения, иначе ложный arith_slip на верных)
# i=19 — корректная цепочка; ложного bad_eq нет (в r1.1 матчер объявлял
# «5 * 12 - 18 = 60» — записью, которой в тексте нет)
T19 = (" 18 books are taken away, so the number of books remaining is "
       "5 * 12 - 18 = 60 - 18 = 42 books.\nThe answer is 42.")
cs = find_chain_eqs(T19)
assert len(cs) == 1 and cs[0]["ok"] and len(cs[0]["exprs"]) == 3, cs
assert first_bad_chain(T19) == (None, None), "верная цепочка не должна давать bad_eq"
assert classify_chain(T19, 42)[1] == "correct"

# i=9 — внутренне несогласованная цепочка (31 ≠ 20) → arith_slip (в r1.1 — plan_error)
T9 = " 17 + 25 - 11 = 31 - 11 = 20 eggs.\nThe answer is 20."
c9 = find_chain_eqs(T9)
assert len(c9) == 1 and not c9[0]["ok"], c9
off9, desc9 = first_bad_chain(T9)
assert off9 is not None and "31 - 11" in desc9, (off9, desc9)
assert classify_chain(T9, 31)[1] == "arith_slip", "цепочное правило: это arith_slip"
assert classify(T9, 31)[1] == "plan_error", "машина r1.1 не меняется (оба вектора)"
assert error_position_chain(T9, True)[0] == "bad_chain"

# i=29 — $…$-регион с переменной не читается (хвост «2 + 6 - 20» не матчится)
T29 = ("There were 20 marbles left, so $x/2 + 6 - 20 = 20$.\n"
       "Solving for $x$, we get $x/2 = 14$, so $x = 28$.\nThe answer is 28.")
assert find_chain_eqs(T29) == [], "уравнение с x — не машинно-читаемое число"
assert classify_chain(T29, 28)[1] == "correct"

# конвертация единиц без оператора и rate с «/» в слове — не уравнения
assert find_chain_eqs("Grandma baked 3 dozen muffins. 3 dozen = 36 muffins.") == []
assert find_chain_eqs("Lena reads 15 pages a day. 15 pages/day * 6 days = 90 pages.") == []

# простые цепочки: согласованная, и две цепочки в одной строке
c = find_chain_eqs("Total seats = 4 * 8 = 32.")
assert len(c) == 1 and c[0]["ok"] and c[0]["vals"] == [32, 32], c
cs2 = find_chain_eqs("17 + 25 = 42. Next 3 * 4 = 12.")
assert len(cs2) == 2 and all(x["ok"] for x in cs2), cs2
assert chain_stats("17 + 25 - 11 = 31 - 11 = 20 eggs.") == (1, 1)
assert position_key_chain(T9, True) == ("bad_chain", 1), "цепочка до точки вставки считается одной"

print("AT8_7_FEAS_TEST_DONE")


def test_at8_7_feas_module() -> None:
    """G1 (pytest-обёртка): ВСЕ проверки выше — module-level asserts, исполняемые при
    импорте модуля (pytest импортирует файл при сборе): любой FAIL выше = collection
    error (RC=2 = DEAD_TEST у G1). Эта функция — коллектор, дающий G1 ≥1 собранный тест;
    если импорт модуля прошёл, она тривиально верна."""
    assert True
