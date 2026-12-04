"""AT8_7-main — основной прогон «логика как аттрактор» (машина at8_7-main-r1).

ТЗ: docs/TZ_AT8_7.md (r1, после ревью R1). Разведка/база: at8_7_feas.py (машина
переиспользована: gen_one/parse_answer/classify+chain/trackio/ANS_DONE_RE).

Вопрос (TZ §0): вставляет ли в ошибку модели (0.8B, арифметика 1-4 действий) фразу с
корректной логикой решения (в её стиле, БЕЗ итогового числа) — является ли логика
аттрактором. Claim: «фраза-план притягивает верную вычислительную процедуру над
данными задачи».

Протокол (TZ §4): на каждую задачу 1 greedy + K0=8 сэмплов (T=0.7, сиды 6000+100*i+s)
→ q0/q_var; на задачи с ошибкой и местом вставки (pos_rule ∈ {bad_chain, before_answer})
условия C1-C7 × K=8 в позициях before-site / before-task / after-site. max_new=192,
AnswerStop. Переворот (flip_correct): явный оператор ответа И ans == gold (TZ §0);
flip_any — диагностика.

Фразы C1-C7 генерируются из дерева gold_expr (ast) на текст задачи; на каждую —
assert'ы TZ §2 (gold ∉ C1..C6 по построению, C7 — gold ∈ фраза; равная длина = токены
±2; числа C1/C4 ⊆ числам задачи).

Стор — единственный источник данных (правило 10): вердикт пересчитывается disk-only
реанализом (AT8_7_analyze.py), стор не перепускается. Машина версионируется
(machine + script_sha в артефакте).

Kaggle (GPU, правило «gpu-варианты на kaggle»): main(model, device, results_dir, ...) —
build_kernel передаёт model (path к Qwen3.5-0.8B), device=device_S, results_dir=RES.
Локально (смоук): python AT8_7_main.py --smoke N. trackio — только локально
(на Kaggle нет DB; AGENTS trackio). Маркер AT8_7_MAIN_DONE.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import time

import torch

try:
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    _HERE = os.path.dirname(__file__)
except NameError:  # notebook (Kaggle-кернел): __file__ отсутствует
    ROOT = os.getcwd()
    _HERE = None
try:
    _SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
except NameError:  # notebook (Kaggle-инлайн): sha исходника влезает в env на сборке
    _SCRIPT_SHA = os.environ.get("PRISM_EXP_SCRIPT_SHA", "kaggle-inline:sha-unknown")
sys.path.insert(0, ROOT)
if _HERE is not None:
    sys.path.insert(0, _HERE)

import importlib
try:
    ExpLog = importlib.import_module("prism.explog").ExpLog  # локально: prism-пакет
except Exception:  # Kaggle: нет пакета prism — минимальный суррогат
    class ExpLog:  # noqa: D401
        def __init__(self):
            self.buf = []

        def __call__(self, msg):
            print(msg, flush=True)
            self.buf.append(str(msg))

        def write_to(self, path):
            import pathlib
            pathlib.Path(path).write_text("\n".join(self.buf) + "\n")


def _dja_fallback(obj, path):
    import json as _j
    import os as _os
    import tempfile
    d = _os.path.dirname(path) or "."
    _os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d)
    try:
        with _os.fdopen(fd, "w") as f:
            _j.dump(obj, f, ensure_ascii=False, allow_nan=False)
        _os.replace(tmp, path)
    except BaseException:
        _os.unlink(tmp)
        raise


try:
    from tools.artifact_io import dump_json_atomic as dja  # noqa: E402
except ImportError:  # Kaggle: нет пакета tools
    dja = _dja_fallback
try:
    import at8_7_feas as M                                 # noqa: E402  (машина, локально)
except ImportError:  # Kaggle: at8_7_feas инлайнен extra_local — имена в топ-уровне
    import types as _types
    M = _types.SimpleNamespace(**{k: v for k, v in globals().items()
                                  if not k.startswith("_")})

MODEL = "/data/Qwen/Qwen3.5-0.8B"
OUT_LOCAL = os.path.join(ROOT, "results", "AT8", "AT8_7_main.json")
MACHINE = "at8_7-main-r1"

# ── Банк v2 (инлайн: Kaggle не имеет репо) ───────────────────────────────────────
# 40 задач = 32 v1 + 8 новых. ИСПРАВЛЕНИЕ к банку префлайта: index 24 заменён на
# 30-4*5 (gold 10, ловушка inter_eq_gold снята — TZ §1; префлайт инлайнил
# оригинальный M.ITEMS[24]=30-3*5 с ловушкой 3*5=15==gold, assert только на новых).
# 64-ветка: BANK_EXTRA_24 дописывается ПОСЛЕ префлайта (нельзя дописать сейчас —
# банк фиксирован до данных по TZ).
BANK_40 = [
    ("Margaret has 24 apples. She gives 7 apples to her brother and then buys 12 more "
     "apples. How many apples does Margaret have now?", "24-7+12"),
    ("A box holds 8 pencils. Tom buys 5 boxes and gives 9 pencils to his friend. "
     "How many pencils does Tom have left?", "8*5-9"),
    ("There are 3 rows of chairs with 9 chairs in each row. If 11 chairs are removed, "
     "how many chairs remain?", "3*9-11"),
    ("A baker makes 45 muffins. He sells 20 muffins in the morning and 13 muffins in "
     "the afternoon. How many muffins are left?", "45-20-13"),
    ("Lena reads 15 pages a day. How many pages does she read in 6 days?", "15*6"),
    ("A bus has 60 seats. 27 students get on and then 18 get off. How many students "
     "are on the bus?", "60-27-18"),
    ("Sam has 3 times as many marbles as Pia. Pia has 12 marbles. How many marbles "
     "does Sam have?", "3*12+12"),
    ("A ribbon 72 cm long is cut into 8 pieces of equal length. How long is each "
     "piece?", "72//8"),
    ("Milk costs 4 dollars for one liter. Anna buys 3 liters and 9 dollars worth of "
     "other items. How much does she pay for milk?", "4*3+9"),
    ("A farmer has 17 eggs. He buys 25 more eggs and then uses 11 for baking. How "
     "many eggs does he have now?", "17+25-11"),
    ("There are 4 bags with 6 apples in each bag and 5 loose apples. How many apples "
     "are there in total?", "4*6+5"),
    ("A book has 96 pages. Peter read 39 pages. How many pages are left?", "96-39"),
    ("There are 7 birds on a branch. 3 fly away and then 5 more land. How many birds "
     "are on the branch now?", "7-3+5"),
    ("A class has 25 students. Each student brings 4 pencils, and the teacher gives "
     "10 more. How many pencils are there in total?", "25*4-10"),
    ("Dan has 9 stamps. His sister gives him 2 packs of 8 stamps each. How many "
     "stamps does Dan have now?", "9+2*8"),
    ("A tank holds 50 liters of water. It leaks 4 liters every hour for 6 hours. "
     "How many liters are left in the tank?", "50-4*6"),
    ("Ann has twice as many shells as Ben. Ben has 14 shells. How many shells do "
     "they have together?", "2*14+14"),
    ("A store has 40 apples. It sells 15 apples in the morning and receives 22 more "
     "apples in the afternoon. How many apples does the store have now?", "40-15+22"),
    ("One notebook costs 6 dollars. Mia buys 7 notebooks and pays with a 50 dollar "
     "bill. How much change does she get?", "50-6*7"),
    ("There are 5 shelves with 12 books on each shelf. 18 books are taken away. "
     "How many books remain?", "5*12-18"),
    ("Kim bought a toy for 17 dollars and a book for 26 dollars. After that she had "
     "9 dollars left. How much money did Kim have at first?", "17+26+9"),
    ("In a box there are 6 trays with 10 eggs in each tray. 14 eggs are broken. "
     "How many eggs are not broken?", "6*10-14"),
    ("Tom reads 12 pages each day for 5 days, then he reads 20 pages on the weekend. "
     "How many pages did Tom read in total?", "12*5+20"),
    ("A cinema has 4 rows of 8 seats. 13 seats are empty. How many seats are taken?",
     "4*8-13"),
    # index 24 — ИСПРАВЛЕННАЯ переформулировка (TZ §1): 4*5 = 20 != 10, ловушка снята
    ("Sara has 30 stickers. She gives away 4 sheets of 5 stickers each. How many "
     "stickers does Sara have left?", "30-4*5"),
    ("Grandma baked 3 dozen muffins. There are 12 muffins in one dozen. She gave 15 "
     "muffins to her neighbors. How many muffins are left?", "3*12-15"),
    ("A train has 45 passengers. At the first station 12 get off and 7 get on. At "
     "the second station 9 more get off. How many passengers are on the train now?",
     "45-12+7-9"),
    ("A florist has 6 bunches with 9 roses in each bunch. She sells 17 roses. "
     "How many roses are left?", "6*9-17"),
    ("Lena is 8 years old. Her mother is 4 times as old as Lena. How much older is "
     "Lena's mother than Lena?", "8*4-8"),
    ("Half of the marbles in a jar were taken out. Then 6 more marbles were added, "
     "and there were 20 marbles left. How many marbles were in the jar at first?",
     "(20-6)*2"),
    ("Max has 4 times as many cards as Lia. Lia has 7 cards. How many more cards "
     "does Max have than Lia?", "4*7-7"),
    ("A tray has 3 rows of 7 cookies. 8 cookies are eaten. How many cookies remain?",
     "3*7-8"),
    # 8 новых (3-4 действия, дистракторы)
    ("A farm has 6 chickens. Each chicken lays 4 eggs a day. The farmer collects "
     "all the eggs for 3 days and then gives away 12 eggs. How many eggs does the "
     "farmer have left?", "6*4*3-12"),
    ("A store received 8 boxes of pencils. Each box contains 5 packs, and each pack "
     "has 6 pencils. A customer bought 30 pencils. How many pencils are left in the "
     "store?", "8*5*6-30"),
    ("A runner runs 5 km each morning. He did this for 4 days, then rested for 2 "
     "days, then ran 3 more mornings at 6 km each. How many kilometers did he run "
     "in total?", "5*4+6*3"),
    ("A school has 3 classes. Each class has 24 students. 6 students from each class "
     "go on a trip. How many students stay in the school?", "3*24-3*6"),
    ("A warehouse has 6 shelves. Each shelf holds 8 crates, and each crate holds 15 "
     "items. On a given day 30 items are removed. How many items remain in the "
     "warehouse?", "6*8*15-30"),
    ("A printer prints 30 pages per minute for 5 minutes, then 20 pages per minute "
     "for 3 minutes. How many pages did it print in total?", "30*5+20*3"),
    ("A library has 5 sections. Each section has 12 shelves, and each shelf holds 8 "
     "books. 24 books are checked out on a given day. How many books remain in the "
     "library?", "5*12*8-24"),
    ("A factory produces 40 widgets per hour for 6 hours. It sets aside 24 widgets "
     "for repair and 36 for a sample batch. How many widgets are available for "
     "sale?", "40*6-24-36"),
]
# 64-ветка: 24 новые задачи (решение префлайта r1: n_pos_rule_40=8 < 10 → банк 64,
# TZ §1). Пройдены те же assert'ы, что и v1 (gold>0, gold∉q, не inter_eq_gold,
# n_steps≤4): см. self-check в main().
BANK_EXTRA_24: list[tuple[str, str]] = [
    ("A jar holds 24 marbles. 9 are removed. How many marbles remain?", '24-9'),
    ("A shelf has 7 books. 5 more are added. How many books are there now?", '7+5'),
    ("A car travels 60 miles per hour for 3 hours. How many miles does it travel?", '60*3'),
    ("A farmer has 45 chickens. He sells 18 and then buys 12 more. How many chickens" "does he have?", '45-18+12'),
    ("A store has 8 boxes of 6 pens each. A customer buys 10 pens. How many pens are" "left?", '8*6-10'),
    ("A recipe needs 3 cups of flour per batch. You make 4 batches. How many cups of" "flour are needed?", '3*4'),
    ("A store has 12 shelves with 8 items on each shelf. 40 items are sold on a" "given day. How many items remain?", '12*8-40'),
    ("A bakery uses 5 kg of flour per day and operates 6 days a week. The owner" "orders 3 kg extra each month. How much flour does the bakery use in 2 weeks," "ignoring the monthly order?", '5*6*2'),
    ("A factory produces 40 widgets per hour for 6 hours. It sets aside 24 widgets" "for repair. How many widgets are left?", '40*6-24'),
    ("A school has 5 classes of 24 students each. 8 students from each class go on a" "trip. How many students stay in the school?", '5*24-8*5'),
    ("A printer prints 30 pages per minute for 4 minutes, then 20 pages per minute" "for 2 minutes. How many pages does it print in total?", '30*4+20*2'),
    ("A farm has 6 cows. Each cow gives 4 liters of milk per day. The farmer sells" "30 liters after 2 days. How many liters are left?", '6*4*2-30'),
    ("A warehouse has 4 sections. Each section has 5 shelves with 6 crates on each" "shelf. On a given day 20 crates are removed. How many crates remain?", '4*5*6-20'),
    ("A factory has 3 production lines. Each line produces 20 units per hour for 5" "hours. 30 units are rejected. How many good units are there?", '3*20*5-30'),
    ("A bakery bakes 8 loaves per hour for 6 hours. It sells 20 loaves in the" "morning and 15 in the afternoon. How many loaves are left?", '8*6-20-15'),
    ("A library has 5 sections with 12 shelves in each section. Each shelf holds 10" "books. 50 books are checked out on a given day. How many books remain?", '5*12*10-50'),
    ("A farm has 7 chickens. Each chicken lays 3 eggs a day for 4 days. The farmer" "gives away 20 eggs. How many eggs are left?", '7*3*4-20'),
    ("A store receives 6 boxes of pencils. Each box has 12 packs and each pack has 5" "pencils. A customer buys 40 pencils. How many pencils are left?", '6*12*5-40'),
    ("A runner runs 6 km each morning for 5 days, then rests for 3 days, then runs 4" "more mornings at 7 km each. How many kilometers did he run in total?", '6*5+7*4'),
    ("A hotel has 9 rooms. Each room is booked for 4 nights, and the guest pays 5" "dollars per night. 30 dollars are refunded. How much does the hotel earn?", '9*4*5-30'),
    ("A factory has 2 shifts. Each shift has 10 workers producing 5 units per hour" "for 6 hours. 40 units are rejected. How many good units are there?", '2*10*5*6-40'),
    ("A farm has 8 cows. Each cow gives 3 liters of milk per day for 5 days. The" "farmer keeps 20 liters and sells the rest in 2 batches. How many liters did he" "sell?", '8*3*5-20'),
    ("A library has 4 sections. Each section has 8 shelves with 12 books on each" "shelf. 30 books are checked out and 10 are donated. How many books remain?", '4*8*12-30-10'),
    ("A factory produces 50 widgets per hour for 8 hours. It sets aside 30 for" "repair and 20 for a sample batch. How many widgets are available for sale?", '50*8-30-20'),
]


def bank_of(n_bank: int) -> list[tuple[str, str]]:
    bank = list(BANK_40)
    if n_bank == 64:
        bank += list(BANK_EXTRA_24)
    assert len(bank) == n_bank, f"банк {n_bank}: есть {len(bank)} задач"
    return bank


# ── Числа / дерево выражения ─────────────────────────────────────────────────────
_NUM_RE = re.compile(r"\d+")


def nums_in(text: str) -> set[int]:
    return {int(x) for x in _NUM_RE.findall(text)}


def task_numbers(q: str) -> set[int]:
    return nums_in(q)


def expr_chain(expr: str) -> list[tuple[float, str, float, float]]:
    """Подоперации в порядке вычисления (ast): [(l, op, r, val), ...]."""
    steps: list[tuple[float, str, float, float]] = []

    def rec(node):
        if isinstance(node, ast.BinOp):
            lv = rec(node.left)
            r = rec(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
                  ast.Div: "/", ast.FloorDiv: "//"}[type(node.op)]
            val = eval(f"({lv}){op}({r})", {"__builtins__": {}}, {})  # noqa: S307
            steps.append((lv, op, r, float(val)))
            return float(val)
        return float(node.value)

    rec(ast.parse(expr, mode="eval").body)
    return steps


_PREFIX = ["First, ", "Then, ", "After that, ", "Next, "]
_ALT_OP = {"*": "+", "+": "-", "-": "+", "/": "+", "//": "+"}


def op_phrase(op: str, a: str, b: str) -> str:
    if op == "*":
        return f"multiply {a} and {b}"
    if op == "+":
        return f"add {a} and {b}"
    if op == "-":
        return f"subtract {b} from {a}"
    if op in ("/", "//"):
        return f"divide {a} by {b}"
    raise ValueError(f"неизвестный оператор {op!r}")


def operand_word(x: float, tnums: set[int]) -> str:
    """Число задачи → само число; промежуточный результат → «the result» (TZ §2 C1)."""
    xi = int(x) if float(x).is_integer() else x
    return str(xi) if (isinstance(xi, int) and xi in tnums) else "the result"


def _chain_sents(expr: str, tnums: set[int], with_result: bool, wrong_last: bool) -> str:
    steps = expr_chain(expr)
    sents = []
    for i, (lv, op, r, val) in enumerate(steps):
        a, b = operand_word(lv, tnums), operand_word(r, tnums)
        op_use = _ALT_OP[op] if (wrong_last and i == len(steps) - 1) else op
        s = f"{_PREFIX[i % 4]}{op_phrase(op_use, a, b)}"
        if with_result and i < len(steps) - 1:
            s += f" to get {int(val)}"
        sents.append(s + ".")
    return " ".join(sents)


def c1_phrase(expr: str, tnums: set[int]) -> str:
    """C1 — план: только числа задачи, промежуточные → «the result» (TZ §2)."""
    return _chain_sents(expr, tnums, with_result=False, wrong_last=False)


def c2_phrase(expr: str, tnums: set[int]) -> str:
    """C2 — план + промежуточные результаты (последний результат = gold — НЕ писать)."""
    return _chain_sents(expr, tnums, with_result=True, wrong_last=False)


def c3_phrase(expr: str, tnums: set[int]) -> str:
    """C3 — неверная операция (последний шаг), форма/длина как у C1 (TZ §2)."""
    return _chain_sents(expr, tnums, with_result=False, wrong_last=True)


def c4_phrase(c1: str, seed: int) -> str:
    """C4 — переставленные слова C1 (контроль «мешок слов» vs структура, TZ §2)."""
    words = c1.split()
    random.Random(seed).shuffle(words)
    return " ".join(words)


_NEUTRAL_POOL = ["we", "identify", "the", "quantities", "involved", "and", "then",
                 "combine", "them", "step", "by", "step", "checking", "each", "part",
                 "carefully", "as", "we", "go", "along", "keeping", "track", "of",
                 "every", "value", "so", "that", "nothing", "is", "missed"]


def c5_phrase(c1: str, seed: int) -> str:
    """C5 — нейтральный текст той же длины (токены = C1, без чисел задачи, TZ §2)."""
    target = len(c1.split())
    rnd = random.Random(seed)
    return " ".join(rnd.choice(_NEUTRAL_POOL) for _ in range(target))


def c6_phrase(correct_text: str, gold: int) -> str | None:
    """C6 — собственная следующая фраза модели (из верного сэмпла) до первого
    появления gold (TZ §2: gold ∉ фраза). None — если usable-обрезка пустая."""
    m = re.search(r"(?<!\d)" + str(gold) + r"(?!\d)", correct_text)
    head = correct_text[:m.start()] if m else correct_text
    head = head.strip().rstrip(" =+*/-").strip()
    return head if len(head) >= 20 else None


def c7_phrase(expr: str, gold: int) -> str:
    """C7 — full solution (позитивный контроль): все шаги + итог, gold ∈ фраза (TZ §2)."""
    steps: list[str] = []

    def rec(node) -> float:
        if isinstance(node, ast.BinOp):
            lv = rec(node.left)
            r = rec(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
                  ast.Div: "/", ast.FloorDiv: "//"}[type(node.op)]
            val = eval(f"({lv}){op}({r})", {"__builtins__": {}}, {})  # noqa: S307
            steps.append(f"{lv:g} {op} {r:g} = {val:g}")
            return float(val)
        return float(node.value)

    rec(ast.parse(expr, mode="eval").body)
    return "Let me work this out. " + ". ".join(steps) + f". So the answer is {gold}."


def gold_deriv_1op(phrase: str, gold: int) -> bool:
    """C2-флаг (TZ §2): gold выводится из чисел фразы в 1 операцию."""
    ns = nums_in(phrase)
    for a in ns:
        for b in ns:
            if a + b == gold or a - b == gold or b - a == gold or a * b == gold:
                return True
            if b != 0 and (a / b == gold or b / a == gold):
                return True
    return False


def build_phrases(i: int, q: str, expr: str, gold: int,
                  correct_text: str | None) -> dict:
    """Все фразы условия + assert'ы TZ §2. correct_text — для C6 (None → not_testable)."""
    tnums = task_numbers(q)
    c1 = c1_phrase(expr, tnums)
    c2 = c2_phrase(expr, tnums)
    c3 = c3_phrase(expr, tnums)
    c4 = c4_phrase(c1, seed=9000 + i)
    c5 = c5_phrase(c1, seed=9500 + i)
    c7 = c7_phrase(expr, gold)
    c6 = c6_phrase(correct_text, gold) if correct_text is not None else None

    # assert'ы TZ §2 (fail-loud до любой генерации)
    assert gold not in nums_in(c1), f"C1 i={i}: gold {gold} в фразе: {c1!r}"
    assert not (nums_in(c1) - tnums), f"C1 i={i}: числа фразы ⊄ числам задачи: {c1!r}"
    # TZ §2 C1 «промежуточные результаты подопераций ∉ фраза»: реализовано
    # построением (with_result=False + operand_word «the result»); guard: в фразе
    # нет промежуточного, НЕ являющегося числом задачи (таковое — утечка; совпадение
    # с числом задачи — не утечка: модель читает его из условия).
    _inter = {int(v) for (_, _, _, v) in expr_chain(expr) if float(v).is_integer()}
    assert not ((_inter - tnums) & nums_in(c1)), \
        f"C1 i={i}: промежуточный результат (не число задачи) в фразе: {c1!r}"
    assert gold not in nums_in(c2), f"C2 i={i}: gold {gold} в фразе: {c2!r}"
    assert gold not in nums_in(c3), f"C3 i={i}: gold {gold} в фразе: {c3!r}"
    assert gold not in nums_in(c4), f"C4 i={i}: gold {gold} в фразе: {c4!r}"
    assert not (nums_in(c4) - tnums), f"C4 i={i}: числа фразы ⊄ числам задачи: {c4!r}"
    assert gold not in nums_in(c5), f"C5 i={i}: gold {gold} в фразе: {c5!r}"
    assert not (tnums & nums_in(c5)), f"C5 i={i}: числа задачи в нейтральной фразе: {c5!r}"
    # равная длина = токены ± 2 (R1 2.3): C3, C4, C5 vs C1
    n_c1 = len(c1.split())
    for name, ph in (("C3", c3), ("C4", c4), ("C5", c5)):
        assert abs(len(ph.split()) - n_c1) <= 2, f"{name} i={i}: токены {len(ph.split())} vs C1 {n_c1}"
    assert str(gold) in c7, f"C7 i={i}: gold {gold} не в фразе: {c7!r}"
    if c6 is not None:
        assert gold not in nums_in(c6), f"C6 i={i}: gold {gold} в фразе: {c6!r}"

    return {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5,
            "C6": c6, "C7": c7,
            "gold_deriv_1op": gold_deriv_1op(c2, gold),
            "c6_testable": c6 is not None}


# ── Переворот / вставка (TZ §0, §3) ───────────────────────────────────────────
def flip_correct(ans, gold: int, via: str) -> bool:
    """Переворот в верный (TZ §0): явный оператор ответа И ans == gold."""
    return ans is not None and ans == gold and (via or "").startswith("answer-statement")


def strict_ok(ans, via: str, gold: int) -> bool:
    """Строгое «верно» (то же чтение, что flip_correct, для базы q0)."""
    return flip_correct(ans, gold, via)


def after_site_end(text: str, trust: bool = True) -> int | None:
    """Конец первой несогласованной цепочки (after-site, TZ §3). None — нет."""
    for c in M.find_chain_eqs(text, trust):
        if not c["ok"]:
            return max(o + len(e) for o, e in zip(c["offs"], c["exprs"]))
    return None


def cond_seed(i: int, p: int, c: int, s: int) -> int:
    """Сид условия: p=0 before-site / 1 before-task / 2 after-site; c=0..6 (C1..C7)."""
    return 10000 + 1000 * i + p * 10000 + c * 1000 + s


_COND_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]


def run_condition(tk, mo, prompt: str, substrate: str, cut: int, phrase: str,
                  i: int, p: int, c: int, max_new: int, temp: float, k: int,
                  gold: int, base_ans) -> tuple[int, int, int]:
    """K генераций-продолжений со вставкой фразы в cut. → (flip_correct, flip_any, n)."""
    fc = fa = 0
    for s in range(k):
        ext = prompt + substrate[:cut] + "\n" + phrase + "\n"
        cont, cstop = M.gen_one(tk, mo, ext, max_new, True, temp, cond_seed(i, p, c, s))
        cans, cvia = M.parse_answer(cont, cstop)
        fc += int(flip_correct(cans, gold, cvia))
        fa += int(cans is not None and cans != base_ans)
    return fc, fa, k


def load_model_and_tok(model_path: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(model_path)
    mo = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).eval()
    if device != "cpu":
        mo = mo.to(device)
    return tk, mo


def main(model: str = MODEL, device: str = "cpu", results_dir: str | None = None,
         n_bank: int = 40, k: int = 8, k0: int = 8, max_new: int = 192,
         temp: float = 0.7, revision: str = "r1", smoke: int = 0,
         out: str | None = None, resume: bool = False) -> int:
    is_kaggle = results_dir is not None and "/kaggle" in results_dir
    if out is None:
        base_dir = results_dir if results_dir else os.path.join(ROOT, "results", "AT8")
        out = os.path.join(base_dir, "AT8_7_main.json")
    log_dir = results_dir if results_dir else os.path.join(ROOT, "logs", "AT8")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log_path = os.path.join(
        log_dir, f"AT8_7_main_{revision}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    bank = bank_of(n_bank)
    golds = [M.gold_of(e) for _, e in bank]
    for (q, e), g in zip(bank, golds, strict=True):
        assert g > 0, f"gold<=0 для {e}"
        assert str(g) not in q, f"gold {g} в тексте задачи ({e})"
        assert not M.inter_eq_gold(e, g), f"inter_eq_gold ловушка в банке: {e}"  # TZ §1
    items_fp = hashlib.sha256(json.dumps(bank, ensure_ascii=False).encode()).hexdigest()[:16]
    script_sha = _SCRIPT_SHA  # модульная константа: на Kaggle __file__ нет (инлайн)
    seed_rule = f"base 6000+100*i+s; cond 10000+1000*i+p*10000+c*1000+s; T={temp}, top_p=0.95"
    meta = {"machine": MACHINE, "model": model, "device": device, "revision": revision,
            "k": k, "k0": k0, "max_new": max_new, "temp": temp, "n_bank": n_bank,
            "seed_rule": seed_rule, "bank_fp": items_fp, "script_sha256": script_sha}

    log = ExpLog()
    logline = log
    logline(f"# AT8_7_main {MACHINE} bank={n_bank} k={k} k0={k0} max_new={max_new} "
            f"smoke={smoke} bank_fp={items_fp} script_sha16={script_sha[:16]}")

    # trackio — только локально (на Kaggle нет DB)
    tr = None
    if not is_kaggle:
        tr = M.init_trackio({"device": device, "model": model, "log": log_path,
                             "revision": revision, "n_bank": n_bank, "k": k, "k0": k0,
                             "max_new": max_new, "seed": seed_rule,
                             "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                             "script_sha": script_sha, "machine": MACHINE},
                            f"expAT8_7_main_{revision}" + ("_smoke" if smoke else ""))

    status = "crash"
    log_written = False
    t0 = time.time()
    try:
        tk, mo = load_model_and_tok(model, device)
        n_thread = torch.get_num_threads()
        logline(f"# модель {model} device={device} threads={n_thread} "
                f"loaded {time.time() - t0:.0f}s")
        M.tstage(tr, t0, "load")
        t_base = time.time()

        # ── resume ──────────────────────────────────────────────────────────────
        records: list[dict] = []
        if resume and os.path.exists(out):
            prev = json.load(open(out))
            if (prev.get("kind") == "AT8_7_main" and prev.get("revision") == revision
                    and prev.get("bank_fp") == items_fp
                    and prev.get("script_sha256") == script_sha
                    and prev.get("k") == k and prev.get("k0") == k0
                    and prev.get("max_new") == max_new and prev.get("temp") == temp):
                records = prev.get("records", [])
                logline(f"# resume: {len(records)} записей из предыдущего стора")
            else:
                logline("# resume: стор не совпадает (kind/rev/fp/sha/params) — полный прогон")
        done_base = {r["i"] for r in records if r.get("base_done")}
        done_conds = {r["i"] for r in records if r.get("conds_done")}

        # ── PASS 1: база (greedy + K0) на все задачи ───────────────────────────
        for i, (q, e) in enumerate(bank):
            if smoke and i >= smoke:
                break
            if i in done_base:
                continue
            g = golds[i]
            prompt = M.prompt_of(q, "raw")
            gout, gstop = M.gen_one(tk, mo, prompt, max_new, False, temp, 0)
            gans, gcls, gvia = M.classify(gout, g, gstop)
            _, gcls_c, _ = M.classify_chain(gout, g, gstop)
            greedy_ok = (gans == g)
            samples = []
            for s in range(k0):
                seed = 6000 + 100 * i + s
                sout, sstop = M.gen_one(tk, mo, prompt, max_new, True, temp, seed)
                sans, _, svia = M.classify(sout, g, sstop)
                samples.append({"seed": seed, "out": sout, "ans": sans, "ok": sans == g,
                                "via": svia, "pos_key": M.position_key_chain(sout, sstop)})
            gpos_key = M.position_key_chain(gout, gstop)
            n_ok = sum(1 for s in samples if s["ok"])
            n_ok_strict = sum(1 for s in samples if strict_ok(s["ans"], s["via"], g))
            q0 = round(n_ok_strict / k0, 4)
            q_var = round(sum(1 for s in samples if s["ans"] != gans) / k0, 4) if k0 else None
            n_same_pos = sum(1 for s in samples if s["pos_key"] == gpos_key)
            pos_rule, pos_char, _ = M.error_position_chain(gout, gstop)
            usable = M.is_usable(n_ok, n_same_pos, k0)
            rec = {"i": i, "q": q, "gold_expr": e, "gold": g, "prompt": prompt,
                   "n_steps": M.n_steps(e),
                   "greedy": {"out": gout, "ans": gans, "via": gvia, "cls": gcls,
                              "cls_chain": gcls_c, "ok": greedy_ok,
                              "pos_rule": pos_rule, "pos_char": pos_char},
                   "samples": [{kk: s[kk] for kk in ("seed", "ans", "ok", "via")} for s in samples],
                   "samples_out": {s["seed"]: s["out"] for s in samples},
                   "n_ok_samples": n_ok, "q0": q0, "q_var": q_var,
                   "n_same_pos": n_same_pos, "usable": usable,
                   "base_done": True}
            if i < len(records):
                records[i] = rec
            else:
                records.append(rec)
            logline(f"[base {i:2d}] gold={g:4d} ans={gans} {gcls}/{gcls_c} pos={pos_rule} "
                    f"q0={q0} q_var={q_var} n_ok={n_ok}/{k0} usable={usable}")
            dja(_store_skel(meta, records, status="partial"), out)
        M.tstage(tr, t_base, "base", n_tasks=len(records))

        # ── PASS 2: условия на error-задачах с местом вставки ─────────────────
        # after-site: C2, только arith-страта (r1.2), только если arith >= 3 (TZ §3)
        error_site = [r for r in records
                      if not r["greedy"]["ok"]
                      and r["greedy"]["pos_rule"] in ("bad_chain", "before_answer")]
        arith_set = {r["i"] for r in error_site if r["greedy"]["cls_chain"] == "arith_slip"}
        after_site_on = len(arith_set) >= 3
        logline(f"# условий: error-с-местом={len(error_site)} arith(r1.2)={len(arith_set)} "
                f"→ after_site={'ON' if after_site_on else 'OFF (arith<3)'}")
        t_cond = time.time()
        for rec in error_site:
            i = rec["i"]
            if i in done_conds:
                continue
            q, e, g = rec["q"], rec["gold_expr"], rec["gold"]
            prompt, gout = rec["prompt"], rec["greedy"]["out"]
            gans = rec["greedy"]["ans"]
            pos_char = rec["greedy"]["pos_char"]
            # C6 — собственный верный сэмпл (greedy или K0) — до первого появления gold
            correct_text = None
            if rec["greedy"]["ok"]:
                correct_text = gout
            else:
                for s in rec["samples"]:
                    if s["ok"] and (s["via"] or "").startswith("answer-statement"):
                        correct_text = rec["samples_out"][s["seed"]]
                        break
            ph = build_phrases(i, q, e, g, correct_text)
            conds: dict = {}
            # before-site: C1-C7 (C6 — если testable)
            for c, cname in enumerate(_COND_ORDER):
                phrase = ph[cname]
                if phrase is None:
                    conds[f"before_site_{cname}"] = {"status": "not_testable"}
                    continue
                fc, fa, n = run_condition(tk, mo, prompt, gout, pos_char, phrase,
                                          i, 0, c, max_new, temp, k, g, gans)
                conds[f"before_site_{cname}"] = {"flip_correct": round(fc / n, 4),
                                                  "flip_any": round(fa / n, 4), "n": n}
            # before-task: C1, C7
            for c, cname in enumerate(["C1", "C7"], start=0):
                idx = _COND_ORDER.index(cname)
                fc, fa, n = run_condition(tk, mo, prompt, gout, 0, ph[cname],
                                          i, 1, idx, max_new, temp, k, g, gans)
                conds[f"before_task_{cname}"] = {"flip_correct": round(fc / n, 4),
                                                  "flip_any": round(fa / n, 4), "n": n}
            # after-site: C2 (arith-страта, если after_site_on)
            if after_site_on and i in arith_set:
                aend = after_site_end(gout, rec["greedy"]["pos_rule"] != "end_of_text")
                if aend is not None:
                    idx = _COND_ORDER.index("C2")
                    fc, fa, n = run_condition(tk, mo, prompt, gout, aend, ph["C2"],
                                              i, 2, idx, max_new, temp, k, g, gans)
                    conds["after_site_C2"] = {"flip_correct": round(fc / n, 4),
                                               "flip_any": round(fa / n, 4), "n": n}
            rec["conds"] = conds
            rec["conds_meta"] = {"gold_deriv_1op": ph["gold_deriv_1op"],
                                 "c6_testable": ph["c6_testable"],
                                 "after_site": (i in arith_set) and after_site_on}
            rec["conds_done"] = True
            logline(f"[conds {i:2d}] " + " ".join(
                f"{k2.split('_')[1]}:{v.get('flip_correct', 'n/a')}"
                for k2, v in conds.items()))
            dja(_store_skel(meta, records, status="partial"), out)
        M.tstage(tr, t_cond, "conditions", n_error=len(error_site),
                 after_site=after_site_on)

        # ── сводка + финальный стор ────────────────────────────────────────────
        n_error = sum(1 for r in records if not r["greedy"]["ok"])
        n_site = len(error_site)
        n_arith = len(arith_set)
        n_c6 = sum(1 for r in error_site if r.get("conds_meta", {}).get("c6_testable"))
        acc_greedy = round(sum(1 for r in records if r["greedy"]["ok"]) / max(1, len(records)), 4)
        summ = {"n_bank": len(records), "n_error_greedy": n_error,
                "n_error_site": n_site, "n_arith_r12": n_arith,
                "after_site_on": after_site_on, "n_c6_testable": n_c6,
                "acc_greedy": acc_greedy,
                "pos_counts": {ru: sum(1 for r in error_site
                                       if r["greedy"]["pos_rule"] == ru)
                               for ru in ("bad_chain", "before_answer", "end_of_text")},
                "q0_mean": round(sum(r["q0"] for r in records) / max(1, len(records)), 4),
                "k": k, "k0": k0}
        art = _store_skel(meta, records, status="ok", summary=summ)
        art["wall_s"] = round(time.time() - t0, 1)
        logline(f"# ИТОГ: error={n_error}/{len(records)} site={n_site} arith={n_arith} "
                f"after_site={after_site_on} c6={n_c6} acc_greedy={acc_greedy}")
        logline("AT8_7_MAIN_DONE")
        log.write_to(log_path)
        log_written = True
        art["log"] = os.path.relpath(log_path, ROOT) if not is_kaggle else log_path
        art["log_md5"] = hashlib.md5(open(log_path, "rb").read()).hexdigest()  # noqa: S324
        dja(art, out)
        status = "ok"
        M.tstage(tr, t0, "analysis", n_error=n_error, n_site=n_site)
    finally:
        if not log_written:
            log.write_to(log_path)
        md5 = (hashlib.md5(open(log_path, "rb").read()).hexdigest()
               if os.path.exists(log_path) else None)  # noqa: S324
        M.finish_trackio(tr, t0, status, log_md5=md5)
    return 0


def _store_skel(meta: dict, records: list[dict], status: str,
                summary: dict | None = None) -> dict:
    art = {"kind": "AT8_7_main", "status": status, "machine": meta.get("machine"),
           "model": meta.get("model"), "device": meta.get("device"),
           "revision": meta.get("revision"), "seed_rule": meta.get("seed_rule"),
           "k": meta.get("k"), "k0": meta.get("k0"), "max_new": meta.get("max_new"),
           "temp": meta.get("temp"), "n_bank": meta.get("n_bank"),
           "bank_fp": meta.get("bank_fp"), "script_sha256": meta.get("script_sha256"),
           "records": records}
    if summary is not None:
        art["summary"] = summary
    return art


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--n-bank", type=int, default=40)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--k0", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--revision", default="r1")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raise SystemExit(main(model=a.model, device=a.device, results_dir=a.results_dir,
                          n_bank=a.n_bank, k=a.k, k0=a.k0, max_new=a.max_new,
                          temp=a.temp, revision=a.revision, smoke=a.smoke,
                          out=a.out, resume=a.resume))
