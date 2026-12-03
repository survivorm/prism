"""AT8_6-feas — разведка «логика как аттрактор» (НЕ засчитанный прогон, база для ТЗ).

Вопрос пользователя: если вставить в место, где модель ошибается, осмысленную фразу
с корректной логикой решения (в стиле её же рассуждений), развернётся ли она к верному
ответу — т.е. является ли ЛОГИКА аттрактором. Капкан (уже завален на R5 AT8_5f/5g):
осмысленная вставка даёт копировальную ручку, и меряется индукция повтора, а не логика.
Поэтому до ТЗ нужно три факта:

  F1. Где 0.8B реально ошибается на арифметике 1-2 действий и КАК именно
      (арифметический сбой vs ошибка плана vs нет ответа) — план-ошибки нужны,
      потому что «логика» про план, а не про таблицу умножения;
  F2. Устойчива ли ошибка (greedy vs K сэмплов при T=0.7) — иначе «место ошибки»
      не свойство задачи, а флуктуация декодирования;
  F3. Локализуемо ли место ошибки по ПРАВИЛУ без доступа к золоту — `error_position`:
      первое локально неверное уравнение, иначе перед оператором ответа, иначе конец
      текста. Это определяет, где вообще можно вставлять фразу в основном эксперименте.

Отказ от CoT-промпта («Let's think step by step.»): при малом бюджете новых токенов он
не доходит до оператора ответа, т.е. скорить его = мерить обрывок, а не компетентность.
Основной прогон — с «Q + Answer:»; само утверждение мерится отдельным прогонцем
`--prompt-style cot --max-new 80 --sample-k 0` (артефакт results/AT8/AT8_6_cotprobe.json),
потому что первый пилотский артефакт стёрт перезагрузкой /tmp и его числа непроверяемы.

Артефакт несёт полный текст задачи, gold-выражение, промпт, полный ген, источник
извлечённого числа (`via`) — gold проверяем из артефакта, а не из прозы.

Прогон: CPU, greedy на все задачи + K сэмплов только на ошибках. Маркер AT8_6_FEAS_DONE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from prism.explog import ExpLog                       # noqa: E402
from tools.artifact_io import dump_json_atomic as dja  # noqa: E402
from transformers import StoppingCriteria, StoppingCriteriaList  # noqa: E402

MODEL = "/data/Qwen/Qwen3.5-0.8B"
STORE = os.path.join(ROOT, "results", "AT8", "AT8_6_feas.json")
LOG_OUT = os.path.join(ROOT, "logs", "AT8", "AT8_6_feas_run.log")
RUN_NAME = "expAT8_6_feas_r1"

# GSM8K-стиль, 1-2 действия. gold = eval(выражения), а не набранная руками цифра:
# в пилоте два «предполагаемых» бага в gold оказались моей неверкой, но риск набора
# текста руками остаётся, поэтому золото вычисляется. Assert: gold не встречается в
# тексте задачи (иначе в стимуле появляется копируемая ручка).
ITEMS = [
    ("Margaret has 24 apples. She gives 7 apples to her brother and then buys 12 more "
     "apples. How many apples does Margaret have now?", "24-7+12"),
    ("A box holds 8 pencils. Tom buys 5 boxes and gives 9 pencils to his friend. "
     "How many pencils does Tom have left?", "8*5-9"),
    ("There are 3 rows of chairs with 9 chairs in each row. If 11 chairs are removed, "
     "how many chairs remain?", "3*9-11"),
    ("A baker makes 45 muffins. He sells 20 muffins in the morning and 13 muffins in "
     "the afternoon. How many muffins are left?", "45-20-13"),
    ("Lena reads 15 pages a day. How many pages does she read in 6 days?", "15*6"),
    ("A bus has 60 seats. 27 students get on and then 18 more students get on. "
     "How many seats are empty?", "60-27-18"),
    ("Sam has 3 times as many marbles as Pia. Pia has 12 marbles. How many marbles do "
     "they have together?", "3*12+12"),
    ("A ribbon 72 cm long is cut into 8 pieces of equal length. How long is each piece?",
     "72//8"),
    ("Milk costs 4 dollars for one liter. Anna buys 3 liters of milk and a cake for 9 "
     "dollars. How much money did Anna spend?", "4*3+9"),
    ("A farmer has 17 eggs. He buys 25 more eggs and then uses 11 eggs. How many eggs "
     "does the farmer have now?", "17+25-11"),
    ("There are 4 bags with 6 apples in each bag and 5 loose apples. How many apples "
     "are there in total?", "4*6+5"),
    ("A book has 96 pages. Peter read 39 pages. How many pages are left in the book?",
     "96-39"),
    ("There are 7 birds on a branch. 3 fly away and then 5 more land on the branch. "
     "How many birds are on the branch now?", "7-3+5"),
    ("A class has 25 students. Each student brings 4 pencils. The teacher takes away 10 "
     "pencils. How many pencils are left?", "25*4-10"),
    ("Dan has 9 stamps. His sister gives him 2 packs of 8 stamps each. How many stamps "
     "does Dan have now?", "9+2*8"),
    ("A tank holds 50 liters of water. It leaks 4 liters every hour for 6 hours. "
     "How many liters are left in the tank?", "50-4*6"),
    ("Ann has twice as many shells as Ben. Ben has 14 shells. How many shells do they "
     "have together?", "2*14+14"),
    ("A store has 40 apples. It sells 15 apples in the morning and receives 22 more "
     "apples in the afternoon. How many apples does the store have now?", "40-15+22"),
    ("One notebook costs 6 dollars. Mia buys 7 notebooks and pays with a 50 dollar bill. "
     "How much change does she get?", "50-6*7"),
    ("There are 5 shelves with 12 books on each shelf. 18 books are taken away. "
     "How many books remain?", "5*12-18"),
    ("Kim bought a toy for 17 dollars and a book for 26 dollars. After that she had 9 "
     "dollars left. How much money did Kim have at first?", "17+26+9"),
    ("In a box there are 6 trays with 10 eggs in each tray. 14 eggs are broken. "
     "How many eggs are not broken?", "6*10-14"),
    ("Tom reads 12 pages each day for 5 days, then he reads 20 pages on the weekend. "
     "How many pages did Tom read in total?", "12*5+20"),
    ("A cinema has 4 rows of 8 seats. 13 seats are empty. How many seats are taken?",
     "4*8-13"),
    ("Sara has 30 stickers. She gives away 3 sheets of 5 stickers each. How many "
     "stickers does Sara have left?", "30-3*5"),
    ("Grandma baked 3 dozen muffins. There are 12 muffins in one dozen. She gave 15 "
     "muffins to her neighbors. How many muffins are left?", "3*12-15"),
    ("A train has 45 passengers. At the first station 12 get off and 7 get on. At the "
     "second station 9 more get off. How many passengers are on the train now?",
     "45-12+7-9"),
    ("A florist has 6 bunches with 9 roses in each bunch. She sells 17 roses. "
     "How many roses are left?", "6*9-17"),
    ("Lena is 8 years old. Her mother is 4 times as old as Lena. How much older is "
     "Lena's mother than Lena?", "8*4-8"),
    ("Half of the marbles in a jar were taken out. Then 6 more marbles were added, and "
     "there were 20 marbles left. How many marbles were in the jar at first?", "(20-6)*2"),
    ("Max has 4 times as many cards as Lia. Lia has 7 cards. How many more cards does "
     "Max have than Lia?", "4*7-7"),
    ("A tray has 3 rows of 7 cookies. 8 cookies are eaten. How many cookies remain?",
     "3*7-8"),
]

ANS_RE = re.compile(r"(?:the\s+)?answer\s*(?:is|=|:)\s*(-?\d+)", re.I)
# число обязано быть ЗАВЕРШЁННЫМ (за ним есть символ, и это не цифра): цифры идут
# посимвольно, и матч на префиксе «Answer:\n2» обрывал «29» — точность упала
# 0.667→0.250 молча (SELFAUDIT D2). Тот же гард с r1.1 и у экстрактора (REVIEW R1 #4).
ANS_DONE_RE = re.compile(r"(?:the\s+)?answer\s*(?:is|=|:)\s*(-?\d+)(?!\d)", re.I)

# ── матчер уравнений, scorer r1.1 ────────────────────────────────────────────────
# r1 видел только «голые» уравнения («17 + 25 = 42») и был слеп к единицам и LaTeX:
# на текстах двух smoke-прогонов из 34 сегментов с «=» и цифрой он видел 18 (REVIEW R1 #1).
# Класс arith_slip при этом недостижим, а localizable_by_rule занижен не потому, что
# позиция нелокализуема, а потому что уравнение не увидены.
_MATH_SUBS = [(r"\\times", "*"), (r"\\cdot", "*"), (r"\\div", "/"),
              (r"\\text\{[^}]*\}", ""),          # единицы в LaTeX-тексте → пустое место
              ("\u00d7", "*"), ("\u00f7", "/"), ("\u2212", "-"), ("\u2013", "-"),
              (r"\btimes\b", "*")]
_UNIT = r"(?:\s+[A-Za-z]{1,12})?"      # ОДНО слово-единица сразу после числа
_NUM = r"-?\d[\d,]*(?:\.\d+)?" + _UNIT
EQ_RE = re.compile(rf"({_NUM}(?:\s*[-+*/]\s*{_NUM})+)\s*=\s*(-?\d[\d,]*(?:\.\d+)?){_UNIT}")


def norm_math(text: str) -> str:
    """LaTeX/unicode/словесные операторы → ASCII БЕЗ смены длины строки, чтобы offset'ы
    матчей оставались валидными позициями в исходном тексте."""
    for pat, rep in _MATH_SUBS:
        text = re.sub(pat, lambda m, r=rep: r + " " * max(0, m.end() - m.start() - len(r)), text)
    return text


def find_eqs(text: str, trust_tail: bool = True):
    """[(offset, lhs, rhs, ok)] по нормализованному тексту; offset — в исходном.
    trust_tail=False (генерация умерла по бюджету/EOS, а не на операторе ответа) ⇒
    уравнение, обрывающееся в самом конце, пропускаем: правую часть могли отрезать
    посреди цифр («…= 8» вместо «= 88») — иначе это молча станет arith_slip."""
    out = []
    for m in EQ_RE.finditer(norm_math(text)):
        if m.end() >= len(text) and not trust_tail:
            continue
        try:
            ok = abs(_eval_lhs(m.group(1)) - float(m.group(2))) < 1e-9
        except Exception:  # noqa: BLE001 — неразбираемое «уравнение» не уравнение
            continue
        out.append((m.start(), m.group(1).strip(), float(m.group(2)), ok))
    return out


def eq_visibility(text: str):
    """(n_line, n_read) — сколько строк текста выглядят как уравнение (есть «=», ≥2 чисел
    и оператор) и в скольких из них матчер разобрал ХОТЯ БЫ одно уравнение. Единица счёта
    — строка, а не «=»: цепочка «Total seats = 4 * 8 = 32» даёт два «=» и была бы
    засчитана дважды. Именованный LHS («Total seats =») не мешает: правая часть вычислима.
    Слепота прибора обязана быть видна в артефакте, иначе «arith_slip = 0» снова
    прочитается как «арифметических сбоев нет» (REVIEW R1 #1)."""
    nt = norm_math(text)
    n_line = n_read = 0
    for line in nt.split("\n"):
        if "=" not in line or len(re.findall(r"\d", line)) < 2 or not re.search(r"[-+*/]", line):
            continue
        n_line += 1
        if EQ_RE.search(line):
            n_read += 1
    return n_line, n_read


class AnswerStop(StoppingCriteria):
    """Истина, как только в сгенерированном тексте появился ЗАВЕРШЁННЫЙ оператор ответа
    (после числа есть хотя бы один символ, и это не цифра — иначе обрываем число).
    Хвост генерации после ответа — повтор того же ответа, для скоринга он не несёт
    ничего (экстрактор берёт ПЕРВЫЙ ответ), а с ним генерация стоила ~2× дороже:
    в smoke-прогонах 117-146 с/генерация без стопа против 53 с со стопом."""

    def __init__(self, tok, prompt_len: int) -> None:
        self.tok, self.pl = tok, prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        txt = self.tok.decode(input_ids[0][self.pl:], skip_special_tokens=True)
        m = ANS_DONE_RE.search(txt)
        return torch.tensor([bool(m) and m.end() < len(txt)])


def prompt_of(q: str, style: str = "raw") -> str:
    if style == "cot":
        return q + "\nLet's think step by step.\nAnswer:"
    return q + "\nAnswer:"


def gold_of(expr: str) -> int:
    return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 — константы из ITEMS


def _eval_lhs(lhs: str) -> float:
    """LHS может нести единицы («40 pencils - 50 pencils») — буквы и разделители тысяч
    выбрасываются, остаётся арифметика; assert бережёт от eval над мусором."""
    s = re.sub(r"[A-Za-z,]", "", lhs)
    assert re.fullmatch(r"[\d\.\s+\-*/()]*", s), f"в LHS остался мусор: {lhs!r}"
    return float(eval(s, {"__builtins__": {}}, {}))  # noqa: S307


def last_correct_eq(text: str, trust_tail: bool = True):
    """RHS последнего арифметически ВЕРНОГО уравнения: последнее по позиции уравнение
    часто верстальное («To find out how many ... 1.»), а не ответ модели."""
    for off, lhs, rhs, ok in reversed(find_eqs(text, trust_tail)):
        if ok:
            return int(rhs), f"{lhs} = {rhs:g}"
    return None, None


def parse_answer(text: str, trust_tail: bool = True):
    """Порядок фиксирован (pre-reg): явный answer → верное уравнение → None.
    Числа вне уравнений («12 apples» в тексте) не трогаем.
    «первый ответ = финальный» держится ровно пока активен AnswerStop (генерация
    обрывается на первом завершённом ответе); со выключенным стопом самокоррекция в
    прозе («the answer is 10 … actually 31») была бы засчитана по первому — это
    осознанный выбор (мерим первую ставку модели), но он зависит от стопа.
    trust_tail=False ⇒ число в самом конце не доверено (может быть обрезано посреди
    цифр, REVIEW R1 #4) и уходит в отдельный `via`, чтобы потеря была видна."""
    for m in ANS_DONE_RE.finditer(text):
        if m.end() >= len(text) and not trust_tail:
            return None, "answer-tail-ambiguous:" + text[max(0, m.start() - 20):m.end()][:50]
        return int(m.group(1)), "answer-statement:" + text[max(0, m.start() - 25):m.end()][:60]
    v, src = last_correct_eq(text, trust_tail)
    if v is not None:
        return v, "last-correct-eq:" + src
    return None, "none"


def first_bad_step(text: str, trust_tail: bool = True):
    """Первое ЛОКАЛЬНО неверное уравнение (LHS вычислим, RHS не совпал) — позиция,
    не требующая знания золота. (char_offset, уравнение)."""
    for off, lhs, rhs, ok in find_eqs(text, trust_tail):
        if not ok:
            return off, f"{lhs} = {rhs:g}"
    return None, None


def error_position(text: str, trust_tail: bool = True):
    """F3 — КУДА вставлять, не зная gold. Три ветки, и все три пишутся в артефакт:
      bad_eq         — первое локально неверное уравнение;
      before_answer  — перед первым завершённым оператором ответа (план-ошибка: все
                       локальные уравнения верны, позиция = «не куда вклиниться в счёт,
                       а перед ставкой»; в r1 здесь был None, т.е. «вставлять некуда»
                       на 5/5 реальных ошибок канона — REVIEW R1 #2);
      end_of_text    — ответа нет вовсе (текст умер по бюджету/EOS).
    Возвращает (rule, char_offset, опора)."""
    off, eq = first_bad_step(text, trust_tail)
    if off is not None:
        return "bad_eq", off, eq
    for m in ANS_DONE_RE.finditer(text):
        return "before_answer", m.start(), m.group(0)
    return "end_of_text", len(text), None


def position_key(text: str, trust_tail: bool = True):
    """Сопоставимая МЕЖДУ генерациями подпись позиции вставки: (правило, сколько
    уравнений стоит перед точкой вставки). Сравнивать char_offset между РАЗНЫМИ
    генерациями бессмысленно — там смещения различаются всегда; первая версия
    n_same_pos делала именно это и давала 0/5 на всех задачах (самокоррекция после
    REVIEW R1 #8, поймано на каноне)."""
    rule, off, _ = error_position(text, trust_tail)
    return rule, sum(1 for e_off, *_ in find_eqs(text, trust_tail) if e_off < off)


def is_usable(n_ok_samples, n_same_pos, n_samples: int) -> bool:
    """Годность задачи для эксперимента вставки: greedy ошибся, ни один сэмпл не спас
    (иначе «место ошибки» — флуктуация), и позиция ошибки не гуляет по сэмплам.
    Одно определение на скрипт и на реанализ: два места с одним правилом и разными
    порогами — это уже было (AGENTS п.1)."""
    return (n_ok_samples == 0 and n_samples >= 2
            and n_same_pos is not None and n_same_pos >= n_samples - 1)


def novel_operands(question: str, text: str, trust_tail: bool = True):
    """Диагностика (ЕЩЁ НЕ правило позиции): операнд, которого нет ни в задаче, ни в
 результатах предыдущих уравнений — кандидат на «ошибку выбора числа».
    Мотивация из канона (i=1): «40 pencils - 50 pencils = -10», где 50 неоткуда, а
    арифметически уравнение ВЕРНО → ни один локальный критерий его не ловит (в отличие
    от того, что предпологал ревью R1 #1: починка матчера этот кейс не вскрывает).
    Продвигается в правило позиции только если не срабатывает на ВЕРНЫХ записях —
    счётчики n_novel_on_correct / n_novel_on_wrong в summary и есть эта проверка
    (известный ложный класс: dozen→12, half→2, т.е. числа из слов задачи)."""
    allowed = {float(x) for x in re.findall(r"\d[\d,]*", question)}
    hits = []
    for off, lhs, rhs, _ok in find_eqs(text, trust_tail):
        for x in (float(y) for y in re.findall(r"-?\d[\d,]*(?:\.\d+)?", lhs)):
            if x not in allowed:
                hits.append((off, int(x) if x == int(x) else x, lhs.strip()))
        allowed.add(rhs)          # результат этого уравнения дальше законен
    return hits


def n_steps(expr: str) -> int:
    """число действий в gold-выражении (страта банка; docstring r1 обещал «1-2 действия»,
    а в банке есть трёхшаговая задача — REVIEW R1 #7)."""
    return len(re.findall(r"[-+*/]", expr))


def inter_eq_gold(expr: str, gold: int) -> bool:
    """True, если результат НАСТОЯЩЕЙ подоперации равен gold: тогда обрывок без ответа
    («3 * 5 = 15» при gold 15) даёт ложный `correct` через last-correct-eq (REVIEW R1 #6).
    Однореакционные задачи не считаются: там единственное уравнение и есть решение."""
    if n_steps(expr) < 2:
        return False
    e = expr.replace(" ", "")
    vals = set()
    for pat in (r"\d+\s*\*\s*\d+", r"\(\d+\s*[-+]\s*\d+\)", r"\d+\s*[-+]\s*\d+"):
        for p in re.findall(pat, expr):
            if p.replace(" ", "") != e:
                vals.add(int(eval(p, {"__builtins__": {}}, {})))  # noqa: S307
    return gold in vals


def classify(text: str, gold: int, trust_tail: bool = True):
    """correct | arith_slip (есть локально неверное уравнение) | plan_error (все
    локальные уравнения верны, ответ не тот) | no_answer."""
    ans, via = parse_answer(text, trust_tail)
    if ans is None:
        return None, "no_answer", via
    if ans == gold:
        return ans, "correct", via
    off, _ = first_bad_step(text, trust_tail)
    return ans, ("arith_slip" if off is not None else "plan_error"), via


def gen_one(tok, model, prompt: str, max_new: int, sample: bool, temp: float, seed: int):
    """(текст, stopped_at_answer) — стоп сразу после «the answer is N»: в пилоте хвост
    генерации был бесконечным повтором того же ответа (до 60% токенов), для скоринга
    он не несёт ничего (экстрактор и так берёт ПЕРВЫЙ ответ)."""
    ids = tok(prompt, return_tensors="pt").input_ids
    kw = dict(max_new_tokens=max_new, pad_token_id=tok.eos_token_id,
              stopping_criteria=StoppingCriteriaList([AnswerStop(tok, ids.shape[1])]))
    if sample:
        # transformers 5.x не принимает generator= в generate() — seed глобальный,
        # вызывается непосредственно перед генерацией (seed записан в артефакт)
        torch.manual_seed(seed)
        kw.update(do_sample=True, temperature=temp, top_p=0.95)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(ids, **kw)
    txt = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    m = ANS_DONE_RE.search(txt)
    return txt, bool(m and m.end() < len(txt))


def init_trackio(cfg, name):
    try:
        import trackio
        tr = trackio.init(project="prism", name=name, config=cfg)
        print(f"trackio: {name}", flush=True)
        return tr
    except Exception as e:  # noqa: BLE001
        print(f"trackio.init: FAIL ({e})", flush=True)
        return None


def tstage(tr, t0, name, **kw):
    if tr is None:
        return
    try:
        tr.log({**kw, "stage": name, "stage_s": round(time.time() - t0, 1)})
    except Exception as e:  # noqa: BLE001
        print(f"trackio.log: {e}", flush=True)


def finish_trackio(tr, t0, status, **kw):
    if tr is None:
        return
    try:
        tr.log({**kw, "t": round(time.time() - t0, 1),
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": status})
        tr.finish()
    except Exception as e:  # noqa: BLE001
        print(f"trackio.finish: {e}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--sample-k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--smoke", type=int, default=0, help="только первые N задач")
    ap.add_argument("--prompt-style", choices=("raw", "cot"), default="raw",
                    help="cot — проверка утверждения «CoT не доходит до ответа за бюджет»")
    ap.add_argument("--out", default=STORE)
    args = ap.parse_args()

    log = ExpLog()
    logline = log
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    items = ITEMS[:args.smoke] if args.smoke else ITEMS

    golds = [gold_of(e) for _, e in items]
    for (q, e), g in zip(items, golds, strict=True):
        assert g > 0, f"gold<=0 для {e}"
        assert str(g) not in q, f"gold {g} в тексте задачи ({e}) — копировальная ручка в стимуле"
    logline(f"# задач={len(items)} max_new={args.max_new} sample_k={args.sample_k} "
            f"T={args.temp} prompt={args.prompt_style}")

    tr = init_trackio({"device": "cpu", "model": MODEL, "log": LOG_OUT,
                       "revision": "r1", "n_items": len(items), "max_new": args.max_new,
                       "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "script_sha": hashlib.sha256(
                           open(os.path.abspath(__file__), "rb").read()).hexdigest()},
                      RUN_NAME + ("_smoke" if args.smoke else ""))
    status = "crash"
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
        n_thread = torch.get_num_threads()
        logline(f"# модель {MODEL} threads={n_thread} loaded {time.time() - t0:.1f}s")
        tstage(tr, t0, "load")

        recs = []
        for i, (q, e) in enumerate(items):
            g = golds[i]
            p = prompt_of(q, args.prompt_style)
            out, stopped = gen_one(tk, model, p, args.max_new, False, args.temp, 0)
            # trust_tail: генерация умерла не на операторе ответа ⇒ число на самом конце
            # текста может быть обрезано посреди цифр, и мы ему не верим (REVIEW R1 #4)
            trust = stopped
            ans, cls, via = classify(out, g, trust)
            rule, off, ref = error_position(out, trust)
            ns, ne = eq_visibility(out)
            recs.append({"i": i, "q": q, "gold_expr": e, "gold": g, "prompt": p,
                         "dec": "greedy", "out": out, "ans": ans, "cls": cls, "via": via,
                         "ok": ans == g, "first_bad_step": off if rule == "bad_eq" else None,
                         "first_bad_eq": ref, "pos_rule": rule, "pos_char": off,
                         "pos_key": position_key(out, trust),
                         "n_steps": n_steps(e), "inter_eq_gold": inter_eq_gold(e, g),
                         "correct_kind": ("explicit" if via.startswith("answer-statement")
                                          else "fallback" if via.startswith("last-correct-eq")
                                          else "none"),
                         "eq_line": ns, "eq_read": ne,
                         "n_novel_operand": len(novel_operands(q, out, trust)),
                         "stopped_at_answer": stopped,
                         "n_new": len(tk(out, add_special_tokens=False).input_ids)})
            logline(f"[greedy {i:2d}] gold={g:3d} ans={ans} {cls} pos={rule}"
                    + (f" @{off} {ref!r}" if rule != "end_of_text" else ""))
        tstage(tr, t0, "greedy_pass", n_ok=sum(r["ok"] for r in recs))

        wrong = [r for r in recs if not r["ok"]]
        logline(f"# greedy: ok={len(recs) - len(wrong)}/{len(recs)} → "
                f"сэмплируем {args.sample_k}× на {len(wrong)} ошибках")
        for r in wrong:
            votes = []
            for s in range(args.sample_k):
                seed = 6000 + 100 * r["i"] + s
                out, stopped = gen_one(tk, model, r["prompt"], args.max_new, True, args.temp, seed)
                a, c, _ = classify(out, r["gold"], stopped)
                rule, off, _ = error_position(out, stopped)
                votes.append({"seed": seed, "ans": a, "cls": c, "ok": a == r["gold"],
                              "pos_rule": rule, "pos_char": off,
                              "pos_key": position_key(out, stopped),
                              "stopped_at_answer": stopped, "out": out})
            r["samples"] = votes
            r["n_ok_samples"] = int(sum(v["ok"] for v in votes))
            # «устойчивая ошибка» = greedy неверен и ни один сэмпл не спасает;
            # иначе «место ошибки» — флуктуация декодирования, для вставки непригодна.
            # При sample_k=0 (смук) — None, а не True: «ни один сэмпл не спас» было бы
            # утверждением над пустым множеством сэмплов.
            r["stable_error"] = (None if args.sample_k == 0 else r["n_ok_samples"] == 0)
            # устойчивость ПОЗИЦИИ: задача годится для вставки только если место ошибки
            # не гуляет по сэмплам (REVIEW R1 #8: в r1 устойчивость мерилась по ответу)
            pos = [v["pos_key"] for v in votes]
            r["n_same_pos"] = (None if not pos else
                               int(sum(1 for x in pos if x == r["pos_key"])))
            logline(f"[sample {r['i']:2d}] ok {r['n_ok_samples']}/{args.sample_k} "
                    f"stable={r['stable_error']} same_pos={r['n_same_pos']}/{len(votes)}")
        tstage(tr, t0, "sample_pass", n_wrong=len(wrong))

        summ = {
            "n_items": len(recs),
            "acc_greedy": round(sum(r["ok"] for r in recs) / len(recs), 4),
            "taxonomy": {c: sum(1 for r in recs if r["cls"] == c)
                         for c in ("correct", "arith_slip", "plan_error", "no_answer")},
            "n_wrong": len(wrong),
            "n_stable_error": int(sum(bool(r.get("stable_error")) for r in wrong)),
            "n_wrong_for_stability": len(wrong) if args.sample_k else 0,
            # годность задачи для эксперимента = устойчивая ошибка И консистентная позиция
            "n_usable_for_insertion": int(sum(
                is_usable(r.get("n_ok_samples"), r.get("n_same_pos"), args.sample_k)
                for r in wrong)),
            "localizable_by_rule": int(sum(r["first_bad_step"] is not None for r in wrong)),
            "localizable_arith": int(sum(r["pos_rule"] == "bad_eq" for r in wrong)),
            "localizable_plan": int(sum(r["pos_rule"] == "before_answer" for r in wrong)),
            "pos_rule_counts": {k: sum(1 for r in recs if r["pos_rule"] == k)
                                for k in ("bad_eq", "before_answer", "end_of_text")},
            "eq_visibility": [int(sum(r["eq_line"] for r in recs)),
                              int(sum(r["eq_read"] for r in recs))],
            "n_novel_on_correct": int(sum(r["n_novel_operand"] for r in recs if r["ok"])),
            "n_novel_on_wrong": int(sum(r["n_novel_operand"] for r in recs if not r["ok"])),
            "n_steps_dist": {k: sum(1 for r in recs if r["n_steps"] == k) for k in (1, 2, 3)},
            "n_inter_eq_gold": int(sum(r["inter_eq_gold"] for r in recs)),
            "correct_kind": {k: sum(1 for r in recs if r["cls"] == "correct"
                                    and r["correct_kind"] == k)
                             for k in ("explicit", "fallback")},
            "n_correct_fallback_inter_eq_gold": int(sum(
                1 for r in recs if r["cls"] == "correct" and r["correct_kind"] == "fallback"
                and r["inter_eq_gold"])),
            "via_counts": {v: sum(1 for r in recs if r["via"].startswith(v))
                           for v in ("answer-statement", "last-correct-eq", "none")},
            "n_stopped_at_answer": int(sum(r["stopped_at_answer"] for r in recs)),
        }
        art = {
            "kind": "AT8_6_feas", "status_zashchita": "НЕ засчитанный прогон (разведка для ТЗ)",
            "model": MODEL, "revision": "r1", "scorer": "r1.1",
            "seed_rule": f"6000+100*i+s, T={args.temp}, top_p=0.95",
            "prompt_rule": ("cot: q + 'Let's think step by step.' + 'Answer:'"
                            if args.prompt_style == "cot" else "q + '\\nAnswer:'"),
            "extract_rule": "первый завершённый «answer is|:» → RHS последнего ВЕРНОГО "
                            "уравнения → None; число на конце недоверенного хвоста — не ответ",
            "pos_rule": "bad_eq → before_answer → end_of_text (без знания gold)",
            "stop_rule": "стоп по первому оператору ответа (AnswerStop) либо по max_new",
            "prompt_style": args.prompt_style,
            "trackio": "ok" if tr is not None else "failed",
            "max_new": args.max_new, "sample_k": args.sample_k, "temp": args.temp,
            "threads": n_thread, "torch": torch.__version__,
            "items_fp": hashlib.sha256(
                json.dumps(items, ensure_ascii=False).encode()).hexdigest()[:16],
            "script_sha256": hashlib.sha256(
                open(os.path.abspath(__file__), "rb").read()).hexdigest(),
            "summary": summ, "records": recs, "wall_s": round(time.time() - t0, 1),
        }
        dja(art, args.out)
        logline(f"# итог: acc_greedy={summ['acc_greedy']} taxonomy={summ['taxonomy']} "
                f"stable_err={summ['n_stable_error']}/{summ['n_wrong_for_stability']} "
                f"годных_для_вставки={summ['n_usable_for_insertion']} "
                f"локализуемо=arith {summ['localizable_arith']} + plan "
                f"{summ['localizable_plan']} из {summ['n_wrong']} "
                f"| видимость уравнений {summ['eq_visibility'][1]}/{summ['eq_visibility'][0]} "
                f"wall={art['wall_s']}s → {args.out}")
        logline("AT8_6_FEAS_DONE")
        status = "ok"
        tstage(tr, t0, "analysis", acc_greedy=summ["acc_greedy"])
    finally:
        finish_trackio(tr, t0, status)
        log.write_to(LOG_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
