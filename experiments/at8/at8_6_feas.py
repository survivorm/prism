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
  F3. Локализуемо ли место ошибки по ПРАВИЛУ без доступа к золоту (первое локально
      неверное уравнение) или только по золоту — это определяет, где вообще можно
      вставлять фразу в основном эксперименте.

Отказ от CoT-промпта («Let's think step by step.»): в пилоте на 80 новых токенах он не
доходит до ответа ни у одной задачи (0/12 любым экстрактором) — скорить его = мерить
обрывок, а не компетентность. Дальше только «Q\\nAnswer:».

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
# для стоп-критерия: число обязано быть ЗАВЕРШЁННЫМ (за ним есть символ, и это не цифра).
# Цифры генерируются посимвольно, и матч на префиксе «Answer:\n2» обрывал «29» —
# в смyке это уполовинило точность (0.67→0.25) молча.
ANS_DONE_RE = re.compile(r"(?:the\s+)?answer\s*(?:is|=|:)\s*(-?\d+)(?!\d)", re.I)
EQ_RE = re.compile(r"(-?\d+(?:\s*[-+*/]\s*-?\d+)+)\s*=\s*(-?\d+)")


class AnswerStop(StoppingCriteria):
    """Истина, как только в сгенерированном тексте появился ЗАВЕРШЁННЫЙ оператор ответа
    (после числа есть хотя бы один символ, и это не цифра — иначе обрываем число).
    Хвост генерации в пилоте — бесконечный повтор того же ответа; экстрактор и так
    берёт первый ответ, поэтому он не несёт информации."""

    def __init__(self, tok, prompt_len: int) -> None:
        self.tok, self.pl = tok, prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        txt = self.tok.decode(input_ids[0][self.pl:], skip_special_tokens=True)
        m = ANS_DONE_RE.search(txt)
        return torch.tensor([bool(m) and m.end() < len(txt)])


def prompt_of(q: str) -> str:
    return q + "\nAnswer:"


def gold_of(expr: str) -> int:
    return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 — константы из ITEMS


def _eval(lhs: str) -> float:
    return float(eval(lhs, {"__builtins__": {}}, {}))  # noqa: S307


def last_correct_eq(text: str):
    """RHS последнего арифметически ВЕРНОГО уравнения: последнее по позиции уравнение
    часто верстальное («To find out how many ... 1.»), а не ответ модели."""
    for m in reversed(list(EQ_RE.finditer(text))):
        try:
            if abs(_eval(m.group(1)) - float(m.group(2))) < 1e-9:
                return int(m.group(2)), m.group(0).strip()
        except Exception:
            continue
    return None, None


def parse_answer(text: str):
    """Порядок фиксирован (pre-reg): явный answer → верное уравнение → None.
    Числа вне уравнений («12 apples» в тексте) не трогаем."""
    m = ANS_RE.search(text)
    if m:
        return int(m.group(1)), "answer-statement:" + text[max(0, m.start() - 25):m.end()][:60]
    v, src = last_correct_eq(text)
    if v is not None:
        return v, "last-correct-eq:" + src
    return None, "none"


def first_bad_step(text: str):
    """F3: первое ЛОКАЛЬНО неверное уравнение (LHS вычислим, RHS не совпал) —
    позиция вставки, не требующая знания gold. (char_offset, уравнение)."""
    for m in EQ_RE.finditer(text):
        try:
            bad = abs(_eval(m.group(1)) - float(m.group(2))) > 1e-9
        except Exception:
            continue
        if bad:
            return m.start(), m.group(0).strip()
    return None, None


def classify(text: str, gold: int):
    """correct | arith_slip (есть локально неверное уравнение) | plan_error (все
    локальные уравнения верны, ответ не тот) | no_answer."""
    ans, via = parse_answer(text)
    if ans is None:
        return None, "no_answer", via
    if ans == gold:
        return ans, "correct", via
    off, _ = first_bad_step(text)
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
    logline(f"# задач={len(items)} max_new={args.max_new} sample_k={args.sample_k} T={args.temp}")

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
            p = prompt_of(q)
            out, stopped = gen_one(tk, model, p, args.max_new, False, args.temp, 0)
            ans, cls, via = classify(out, g)
            off, eq = first_bad_step(out)
            recs.append({"i": i, "q": q, "gold_expr": e, "gold": g, "prompt": p,
                         "dec": "greedy", "out": out, "ans": ans, "cls": cls, "via": via,
                         "ok": ans == g, "first_bad_step": off, "first_bad_eq": eq,
                         "stopped_at_answer": stopped,
                         "n_new": len(tk(out, add_special_tokens=False).input_ids)})
            logline(f"[greedy {i:2d}] gold={g:3d} ans={ans} {cls}"
                    + (f" bad_eq@{off} {eq!r}" if off is not None else ""))
        tstage(tr, t0, "greedy_pass", n_ok=sum(r["ok"] for r in recs))

        wrong = [r for r in recs if not r["ok"]]
        logline(f"# greedy: ok={len(recs) - len(wrong)}/{len(recs)} → "
                f"сэмплируем {args.sample_k}× на {len(wrong)} ошибках")
        for r in wrong:
            votes = []
            for s in range(args.sample_k):
                seed = 6000 + 100 * r["i"] + s
                out, stopped = gen_one(tk, model, r["prompt"], args.max_new, True, args.temp, seed)
                a, c, _ = classify(out, r["gold"])
                votes.append({"seed": seed, "ans": a, "cls": c, "ok": a == r["gold"],
                              "stopped_at_answer": stopped, "out": out})
            r["samples"] = votes
            r["n_ok_samples"] = int(sum(v["ok"] for v in votes))
            # «устойчивая ошибка» = greedy неверен и ни один сэмпл не спасает;
            # иначе «место ошибки» — флуктуация декодирования, для вставки непригодна.
            # При sample_k=0 (смук) — None, а не True: «ни один сэмпл не спас» было бы
            # утверждением над пустым множеством сэмплов.
            r["stable_error"] = (None if args.sample_k == 0 else r["n_ok_samples"] == 0)
            logline(f"[sample {r['i']:2d}] ok {r['n_ok_samples']}/{args.sample_k} "
                    f"stable={r['stable_error']}")
        tstage(tr, t0, "sample_pass", n_wrong=len(wrong))

        summ = {
            "n_items": len(recs),
            "acc_greedy": round(sum(r["ok"] for r in recs) / len(recs), 4),
            "taxonomy": {c: sum(1 for r in recs if r["cls"] == c)
                         for c in ("correct", "arith_slip", "plan_error", "no_answer")},
            "n_wrong": len(wrong),
            "n_stable_error": int(sum(bool(r.get("stable_error")) for r in wrong)),
            "n_wrong_for_stability": len(wrong) if args.sample_k else 0,
            "localizable_by_rule": int(sum(r["first_bad_step"] is not None for r in wrong)),
            "via_counts": {v: sum(1 for r in recs if r["via"].startswith(v))
                           for v in ("answer-statement", "last-correct-eq", "none")},
            "n_stopped_at_answer": int(sum(r["stopped_at_answer"] for r in recs)),
        }
        art = {
            "kind": "AT8_6_feas", "status_zashchita": "НЕ засчитанный прогон (разведка для ТЗ)",
            "model": MODEL, "revision": "r1",
            "seed_rule": f"6000+100*i+s, T={args.temp}, top_p=0.95",
            "prompt_rule": "q + '\\nAnswer:' (CoT-промпт отвергнут: не доходит до ответа)",
            "extract_rule": "первый явный «answer is|:» → RHS последнего ВЕРНОГО уравнения → None",
            "stop_rule": "стоп по первому оператору ответа (AnswerStop) либо по max_new",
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
                f"локализуемо_по_правилу={summ['localizable_by_rule']}/{summ['n_wrong']} "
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
