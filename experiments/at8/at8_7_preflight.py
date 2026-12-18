"""AT8_7 preflight (TZ §6) — ДО основного прогона, локально (nice), однострочные решения:

  Q1  доля ошибок банка v2 (база 8 новых задач)  -> 40 vs 64 (правило §1: n_pos_rule < 10?)
  Q2  калибровка C7 (max(before-site, before-task) >= 50 % error-задач с >=1/8 флипом)
      -> STOP (прибор некалиброван) или продолжение
  Q3  валидность позиции (распределение pos_rule на error-задачах)
  Q4  замер s/генерации вставки

Машина — переиспользование at8_7_feas (gen_one, parse_answer, цепочные правила, trackio).
База 32 v1 задач НЕ перепускается (уже в AT8_7_feas.json); база только на 8 новых.
C7 — на ВСЕХ error-задачах (5 v1 из стора + новые ошибки из 8), обе позиции, K=8.
Числа артефакта — из стора/замеров, не из прозы (AGENTS p.10).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time

import torch

import at8_7_feas as M
from prism.infra.explog import ExpLog
from tools.artifact_io import dump_json_atomic as dja

ROOT = M.ROOT
MODEL = M.MODEL
STORE_FEAS = M.STORE
BANK_PATH = os.path.join(ROOT, "experiments", "at8", "bank_v2.json")
OUT = os.path.join(ROOT, "results", "AT8", "AT8_7_preflight.json")

# 8 новых задач страты 3–4 действия с дистракторами (TZ §1). gold = eval(gold_expr).
# Assert (проверяется в main): gold > 0, str(gold) не в тексте, inter_eq_gold == False,
# n_steps >= 3. Числа в тексте ⊇ чисел gold_expr (дистракторы — лишние числа в прозе).
NEW_TASKS = [
    ["A farm has 6 chickens. Each chicken lays 4 eggs a day. The farmer collects all the "
     "eggs for 3 days and then gives away 12 eggs. How many eggs does the farmer have left?",
     "6*4*3-12"],
    ["A store received 8 boxes of pencils. Each box contains 5 packs, and each pack has 6 "
     "pencils. A customer bought 30 pencils. How many pencils are left in the store?",
     "8*5*6-30"],
    ["A runner runs 5 km each morning. He did this for 4 days, then rested for 2 days, then "
     "ran 3 more mornings at 6 km each. How many kilometers did he run in total?",
     "5*4+6*3"],
    ["A school has 3 classes. Each class has 24 students. 6 students from each class go on a "
     "trip. How many students stay in the school?",
     "3*24-3*6"],
    ["A warehouse has 6 shelves. Each shelf holds 8 crates, and each crate holds 15 items. On "
     "a given day 30 items are removed. How many items remain in the warehouse?",
     "6*8*15-30"],
    ["A printer prints 30 pages per minute for 5 minutes, then 20 pages per minute for 3 "
     "minutes. How many pages did it print in total?",
     "30*5+20*3"],
    ["A library has 5 sections. Each section has 12 shelves, and each shelf holds 8 books. 24 "
     "books are checked out on a given day. How many books remain in the library?",
     "5*12*8-24"],
    ["A factory produces 40 widgets per hour for 6 hours. It sets aside 24 widgets for repair "
     "and 36 for a sample batch. How many widgets are available for sale?",
     "40*6-24-36"],
]


def c7_phrase(expr: str, gold: int) -> str:
    """C7 = full solution (позитивный контроль): все промежуточные шаги + итоговое число,
    в стиле цепочки модели. Генерация из дерева gold_expr (порядок вычисления — ast).
    Для C7 гейт «∉ фраза» НЕ применяется (TZ §0): gold ∈ фраза по построению."""
    steps: list[str] = []

    def rec(node) -> float:
        if isinstance(node, ast.BinOp):
            l = rec(node.left)
            r = rec(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(node.op)]
            val = eval(f"({l}){op}({r})", {"__builtins__": {}}, {})  # noqa: S307
            steps.append(f"{l:g} {op} {r:g} = {val:g}")
            return float(val)
        return float(node.value)

    rec(ast.parse(expr, mode="eval").body)
    return "Let me work this out. " + ". ".join(steps) + f". So the answer is {gold}."


def flip_correct(ans, gold: int, via: str) -> bool:
    """Переворот в верный (TZ §0): явный оператор ответа И ans == gold."""
    return ans is not None and ans == gold and (via or "").startswith("answer-statement")


def insert_continue(tk, model, prompt: str, greedy_out: str, pos_rule: str,
                    pos_char: int, phrase: str, position: str,
                    max_new: int, sample: bool, temp: float, seed: int):
    """Вставка фразы в позиции `position` + продолжение генерации.
    before-task:  prompt + фраза (до старта решения).
    before-site:  prompt + (greedy-цепочка до места ошибки) + фраза.
    Возврат (continuation, stopped)."""
    if position == "before-task":
        ext = prompt + "\n" + phrase + "\n"
    elif position == "before-site":
        if pos_rule in ("bad_chain", "before_answer") and 0 <= pos_char <= len(greedy_out):
            cut = greedy_out[:pos_char]
        else:
            # end_of_text / недостоверная позиция — вставка в конец (диагностика)
            cut = greedy_out
        ext = prompt + cut + "\n" + phrase + "\n"
    else:
        raise ValueError(f"неизвестная позиция {position!r}")
    cont, stopped = M.gen_one(tk, model, ext, max_new, sample, temp, seed)
    return cont, stopped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--k", type=int, default=8, help="K сэмплов на условие (C7) и K0 (база)")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--smoke", type=int, default=0, help="только первые N новых задач")
    ap.add_argument("--revision", default="r1")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    script_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    log_path = os.path.join(ROOT, "logs", "AT8",
                            f"AT8_7_preflight_{args.revision}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    seed_rule = f"6000+100*i+s, T={args.temp}, top_p=0.95"
    log = ExpLog()
    logline = log
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # банк v2 = 32 v1 (ITEMS) + 8 новых; пишем bank_v2.json для основного прогона
    items = list(M.ITEMS) + [tuple(x) for x in NEW_TASKS]
    golds = [M.gold_of(e) for _, e in items]
    for (q, e), g in zip(items, golds, strict=True):
        assert g > 0, f"gold<=0 для {e}"
        assert str(g) not in q, f"gold {g} в тексте задачи ({e})"
    for (q, e), g in zip(NEW_TASKS, golds[len(M.ITEMS):], strict=True):
        assert M.n_steps(e) >= 3, f"новая задача {e}: n_steps={M.n_steps(e)} < 3"
        assert not M.inter_eq_gold(e, g), f"новая задача {e}: inter_eq_gold (ловушка fallback)"
    dja([list(x) for x in items], BANK_PATH)
    items_fp = hashlib.sha256(
        json.dumps(items, ensure_ascii=False).encode()).hexdigest()[:16]
    logline(f"# банк v2={len(items)} (v1={len(M.ITEMS)} + new={len(NEW_TASKS)}) "
            f"sha16={script_sha[:16]} bank_fp={items_fp}")

    tr = M.init_trackio({"device": "cpu", "model": MODEL, "log": log_path,
                         "revision": args.revision, "n_bank": len(items),
                         "max_new": args.max_new, "k": args.k, "seed": seed_rule,
                         "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                         "script_sha": script_sha},
                        f"expAT8_7_preflight_{args.revision}"
                        + ("_smoke" if args.smoke else ""))

    status = "crash"
    log_written = False
    t_start = time.time()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
        n_thread = torch.get_num_threads()
        logline(f"# модель {MODEL} threads={n_thread} loaded {time.time() - t_start:.0f}s")
        M.tstage(tr, t_start, "load")
        t0 = time.time()

        # ── Q1: база на 8 новых задач (greedy + K0 сэмплов на ошибках) ──────────
        new_recs = []
        t_new = time.time()
        for j, (q, e) in enumerate(NEW_TASKS[:args.smoke or len(NEW_TASKS)]):
            g = golds[len(M.ITEMS) + j]
            p = M.prompt_of(q, "raw")
            out, stopped = M.gen_one(tk, model, p, args.max_new, False, args.temp, 0)
            trust = stopped
            ans, cls, via = M.classify(out, g, trust)
            rule, off, _ = M.error_position_chain(out, trust)
            rec = {"i": len(M.ITEMS) + j, "q": q, "gold_expr": e, "gold": g, "prompt": p,
                   "out": out, "ans": ans, "cls": cls, "via": via, "ok": ans == g,
                   "pos_rule": rule, "pos_char": off,
                   "pos_key": M.position_key_chain(out, trust), "n_steps": M.n_steps(e),
                   "stopped_at_answer": stopped}
            if not rec["ok"]:
                votes = []
                for s in range(args.k):
                    seed = 6000 + 100 * rec["i"] + s
                    o2, st2 = M.gen_one(tk, model, p, args.max_new, True, args.temp, seed)
                    a2, c2, _ = M.classify(o2, g, st2)
                    r2, o2c, _ = M.error_position_chain(o2, st2)
                    votes.append({"seed": seed, "ans": a2, "ok": a2 == g,
                                  "pos_key": M.position_key_chain(o2, st2),
                                  "stopped_at_answer": st2})
                rec["samples"] = votes
                rec["n_ok_samples"] = int(sum(v["ok"] for v in votes))
                rec["stable_error"] = (rec["n_ok_samples"] == 0)
                pos = [v["pos_key"] for v in votes]
                rec["n_same_pos"] = int(sum(1 for x in pos if x == rec["pos_key"]))
                # q_var = частота ответов != greedy-ответу среди сэмплов (база возмущения)
                rec["q_var"] = round(
                    sum(1 for v in votes if v["ans"] != ans) / len(votes), 4) if votes else None
            logline(f"[new {rec['i']:2d}] gold={g:4d} ans={ans} {cls} pos={rule}"
                    + (f" ok_s={rec['n_ok_samples']}/{args.k} same_pos={rec['n_same_pos']}"
                       if not rec["ok"] else ""))
            new_recs.append(rec)
        tstage_new = time.time() - t_new
        M.tstage(tr, t0, "new_baseline", n_new=len(new_recs),
                 n_new_wrong=sum(1 for r in new_recs if not r["ok"]), wall_s=round(tstage_new, 1))

        # ── error-задачи: 5 v1 (из стора + rescored r12) + новые ошибки ────────
        feas = json.load(open(STORE_FEAS))
        v1_recs = {r["i"]: r for r in feas["records"]}
        r12 = json.load(open(os.path.join(
            ROOT, "results", "AT8", "AT8_7_feas_rescored_r12.json")))
        r12_wrong = {w["i"]: w for w in r12["r12_vector"]["wrong_records"]}
        v1_wrong_all = [1, 8, 9, 17, 26]  # канон r1.2 (rescored); fail-loud ниже
        v1_wrong_i = v1_wrong_all[:args.smoke] if args.smoke else v1_wrong_all
        for i in v1_wrong_i:
            assert i in v1_recs and not v1_recs[i]["ok"], f"стор: v1 i={i} не ошибка"
            assert i in r12_wrong, f"rescored r12: нет i={i}"
        # n_ok_samples — из стора, n_same_pos — из rescored r12 (в сторе None)
        v1_stab = {i: (v1_recs[i].get("n_ok_samples"), r12_wrong[i]["n_same_pos"])
                   for i in v1_wrong_i}
        error_tasks = [dict(v1_recs[i]) for i in v1_wrong_i] \
            + [dict(r) for r in new_recs if not r["ok"]]
        # позиция вставки — по r1.2 (error_position_chain) из greedy-вывода, единая
        # для v1 и new (стор хранит r1.1 pos_rule=None — не используем)
        for rec in error_tasks:
            trust = rec.get("stopped_at_answer", True)
            rule, off, _ = M.error_position_chain(rec["out"], trust)
            rec["pos_rule"] = rule
            rec["pos_char"] = off

        # ── Q2: C7 на всех error-задачах, обе позиции, K=8 ─────────────────────
        c7_res = []
        t_c7 = time.time()
        for rec in error_tasks:
            g = rec["gold"]
            phrase = c7_phrase(rec["gold_expr"], g)
            per_pos = {}
            for position in ("before-site", "before-task"):
                flips = 0
                n = 0
                for s in range(args.k):
                    seed = 7000 + 100 * rec["i"] + 200 * (position == "before-task") + s
                    cont, stopped = insert_continue(
                        tk, model, rec["prompt"], rec["out"], rec["pos_rule"],
                        rec["pos_char"], phrase, position, args.max_new, True, args.temp, seed)
                    ans, via = M.parse_answer(cont, stopped)
                    ok = flip_correct(ans, g, via)
                    flips += int(ok)
                    n += 1
                per_pos[position] = {"flip": flips, "n": n,
                                     "frac": round(flips / n, 4) if n else None}
            # «флип задачи» = >=1 генерации с ans==gold на ЛЮБОЙ из позиций (per-task деф., TZ §5)
            task_flip = (per_pos["before-site"]["flip"] + per_pos["before-task"]["flip"]) >= 1
            c7_res.append({"i": rec["i"], "gold": g, "phrase": phrase,
                           "pos_rule": rec["pos_rule"],
                           "before_site": per_pos["before-site"],
                           "before_task": per_pos["before-task"],
                           "task_flip": task_flip})
            logline(f"[C7 {rec['i']:2d}] bs={per_pos['before-site']['flip']}/{args.k} "
                    f"bt={per_pos['before-task']['flip']}/{args.k} "
                    f"task_flip={task_flip} phrase={phrase!r}")
        tstage_c7 = time.time() - t_c7
        M.tstage(tr, t0, "c7_calibration", n_error=len(error_tasks), wall_s=round(tstage_c7, 1))

        # ── Q3: валидность позиции (распределение pos_rule на error-задачах) ────
        pos_counts = {}
        for rec in error_tasks:
            pos_counts[rec["pos_rule"]] = pos_counts.get(rec["pos_rule"], 0) + 1
        n_localizable = sum(1 for rec in error_tasks
                            if rec["pos_rule"] in ("bad_chain", "before_answer"))
        # порог TZ §6: >= 0.7 * n_error (масштабируется при n_error < 10)
        pos_ok = n_localizable >= 0.7 * len(error_tasks)

        # ── сводка + решения ────────────────────────────────────────────────────
        n_new_wrong = sum(1 for r in new_recs if not r["ok"])
        # n_pos_rule банка 40 = error-задачи с консистентной позицией (5 v1 + новые ошибки)
        n_pos_rule_40 = sum(1 for rec in error_tasks
                            if rec["pos_rule"] in ("bad_chain", "before_answer"))
        n_usable_40 = sum(1 for i in v1_wrong_i
                          if M.is_usable(v1_stab[i][0], v1_stab[i][1], 4)) \
            + sum(1 for r in new_recs
                  if not r["ok"] and M.is_usable(r.get("n_ok_samples"),
                                                  r.get("n_same_pos"), args.k))
        # C7-гейт (TZ §5): max по позициям >= 50 % error-задач с флипом, m >= 3
        m = len(error_tasks)
        # per-task: флип задачи уже = >=1 на любой позиции; доля задач с флипом
        n_task_flip = sum(1 for r in c7_res if r["task_flip"])
        c7_frac = round(n_task_flip / m, 4) if m else None
        c7_gate_pass = (m >= 3) and (c7_frac is not None and c7_frac >= 0.5)
        c7_stop = (m >= 3) and (c7_frac is not None and c7_frac < 0.5)
        bank_expand = n_pos_rule_40 < 10

        # s/генерацию: база (8 новых: 8 greedy + n_new_wrong*K) + C7 (m*2*K)
        n_gen = len(new_recs) + n_new_wrong * args.k + m * 2 * args.k
        s_per_gen = round(tstage_new / max(1, len(new_recs) + n_new_wrong * args.k), 2) \
            if (len(new_recs) + n_new_wrong * args.k) else None

        summ = {
            "n_bank": len(items), "n_v1": len(M.ITEMS), "n_new": len(NEW_TASKS),
            "n_new_wrong": n_new_wrong,
            "acc_greedy_new": round(
                sum(1 for r in new_recs if r["ok"]) / len(new_recs), 4) if new_recs else None,
            "n_error_total": m,
            "n_pos_rule_40": n_pos_rule_40, "n_usable_40": n_usable_40,
            "pos_counts_error": pos_counts, "n_localizable": n_localizable,
            "c7": {"m": m, "n_task_flip": n_task_flip, "frac": c7_frac,
                   "gate_pass": c7_gate_pass, "stop": c7_stop,
                   "min_m": 3, "threshold": 0.5,
                   "by_pos": {"before_site": round(
                       sum(r["before_site"]["flip"] for r in c7_res)
                       / max(1, sum(r["before_site"]["n"] for r in c7_res)), 4),
                               "before_task": round(
                       sum(r["before_task"]["flip"] for r in c7_res)
                       / max(1, sum(r["before_task"]["n"] for r in c7_res)), 4)}},
            "decisions": {
                "bank_expand_to_64": bank_expand,
                "c7_stop": c7_stop,
                "position_ok": bool(pos_ok),
                "proceed_to_main": (not c7_stop) and bool(pos_ok),
            },
            "s_per_gen_baseline": s_per_gen, "n_gen": n_gen,
        }
        art = {
            "kind": "AT8_7_preflight", "status": "ok",
            "machine": f"at8_7-preflight-{args.revision}",
            "model": MODEL, "revision": args.revision,
            "seed_rule": seed_rule, "max_new": args.max_new, "k": args.k,
            "temp": args.temp, "threads": n_thread, "torch": torch.__version__,
            "items_fp": items_fp, "script_sha256": script_sha,
            "feas_store": os.path.relpath(STORE_FEAS, ROOT),
            "feas_store_sha256": hashlib.sha256(open(STORE_FEAS, "rb").read()).hexdigest(),
            "summary": summ, "new_records": new_recs, "c7": c7_res,
            "wall_s": round(time.time() - t0, 1),
        }
        logline(f"# Q1: new acc_greedy={summ['acc_greedy_new']} wrong={n_new_wrong}/"
                f"{len(new_recs)}; n_pos_rule_40={n_pos_rule_40} n_usable_40={n_usable_40} "
                f"→ expand_to_64={bank_expand}")
        logline(f"# Q2: C7 m={m} task_flip={n_task_flip} frac={c7_frac} "
                f"bs={summ['c7']['by_pos']['before_site']} bt={summ['c7']['by_pos']['before_task']} "
                f"→ gate_pass={c7_gate_pass} STOP={c7_stop}")
        logline(f"# Q3: pos_counts={pos_counts} localizable={n_localizable}/{m} "
                f"→ position_ok={pos_ok}")
        logline(f"# Q4: s/gen={s_per_gen} n_gen={n_gen}")
        logline(f"# ИТОГ: proceed_to_main={summ['decisions']['proceed_to_main']} "
                f"(bank={'64' if bank_expand else '40'}, c7_stop={c7_stop}, pos_ok={pos_ok})")
        logline("AT8_7_PREFLIGHT_DONE")
        log.write_to(log_path)
        log_written = True
        art["log"] = os.path.relpath(log_path, ROOT)
        art["log_md5"] = hashlib.md5(open(log_path, "rb").read()).hexdigest()  # noqa: S324
        dja(art, args.out)
        status = "ok"
        M.tstage(tr, t0, "analysis", proceed=summ["decisions"]["proceed_to_main"])
    finally:
        if not log_written:
            log.write_to(log_path)
        md5 = (hashlib.md5(open(log_path, "rb").read()).hexdigest()
               if os.path.exists(log_path) else None)  # noqa: S324
        M.finish_trackio(tr, t0, status, log_md5=md5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
