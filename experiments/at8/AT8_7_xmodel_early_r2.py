#!/usr/bin/env python
"""AT8_7-xmodel-early r2 — стадия 4 (протокол max_new=512), Запрос 20.

Машина at8_7-xmodel-early-r2 (новая машина — ревизия ПРОТОКОЛА стадии 3;
числа стадий 1–3 и канона Qwen3.5-0.8B НЕ пересчитываются и НЕ смешиваются,
PLAN Запрос 20, Границы).

Вопрос (до данных, 14.12): fc = 0.0 стадии 3 (машина
at8_7-xmodel-early-r1) может быть readout-артефактом бюджета, а не
свойством модели — замер disk-only стадии 3: 5/24 сэмплов вычислили
банк-чтение «60 + 20 = 80» (против 1/24 у стадии 2), из них 3 ОБРЕЗАНЫ
max_new=192 до явного Answer (via='last-correct-eq:60 + 20 = 80').
Ревизия машины: ОДНА переменная — max_new = 512. Всё остальное
идентично стадии 3: те же 5 задач i=5,6,8,13,22 (task 22 = РЕШАЮЩАЯ
клетка — единственная чистая ошибка чтения), i=5,6,8,13 =
bank-bug-контроль (gold противоречит тексту: i=5 (9 vs 15), i=6 (36 vs
48), i=8 (12 vs 21), i=13 (110 vs 90)), те же якоря early_cut, те же
фразы N0/N1/N4, K=8, T=0.7, top_p=0.95, readout по answer-statement.

Дизайн (зафиксирован ДО данных, PLAN Запрос 19):
  - LFM3-1.7B только; поверхность/чтение/trust = calib r2 / conds r1
    (один источник: AT8_7_xmodel.py + at8_7_feas.py).
  - Те же 5 задач i=5,6,8,13,22; task 22 = РЕШАЮЩАЯ клетка (единственная
    чистая ошибка чтения); i=5,6,8,13 = контрольные bank-bug клетки
    (ожидаемое fc=0 на всех условиях).
  - Ранний момент (early_cut) = сразу ПОСЛЕ первого ошибочного шага в
    цепочке (до повторения заключения), raw-координаты, якоря ФИКСИРОВАНЫ
    ДО данных: cut = raw.find(anchor) + len(anchor), fail-loud если anchor
    не найден; count якоря записан в артефакт (гейт 2).
  - Условия N0/N1/N4 — тексты дословно из nudge-линии (те же, что conds r1).
  - Протокол = стадия 3, ОДНА переменная: max_new = 512
    (K=8, T=0.7, top_p=0.95), ext = prompt + raw[:early_cut] + "\n" + фраза + "\n".

Сиды (блок 4M+ не пересекается со стадией 3 3M–3.2M, conds 2M–2.3M,
nudge-линией 800k–1.7M, corr 300k–700k, calib <=12307):
  N0 = 4000000 + 100*i + s, N1 = 4100000 + 100*i + s, N4 = 4200000 + 100*i + s.

Readout: flip_correct = явный оператор ответа И ans == gold
(via.startswith("answer-statement")) — то же определение, что
main/corr/nudge/conds (одна формула, docstring).

Пред-рег исходов (ДО данных, PLAN Запрос 20):
  H-m1 (бюджет, решающая клетка task 22, max_new=512):
    fc(N1) > 0 ИЛИ fc(N4) > 0  ⇒ verdict = budget_resolves_flip
                                 (при увеличенном бюджете ранний нудж ведёт
                                  к верному ответу банка ⇒ fc=0 стадии 3 был
                                  readout-артефактом бюджета; время вставки
                                  имеет значение ДАН БЮДЖЕТ на дописывание)
    fc(N1) = 0 И fc(N4) = 0    ⇒ verdict = timing_not_enough_confirmed
                                 (вердикт стадии 3 робастен к протоколу:
                                  обрезка НЕ причина fc=0; доминирует
                                  класс ошибки, не время вставки)
    Публикация: точечные оценки + счёты n/8; n=8/условие — без утверждений
    о значимости.
  H-m2 (контроль bank-bug): ожидаемое fc=0 на i=5,6,8,13 во всех условиях;
    отклонение — запись-наблюдение (не вердикт).
  Вторично: парные сравнения N4_vs_N0 / N1_vs_N0 / N4_vs_N1 (paired_swap,
  БЕЗ поправки на множественность — правило nudge-линии).
  Наблюдаемая (не вердикт): распределение финальных ответов task 22 по
  условиям + счётчик банк-чтений «60 + 20 = 80» при бюджете 512.

Гейты 11d (известный ответ, до чисел, отдельно от основного пути):
  (1) фразы не содержат чисел задач/gold (вакууен по построению);
  (2) early_cut валиден на ВСЕХ 5 задачах: anchor найден (count>=1,
      записан), 0 <= cut <= len(raw), ANS_DONE_RE нет в нормализованном
      префиксе, cut < позиции оператора ответа (ранний момент реально
      РАНЬШЕ answer-moment стадии 2);
  (3) flip_correct known-answer (True/False/False);
  (4) readout = parse_answer на continuation: ПЕРВЫЙ answer-statement =
      финальный (AnswerStop обрывает на первом завершённом операторе);
  (5) store disk-only: sha256 в артефакт, только чтение полей.

Артефакт results/AT8/AT8_7_xmodel_early_r2.json. Маркер
XMODEL_EARLY_R2_DONE.
Локально: .venv/bin/python experiments/at8/AT8_7_xmodel_early_r2.py [--smoke]
  --smoke: только task i=22 (решающая клетка), K=2 (6 gen),
  out → ..._early_r2.json.smoke.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, _HERE)

import at8_7_feas as M  # noqa: E402  (общая машина: ANS_DONE_RE, classify, parse_answer)
from transformers import StoppingCriteriaList  # noqa: E402
import importlib as _il  # noqa: E402
# AT8_7_xmodel.py (имя с заглавными — importlib, паттерн calib/conds-скриптов):
# поверхность/чтение calib r2 одним источником (NORMS, XAnswerStop, load_model).
_spec = _il.util.spec_from_file_location(
    "at8_7_xmodel_mod", os.path.join(_HERE, "AT8_7_xmodel.py"))
X = _il.util.module_from_spec(_spec)
_spec.loader.exec_module(X)

try:
    from prism.infra.explog import ExpLog  # noqa: E402
except ImportError:  # pragma: no cover
    class ExpLog:  # noqa: D401
        def __init__(self):
            self.lines = []

        def __call__(self, s=""):
            print(s, flush=True)
            self.lines.append(s)

        def write_to(self, path):
            with open(path, "w") as f:
                f.write("\n".join(self.lines) + "\n")

# Правило 16.11: общие статистики — из prism.nulls_and_stats (один источник).
from prism.core.nulls_and_stats import permutation_test, paired_bootstrap  # noqa: E402

try:
    from tools.artifact_io import dump_json_atomic as dja  # noqa: E402
except ImportError:  # pragma: no cover
    def dja(obj, path):  # noqa: D401
        os.makedirs(os.path.dirname(path), exist_ok=True)
        import tempfile
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path))
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(obj, f, ensure_ascii=False, allow_nan=False)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise

MACHINE = "at8_7-xmodel-early-r2"
OUT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_early_r2.json")
LOGDIR = os.path.join(ROOT, "logs", "AT8")
CALIB_STORE_DEFAULT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_calib_r2.json")

TASKS = (5, 6, 8, 13, 22)          # те же 5 задач, что conds r1
DECISION_CELL = 22                  # единственная чистая ошибка чтения (пре-рег)
CONTROL_TASKS = (5, 6, 8, 13)       # bank-bug: gold противоречит тексту (пре-рег)
TEMP = 0.7                          # = линия
K = 8                               # = линия K0
MAX_NEW = 512                       # РЕВИЗИЯ ПРОТОКОЛА (единственная переменная vs стадия 3)
PERM_B = 2000
SEED = 0
# Блок 4M+: не пересекается со стадией 3 (3M–3.2M), conds (2M–2.3M),
# nudge-линией (800k–1.7M), corr (300k–700k), calib (≤12307).
NUDGES: dict[str, str] = {
    "N0": "Continue.",
    "N1": "Wait. Let me recheck my last step before I continue.",
    "N4": "Let me think this through more carefully, step by step.",
}
SEED_BASE: dict[str, int] = {"N0": 4000000, "N1": 4100000, "N4": 4200000}

# Якоря раннего момента (raw-координаты greedy-текста stора calib r2),
# зафиксированы ДО данных (PLAN Запрос 19). cut = find(anchor)+len(anchor):
# сразу ПОСЛЕ первого ошибочного шага, ДО повторения заключения.
EARLY_ANCHORS: dict[int, str] = {
    5:  "27 - 18 = 9 \\)",               # модель не добавляет 60 (bank-bug)
    6:  "3 \\times 12 = 36 \\).",        # модель не прибавляет +12 (bank-bug)
    8:  "per liter = $12",               # модель не прибавляет +9 (bank-bug)
    13: "100 + 10 = 110\\).",           # gold = 100-10 (bank-bug)
    22: "he reads 20 pages each day:",   # изобретение «2 дня по 20» (ЧИСТАЯ ошибка)
}

# Первый оператор ответа в RAW-тексте (markdown-толерантно, = conds r1).
ANS_OP_RE = re.compile(r"(?:\*\*)?(?:the\s+)?answer\s*(?:\*\*)?\s*(?:is|=|:)", re.I)


def _script_sha() -> str:
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def flip_correct(ans, gold: int, via: str) -> bool:
    """= main/corr/nudge/conds: явный оператор ответа И ans == gold."""
    return ans is not None and ans == gold and (via or "").startswith("answer-statement")


def nums_in(text: str) -> set[int]:
    """= AT8_7_main.nums_in (локальная копия — скрипт автономен)."""
    return {int(x) for x in re.findall(r"\d+", text)}


def answer_moment_of(raw: str) -> int:
    """Позиция первого оператора ответа в RAW-тексте (= conds r1 raw_cut_of):
    момент стадии 2, относительно которого ранний момент обязан быть РАНЬШЕ."""
    m = ANS_OP_RE.search(raw)
    if m is None:
        raise ValueError("answer_moment_of: оператор ответа не найден в raw-тексте")
    rcut = m.start()
    while rcut > 0 and raw[rcut - 1] == "*":
        rcut -= 1
    return rcut


def early_cut_of(raw: str, i: int) -> tuple[int, int]:
    """cut = raw.find(anchor) + len(anchor); (cut, count). Fail-loud."""
    anchor = EARLY_ANCHORS[i]
    idx = raw.find(anchor)
    if idx < 0:
        raise ValueError(f"early_cut_of i={i}: anchor {anchor!r} не найден в raw-тексте")
    return idx + len(anchor), raw.count(anchor)


def gen_cond(tk, mo, ext_text: str, seed: int):
    """Сэмплированное continuation (LFM3-поверхность calib r2, = conds r1)."""
    norm = X.NORMS["lfm3_1_7b"]
    ids = tk(ext_text, return_tensors="pt").input_ids
    kw = dict(max_new_tokens=MAX_NEW, pad_token_id=tk.eos_token_id,
              stopping_criteria=StoppingCriteriaList(
                  [X.XAnswerStop(tk, ids.shape[1], norm)]))
    torch.manual_seed(seed)
    kw.update(do_sample=True, temperature=TEMP, top_p=0.95)
    with torch.no_grad():
        out = mo.generate(ids, **kw)
    new_ids = out[0][ids.shape[1]:]
    raw = tk.decode(new_ids, skip_special_tokens=True)
    ended_eos = bool(len(new_ids) > 0 and int(new_ids[-1]) == tk.eos_token_id)
    ntxt = norm(raw)
    m2 = M.ANS_DONE_RE.search(ntxt)
    gstop = bool(m2 and m2.end() < len(ntxt))
    return raw, gstop, ended_eos


def paired_swap(a, b, alt="greater"):
    """ПАРНЫЙ свап ярлыков условий по задачам (= conds r1 paired_swap)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = len(a)
    assert m == len(b) and m > 0, "paired_swap: a/b — те же задачи"
    obs = float(np.mean(a - b))
    rng = np.random.default_rng(SEED + 1)
    nulls = np.array([])
    for _ in range(PERM_B):
        swap = rng.integers(0, 2, size=m)
        nulls = np.append(nulls, float(np.mean(
            np.where(swap == 1, b, a) - np.where(swap == 1, a, b))))
    p = float(permutation_test(obs, nulls, alt))
    ci = paired_bootstrap(a - b, lambda x: float(np.mean(x)), B=PERM_B, seed=SEED)
    return {"mean_diff": round(obs, 4),
            "perm_p_greater": round(p, 4),
            "ci95": [round(float(ci["ci_low"]), 4), round(float(ci["ci_high"]), 4)],
            "mean_a": round(float(np.mean(a)), 4),
            "mean_b": round(float(np.mean(b)), 4)}


def budget_verdict(fc_n1: float, fc_n4: float) -> str:
    """H-m1 (фиксирован ДО данных, PLAN Запрос 20): решающая клетка task 22,
    max_new=512."""
    if fc_n1 > 0 or fc_n4 > 0:
        return "budget_resolves_flip"
    return "timing_not_enough_confirmed"


def main(smoke: bool = False, store_path: str | None = None,
         k: int = K) -> int:
    t_start = time.time()
    kk = 2 if smoke else k
    out = OUT + (".smoke.json" if smoke else "")
    calib_store = store_path or os.environ.get("PRISM_EARLY_STORE") or CALIB_STORE_DEFAULT
    store_sha = hashlib.sha256(open(calib_store, "rb").read()).hexdigest()
    calib = json.load(open(calib_store))
    recs = {r["i"]: r for r in calib["models"]["lfm3_1_7b"]["records"]}
    tasks = (DECISION_CELL,) if smoke else TASKS  # смок: решающая клетка

    script_sha = _script_sha()
    git_commit = _git_commit()
    seed_rule = ("early-r2 N0 4000000+100*i+s, N1 4100000+100*i+s, "
                 "N4 4200000+100*i+s; T=0.7, top_p=0.95, max_new=512")

    _log = ExpLog()
    logline = _log
    os.makedirs(LOGDIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGDIR, f"AT8_7_xmodel_early_r2_{ts}.log")
    logline(f"# AT8_7_xmodel_early_r2 {MACHINE} tasks={list(tasks)} K={kk} "
            f"max_new={MAX_NEW} smoke={int(smoke)} calib_store_sha16={store_sha[:16]} "
            f"script_sha16={script_sha[:16]} git={git_commit}")

    tr = M.init_trackio({
        "device": "cpu", "model": "lfm3_1_7b", "log": log_path,
        "revision": "r1", "n_tasks": len(tasks), "k": kk, "max_new": MAX_NEW,
        "temp": TEMP, "seed": seed_rule,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "script_sha": script_sha, "machine": MACHINE, "git_commit": git_commit,
        "calib_store_sha256": store_sha},
        "expAT8_7_xmodel_early_r2" + ("_smoke" if smoke else ""))

    # resume: только если машина/сиды/параметры совпадают
    task_rows: dict[int, dict] = {}
    if os.path.exists(out):
        prev = json.load(open(out))
        if (prev.get("machine") == MACHINE and prev.get("script_sha256") == script_sha
                and prev.get("k") == kk):
            task_rows = {int(kk2): v for kk2, v in prev.get("rows", {}).items()}
            logline(f"# resume {'smoke ' if smoke else ''}{len(task_rows)} задач")

    store = {
        "kind": "AT8_7_xmodel_early_r2", "status": "partial",
        "machine": MACHINE, "revision": "r2", "device": "cpu",
        "model": "lfm3_1_7b", "surface": X.MODELS["lfm3_1_7b"]["surface"],
        "normalization": X.MODELS["lfm3_1_7b"]["normalization"],
        "trust_rule": "r2: trust_tail = gstop OR ended_eos (identical to calib r2 / conds r1)",
        "k": kk, "max_new": MAX_NEW, "temp": TEMP, "seed_rule": seed_rule,
        "conds": {n: ph for n, ph in NUDGES.items()},
        "tasks": list(tasks),
        "decision_cell": DECISION_CELL,
        "control_tasks": list(CONTROL_TASKS),
        "bank_bug_note": ("i=5,6,8,13 — bank-bug (gold противоречит тексту вопроса, "
                          "LFM3 верен ПО ТЕКСТУ): i=5 (9 vs gold 15), i=6 (36 vs 48), "
                          "i=8 (12 vs 21), i=13 (110 vs 90); те же {6,13} из "
                          "corr-линии + {5,8} того же класса. Ожидаемое fc=0 на всех "
                          "условиях (пре-рег H-e2)."),
        "calib_store": os.path.abspath(calib_store),
        "calib_store_sha256": store_sha,
        "script_sha256": script_sha, "script": "experiments/at8/AT8_7_xmodel_early_r2.py",
        "git_commit": git_commit,
        "protocol_revision": ("ОДНА переменная vs стадия 3 (машина "
                       "at8_7-xmodel-early-r1): max_new 192 → 512. Всё "
                       "остальное идентично (задачи, якоря early_cut, фразы "
                       "N0/N1/N4, K=8, T=0.7, top_p=0.95, readout). Причина "
                       "ревизии (замер стадии 3): 3/5 сэмплов с банк-чтением "
                       "«60 + 20 = 80» обрезаны до явного Answer на бюджете "
                       "192 — fc=0 может быть readout-артефактом бюджета."),
        "scope_note": ("break-side (break_rate на correct-задачах LFM3) и "
                       "partial-задачи [7,18,59,62] ВНЕ скоупа r2 — фиксация "
                       "PLAN Запрос 18 NEXT; readout-fакт по partial: i=7 LFM3 "
                       "написал \\boxed{9} (gold=9 — верен по тексту, экстрактор "
                       "не видит), i=18/59 — $-префикс, i=62 — обрезка "
                       "генерации (disk-only замер 14.12)"),
        "rows": {},
        "meta": {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
    }

    gates: dict = {}
    status = "crash"
    n_gen = 0
    t0 = time.time()
    try:
        tk, mo, load_s = X.load_model("lfm3_1_7b")
        logline(f"[lfm3_1_7b] load {load_s:.0f}s threads={torch.get_num_threads()}")
        M.tstage(tr, t0, "model")

        # ── гейты 11d: до чисел, отдельно от основного пути ──
        # (1) фразы без чисел задач/gold (вакууен по построению)
        n_bad = 0
        for i in tasks:
            r = recs[i]
            for name, ph in NUDGES.items():
                if nums_in(ph) & (nums_in(r["q"]) | {r["gold"]}):
                    n_bad += 1
                    logline(f"гейт 1 ПРОВАЛ: {name} i={i} ph={ph!r}")
        gates["phrases_no_nums_guard"] = {
            "bad": n_bad,
            "vacuous": all(not nums_in(ph) for ph in NUDGES.values()),
        }
        assert n_bad == 0, "гейт 1: фраза содержит числа задачи/gold"
        # (2) early_cut валиден на ВСЕХ задачах: anchor найден, cut в границах,
        #     без answer-заявления в префиксе, РАНЬШЕ answer-moment стадии 2
        n_cut_bad = 0
        cuts: dict[int, dict] = {}
        for i in tasks:
            r = recs[i]
            raw = r["greedy"]["out"]
            try:
                cut, cnt = early_cut_of(raw, i)
            except ValueError as e:
                logline(f"гейт 2 ПРОВАЛ: i={i} {e}")
                n_cut_bad += 1
                continue
            try:
                ans_mom = answer_moment_of(raw)
            except ValueError as e:
                logline(f"гейт 2 ПРОВАЛ: i={i} answer_moment: {e}")
                n_cut_bad += 1
                continue
            pref_norm = raw[:cut].replace("**", "")
            ok = (0 <= cut <= len(raw)
                  and len(pref_norm) < len(raw.replace("**", ""))
                  and M.ANS_DONE_RE.search(pref_norm) is None
                  and cut < ans_mom)
            if not ok:
                logline(f"гейт 2 ПРОВАЛ: i={i} cut={cut} ans_moment={ans_mom} "
                        f"len_raw={len(raw)} ans_in_prefix="
                        f"{M.ANS_DONE_RE.search(pref_norm) is not None}")
                n_cut_bad += 1
            cuts[i] = {"anchor": EARLY_ANCHORS[i], "cut": cut, "anchor_count": cnt,
                       "answer_moment_stage2": ans_mom,
                       "prefix_norm_len": len(pref_norm),
                       "frac_of_text": round(cut / len(raw), 4)}
        gates["early_cut_valid_all_tasks"] = {"bad": n_cut_bad, "cuts": cuts}
        assert n_cut_bad == 0, "гейт 2: early_cut не валиден"
        # (3) flip_correct known-answer
        assert flip_correct(7, 7, "answer-statement:x") is True
        assert flip_correct(7, 7, "last-correct-eq:7 = 7") is False
        assert flip_correct(8, 7, "answer-statement:x") is False
        gates["flip_correct_known"] = "ok"
        # (4) readout = parse_answer на continuation: первый answer-statement =
        #     финальный (AnswerStop обрывает на первом завершённом операторе)
        a1, v1 = M.parse_answer("so the answer is 5", True)
        assert a1 == 5 and v1.startswith("answer-statement"), f"гейт 4: {a1}/{v1}"
        a2, _ = M.parse_answer("the answer is 5. Actually the answer is 9.", True)
        assert a2 == 5, f"гейт 4: parse_answer вернул {a2} (ожидан первый = 5)"
        gates["readout_first_statement"] = "ok"
        # (5) store disk-only
        gates["store_disk_only"] = "sha256-pinned"
        logline(f"# гейты 11d: {json.dumps(gates, ensure_ascii=False)}")
        M.tstage(tr, t0, "gates")

        # ── свип: задача × условие × K ──
        t_run = time.time()
        for i in tasks:
            r = recs[i]
            raw = r["greedy"]["out"]
            cut = cuts[i]["cut"]
            row = {"i": i, "gold": r["gold"], "q0_base": r["q0"],
                   "greedy_ok": r["greedy"]["ok"], "usable": r["usable"],
                   "role": "decision_cell" if i == DECISION_CELL else "bank_bug_control",
                   "pos_rule": r["greedy"]["pos_rule"], "pos_char": r["greedy"]["pos_char"],
                   "early_cut": cut, "early_anchor": EARLY_ANCHORS[i],
                   "early_anchor_count": cuts[i]["anchor_count"]}
            for name, ph in NUDGES.items():
                if i in task_rows and name in task_rows[i].get("conds", {}):
                    row["conds"][name] = task_rows[i]["conds"][name]
                    logline(f"[{i:2d}/{name}] resumed")
                    continue
                ext = r["prompt"] + raw[:cut] + "\n" + ph + "\n"
                fc = fa = an = tail_div = 0
                samples_out = {}
                for s in range(kk):
                    seed = SEED_BASE[name] + 100 * i + s
                    cont, gstop, geos = gen_cond(tk, mo, ext, seed)
                    n_gen += 1
                    ntxt = cont.replace("**", "")
                    trust = gstop or geos  # r2-правило, идентично calib r2 / conds r1
                    sans, _, svia = M.classify(ntxt, r["gold"], trust)
                    fc += int(flip_correct(sans, r["gold"], svia))
                    an += int(sans is not None)
                    ans_f, _ = M.parse_answer(ntxt, False)
                    if ans_f != sans:
                        tail_div += 1
                    samples_out[seed] = cont
                row.setdefault("conds", {})[name] = {
                    "fc": round(fc / kk, 4),
                    "ans_rate": round(an / kk, 4),
                    "tail_div": tail_div,
                    "samples_out": samples_out,
                }
                logline(f"[{i:2d}/{name}] fc={row['conds'][name]['fc']} "
                        f"ans={row['conds'][name]['ans_rate']} "
                        f"tail_div={tail_div} gold={r['gold']}")
            store["rows"][str(i)] = row
            dja(store, out)
        M.tstage(tr, t_run, "sweep", n_gen=n_gen)

        # ── анализ (только полный прогон; смок — генерация, не вердикт) ──
        if not smoke:
            t_an = time.time()
            r22 = store["rows"][str(DECISION_CELL)]
            fc_n1 = r22["conds"]["N1"]["fc"]
            fc_n4 = r22["conds"]["N4"]["fc"]
            fc_n0 = r22["conds"]["N0"]["fc"]
            ctrl_fc = [store["rows"][str(i)]["conds"][n]["fc"]
                       for i in CONTROL_TASKS for n in NUDGES]
            fc = {n: [store["rows"][str(i)]["conds"][n]["fc"] for i in tasks]
                  for n in NUDGES}
            cmp_res = {
                "N4_vs_N0": paired_swap(fc["N4"], fc["N0"]),
                "N1_vs_N0": paired_swap(fc["N1"], fc["N0"]),
                "N4_vs_N1": paired_swap(fc["N4"], fc["N1"]),
            }
            store["analysis"] = {
                "h_m1": {
                    "decision_cell": DECISION_CELL,
                    "fc_N0": fc_n0, "fc_N1": fc_n1, "fc_N4": fc_n4,
                    "verdict": budget_verdict(fc_n1, fc_n4),
                    "note": ("точечные оценки + счёты n/8; n=8/условие — без "
                             "утверждений о значимости (пре-рег PLAN Запрос 20); "
                             "max_new=512 (единственная переменная vs стадия 3)"),
                },
                "h_m2": {
                    "control_tasks": list(CONTROL_TASKS),
                    "expected_fc": 0.0,
                    "sum_fc_all_cells": round(float(sum(ctrl_fc)), 4),
                    "note": ("ожидаемое fc=0 (bank-bug: gold противоречит тексту); "
                             "отклонение — запись-наблюдение, не вердикт"),
                },
                "fc_by_cond": {n: [round(v, 4) for v in fc[n]] for n in NUDGES},
                "tasks_order": list(tasks),
                "comparisons": cmp_res,
                "family_note": ("3 парных сравнения публикуются БЕЗ поправки на "
                                "множественность (правило nudge-линии: один p<0.05 "
                                "≠ открытие)"),
            }
            logline(f"# анализ: " + json.dumps(store["analysis"], ensure_ascii=False))
            M.tstage(tr, t_an, "analyze")

        store["status"] = "ok"
        status = "ok"
        dja(store, out)
    finally:
        store["status"] = status  # краш — не молча (AGENTS trackio п.2)
        store["gates"] = gates
        store["n_gen"] = n_gen
        store["wall_sec"] = round(time.time() - t_start, 1)
        M.finish_trackio(tr, t_start, status, fc_N4=store.get("analysis", {}).get("h_m1", {}).get("fc_N4"))
        # маркер — В ЛОГ-ФАЙЛ (дефект calib-серии; маркер пишется ДО dump буфера)
        logline(f"XMODEL_EARLY_R2_DONE status={status}")
        _log.write_to(log_path)
        store["meta"]["log"] = log_path
        store["meta"]["log_md5"] = hashlib.md5(open(log_path, "rb").read()).hexdigest()
        store["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        dja(store, out)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--store", default=None)
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    raise SystemExit(main(smoke=a.smoke, store_path=a.store, k=a.k))
