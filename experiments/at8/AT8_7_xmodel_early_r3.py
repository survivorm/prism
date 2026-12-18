#!/usr/bin/env python
"""AT8_7-xmodel-early r3 — стадия 5 (подтверждение флипа N1-task-22, K=32), Запрос 21.

Машина at8_7-xmodel-early-r3 (новая машина — подтверждающий прогон стадии 4;
числа стадий 1–4 и канона Qwen3.5-0.8B НЕ пересчитываются и НЕ смешиваются,
PLAN Запрос 21, Границы).

Вопрос (до данных, 14.12): стадия 4 (машина at8_7-xmodel-early-r2, коммит
d418ffb) дала fc(N1) = 2/8 = 0.25 на решающей клетке task 22 (max_new=512,
T=0.7) — машинный вердикт H-m1 = budget_resolves_flip. n=8/условие — без
значимости (пре-рег). Флип N1-специфичен и воспроизводим на свежих сидах,
или это шум T=0.7? Подтверждение: свежие сиды (блок 5M+), K = 8 → 32,
task 22 only (N0/N1/N4); ПРОТОКОЛ НА СЭМПЛ идентичен r2 (max_new=512, T=0.7,
top_p=0.95, фразы N0/N1/N4 дословно, early_cut-якорь, readout по
answer-statement). bank-bug-контроли (i=5,6,8,13) НЕ перепускаются: r2 уже
дал 12 контрольных клеток fc=0 (H-m2 подтверждено).

Дизайн (зафиксирован ДО данных, PLAN Запрос 21):
  - LFM3-1.7B только; поверхность/чтение/trust = calib r2 / conds r1 /
    early r2 (один источник: AT8_7_xmodel.py + at8_7_feas.py).
  - Task 22 = решающая клетка (единственная чистая ошибка чтения LFM3):
    по тексту «20 страниц в день» → 60 + 40 = 100, банк ждёт чтение «2 дня»
    (gold 80).
  - Ранний момент (early_cut) = сразу ПОСЛЕ первого ошибочного шага, якорь
    «he reads 20 pages each day:» (тот же, что early r1/r2), raw-координаты,
    fail-loud; cut обязан воспроизвести cut=120 / frac_of_text=0.5581
    стора r2 (гейт 2).
  - ext = prompt + raw[:early_cut] + "\\n" + фраза + "\\n".

Сиды (блок 5M+ не пересекается с early r2 (4M–4.2M), стадией 3 (3M–3.2M),
conds (2M–2.3M), nudge-линией (800k–1.7M), corr (300k–700k), calib (≤12307);
exec-гейт 6):
  N0 = 5000000 + 100*i + s, N1 = 5100000 + 100*i + s, N4 = 5200000 + 100*i + s,
  i=22, s=0..31.

Readout: flip_correct = явный оператор ответа И ans == gold
(via.startswith("answer-statement")) — то же определение, что
main/corr/nudge/conds/early r1/r2 (одна формула, docstring).

Пред-рег исходов (ДО данных, PLAN Запрос 21):
  H-c1 (N1, решающая клетка task 22, K=32): k1 = число сэмплов с явным
  «Answer: 80» (n_fc):
    k1 = 0                                         ⇒ flip_refuted
                                               (2/8 стадии 4 — шум T=0.7;
                                                fc(N1)=0 на свежих сидах)
    1 <= k1 <= 3                                   ⇒ flip_weak
                                               (согласно точечной оценке r2,
                                                слабо: n=32 не отделяет от шума)
    k1 >= 4 И fc(N1) > fc(N0) И fc(N1) > fc(N4)    ⇒ flip_confirmed
                                               (флип N1-специфичен и
                                                воспроизводим на свежих сидах)
    k1 >= 4 И НЕ N1-специфично                     ⇒ flip_not_n1_specific
                                               (флипы есть, но не
                                                N1-специфичны — переписать
                                                механизм)
  Мощность (зафиксирована до данных, биномиальное n=32):
    P(k1 >= 4 | p = 0.25) ≈ 0.975; P(k1 >= 4 | p = 0.125) ≈ 0.58.
  H-c2 (N0/N4): только отчёт fc — без вердикта (наблюдение).
  Утверждений о значимости НЕТ (сэмплирование T=0.7, правило линии).
  Наблюдаемые (не вердикты): распределение финальных ответов task 22 по
  условиям + счётчик банк-чтений «60 + 20 = 80» в continuation (тот же
  счётчик, что стадия 3).

Гейты 11d (известный ответ, до чисел, отдельно от основного пути):
  (1) фразы не содержат чисел задачи/gold (вакууен по построению);
  (2) early_cut валиден на task 22: anchor найден (count>=1, записан),
      0 <= cut <= len(raw), ANS_DONE_RE нет в нормализованном префиксе,
      cut < позиции оператора ответа; ПЛЮС cut обязан воспроизвести
      cut=120 / frac_of_text=0.5581 / answer_moment_stage2=196 из стора
      r2 (те же calib-store и якорь — иначе что-то изменилось в каноне);
  (3) flip_correct known-answer (True/False/False);
  (4) readout = parse_answer на continuation: ПЕРВЫЙ answer-statement =
      финальный (AnswerStop обрывает на первом завершённом операторе);
  (5) confirm_verdict known-answer (4 ветки: 0→refuted, 2→weak,
      4-специфично→confirmed, 4-неспецифично→not_n1_specific);
  (6) сиды 0 пересечений с 2M/3M/4M блоками на task 22 (exec, точные
      множества) + min(r3-сидов) > 4.5M;
  (7) store disk-only: sha256 в артефакт, только чтение полей.

Артефакт results/AT8/AT8_7_xmodel_early_r3.json. Маркер
XMODEL_EARLY_R3_DONE.
Локально: .venv/bin/python experiments/at8/AT8_7_xmodel_early_r3.py [--smoke]
  --smoke: только task i=22 (решающая клетка), K=2 (6 gen),
  out → ..._early_r3.json.smoke.json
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
from collections import Counter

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

MACHINE = "at8_7-xmodel-early-r3"
OUT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_early_r3.json")
LOGDIR = os.path.join(ROOT, "logs", "AT8")
CALIB_STORE_DEFAULT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_calib_r2.json")
R2_STORE_DEFAULT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_early_r2.json")

TASKS = (22,)                     # только решающая клетка (подтверждающий прогон)
DECISION_CELL = 22
TEMP = 0.7                        # = линия = r2
K = 32                            # ПОДТВЕРЖДЕНИЕ: K 8 → 32 свежие сиды (единственная переменная vs r2)
MAX_NEW = 512                     # = r2
BANK_READ_RE = re.compile(r"60\s*\+\s*20\s*=\s*80")  # счётчик стадии 3 (наблюдаемая)
NUDGES: dict[str, str] = {
    "N0": "Continue.",
    "N1": "Wait. Let me recheck my last step before I continue.",
    "N4": "Let me think this through more carefully, step by step.",
}
# Блок 5M+: не пересекается с early r2 (4M–4.2M), стадией 3 (3M–3.2M),
# conds (2M–2.3M), nudge-линией (800k–1.7M), corr (300k–700k), calib (≤12307).
SEED_BASE: dict[str, int] = {"N0": 5000000, "N1": 5100000, "N4": 5200000}

# Якорь раннего момента task 22 (raw-координаты greedy-текста stора calib r2),
# зафиксирован ДО данных (PLAN Запрос 19; тот же, что early r1/r2).
EARLY_ANCHORS: dict[int, str] = {
    22: "he reads 20 pages each day:",  # изобретение «2 дня по 20» (ЧИСТАЯ ошибка)
}

def _r2_cut_expectation() -> dict:
    """Ожидаемые значения гейта 2 Читаются из стора r2 (источник = артефакт,
    не память — правило 11b). results/AT8/AT8_7_xmodel_early_r2.json,
    gates.early_cut_valid_all_tasks.cuts["22"] (коммит d418ffb): те же
    calib-store и якорь ⇒ cut обязан воспроизвестись."""
    r2 = json.load(open(R2_STORE_DEFAULT))
    c = r2["gates"]["early_cut_valid_all_tasks"]["cuts"]["22"]
    return {"cut": int(c["cut"]), "anchor_count": int(c["anchor_count"]),
            "answer_moment_stage2": int(c["answer_moment_stage2"]),
            "frac_of_text": float(c["frac_of_text"])}

# Первый оператор ответа в RAW-тексте (markdown-толерантно, = conds r1 / early r2).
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
    """= main/corr/nudge/conds/early r1/r2: явный оператор ответа И ans == gold."""
    return ans is not None and ans == gold and (via or "").startswith("answer-statement")


def nums_in(text: str) -> set[int]:
    """= AT8_7_main.nums_in (локальная копия — скрипт автономен)."""
    return {int(x) for x in re.findall(r"\d+", text)}


def answer_moment_of(raw: str) -> int:
    """Позиция первого оператора ответа в RAW-тексте (= conds r1 / early r2):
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


def confirm_verdict(k_n1: int, fc_n1: float, fc_n0: float, fc_n4: float) -> str:
    """H-c1 (зафиксировано ДО данных, PLAN Запрос 21): task 22, N1, K=32
    свежие сиды. Полный разрез исходов (все комбинации k1/fc покрываются)."""
    if k_n1 == 0:
        return "flip_refuted"
    if k_n1 <= 3:
        return "flip_weak"
    if fc_n1 > fc_n0 and fc_n1 > fc_n4:
        return "flip_confirmed"
    return "flip_not_n1_specific"


def seed_sets(k: int) -> dict[str, set[int]]:
    """Сиды r3 по условиям (i = DECISION_CELL)."""
    return {name: {SEED_BASE[name] + 100 * DECISION_CELL + s for s in range(k)}
            for name in NUDGES}


def gen_cond(tk, mo, ext_text: str, seed: int):
    """Сэмплированное continuation (LFM3-поверхность calib r2, = early r2)."""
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


def main(smoke: bool = False, store_path: str | None = None,
         k: int = K) -> int:
    t_start = time.time()
    kk = 2 if smoke else k
    out = OUT + (".smoke.json" if smoke else "")
    calib_store = store_path or os.environ.get("PRISM_EARLY_STORE") or CALIB_STORE_DEFAULT
    store_sha = hashlib.sha256(open(calib_store, "rb").read()).hexdigest()
    calib = json.load(open(calib_store))
    recs = {r["i"]: r for r in calib["models"]["lfm3_1_7b"]["records"]}
    tasks = TASKS  # только task 22 (смок и полный прогон — одна клетка)

    script_sha = _script_sha()
    git_commit = _git_commit()
    seed_rule = ("early-r3 N0 5000000+100*i+s, N1 5100000+100*i+s, "
                 "N4 5200000+100*i+s (i=22, s=0..31); T=0.7, top_p=0.95, max_new=512")

    _log = ExpLog()
    logline = _log
    os.makedirs(LOGDIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGDIR, f"AT8_7_xmodel_early_r3_{ts}.log")
    logline(f"# AT8_7_xmodel_early_r3 {MACHINE} tasks={list(tasks)} K={kk} "
            f"max_new={MAX_NEW} smoke={int(smoke)} calib_store_sha16={store_sha[:16]} "
            f"script_sha16={script_sha[:16]} git={git_commit}")

    tr = M.init_trackio({
        "device": "cpu", "model": "lfm3_1_7b", "log": log_path,
        "revision": "r1", "n_tasks": len(tasks), "k": kk, "max_new": MAX_NEW,
        "temp": TEMP, "seed": seed_rule,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "script_sha": script_sha, "machine": MACHINE, "git_commit": git_commit,
        "calib_store_sha256": store_sha},
        "expAT8_7_xmodel_early_r3" + ("_smoke" if smoke else ""))

    # resume: только если машина/сиды/параметры совпадают
    task_rows: dict[int, dict] = {}
    if os.path.exists(out):
        prev = json.load(open(out))
        if (prev.get("machine") == MACHINE and prev.get("script_sha256") == script_sha
                and prev.get("k") == kk):
            task_rows = {int(kk2): v for kk2, v in prev.get("rows", {}).items()}
            logline(f"# resume {'smoke ' if smoke else ''}{len(task_rows)} задач")

    store = {
        "kind": "AT8_7_xmodel_early_r3", "status": "partial",
        "machine": MACHINE, "revision": "r3", "device": "cpu",
        "model": "lfm3_1_7b", "surface": X.MODELS["lfm3_1_7b"]["surface"],
        "normalization": X.MODELS["lfm3_1_7b"]["normalization"],
        "trust_rule": "r2: trust_tail = gstop OR ended_eos (identical to calib r2 / conds r1 / early r2)",
        "k": kk, "max_new": MAX_NEW, "temp": TEMP, "seed_rule": seed_rule,
        "conds": {n: ph for n, ph in NUDGES.items()},
        "tasks": list(tasks),
        "decision_cell": DECISION_CELL,
        "scope_note": ("bank-bug-контроли (i=5,6,8,13) ВНЕ скоупа r3 — r2 дал "
                       "12 контрольных клеток fc=0 (H-m2 подтверждено, коммит "
                       "d418ffb); break-side и partial-задачи [7,18,59,62] "
                       "ВНЕ скоупа (PLAN Запрос 18 NEXT). r2-значения "
                       "(fc N0=0/8, N1=2/8, N4=0/8, семена блока 4M+) остаются "
                       "в сторе r2 и не пересчитываются (Границы PLAN "
                       "Запроса 21)."),
        "calib_store": os.path.abspath(calib_store),
        "calib_store_sha256": store_sha,
        "r2_prior": {"store": "results/AT8/AT8_7_xmodel_early_r2.json",
                     "fc_N0": 0.0, "fc_N1": 0.25, "fc_N4": 0.0, "k": 8,
                     "note": "та же клетка, тот же протокол на сэмпл, семена блока 4M+ — prior, не пересчёт"},
        "script_sha256": script_sha, "script": "experiments/at8/AT8_7_xmodel_early_r3.py",
        "git_commit": git_commit,
        "protocol_revision": ("Подтверждающий прогон стадии 4 (машина "
                       "at8_7-xmodel-early-r2): task 22 only, K=32 СВЕЖИЕ "
                       "сиды (блок 5M+, 0 пересечений с блоками 2M/3M/4M — "
                       "гейт 6). Протокол на сэмпл идентичен r2 (max_new=512, "
                       "T=0.7, top_p=0.95, фразы N0/N1/N4, early_cut-якорь, "
                       "readout по answer-statement). Причина (замер стадии 4): "
                       "fc(N1)=2/8 при n=8 без значимости — флип "
                       "N1-специфичен и воспроизводим, или шум T=0.7."),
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
        # (1) фразы без чисел задачи/gold (вакууен по построению)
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
        # (2) early_cut валиден на task 22 + обязан воспроизвести cut стора r2
        exp22 = _r2_cut_expectation()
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
            # воспроизведение стора r2 (тот же calib-store и якорь):
            ok_r2 = (cut == exp22["cut"]
                     and cnt == exp22["anchor_count"]
                     and ans_mom == exp22["answer_moment_stage2"]
                     and round(cut / len(raw), 4) == exp22["frac_of_text"])
            if not ok or not ok_r2:
                logline(f"гейт 2 ПРОВАЛ: i={i} cut={cut} (ожид. {exp22['cut']}) "
                        f"ans_moment={ans_mom} (ожид. {exp22['answer_moment_stage2']}) "
                        f"frac={round(cut/len(raw),4)} (ожид. {exp22['frac_of_text']})")
                n_cut_bad += 1
            cuts[i] = {"anchor": EARLY_ANCHORS[i], "cut": cut, "anchor_count": cnt,
                       "answer_moment_stage2": ans_mom,
                       "prefix_norm_len": len(pref_norm),
                       "frac_of_text": round(cut / len(raw), 4)}
        gates["early_cut_valid_task22"] = {"bad": n_cut_bad, "cuts": cuts,
                                           "r2_store_expectation": exp22,
                                           "r2_store": os.path.abspath(R2_STORE_DEFAULT)}
        assert n_cut_bad == 0, "гейт 2: early_cut не валиден или не воспроизводит стора r2"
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
        # (5) confirm_verdict known-answer (4 ветки пре-rega)
        assert confirm_verdict(0, 0.0, 0.0, 0.0) == "flip_refuted"
        assert confirm_verdict(2, 2 / 32, 0.0, 0.0) == "flip_weak"
        assert confirm_verdict(4, 4 / 32, 0.0, 0.0) == "flip_confirmed"
        assert confirm_verdict(4, 4 / 32, 0.0, 4 / 32) == "flip_not_n1_specific"
        assert confirm_verdict(3, 3 / 32, 3 / 32, 0.0) == "flip_weak"
        gates["confirm_verdict_known"] = "ok"
        # (6) сиды 0 пересечений с блоками 2M/3M/4M на task 22 (exec)
        r3_seeds = set().union(*seed_sets(kk).values())
        old: set[int] = set()
        for base_block in (2000000, 2100000, 2200000,   # conds r1 (K=8)
                           3000000, 3100000, 3200000,   # early r1 (K=8)
                           4000000, 4100000, 4200000):  # early r2 (K=8)
            for s in range(8):
                old.add(base_block + 100 * DECISION_CELL + s)
        overlap = r3_seeds & old
        assert not overlap, f"гейт 6: пересечение сидов {sorted(overlap)}"
        assert min(r3_seeds) > 4_500_000, f"гейт 6: min сидов {min(r3_seeds)}"
        gates["seed_overlap_zero"] = {"overlap": 0,
                                      "min_r3_seed": int(min(r3_seeds)),
                                      "max_r3_seed": int(max(r3_seeds))}
        # (7) store disk-only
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
                   "role": "decision_cell",
                   "pos_rule": r["greedy"]["pos_rule"], "pos_char": r["greedy"]["pos_char"],
                   "early_cut": cut, "early_anchor": EARLY_ANCHORS[i],
                   "early_anchor_count": cuts[i]["anchor_count"]}
            for name, ph in NUDGES.items():
                if i in task_rows and name in task_rows[i].get("conds", {}):
                    row.setdefault("conds", {})[name] = task_rows[i]["conds"][name]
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
                    trust = gstop or geos  # r2-правило, идентично calib r2 / conds r1 / early r2
                    sans, _, svia = M.classify(ntxt, r["gold"], trust)
                    fc += int(flip_correct(sans, r["gold"], svia))
                    an += int(sans is not None)
                    ans_f, _ = M.parse_answer(ntxt, False)
                    if ans_f != sans:
                        tail_div += 1
                    samples_out[seed] = cont
                row.setdefault("conds", {})[name] = {
                    "fc": round(fc / kk, 4),
                    "n_fc": fc,
                    "ans_rate": round(an / kk, 4),
                    "tail_div": tail_div,
                    "samples_out": samples_out,
                }
                logline(f"[{i:2d}/{name}] fc={row['conds'][name]['fc']} "
                        f"(n_fc={fc}/{kk}) "
                        f"ans={row['conds'][name]['ans_rate']} "
                        f"tail_div={tail_div} gold={r['gold']}")
            store["rows"][str(i)] = row
            dja(store, out)
        M.tstage(tr, t_run, "sweep", n_gen=n_gen)

        # ── анализ (только полный прогон; смок — генерация, не вердикт) ──
        if not smoke:
            t_an = time.time()
            r22 = store["rows"][str(DECISION_CELL)]
            cN0, cN1, cN4 = r22["conds"]["N0"], r22["conds"]["N1"], r22["conds"]["N4"]
            fc_n0, fc_n1, fc_n4 = cN0["fc"], cN1["fc"], cN4["fc"]
            k_n1 = int(cN1["n_fc"])

            # Наблюдаемые (не вердикты): распределение финальных ответов +
            # счётчик банк-чтений (тот же, что стадия 3)
            def _final_dist(cond):
                dist: Counter = Counter()
                for _seed, txt in cond["samples_out"].items():
                    a, _ok, _via = M.classify(txt.replace("**", ""), r22["gold"], True)
                    dist[str(a)] += 1
                return dict(dist)

            def _bank_reads(cond) -> int:
                return sum(1 for txt in cond["samples_out"].values()
                           if BANK_READ_RE.search(txt.replace("**", "")))

            store["analysis"] = {
                "h_c1": {
                    "decision_cell": DECISION_CELL,
                    "k_n1": k_n1, "k": kk,
                    "fc_N0": fc_n0, "fc_N1": fc_n1, "fc_N4": fc_n4,
                    "verdict": confirm_verdict(k_n1, fc_n1, fc_n0, fc_n4),
                    "power_note": ("мощность зафиксирована до данных "
                                   "(биномиальное n=32): P(k1>=4|p=0.25) ≈ 0.975; "
                                   "P(k1>=4|p=0.125) ≈ 0.58"),
                    "note": ("точечные оценки + счёты n/32; сэмплирование T=0.7 — "
                             "без утверждений о значимости (пре-рег PLAN Запрос 21); "
                             "сиды блока 5M+ (0 пересечений с блоками 2M/3M/4M — "
                             "гейт 6)"),
                },
                "h_c2": {
                    "conds_reported": ["N0", "N4"],
                    "fc_N0": fc_n0, "fc_N4": fc_n4,
                    "note": "только отчёт, без вердикта (пре-рег PLAN Запрос 21)",
                },
                "observations": {
                    "final_answer_dist": {n: _final_dist(r22["conds"][n]) for n in NUDGES},
                    "bank_read_60_20_80": {n: _bank_reads(r22["conds"][n]) for n in NUDGES},
                    "note": ("наблюдаемые (не вердикты): счётчик банк-чтений "
                             "«60 + 20 = 80» (тот же, что стадия 3) и "
                             "распределение финальных ответов, K=32; "
                             "readout trust=True (верхняя граница = stored)"),
                },
                "r2_prior": ("r2 (та же клетка, протокол на сэмпл идентичен, "
                             "сиды блока 4M+): fc N0=0/8, N1=2/8, N4=0/8 — prior, "
                             "не пересчёт (Границы PLAN Запроса 21)"),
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
        M.finish_trackio(tr, t_start, status,
                         fc_N1=store.get("analysis", {}).get("h_c1", {}).get("fc_N1"),
                         verdict=store.get("analysis", {}).get("h_c1", {}).get("verdict"))
        # маркер — В ЛОГ-ФАЙЛ (маркер пишется ДО dump буфера)
        logline(f"XMODEL_EARLY_R3_DONE status={status}")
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
