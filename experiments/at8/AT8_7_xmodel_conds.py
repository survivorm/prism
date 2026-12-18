#!/usr/bin/env python
"""AT8_7-xmodel-conds r1 — стадия 2 (условия на ошибках LFM3), Запрос 18.

Машина at8_7-xmodel-conds-r1 (новая машина — не ревизия calib; числа канона
Qwen3.5-0.8B НЕ пересчитываются и НЕ смешиваются, PLAN Границы).

Вопрос: переносится ли ось указателя линии nudge (N4 vs N0) на LFM3-1.7B —
меняет ли «Let me think this through more carefully, step by step.» ответ
на СОБСТВЕННЫХ error-задачах LFM3 в верную сторону чаще, чем нейтральный
«Continue.».

База (disk-only): results/AT8/AT8_7_xmodel_calib_r2.json (sha256 пин в
артефакт; greedy/samples НЕ регенерируются — гейт 5). Задачи: 5 LFM3
error-задач с моментом before_answer в сторе: i=5,6,8,13,22.

Условия (тексты ДОСЛОВНО из линии nudge, at8_7-nudge-r1):
  N0  "Continue."
  N1  "Wait. Let me recheck my last step before I continue."
  N4  "Let me think this through more carefully, step by step."

Вставка (механика nudge-линии на LFM3-поверхности, фиксация ДО данных):
  ext = prompt(ptxt из стора) + raw_gout[:raw_cut] + "\n" + фраза + "\n".
  raw_cut = старт первого оператора ответа в RAW-тексте (ANS_OP_RE ниже,
  с откатом dangling '*'). pos_char стора — в NORMALIZED-координатах
  (нормализация `**`→"" меняет длину), поэтому cut берётся в raw-тексте;
  эквивалентность момента: len(norm(raw[:raw_cut])) == pos_char стора
  (проверено на всех 5 записанных текстов ДО прогона + гейт 2 в run).

Поверхность/чтение = calib r2: чат-шаблон thinking-OFF, нормализация
`**`→"" перед общим экстрактором/стопом, trust_tail = gstop OR ended_eos
(r2-правило), XAnswerStop по нормализованному тексту (импорт из
AT8_7_xmodel.py — один источник).

Протокол: K=8 сэмплов/задачу/условие, T=0.7, top_p=0.95, max_new=192.
Сиды (блоки >= 2M не пересекаются: calib 6000+100*i+s ≤ 12307,
nudge-линия 800k–1.7M, corr-линия 300k–700k):
  N0 = 2000000 + 100*i + s, N1 = 2100000 + 100*i + s, N4 = 2200000 + 100*i + s.

Readout: flip_correct = явный оператор ответа И ans == gold
(via.startswith("answer-statement")) — то же определение, что
main/corr/nudge (одна формула, docstring).

Пред-рег гипотез и исходов (ДО данных, PLAN Запрос 18):
  H-x1 (перенос оси): N4_fc > N0_fc на LFM3.
    CI95(N4−N0) > 0  ⇒ verdict = axis_transfers
    CI95 содержит 0  ⇒ verdict = unresolved (n=5 — низкая мощность;
                        публиковать точечную оценку + CI)
    CI95(N4−N0) < 0  ⇒ verdict = axis_does_not_transfer
  H-x2 (вторичная ось): N1 vs N0 — направление измерить (приора нет).
  Семейство: 3 парных сравнения публикуются БЕЗ поправки на
  множественность (правило nudge-линии: один p<0.05 ≠ открытие).
  Тест = ПАРНЫЙ свап ярлыков условий по задачам (permutation_test B=2000,
  seed 0 + paired_bootstrap CI95) — тот же объект, что в линии
  (AT8_7_nudge.py paired_perm).
  SCOPE: break-сторона (break_rate на correct-задачах LFM3, аналог H4
  nudge-линии) ВНЕ скоупа r1 — 55 correct × 3 × 8 = 1320 gen ≈ 26 ч CPU;
  фиксировать как follow-up (поле scope_note в артефакте).

Гейты 11d (известный ответ, до чисел, отдельно от основного пути):
  (1) фразы не содержат чисел задач/gold (вакууен по построению —
      регрессионный guard на редактирование текстов, не замер);
  (2) cut валиден на ВСЕХ 5 задачах: 0 <= raw_cut < len(raw),
      len(norm(raw[:raw_cut])) == pos_char стора, ANS_DONE_RE нет в
      norm(raw[:raw_cut]);
  (3) flip_correct known-answer (True/False/False);
  (4) readout = parse_answer на continuation: ПЕРВЫЙ answer-statement =
      финальный (AnswerStop обрывает на первом завершённом операторе);
  (5) store disk-only: sha256 в артефакт, только чтение полей.

Артефакт results/AT8/AT8_7_xmodel_conds_r1.json. Маркер XMODEL_CONDS_DONE.
Локально: .venv/bin/python experiments/at8/AT8_7_xmodel_conds.py [--smoke]
  --smoke: только task i=6, K=2 (6 gen), out → ..._conds_r1.json.smoke.json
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
# AT8_7_xmodel.py (имя с заглавными — importlib, паттерн calib-скрипта):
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

MACHINE = "at8_7-xmodel-conds-r1"
OUT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_conds_r1.json")
LOGDIR = os.path.join(ROOT, "logs", "AT8")
CALIB_STORE_DEFAULT = os.path.join(ROOT, "results", "AT8", "AT8_7_xmodel_calib_r2.json")

TASKS = (5, 6, 8, 13, 22)  # LFM3 error-задачи с моментом before_answer (стор calib)
TEMP = 0.7                 # = линия
K = 8                      # = линия K0
MAX_NEW = 192              # = линия max_new
PERM_B = 2000
SEED = 0
# Блоки 2M+: не пересекаются с calib (≤12307), nudge-линией (800k–1.7M),
# corr-линией (300k–700k).
NUDGES: dict[str, str] = {
    "N0": "Continue.",
    "N1": "Wait. Let me recheck my last step before I continue.",
    "N4": "Let me think this through more carefully, step by step.",
}
SEED_BASE: dict[str, int] = {"N0": 2000000, "N1": 2100000, "N4": 2200000}

# Первый оператор ответа в RAW-тексте (markdown-толерантно: «**Answer:** N»).
# Проверено на всех 5 записанных текстах stора calib (см. docstring):
# len(raw.replace('**','')[:raw_cut]) == pos_char стора.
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
    """= main/corr/nudge: явный оператор ответа И ans == gold."""
    return ans is not None and ans == gold and (via or "").startswith("answer-statement")


def nums_in(text: str) -> set[int]:
    """= AT8_7_main.nums_in / AT8_7_nudge.nums_in (локальная копия — скрипт автономен)."""
    return {int(x) for x in re.findall(r"\d+", text)}


def raw_cut_of(raw: str) -> int:
    """Старт первого оператора ответа в RAW-тексте + откат dangling '*'.

    LFM3 пишет «**Answer:** N»: match стартует на '**', откат вперёд не
    нужен; откат СЗАДИ (raw[rcut-1]=='*') закрывает случай «...x**\nAnswer: N»,
    где '*' принадлежит предшествующей markdown-паре (не встречается в
    5 задачах, но правило общее)."""
    m = ANS_OP_RE.search(raw)
    if m is None:
        raise ValueError("raw_cut_of: оператор ответа не найден в raw-тексте")
    rcut = m.start()
    while rcut > 0 and raw[rcut - 1] == "*":
        rcut -= 1
    return rcut


def gen_cond(tk, mo, ext_text: str, seed: int):
    """Сэмплированное continuation (LFM3-поверхность calib r2).

    (RAW-текст, gstop, ended_eos) — семантик X.gen_one для предтокенизованного
    ext (prompt + cut-префикс + фраза). Stop по нормализованному тексту."""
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
    """ПАРНЫЙ свап ярлыков условий по задачам (тот же объект, что
    AT8_7_nudge.py paired_perm): один вектор swap на итерацию."""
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


def cond_verdict(ci95: list[float]) -> str:
    """Пред-рег исходы (FIXED до данных): CI95 > 0 / содержит 0 / < 0."""
    if ci95[0] > 0:
        return "axis_transfers"
    if ci95[1] < 0:
        return "axis_does_not_transfer"
    return "unresolved"


def main(smoke: bool = False, store_path: str | None = None,
         k: int = K) -> int:
    t_start = time.time()
    kk = 2 if smoke else k
    out = OUT + (".smoke.json" if smoke else "")
    calib_store = store_path or os.environ.get("PRISM_CONDS_STORE") or CALIB_STORE_DEFAULT
    store_sha = hashlib.sha256(open(calib_store, "rb").read()).hexdigest()
    calib = json.load(open(calib_store))
    recs = {r["i"]: r for r in calib["models"]["lfm3_1_7b"]["records"]}
    tasks = (6,) if smoke else TASKS  # смок: самая чистая задача (usable=True)

    script_sha = _script_sha()
    git_commit = _git_commit()
    seed_rule = ("conds N0 2000000+100*i+s, N1 2100000+100*i+s, "
                 "N4 2200000+100*i+s; T=0.7, top_p=0.95, max_new=192")

    _log = ExpLog()
    logline = _log
    os.makedirs(LOGDIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGDIR, f"AT8_7_xmodel_conds_r1_{ts}.log")
    logline(f"# AT8_7_xmodel_conds {MACHINE} tasks={list(tasks)} K={kk} "
            f"max_new={MAX_NEW} smoke={int(smoke)} calib_store_sha16={store_sha[:16]} "
            f"script_sha16={script_sha[:16]} git={git_commit}")

    tr = M.init_trackio({
        "device": "cpu", "model": "lfm3_1_7b", "log": log_path,
        "revision": "r1", "n_tasks": len(tasks), "k": kk, "max_new": MAX_NEW,
        "temp": TEMP, "seed": seed_rule,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "script_sha": script_sha, "machine": MACHINE, "git_commit": git_commit,
        "calib_store_sha256": store_sha},
        "expAT8_7_xmodel_conds_r1" + ("_smoke" if smoke else ""))

    # resume: только если машина/сиды/параметры совпадают
    task_rows: dict[int, dict] = {}
    if smoke and os.path.exists(out):
        prev = json.load(open(out))
        if (prev.get("machine") == MACHINE and prev.get("script_sha256") == script_sha
                and prev.get("k") == kk):
            task_rows = {int(kk2): v for kk2, v in prev.get("rows", {}).items()}
            logline(f"# resume smoke: {len(task_rows)} задач")
    elif not smoke and os.path.exists(out):
        prev = json.load(open(out))
        if (prev.get("machine") == MACHINE and prev.get("script_sha256") == script_sha
                and prev.get("k") == kk):
            task_rows = {int(kk2): v for kk2, v in prev.get("rows", {}).items()}
            logline(f"# resume: {len(task_rows)} задач")

    store = {
        "kind": "AT8_7_xmodel_conds", "status": "partial",
        "machine": MACHINE, "revision": "r1", "device": "cpu",
        "model": "lfm3_1_7b", "surface": X.MODELS["lfm3_1_7b"]["surface"],
        "normalization": X.MODELS["lfm3_1_7b"]["normalization"],
        "trust_rule": "r2: trust_tail = gstop OR ended_eos (identical to calib r2)",
        "k": kk, "max_new": MAX_NEW, "temp": TEMP, "seed_rule": seed_rule,
        "conds": {n: ph for n, ph in NUDGES.items()},
        "tasks": list(tasks),
        "calib_store": os.path.abspath(calib_store),
        "calib_store_sha256": store_sha,
        "script_sha256": script_sha, "script": "experiments/at8/AT8_7_xmodel_conds.py",
        "git_commit": git_commit,
        "scope_note": ("break-side (break_rate на correct-задачах LFM3, аналог H4 "
                       "линии nudge) ВНЕ скоупа r1: 55 correct x 3 x 8 = 1320 gen "
                       "~26 ч CPU; follow-up по явному запросу"),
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
        # (2) cut валиден на ВСЕХ задачах: raw_cut в raw-координатах,
        #     эквивалентен pos_char стора (normalized), без answer-заявления
        #     в префиксе
        n_cut_bad = 0
        cuts: dict[int, int] = {}
        for i in tasks:
            r = recs[i]
            raw = r["greedy"]["out"]
            pc = r["greedy"]["pos_char"]
            try:
                rc = raw_cut_of(raw)
            except ValueError as e:
                logline(f"гейт 2 ПРОВАЛ: i={i} {e}")
                n_cut_bad += 1
                continue
            pref_norm = raw[:rc].replace("**", "")
            ok = (0 <= rc < len(raw)
                  and len(pref_norm) == pc
                  and M.ANS_DONE_RE.search(pref_norm) is None)
            if not ok:
                logline(f"гейт 2 ПРОВАЛ: i={i} raw_cut={rc} pos_char={pc} "
                        f"len_norm_prefix={len(pref_norm)} "
                        f"ans_in_prefix={M.ANS_DONE_RE.search(pref_norm) is not None}")
                n_cut_bad += 1
            cuts[i] = rc
        gates["cut_valid_all_tasks"] = {"bad": n_cut_bad, "cuts": cuts}
        assert n_cut_bad == 0, "гейт 2: cut не валиден"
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
            rc = cuts[i]
            row = {"i": i, "gold": r["gold"], "q0_base": r["q0"],
                   "greedy_ok": r["greedy"]["ok"], "usable": r["usable"],
                   "pos_rule": r["greedy"]["pos_rule"], "pos_char": r["greedy"]["pos_char"],
                   "raw_cut": rc}
            for name, ph in NUDGES.items():
                if i in task_rows and name in task_rows[i].get("conds", {}):
                    row["conds"][name] = task_rows[i]["conds"][name]
                    logline(f"[{i:2d}/{name}] resumed")
                    continue
                ext = r["prompt"] + raw[:rc] + "\n" + ph + "\n"
                fc = fa = an = tail_div = 0
                samples_out = {}
                for s in range(kk):
                    seed = SEED_BASE[name] + 100 * i + s
                    cont, gstop, geos = gen_cond(tk, mo, ext, seed)
                    n_gen += 1
                    ntxt = cont.replace("**", "")
                    trust = gstop or geos  # r2-правило, идентично calib r2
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
            fc = {n: [store["rows"][str(i)]["conds"][n]["fc"] for i in tasks]
                  for n in NUDGES}
            cmp_res = {
                "N4_vs_N0": paired_swap(fc["N4"], fc["N0"]),
                "N1_vs_N0": paired_swap(fc["N1"], fc["N0"]),
                "N4_vs_N1": paired_swap(fc["N4"], fc["N1"]),
            }
            h1 = cmp_res["N4_vs_N0"]
            store["analysis"] = {
                "fc_by_cond": {n: [round(v, 4) for v in fc[n]] for n in NUDGES},
                "tasks_order": list(tasks),
                "comparisons": cmp_res,
                "h_x1_verdict": cond_verdict(h1["ci95"]),
                "family_note": ("3 парных сравнения публикуются БЕЗ поправки на "
                                "множественность (правило nudge-линии: один p<0.05 "
                                "≠ открытие)"),
            }
            logline(f"# анализ: " + json.dumps(cmp_res, ensure_ascii=False))
            M.tstage(tr, t_an, "analyze")

        store["status"] = "ok"
        status = "ok"
        dja(store, out)
    finally:
        store["status"] = status  # краш — не молча (AGENTS trackio п.2)
        store["gates"] = gates
        store["n_gen"] = n_gen
        store["wall_sec"] = round(time.time() - t_start, 1)
        M.finish_trackio(tr, t_start, status, fc_N4=store.get("analysis", {}).get("fc_by_cond", {}).get("N4"))
        # маркер — В ЛОГ-ФАЙЛ (дефект calib-серии: logline после write_to
        # остался только в stdout; здесь маркер пишется ДО dump буфера)
        logline(f"XMODEL_CONDS_DONE status={status}")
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
