#!/usr/bin/env python
"""AT8_7-cor r1: практическая линия — как бороться с ошибкой (PLAN Запрос 16).

Наука (локализация) закрыта Запросом 15 (энтропия 1-го порядка не разделяет
error/correct). Здесь — практика: три дешёвых замера механизмов коррекции.
Диск-только: prompt/greedy.out/gold/q0 берутся из стора results/AT8/AT8_7_main.json;
якоря C5/C1/C7 — из того же стора, без регенерации.

Условия (все T=0.7, K=8, как main):
  SC  — self-recheck В МОМЕНТЕ ошибки (pos_char cut), без информации:
        «wait, let me recheck my last step before I continue». Отвечает
        «подойдёт ли „я ошибся"». flip_correct / flip_any vs якорь C5 (стор).
  VR  — verification РЕТРОСПЕКТИВНО (дорогая ветка): полная задача + неверный
        greedy-ответ + «проверь, решив заново, дай финальный». fix_rate.
  VRf — VR на ВСЕ correct-задачи: break_rate (ломает ли verify верный ответ).
  SCf — SC в моменте на correct-задач с pos_rule=before_answer (34): break_rate
        (негативное влияние дешёвого механизма; end_of_text — не тестабельны).

Пред-рег чтения (фикс. до чисел, PLAN Запрос 16, S1–S5):
  SC:  (a) SC flip_correct ≫ C5 (0.0515 на этих 17, 7/136) → внимание (без информации)
        работает;
        (b) SC ≈ C5 → работает только информация (C1/C7), «я ошибся» — не механизм.
  Тест: парный свап ярлыков по задачам + permutation_test (B=2000, seed 0) +
  paired_bootstrap CI95 — объект = принятая линия (AT8_7_analyze; ревью R1
  AT8_7-nudge M2/M3).
  VR:  fix_rate ≥ C1 (0.294) → ретроспектива эффективнее в-момент;
        fix_rate < C1 → в-момент дешевле и лучше.
  S1:  q0=0 error (7): flip_correct≈0 — самокоррекция не создаёт информацию.
  S2:  q0>0 error (10): flip_correct>0 — механизм работает там, где достижимо.
  S3:  i=6 (консенсус 7/8 на неверном): flip_any(SC) высок — «тряска», а не фикс;
        чёрный ящик на неё не сработает.
  S4:  break_rate(SCf/VRf) ≤ 10% → безопасны; > 10% → вредят верным больше.
  S5:  корреляция отклика с длиной рассуждения до момента (t_dec−Lp, с диска).

Гейты 11d (до чисел, отдельно от основного пути):
  (1) SC-фраза не содержит чисел задачи и gold (assert по всем 17 задачам);
  (2) flip_correct: ans==gold + via=answer-statement → True; via=last-correct-eq
      → False (операторный гейт, known-answer);
  (3) _final_answer: «answer is 5 … answer is 9» → 9 (последний, known-answer);
  (4) VR-промпт несёт вопрос и предложенный ответ (assert).

Локально: python AT8_7_corr.py [--smoke N]. Маркер AT8_7_CORR_DONE.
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

try:
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    _HERE = os.path.dirname(__file__)
except NameError:  # notebook (Kaggle-кернел): __file__ отсутствует
    ROOT = os.getcwd()
    _HERE = None
try:
    _SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
except NameError:  # Kaggle-инлайн: sha исходника влезает в env на сборке
    _SCRIPT_SHA = os.environ.get("PRISM_EXP_SCRIPT_SHA", "kaggle-inline:sha-unknown")
sys.path.insert(0, ROOT)
if _HERE is not None:
    sys.path.insert(0, _HERE)

import importlib  # noqa: E402

try:
    ExpLog = importlib.import_module("prism.explog").ExpLog  # noqa: E402  (локально: prism-пакет)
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
    import at8_7_feas as M  # noqa: E402  (машина, локально)
except ImportError:  # Kaggle: at8_7_feas инлайнен extra_local — имена в топ-уровне
    import types as _types
    M = _types.SimpleNamespace(**{k: v for k, v in globals().items()
                                  if not k.startswith("_")})

try:
    # importlib (а не `from prism. import`): билдер строку `from prism.` выбрасывает,
    # и тело try: оказывалось пустым (ревью R1 AT8_7-nudge, Б1 — клетка не
    # компилировалась на Kaggle). Локально — ровно общие функции (правило 16.11).
    _NAS = importlib.import_module("prism.nulls_and_stats")  # noqa: E402
    permutation_test = _NAS.permutation_test
    paired_bootstrap = _NAS.paired_bootstrap
except ImportError:  # Kaggle: нет пакета prism — копии тех же формул (fail-loud на alt)
    def permutation_test(observed, null_values, alternative="greater"):  # noqa: D401
        if alternative not in ("greater", "less"):
            raise ValueError(f"alternative={alternative!r} not in greater|less")
        nv = np.asarray(null_values, dtype=np.float64)
        B = nv.size
        return float((1 + ((nv >= observed).sum() if alternative == "greater"
                           else (nv <= observed).sum())) / (B + 1))

    def paired_bootstrap(docs, stat_fn, B=1000, seed=0, ci=95.0):  # noqa: D401
        docs = np.asarray(docs)
        rng = np.random.default_rng(seed)
        n = docs.shape[0]
        vals = np.array([stat_fn(docs[rng.integers(0, n, n)]) for _ in range(B)])
        a = (100.0 - ci) / 2.0
        return {"point": float(stat_fn(docs)),
                "ci_low": float(np.quantile(vals, a / 100.0)),
                "ci_high": float(np.quantile(vals, 1 - a / 100.0)),
                "B": B}

MODEL = "/data/Qwen/Qwen3.5-0.8B"
_STORE_LOCAL = os.path.join(ROOT, "results", "AT8", "AT8_7_main.json")
# Kaggle dataset-mount layout varies by Kaggle version (see probe in
# experiments/e31_40/_e38_cache.py): /kaggle/input/<ds>/ (2026-10-25) vs
# /kaggle/input/datasets/<user>/<ds>/ (exp32r31 layout; observed on corr v2
# run 08.12: /kaggle/input = ['datasets', 'notebooks']) — probe both.
_STORE_KAGGLE_CANDIDATES = (
    "/kaggle/input/prism-at8-7-store/AT8_7_main.json",
    "/kaggle/input/datasets/voroninmichael/prism-at8-7-store/AT8_7_main.json",
)
MACHINE = "at8_7-corr-r1"
TEMP = 0.7          # = main
K = 8              # = main k
MAX_NEW = 192      # = main max_new (SC)
VR_MAX_NEW = 256   # VR: нужно место на пересчёт
SEED = 0
PERM_B = 2000

# self-recheck: без информации, без чисел задачи (гейт 1 проверит по всем)
SC_PHRASE = "Wait. Let me recheck my last step before I continue."


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def load_model_and_tok(model_path: str, device: str):
    """Копия лоадера AT8_7_main (fp32 CPU, eval)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(model_path)
    mo = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).eval()
    if device != "cpu":
        mo = mo.to(device)
    return tk, mo


def flip_correct(ans, gold: int, via: str) -> bool:
    """= main: явный оператор ответа И ans == gold."""
    return ans is not None and ans == gold and (via or "").startswith("answer-statement")


def nums_in(text: str) -> set[int]:
    """= AT8_7_main.nums_in (локальная копия — скрипт автономен)."""
    return {int(x) for x in re.findall(r"\d+", text)}


def _final_answer(txt: str) -> tuple[int | None, str]:
    """Финальный ответ VR = ПОСЛЕДНИЙ answer-statement (модель успела пересчитать),
    фолбэк — последнее верное уравнение."""
    ms = list(M.ANS_DONE_RE.finditer(txt))
    if ms:
        return int(ms[-1].group(1)), "answer-statement(last)"
    v, src = M.last_correct_eq(txt, True)
    if v is not None:
        return v, "last-correct-eq(last)"
    return None, "none"


def _vr_prompt(q: str, proposed: int) -> str:
    return (f"Question: {q}\n\nA proposed answer is: {proposed}\n\n"
            f"Is this answer correct? Solve the problem step by step and "
            f"then state the final answer.")


def _gen(tk, mo, text: str, max_new: int, temp: float, seed: int,
         stop_at_answer: bool) -> str:
    """Сэмплированная генерация; input_ids на device модели (чистый GPU, без
    предупреждения main-кернела про cpu-input + cuda-model). Ответ — без prompt."""
    from transformers import StoppingCriteriaList
    dev = next(mo.parameters()).device
    ids = tk(text, return_tensors="pt").input_ids.to(dev)
    kw = dict(max_new_tokens=max_new, pad_token_id=tk.eos_token_id,
              do_sample=True, temperature=temp, top_p=0.95)
    if stop_at_answer:
        kw["stopping_criteria"] = StoppingCriteriaList([M.AnswerStop(tk, ids.shape[1])])
    torch.manual_seed(seed)
    with torch.no_grad():
        o = mo.generate(ids, **kw)
    return tk.decode(o[0][ids.shape[1]:], skip_special_tokens=True)


def _resolve_store(explicit: str | None = None) -> str:
    """Store path: explicit → env → Kaggle-датасет (оба layout'а) → локальный (disk-only, только чтение)."""
    if explicit:
        return explicit
    env = os.environ.get("PRISM_CORR_STORE")
    if env:
        return env
    for p in _STORE_KAGGLE_CANDIDATES:
        if os.path.exists(p):
            return p
    # Loud miss (bare FileNotFoundError не показывает, где искали — corr v2):
    if os.path.isdir("/kaggle/input"):
        try:
            listing = " ".join(
                (e + "/" if os.path.isdir(os.path.join("/kaggle/input", e)) else e)
                for e in sorted(os.listdir("/kaggle/input")))
        except OSError:
            listing = "<listdir failed>"
        print(f"# STORE MISS: /kaggle/input = [{listing}]; "
              f"probed {_STORE_KAGGLE_CANDIDATES}; fallback {_STORE_LOCAL}",
              flush=True)
    return _STORE_LOCAL


def main(model: str = MODEL, smoke: int | None = None,
         results_dir: str | None = None, store_path: str | None = None,
         device: str = "cpu") -> int:
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    revision = "r1"
    is_kaggle = results_dir is not None and "/kaggle" in results_dir
    base_dir = results_dir if results_dir else os.path.join(ROOT, "results", "AT8")
    out = os.path.join(base_dir,
                       f"AT8_7_corr_smoke{smoke}.json" if smoke else "AT8_7_corr_r1.json")
    log_dir = results_dir if results_dir else os.path.join(ROOT, "logs", "AT8")
    store = _resolve_store(store_path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log_path = os.path.join(
        log_dir, f"AT8_7_corr_{revision}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    log = ExpLog()
    logline = log
    store_sha = hashlib.sha256(open(store, "rb").read()).hexdigest()
    store_data = json.load(open(store))
    records = store_data["records"]

    # выбор задач: 17 error-с-местом + ВСЕ correct (аутлайеры-страты, S4)
    err_site = [r for r in records if not r["greedy"]["ok"]
                and r["greedy"]["pos_rule"] in ("bad_chain", "before_answer")]
    corrects = [r for r in records if r["greedy"]["ok"]]
    if smoke:
        err_site, corrects = err_site[:smoke], corrects[:smoke]
    logline(f"# AT8_7-cor {MACHINE} store_sha16={store_sha[:16]} "
            f"script_sha16={_SCRIPT_SHA[:16]} err_site={len(err_site)} "
            f"false={len(corrects)} T={TEMP} K={K}")

    tr = None
    if not is_kaggle:
        tr = M.init_trackio(
            {"device": device, "model": model, "log": log_path,
             "revision": revision, "n_err": len(err_site),
             "n_false": len(corrects), "temp": TEMP, "k": K,
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "script_sha": _SCRIPT_SHA, "machine": MACHINE,
             "store_sha256": store_sha},
            f"expAT8_7_corr_{revision}" + (f"_smoke{smoke}" if smoke else ""))

    status = "crash"
    log_written = False
    t0 = time.time()
    gates: dict = {}
    sc_rows, vr_rows, vrfalse_rows = [], [], []
    try:
        tk, mo = load_model_and_tok(model, device)
        logline(f"# модель {model} device={device} threads={torch.get_num_threads()}")
        M.tstage(tr, t0, "model")

        # ── гейты 11d: до чисел, отдельно от основного пути ──
        # (1) SC-фраза: нет чисел задачи и gold
        n_phrase_bad = 0
        for r in err_site:
            if nums_in(SC_PHRASE) & nums_in(r["q"]) or r["gold"] in nums_in(SC_PHRASE):
                n_phrase_bad += 1
        gates["sc_phrase_no_nums"] = {"bad": n_phrase_bad}
        assert n_phrase_bad == 0, "гейт 1: SC-фраза содержит числа задачи/gold"
        # (2) flip_correct known-answer
        assert flip_correct(7, 7, "answer-statement:x") is True
        assert flip_correct(7, 7, "last-correct-eq:7 = 7") is False
        assert flip_correct(8, 7, "answer-statement:x") is False
        gates["flip_correct_known"] = "ok"
        # (3) _final_answer known-answer (последний)
        v, via = _final_answer("the answer is 5. Actually the answer is 9.")
        assert v == 9 and via.startswith("answer-statement"), \
            f"гейт 3: _final_answer вернул {v} (ожидал 9)"
        gates["final_answer_last"] = "ok"
        # (4) VR-промпт несёт вопрос и ответ
        vp = _vr_prompt("Margaret has 24 apples.", 36)
        assert "Margaret has 24 apples." in vp and "36" in vp
        gates["vr_prompt_sanity"] = "ok"
        logline(f"# гейты 11d: {gates}")

        def gen_sc(ext: str, seed: int):
            """SC-продолжение (AnswerStop) → (ans, via)."""
            cont = _gen(tk, mo, ext, MAX_NEW, TEMP, seed, stop_at_answer=True)
            return M.parse_answer(cont, True)

        def gen_vr(prompt: str, seed: int):
            """VR-генерация БЕЗ AnswerStop → (final_ans, via, text)."""
            txt = _gen(tk, mo, prompt, VR_MAX_NEW, TEMP, seed, stop_at_answer=False)
            ans, via = _final_answer(txt)
            return ans, via, txt

        # ── SC + VR на error-задачах ──
        t_run = time.time()
        for r in err_site:
            i, g, gans = r["i"], r["gold"], r["greedy"]["ans"]
            prompt, gout = r["prompt"], r["greedy"]["out"]
            pos_char = r["greedy"]["pos_char"]
            # якоря с диска (без регенерации)
            c5 = r["conds"].get("before_site_C5", {})
            c1 = r["conds"].get("before_site_C1", {})
            c7 = r["conds"].get("before_site_C7", {})
            # SC
            ext = prompt + gout[:pos_char] + "\n" + SC_PHRASE + "\n"
            sc_fc = sc_fa = 0
            for s in range(K):
                ans, via = gen_sc(ext, 300000 + 1000 * i + s)
                sc_fc += int(flip_correct(ans, g, via))
                sc_fa += int(ans is not None and ans != gans)
            sc_rows.append({"i": i, "q0": r["q0"], "pos_rule": r["greedy"]["pos_rule"],
                            "sc_flip_correct": round(sc_fc / K, 4),
                            "sc_flip_any": round(sc_fa / K, 4),
                            "c5_flip_correct": c5.get("flip_correct"),
                            "c1_flip_correct": c1.get("flip_correct"),
                            "c7_flip_correct": c7.get("flip_correct")})
            # VR (ретроспектива)
            vp = _vr_prompt(r["q"], gans)
            vr_fix = vr_any = 0
            for s in range(K):
                ans, via, _ = gen_vr(vp, 400000 + 1000 * i + s)
                vr_fix += int(ans is not None and ans == g)
                vr_any += int(ans is not None)
            vr_rows.append({"i": i, "q0": r["q0"],
                            "vr_fix_rate": round(vr_fix / K, 4),
                            "vr_answered": round(vr_any / K, 4),
                            "c1_flip_correct": c1.get("flip_correct")})
            logline(f"[{i:2d}] q0={r['q0']:.2f} SC fc={sc_fc}/{K} fa={sc_fa}/{K} "
                    f"VR fix={vr_fix}/{K}  (якоря C5c={c5.get('flip_correct')} "
                    f"C1c={c1.get('flip_correct')} C7c={c7.get('flip_correct')})")
            dja({"status": "partial", "done": len(sc_rows), "rows_sc": sc_rows,
                 "rows_vr": vr_rows}, out)
        M.tstage(tr, t_run, "sc_vr_error", n=len(err_site))

        # ── VR-false + SCf на correct-задачах (аутлайеры S4) ──
        for j, r in enumerate(corrects):
            g = r["gold"]
            # VRf — все correct
            vp = _vr_prompt(r["q"], g)  # предложенный ответ = верный
            vr_break = vr_ans = 0
            for s in range(K):
                ans, via, _ = gen_vr(vp, 700000 + 1000 * j + s)
                vr_ans += int(ans is not None)
                vr_break += int(ans is not None and ans != g)
            row_f = {"i": r["i"], "q_var": r["q_var"], "pos_rule": r["greedy"]["pos_rule"],
                     "vr_break": round(vr_break / K, 4), "answered": round(vr_ans / K, 4)}
            # SCf — только если есть «момент» (before_answer)
            if r["greedy"]["pos_rule"] == "before_answer":
                ext = r["prompt"] + r["greedy"]["out"][:r["greedy"]["pos_char"]] + "\n" + SC_PHRASE + "\n"
                sc_break = sc_ans = 0
                for s in range(K):
                    ans, via = gen_sc(ext, 600000 + 1000 * j + s)
                    sc_ans += int(ans is not None)
                    sc_break += int(ans is not None and ans != g)
                row_f["sc_break"] = round(sc_break / K, 4)
                row_f["sc_answered"] = round(sc_ans / K, 4)
            else:
                row_f["sc_break"] = None  # not_testable: момента нет
            vrfalse_rows.append(row_f)
            logline(f"[false {r['i']:2d}] VRf break={vr_break}/{K} "
                    f"SCf break={'—' if row_f['sc_break'] is None else str(row_f['sc_break'])}")
        M.tstage(tr, t0, "outliers_correct", n=len(corrects))

        checks = None
        if not smoke:
            # агрегаты + парные перестановочные тесты (B=2000, seed 0).
            # Объект = принятая линия (AT8_7_analyze: свап ярлыков по задачам):
            # ревью R1 AT8_7-nudge, M2/M3 — непарный two-sample с двойным
            # rng.permutation — другой объект и неверный null (дисперсия вдвое
            # уже → p занижен); power verdict r1a посчитан под парный гейт.
            def paired_perm(a, b, alt="greater"):
                """Парный свап ярлыков условий по задачам; a, b — ТЕ ЖЕ задачи."""
                a = np.asarray(a, dtype=np.float64)
                b = np.asarray(b, dtype=np.float64)
                m = len(a)
                assert m == len(b) and m > 0, "paired_perm: a/b — те же задачи"
                obs = float(np.mean(a - b))
                rng = np.random.default_rng(SEED + 1)
                nulls = np.array([])
                for _ in range(2000):
                    swap = rng.integers(0, 2, size=m)
                    nulls = np.append(nulls, float(np.mean(
                        np.where(swap == 1, b, a) - np.where(swap == 1, a, b))))
                p = float(permutation_test(obs, nulls, alt))
                ci = paired_bootstrap(a - b, lambda x: float(np.mean(x)),
                                      B=2000, seed=SEED)
                return {"mean_diff": round(obs, 4),
                        "perm_p_greater": round(p, 4),
                        "ci95": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)]}

            # парные извлечения: оба вектора по ОДНИМ и тем же задачам (порядок
            # err_site), иначе pairing ломается
            sc_pair = [r for r in sc_rows if r["c5_flip_correct"] is not None]
            sc_fc = [r["sc_flip_correct"] for r in sc_pair]
            c5_fc = [r["c5_flip_correct"] for r in sc_pair]
            vr_pair = [r for r in vr_rows if r["c1_flip_correct"] is not None]
            vr_fix = [r["vr_fix_rate"] for r in vr_pair]
            c1_fc = [r["c1_flip_correct"] for r in vr_pair]
            c7_fc = [r["c7_flip_correct"] for r in sc_rows if r["c7_flip_correct"] is not None]
            vr_break = [r["vr_break"] for r in vrfalse_rows]
            scf_break = [r["sc_break"] for r in vrfalse_rows if r["sc_break"] is not None]

            sc_res = paired_perm(sc_fc, c5_fc)
            vr_res = paired_perm(vr_fix, c1_fc)
            # S1/S2: страты error по достижимости (q0)
            e_unreach = [r for r in sc_rows if r["q0"] == 0]
            e_reach = [r for r in sc_rows if r["q0"] > 0]
            v_unreach = [r for r in vr_rows if r["q0"] == 0]
            v_reach = [r for r in vr_rows if r["q0"] > 0]
            checks = {
                "prereg": "PLAN Запрос 16 (S1–S5, фикс. до чисел)",
                "n_err_site": len(err_site), "n_false": len(vrfalse_rows),
                "SC_vs_C5": {
                    "sc_mean": round(float(np.mean(sc_fc)), 4),
                    "c5_mean": round(float(np.mean(c5_fc)), 4),
                    **sc_res,
                    "reading": ("(a) внимание работает" if sc_res["perm_p_greater"] < 0.05
                                and sc_res["mean_diff"] > 0 else "(b) только информация"),
                },
                "VR_vs_C1": {
                    "vr_mean": round(float(np.mean(vr_fix)), 4),
                    "c1_mean": round(float(np.mean(c1_fc)), 4),
                    **vr_res,
                    "reading": ("ретроспектива эффективнее в-момент"
                                if vr_res["perm_p_greater"] < 0.05
                                and vr_res["mean_diff"] > 0 else "в-момент не хуже"),
                },
                "strata_error": {
                    "S1_unreachable_q0_0": {
                        "n": len(e_unreach),
                        "sc_flip_correct_gens": int(sum(r["sc_flip_correct"] for r in e_unreach) * K),
                        "vr_fix_gens": int(sum(r["vr_fix_rate"] for r in v_unreach) * K),
                        "reading": "≈0 → самокоррекция не создаёт информации" if
                            sum(r["sc_flip_correct"] for r in e_unreach) == 0 else
                            "ЕСТЬ положительные флипы — записать исключения",
                    },
                    "S2_reachable_q0_gt_0": {
                        "n": len(e_reach),
                        "sc_flip_correct_mean": round(
                            float(np.mean([r["sc_flip_correct"] for r in e_reach])), 4),
                        "vr_fix_mean": round(
                            float(np.mean([r["vr_fix_rate"] for r in v_reach])), 4),
                        "reading": ("механизм работает там, где ответ достижим" if
                                    np.mean([r["sc_flip_correct"] for r in e_reach]) > 0
                                    else "не работает даже на достижимых"),
                    },
                },
                "S3_confident_i6": {
                    "row": next((r for r in sc_rows if r["i"] == 6), None),
                },
                "S4_negative_impact": {
                    "scf_break_mean_34": round(float(np.mean(scf_break)), 4),
                    "vrf_break_mean_41": round(float(np.mean(vr_break)), 4),
                    "n_scf_testable": len(scf_break),
                    "reading": ("безопасны (≤10%)" if max(
                        np.mean(scf_break), np.mean(vr_break)) <= 0.10
                        else "дороже, чем чинит (>10%)"),
                },
                "S5_reasoning_length": "t_dec-Lp с диска (энтропийный артефакт); корреляция — в disk-only анализе",
                "anchors_disk": {
                    "C5_flip_correct": round(float(np.mean(c5_fc)), 4),
                    "C1_flip_correct": round(float(np.mean(c1_fc)), 4),
                    "C7_flip_correct": round(float(np.mean(c7_fc)), 4),
                },
            }
            logline(f"# SC vs C5: {checks['SC_vs_C5']}")
            logline(f"# VR vs C1: {checks['VR_vs_C1']}")
            logline(f"# страты error: {checks['strata_error']}")
            logline(f"# S4 негативное влияние: {checks['S4_negative_impact']}")
            logline(f"# якоря с диска: {checks['anchors_disk']}")

        art = {
            "kind": "at8_7_corr", "status": "ok", "machine": MACHINE,
            "model": model, "device": device, "revision": revision,
            "temp": TEMP, "k": K, "max_new": MAX_NEW, "vr_max_new": VR_MAX_NEW,
            "n_false": len(vrfalse_rows), "seed_rule": (
                "SC 300000+1000*i+s; VR 400000+1000*i+s; SCf 600000+1000*j+s; "
                "VRf 700000+1000*j+s; T=0.7 top_p=0.95"),
            "sc_phrase": SC_PHRASE,
            "store": store, "store_sha256": store_sha,
            # M1 (ревью R1 AT8_7-nudge): __file__ в notebook не определён —
            # NameError ДО ветки else; _HERE (None на Kaggle) — тот же guard
            "script": "kaggle-inline" if _HERE is None
                      else os.path.relpath(os.path.abspath(__file__), ROOT),
            "script_sha": _SCRIPT_SHA, "git_commit": _git_commit(),
            "gates": gates,
            "rows_sc": sc_rows, "rows_vr": vr_rows,
            "rows_scf_vrf": vrfalse_rows,
            "checks": checks, "wall_s": round(time.time() - t0, 1),
        }
        logline(f"# ИТОГ: err_site={len(err_site)} false={len(vrfalse_rows)} "
                f"wall={art['wall_s']}s")
        logline("AT8_7_CORR_DONE" if not smoke else f"AT8_7_CORR_SMOKE{smoke}_DONE")
        log.write_to(log_path)
        log_written = True
        art["log"] = os.path.relpath(log_path, ROOT)
        art["log_md5"] = hashlib.md5(open(log_path, "rb").read()).hexdigest()  # noqa: S324
        dja(art, out)
        status = "ok"
    finally:
        if not log_written:
            log.write_to(log_path)
        md5 = (hashlib.md5(open(log_path, "rb").read()).hexdigest()
               if os.path.exists(log_path) else None)  # noqa: S324
        M.finish_trackio(tr, t0, status, log_md5=md5)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--smoke", type=int, default=None)
    sys.exit(main(**vars(ap.parse_args())))
