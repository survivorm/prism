#!/usr/bin/env python
"""AT8_7-nudge r1: ось текста nudge — «нейтральный нейтральному рознь» (PLAN Запрос 17).

Вопрос: nudge в моменте делает (1) слом импульса (любой текст) и (2) указатель
(куда перенаправить внимание) — и ось (2) при нулевой информации (3) меняет ли
отклик. Свип из 5 безинформационных текстов + C5 из стора (контроль длины/стиля).

Диск-только: prompt/greedy.out/gold/q0/pos_char/якоря C5-C7 — из стора
results/AT8/AT8_7_main.json, без регенерации.

Условия (все в моменте, T=0.7, K=8, max_new=192, AnswerStop — как main/C5):
  N0  "Continue."                                          — нет указателя (импульс)
  N1  "Wait. Let me recheck my last step before I continue." — локальный шаг (= SC corr)
  N2  "Let me reread the problem statement carefully."      — преамбула
  N3  "Let me set up a model of the problem: what is given,
       what is asked."                                      — структура
  N4  "Let me think this through more carefully, step by step." — мягкий
  C5  мешок нейтральных слов (из стора main, без регенерации) — длинный filler

Задачи: 17 error с моментом (pos_rule bad_chain/before_answer) + 34 correct
с моментом (pos_rule=before_answer; end_of_text не тестабельны — как в corr).

Пред-рег (фикс. до чисел, PLAN Запрос 17):
  H1 (локальный): N1 >= N2 (банк арифметический, доминирующий сбой arith_slip).
  H2 (нет указателя): N0 ~ N4 ~ C5 по flip_correct (C5 = 0.0515 с диска, 7/136 на
      этих 17 задачах); «различий нет» читается ПО CI (CI95 содержит 0), а не по
      одностороннему p. Различия, если есть — только в flip_any.
  H3 (структура): направление измерять (priora нет): N3 > N1 ⇒ «не хватило структуры».
  H4 (безопасность): per-condition flip_correct (error) и break_rate (correct)
      публикуются вместе; безопасный порог break <= 10% (S4).
  Репликация: N1 (этот прогон) vs SC (corr run) — канал D, per-task |Δ| <= 2/8.
  Тест (объект = принятая линия, AT8_7_analyze): ПАРНЫЙ свап ярлыков условий по
      задачам + permutation_test (B=2000, seed 0) + paired_bootstrap CI95; мощность
      из power-блока verdict r1a посчитана именно под него: CI-гейт ≈ 0.66 при
      Δ 0.16, perm-гейт ≈ 0.997 при Δ 0.24. Мультипликательность: 6 тестов без
      поправки — публиковать как семейство (один p < 0.05 — не открытие).

Гейты 11d (до чисел, отдельно от основного пути):
  (1) 5 текстов: нет чисел задачи и gold (assert по всем 17 задачам);
      ВАКУУЕН по построению (во всех текстах нет цифр) — это регрессионный guard
      на редактирование текстов, а не замер неинформативности (н1, ревью R1);
  (2) cut валиден: 0 <= pos_char < len(gout) и в gout[:pos_char] нет
      answer-statement (по всем 17 error + 34 correct — весь S4 висит на этом);
  (3) flip_correct known-answer (True/False/False);
  (4) break (correct): (ans is not None) and (ans != gold), readout =
      parse_answer(cont, True) — то же определение, что SCf в corr;
  (5) store disk-only: sha256 в артефакт, greedy/C5 не регенерируются.

Локально: python AT8_7_nudge.py [--smoke N] [--smoke-k M]
(--smoke-k — K только для смока: пайпинг, не результат). Маркер AT8_7_NUDGE_DONE.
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
    # importlib (а не `from prism. import`): билдер билда строку `from prism.`
    # выбрасывает, и тело try: оказывалось пустым (ревью R1, Б1 — клетка не
    # компилировалась на Kaggle). Локально — ровно общий permutation_test/
    # paired_bootstrap (правило 16.11).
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
MACHINE = "at8_7-nudge-r1"
TEMP = 0.7          # = main
K = 8              # = main k
MAX_NEW = 192      # = main max_new (in-moment, AnswerStop)
SEED = 0
PERM_B = 2000

# Пред-рег (PLAN Запрос 17): 5 безинформационных указателей + C5 из стора.
NUDGES: dict[str, str] = {
    "N0": "Continue.",
    "N1": "Wait. Let me recheck my last step before I continue.",
    "N2": "Let me reread the problem statement carefully.",
    "N3": "Let me set up a model of the problem: what is given, what is asked.",
    "N4": "Let me think this through more carefully, step by step.",
}
# Блоки 100000 >= 1000*64 (max i банка) — без пересечений между условиями и
# с блоками corr (300k–700k). error: N0..N4 = 800k..1.2M; correct: 1.3M..1.7M.
SEED_BASE: dict[str, int] = {
    "N0": 800000, "N1": 900000, "N2": 1000000, "N3": 1100000, "N4": 1200000,
    "N0f": 1300000, "N1f": 1400000, "N2f": 1500000, "N3f": 1600000, "N4f": 1700000,
}


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def load_model_and_tok(model_path: str, device: str):
    """Копия лоадера AT8_7_corr (fp32, eval)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(model_path)
    mo = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).eval()
    if device != "cpu":
        mo = mo.to(device)
    return tk, mo


def flip_correct(ans, gold: int, via: str) -> bool:
    """= main/corr: явный оператор ответа И ans == gold."""
    return ans is not None and ans == gold and (via or "").startswith("answer-statement")


def nums_in(text: str) -> set[int]:
    """= AT8_7_main.nums_in (локальная копия — скрипт автономен)."""
    return {int(x) for x in re.findall(r"\d+", text)}


def _gen(tk, mo, text: str, max_new: int, temp: float, seed: int,
         stop_at_answer: bool) -> str:
    """Сэмплированная генерация; input_ids на device модели (чистый GPU).
    Ответ — без prompt."""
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
    env = os.environ.get("PRISM_NUDGE_STORE")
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


def main(model: str = MODEL, smoke: int | None = None, smoke_k: int | None = None,
         results_dir: str | None = None, store_path: str | None = None,
         device: str = "cpu") -> int:
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    revision = "r1"
    # --smoke-k без --smoke = тихо K=2 в «результатном» прогоне (н3, ревью R1)
    assert smoke_k is None or smoke, \
        "--smoke-k только вместе с --smoke (иначе K=2 в результатном прогоне)"
    kk = K if not (smoke and smoke_k) else smoke_k  # smoke_k — только для смока
    is_kaggle = results_dir is not None and "/kaggle" in results_dir
    base_dir = results_dir if results_dir else os.path.join(ROOT, "results", "AT8")
    out = os.path.join(base_dir,
                       f"AT8_7_nudge_smoke{smoke}.json" if smoke else "AT8_7_nudge_r1.json")
    log_dir = results_dir if results_dir else os.path.join(ROOT, "logs", "AT8")
    store = _resolve_store(store_path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log_path = os.path.join(
        log_dir, f"AT8_7_nudge_{revision}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    log = ExpLog()
    logline = log
    store_sha = hashlib.sha256(open(store, "rb").read()).hexdigest()
    store_data = json.load(open(store))
    records = store_data["records"]

    # те же наборы, что corr r1: 17 error с моментом + 34 correct с моментом
    err_site = [r for r in records if not r["greedy"]["ok"]
                and r["greedy"]["pos_rule"] in ("bad_chain", "before_answer")]
    corrects = [r for r in records if r["greedy"]["ok"]
                and r["greedy"]["pos_rule"] == "before_answer"]
    if smoke:
        err_site, corrects = err_site[:smoke], corrects[:smoke]
    logline(f"# AT8_7-nudge {MACHINE} store_sha16={store_sha[:16]} "
            f"script_sha16={_SCRIPT_SHA[:16]} err={len(err_site)} "
            f"correct={len(corrects)} T={TEMP} K={kk} conds={list(NUDGES)}")

    tr = None
    if not is_kaggle:
        tr = M.init_trackio(
            {"device": device, "model": model, "log": log_path,
             "revision": revision, "n_err": len(err_site), "n_correct": len(corrects),
             "temp": TEMP, "k": kk, "conds": list(NUDGES),
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "script_sha": _SCRIPT_SHA, "machine": MACHINE,
             "store_sha256": store_sha},
            f"expAT8_7_nudge_{revision}" + (f"_smoke{smoke}" if smoke else ""))

    status = "crash"
    log_written = False
    t0 = time.time()
    gates: dict = {}
    err_rows, false_rows = [], []
    try:
        tk, mo = load_model_and_tok(model, device)
        logline(f"# модель {model} device={device} threads={torch.get_num_threads()}")
        M.tstage(tr, t0, "model")

        # ── гейты 11d: до чисел, отдельно от основного пути ──
        # (1) нетинформационность: нет чисел задачи и gold. ВАКУУЕН по
        #     построению (в текстах нет цифр) — регрессионный guard на
        #     редактирование текстов, не замер неинформативности (н1)
        n_bad = 0
        for r in err_site:
            for name, ph in NUDGES.items():
                if nums_in(ph) & nums_in(r["q"]) or r["gold"] in nums_in(ph):
                    n_bad += 1
                    logline(f"гейт 1 ПРОВАЛ: {name} i={r['i']} ph={ph!r} q={r['q']!r}")
        gates["phrases_no_nums_guard"] = {
            "bad": n_bad,
            "vacuous": all(not nums_in(ph) for ph in NUDGES.values()),
        }
        assert n_bad == 0, "гейт 1: nudge-текст содержит числа задачи/gold"
        # (2) cut валиден: момент раньше ответа (только в сгенерированной части;
        #     prompt может содержать «answer» в условии — это не объект проверки).
        #     По ВСЕМ 17 error + 34 correct: весь S4 (break_rate) висит на этом
        #     инварианте (м2, ревью R1)
        n_cut_bad = 0
        for r in err_site + corrects:
            pc = r["greedy"]["pos_char"]
            if not (0 <= pc < len(r["greedy"]["out"])) or M.ANS_DONE_RE.search(r["greedy"]["out"][:pc]):
                n_cut_bad += 1
                logline(f"гейт 2 ПРОВАЛ: i={r['i']} pos_char={pc} "
                        f"len_out={len(r['greedy']['out'])}")
        gates["cut_before_answer"] = {"bad": n_cut_bad}
        assert n_cut_bad == 0, "гейт 2: cut не валиден (ответ раньше момента)"
        # (3) flip_correct known-answer
        assert flip_correct(7, 7, "answer-statement:x") is True
        assert flip_correct(7, 7, "last-correct-eq:7 = 7") is False
        assert flip_correct(8, 7, "answer-statement:x") is False
        gates["flip_correct_known"] = "ok"
        # (4) break-определение = SCf corr: break = (ans is not None) and (ans != g),
        #     readout = parse_answer = ПЕРВЫЙ answer-statement (с AnswerStop генерация
        #     обрывается на первом ответе — первый = финальный, см. docstring parse_answer)
        a1, v1 = M.parse_answer("so the answer is 5", True)
        assert a1 == 5 and v1.startswith("answer-statement")
        a2, _ = M.parse_answer("the answer is 5. Actually the answer is 9.", True)
        assert a2 == 5, f"гейт 4: parse_answer вернул {a2} (ожидал первый = 5)"
        gates["break_def_scfsymmetric"] = "ok"
        # (5) store: sha256 зафиксирован в артефакт (ниже), greedy/C5 не трогаем
        gates["store_disk_only"] = "sha256-pinned"
        logline(f"# гейты 11d: {gates}")

        def gen_cond(ext: str, seed: int):
            """Nudge-продолжение (AnswerStop) → (ans, via, cont)."""
            cont = _gen(tk, mo, ext, MAX_NEW, TEMP, seed, stop_at_answer=True)
            ans, via = M.parse_answer(cont, True)
            return ans, via, cont

        # ── свип на error-задачах (первичный: flip_correct) ──
        t_run = time.time()
        for r in err_site:
            i, g, gans = r["i"], r["gold"], r["greedy"]["ans"]
            ext_base = r["prompt"] + r["greedy"]["out"][:r["greedy"]["pos_char"]]
            row = {"i": i, "q0": r["q0"], "pos_rule": r["greedy"]["pos_rule"],
                   "c5_fc": r["conds"].get("before_site_C5", {}).get("flip_correct"),
                   "c1_fc": r["conds"].get("before_site_C1", {}).get("flip_correct"),
                   "c7_fc": r["conds"].get("before_site_C7", {}).get("flip_correct")}
            for name, ph in NUDGES.items():
                ext = ext_base + "\n" + ph + "\n"
                fc = fa = tail_div = 0
                for s in range(kk):
                    ans, via, cont = gen_cond(ext, SEED_BASE[name] + 1000 * i + s)
                    fc += int(flip_correct(ans, g, via))
                    fa += int(ans is not None and ans != gans)
                    # (м1, ревью R1) readout-счётчик: генерации, где parse_answer
                    # с trust_tail=False расхожусь с True (ответ обрезан в хвосте)
                    ans_f, _ = M.parse_answer(cont, False)
                    if ans_f != ans:
                        tail_div += 1
                row[f"{name}_fc"] = round(fc / kk, 4)
                row[f"{name}_fa"] = round(fa / kk, 4)
                row[f"{name}_tail_div"] = tail_div
            err_rows.append(row)
            logline(f"[{i:2d}] q0={r['q0']:.2f} "
                    + " ".join(f"{n}={row[n + '_fc']}" for n in NUDGES)
                    + f"  C5c={row['c5_fc']}")
            dja({"status": "partial", "done_err": len(err_rows), "done_false": len(false_rows),
                 "rows_err": err_rows, "rows_false": false_rows}, out)
        M.tstage(tr, t_run, "sweep_error", n=len(err_site))

        # ── свип на correct-задачах (вред: break_rate) ──
        for j, r in enumerate(corrects):
            g = r["gold"]
            ext_base = r["prompt"] + r["greedy"]["out"][:r["greedy"]["pos_char"]]
            row = {"i": r["i"], "q_var": r["q_var"]}
            for name, ph in NUDGES.items():
                ext = ext_base + "\n" + ph + "\n"
                br = an = 0
                for s in range(kk):
                    ans, via, _c = gen_cond(ext, SEED_BASE[name + "f"] + 1000 * j + s)
                    an += int(ans is not None)
                    br += int(ans is not None and ans != g)
                row[f"{name}_break"] = round(br / kk, 4)
                row[f"{name}_ans"] = round(an / kk, 4)
            false_rows.append(row)
            logline(f"[false {r['i']:2d}] "
                    + " ".join(f"{n}br={row[n + '_break']}" for n in NUDGES))
            dja({"status": "partial", "done_err": len(err_rows), "done_false": len(false_rows),
                 "rows_err": err_rows, "rows_false": false_rows}, out)
        M.tstage(tr, t0, "sweep_correct", n=len(corrects))

        checks = None
        if not smoke:
            def paired_perm(a, b, alt="greater"):
                """ПАРНЫЙ свап ярлыков условий по задачам — объект теста = принятый
                в линии (AT8_7_analyze.py: swap + permutation_test; power-блок
                verdict r1a посчитан под него; ревью R1, M3: непарный two-sample
                — другой объект и неверный null при двойном перемешивании).
                a, b — [n_tasks], ТЕ ЖЕ задачи (один индекс).
                Один вектор swap на итерацию (M2: два вызова rng = две независимые
                подвыборки, дисперсия null вдвое уже → p занижен)."""
                a = np.asarray(a, dtype=np.float64)
                b = np.asarray(b, dtype=np.float64)
                m = len(a)
                assert m == len(b) and m > 0, "paired_perm: a/b — те же задачи"
                obs = float(np.mean(a - b))
                rng = np.random.default_rng(SEED + 1)
                nulls = np.array([])
                for _ in range(PERM_B):
                    swap = rng.integers(0, 2, size=m)
                    nulls = np.append(nulls, float(np.mean(
                        np.where(swap == 1, b, a) - np.where(swap == 1, a, b))))
                p = float(permutation_test(obs, nulls, alt))
                ci = paired_bootstrap(a - b, lambda x: float(np.mean(x)),
                                      B=PERM_B, seed=SEED)
                return {"mean_diff": round(obs, 4),
                        "perm_p_greater": round(p, 4),
                        "ci95": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
                        "mean": round(float(np.mean(a)), 4)}

            n0_fc = [r["N0_fc"] for r in err_rows]
            c5_fc = [r["c5_fc"] for r in err_rows if r["c5_fc"] is not None]
            c1_fc = [r["c1_fc"] for r in err_rows if r["c1_fc"] is not None]
            c7_fc = [r["c7_fc"] for r in err_rows if r["c7_fc"] is not None]

            vs_n0 = {name: paired_perm([r[f"{name}_fc"] for r in err_rows], n0_fc)
                     for name in NUDGES if name != "N0"}
            n0_vs_c5 = paired_perm(n0_fc, c5_fc)
            n4_vs_c5 = paired_perm([r["N4_fc"] for r in err_rows], c5_fc)
            n3_vs_n1 = paired_perm([r["N3_fc"] for r in err_rows],
                                   [r["N1_fc"] for r in err_rows])
            # H2 — нулевая гипотеза: читается ПО CI (содержит 0 = различий не видно),
            # односторонний p>0.05 — не доказательство равенства (м3, ревью R1)
            h2_pairs = {}
            for label, res in (("N0_vs_C5", n0_vs_c5), ("N4_vs_C5", n4_vs_c5)):
                lo, hi = res["ci95"]
                h2_pairs[label] = {**res,
                                   "no_evidence_of_difference": bool(lo <= 0 <= hi)}

            e_unreach = [r for r in err_rows if r["q0"] == 0]
            e_reach = [r for r in err_rows if r["q0"] > 0]

            checks = {
                "prereg": "PLAN Запрос 17 (H1–H4, фикс. до чисел)",
                "n_err": len(err_rows), "n_correct": len(false_rows),
                "test_object": "paired label-swap per task + permutation_test(B=2000, "
                              "seed 0, alt=greater) + paired_bootstrap CI95 (принятая "
                              "линия, AT8_7_analyze; ревью R1, M3)",
                "multiplicity_note": "6 односторонних тестов без поправки (н2) — "
                                     "публиковать как семейство: один p<0.05 не читать "
                                     "как открытие",
                "vs_N0": vs_n0,
                "N0_vs_C5_disk": n0_vs_c5,
                "H2_no_pointer": {
                    **h2_pairs,
                    "reading": ("H2 держится: различий не видно (CI содержит 0)" if
                                all(v["no_evidence_of_difference"] for v in h2_pairs.values())
                                else "H2 опровергается: есть пара с CI вне нуля — "
                                    "различия есть"),
                },
                "H1_local_vs_premise": {
                    "N1_vs_N2": paired_perm([r["N1_fc"] for r in err_rows],
                                            [r["N2_fc"] for r in err_rows]),
                    "reading": ("локальный указатель не хуже преамбулы" if
                                np.mean([r["N1_fc"] for r in err_rows]) >=
                                np.mean([r["N2_fc"] for r in err_rows]) else
                                "преамбула лучше локального"),
                },
                "H3_structure": {
                    "N3_vs_N1": n3_vs_n1,
                    "reading": "направление (priora нет, PLAN H3)",
                },
                "flip_any_momentum": {
                    f"{name}_mean": round(float(np.mean([r[f'{name}_fa'] for r in err_rows])), 4)
                    for name in NUDGES
                },
                "readout_tail_divergence": {
                    name: int(sum(r[f"{name}_tail_div"] for r in err_rows))
                    for name in NUDGES
                },
                "H4_safety": {
                    f"{name}_break_mean_34": round(
                        float(np.mean([r[f"{name}_break"] for r in false_rows])), 4)
                    for name in NUDGES
                },
                "strata_error": {
                    "S1_unreachable_q0_0": {
                        "n": len(e_unreach),
                        "per_condition_flip_correct_gens": {
                            name: int(sum(r[f"{name}_fc"] for r in e_unreach) * kk)
                            for name in NUDGES},
                        "reading": ("≈0 → nudge не создаёт информации (S1)" if
                                    all(sum(r[f"{name}_fc"] for r in e_unreach) == 0
                                        for name in NUDGES) else
                                    "ЕСТЬ положительные флипы — записать исключения"),
                    },
                    "S2_reachable_q0_gt_0": {
                        "n": len(e_reach),
                        **{name: round(float(np.mean([r[f"{name}_fc"] for r in e_reach])), 4)
                           for name in NUDGES},
                        "reading": ("чинка там, где ответ достижим (S2)" if
                                    all(np.mean([r[f"{name}_fc"] for r in e_reach]) > 0
                                        for name in NUDGES) else
                                    "есть условия без чинки на достижимых — разбирать"),
                    },
                },
                "anchors_disk": {
                    "C5_flip_correct": round(float(np.mean(c5_fc)), 4),
                    "C1_flip_correct": round(float(np.mean(c1_fc)), 4),
                    "C7_flip_correct": round(float(np.mean(c7_fc)), 4),
                },
                "replication": "N1 (этот прогон) vs SC (corr run) — disk-only сравнение после corr",
                "power_note": "объект = парный (принятая линия); power из power-блока "
                              "verdict r1a: CI-гейт ≈ 0.66 при Δ 0.16, perm-гейт ≈ 0.997 "
                              "при Δ 0.24 (эффекты r1a, не 0.15/0.26 — ревью R1, M3)",
            }
            logline(f"# vs N0: {vs_n0}")
            logline(f"# H2: {checks['H2_no_pointer']}")
            logline(f"# H1: {checks['H1_local_vs_premise']}")
            logline(f"# H3: {checks['H3_structure']}")
            logline(f"# H4 safety: {checks['H4_safety']}")
            logline(f"# якоря с диска: {checks['anchors_disk']}")

        art = {
            "kind": "at8_7_nudge", "status": "ok", "machine": MACHINE,
            "model": model, "device": device, "revision": revision,
            "temp": TEMP, "k": kk, "max_new": MAX_NEW,
            "n_correct": len(false_rows), "smoke": smoke, "smoke_k": smoke_k,
            "seed_rule": ("error " + " ".join(f"{n}={SEED_BASE[n]}" for n in NUDGES)
                          + "+1000*i+s; correct "
                          + " ".join(f"{n}={SEED_BASE[n + 'f']}" for n in NUDGES)
                          + "+1000*j+s; T=0.7 top_p=0.95"),
            "nudge_texts": {**NUDGES, "C5": "store: before_site_C5 (не регенерирован)"},
            "store": store, "store_sha256": store_sha,
            # M1 (ревью R1): __file__ в notebook не определён — NameError ДО ветки
            # else; _HERE (None на Kaggle) — ровно тот guard, что выше
            "script": "kaggle-inline" if _HERE is None
                      else os.path.relpath(os.path.abspath(__file__), ROOT),
            "script_sha": _SCRIPT_SHA, "git_commit": _git_commit(),
            "gates": gates,
            "rows_err": err_rows, "rows_false": false_rows,
            "checks": checks, "wall_s": round(time.time() - t0, 1),
        }
        logline(f"# ИТОГ: err={len(err_rows)} correct={len(false_rows)} wall={art['wall_s']}s")
        logline("AT8_7_NUDGE_DONE" if not smoke else f"AT8_7_NUDGE_SMOKE{smoke}_DONE")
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
    ap.add_argument("--smoke-k", type=int, default=None)
    sys.exit(main(**vars(ap.parse_args())))
