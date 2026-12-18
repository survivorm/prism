"""AT8_7-analyze — disk-only реанализ основного прогона (машина at8_7-main-r1).

ТЗ §5 (пре-рег): стор — единственный источник данных (правило 10); вердикт
пересчитывается disk-only, стор не перепускается. Скрипт НЕ генерирует — только
читает results/AT8/AT8_7_main.json и считает вердикт по дереву TZ §5.

Дерево вердиктов (явный порядок):
  1. Экран C7 (первый): «прибор откалиброван» = доля error-задач (с местом) с
     флипом C7 (>=1 генерации из K с ans==gold на before-site ИЛИ before-task)
     >= 50 %, m >= 3 (p0=0.5; binom p публикуется).
     - m < 3 → NOT_RESOLVED (долг)
     - доля < 50 % (m >= 3) → UNANSWERABLE «прибор некалиброван» (C1 не засчитывается)
  2. C1 (после экрана, при калибровке):
     - ANSWER_YES  — CI(C1-C5) > 0 И CI(C1-q0) > 0 И permutation p < 0.05
     - ANSWER_NO   — C1 не выше хотя бы одной базы (CI включает 0)
     - NOT_RESOLVED (долг) — C1 выше одной, но не обеих баз

Единица анализа = error-задача с местом вставки (pos_rule ∈ {bad_chain,
before_answer}). paired_bootstrap по задачам (B=2000, seed 0, CI 95 %),
permutation_test — свап ярлыков C1/C5 по задачам (TZ §5).

Прогон: python AT8_7_analyze.py [--store results/AT8/AT8_7_main.json]
Артефакт: results/AT8/AT8_7_main_verdict.json. Маркер AT8_7_ANALYZE_DONE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
try:
    import importlib
    ExpLog = importlib.import_module("prism.explog").ExpLog
except Exception:  # noqa: BLE001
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
    from tools.artifact_io import dump_json_atomic as dja
except ImportError:  # noqa: BLE001
    dja = _dja_fallback

from prism.core.nulls_and_stats import binom_sf, paired_bootstrap, permutation_test  # noqa: E402

B_BOOT = 2000
SEED = 0
ALPHA = 0.05
P0 = 0.5
C7_THRESH = 0.5
M_MIN = 3
B_POWER = 2000
# Провенанс main-скрипта (стор несёт placeholder — cell-order-баг первой сборки,
# см. machine_subrevision): git 17619fe (04.12 17:11), файл с тех пор не менялся;
# тот же sha вшит в pushed kernel.ipynb (сборка 04.12 17:23).
MAIN_SCRIPT_SHA256 = "5a4c5e444151774ba6b8518aa68b35195076fc4b8b91fdebe31aa36c56fc3564"
MAIN_SCRIPT_COMMIT = "17619fe"


def _main_script_sha() -> str:
    """Fact из git-объекта: sha256 main-скрипта на коммите, из которого собран прогон."""
    import subprocess
    out = subprocess.run(["git", "show", f"{MAIN_SCRIPT_COMMIT}:experiments/at8/AT8_7_main.py"],
                         cwd=ROOT, capture_output=True)
    assert out.returncode == 0, f"git show {MAIN_SCRIPT_COMMIT} не удался"
    return hashlib.sha256(out.stdout).hexdigest()


def _fc(cond: dict) -> int:
    """Целое число переворотов из доли flip_correct (доля = fc/n, n<=8 → точно)."""
    if not isinstance(cond, dict) or "flip_correct" not in cond:
        return 0
    return int(round(cond["flip_correct"] * cond.get("n", 8)))


def analyze(store: dict) -> dict:
    # pin main-скрипта: любой потребитель analyze() получает провенанс-проверку
    # (R2-ревью: было только в main())
    main_sha = _main_script_sha()
    assert main_sha == MAIN_SCRIPT_SHA256, (
        f"git {MAIN_SCRIPT_COMMIT} sha {main_sha[:16]}… != pinned {MAIN_SCRIPT_SHA256[:16]}…")
    records = store["records"]
    # единица анализа: error-задача с местом вставки
    unit = [r for r in records
            if not r["greedy"]["ok"]
            and r["greedy"]["pos_rule"] in ("bad_chain", "before_answer")
            and r.get("conds")]
    n_unit = len(unit)

    # ── Экран C7 ──────────────────────────────────────────────────────────────
    c7_flips = []
    c7_bs_frac = c7_bt_frac = 0.0
    n_bs = n_bt = 0
    for r in unit:
        c = r["conds"]
        bs = c.get("before_site_C7", {})
        bt = c.get("before_task_C7", {})
        fc_bs = _fc(bs)
        fc_bt = _fc(bt)
        n_bs += bs.get("n", 0)
        n_bt += bt.get("n", 0)
        c7_bs_frac += fc_bs
        c7_bt_frac += fc_bt
        c7_flips.append(1 if (fc_bs >= 1 or fc_bt >= 1) else 0)
    m = n_unit
    n_flip = int(sum(c7_flips))
    c7_frac = round(n_flip / m, 4) if m else None
    binom_p = float(binom_sf(n_flip, m, P0)) if m else None  # P(X >= n_flip | p0)
    calibrated = (m >= M_MIN) and (c7_frac is not None and c7_frac >= C7_THRESH)
    if m < M_MIN:
        screen = "NOT_RESOLVED (m < 3, долг)"
    elif c7_frac is not None and c7_frac < C7_THRESH:
        screen = "UNANSWERABLE (прибор некалиброван: C7 < 50 %)"
    else:
        screen = "CALIBRATED"

    # ── C1 (только при калибровке) ───────────────────────────────────────────
    c1 = {
        "screen": screen, "calibrated": calibrated, "m": m, "n_flip": n_flip,
        "frac": c7_frac, "binom_p0_05": binom_p,
        "c7_bs_overall": round(c7_bs_frac / n_bs, 4) if n_bs else None,
        "c7_bt_overall": round(c7_bt_frac / n_bt, 4) if n_bt else None,
    }
    if calibrated:
        c1v = np.array([r["conds"]["before_site_C1"]["flip_correct"] for r in unit])
        c5v = np.array([r["conds"]["before_site_C5"]["flip_correct"] for r in unit])
        q0v = np.array([r["q0"] for r in unit])
        d15 = c1v - c5v
        d10 = c1v - q0v
        b15 = paired_bootstrap(d15, lambda x: float(np.mean(x)), B=B_BOOT, seed=SEED)
        b10 = paired_bootstrap(d10, lambda x: float(np.mean(x)), B=B_BOOT, seed=SEED)
        # permutation: свап ярлыков C1/C5 по задачам (null)
        rng = np.random.default_rng(SEED + 1)
        B_perm = 2000
        nulls = np.array([])
        for _ in range(B_perm):
            swap = rng.integers(0, 2, size=m)  # 1 = свап
            a = np.where(swap == 1, c5v, c1v)
            b = np.where(swap == 1, c1v, c5v)
            nulls = np.append(nulls, float(np.mean(a - b)))
        obs = float(np.mean(d15))
        perm_p = float(permutation_test(obs, nulls, alternative="greater"))
        ci15_pos = b15["ci_low"] > 0
        ci10_pos = b10["ci_low"] > 0
        if ci15_pos and ci10_pos and perm_p < ALPHA:
            verdict = "ANSWER_YES"
        elif (not ci15_pos) or (not ci10_pos):
            verdict = "ANSWER_NO"
        else:
            verdict = "NOT_RESOLVED (долг: выше одной, но не обеих баз / perm p >= 0.05)"
        # Мощность (TZ §5: «Мощность публикуется на фактическом n»). Точная
        # симуляция пре-рег тестов при наблюдаемом эффекте: ресэмплинг task-пар
        # с повтором (B_POWER, seed=SEED); в каждом — тот же permutation-тест
        # (B_PERM, seed=SEED+1) и bootstrap CI(C1−C5)/CI(C1−q0) (B_BOOT, seed=SEED);
        # power = доля ресэмплов, где гейт проходит.
        rng_p = np.random.default_rng(SEED)
        n_perm = n_ci15 = n_ci10 = n_joint = 0
        for _ in range(B_POWER):
            idx = rng_p.integers(0, m, m)
            a1, a5, a0 = c1v[idx], c5v[idx], q0v[idx]
            rng2 = np.random.default_rng(SEED + 1)
            swaps = rng2.integers(0, 2, size=(B_perm, m))
            nn = np.mean(np.where(swaps == 1, a5[None, :], a1[None, :])
                         - np.where(swaps == 1, a1[None, :], a5[None, :]), axis=1)
            p_p = float(permutation_test(float(np.mean(a1 - a5)), nn, alternative="greater"))
            rng3 = np.random.default_rng(SEED)
            idx3 = rng3.integers(0, m, size=(B_BOOT, m))
            lo15 = float(np.percentile(np.mean(a1[idx3] - a5[idx3], axis=1), 2.5))
            lo10 = float(np.percentile(np.mean(a1[idx3] - a0[idx3], axis=1), 2.5))
            if p_p < ALPHA:
                n_perm += 1
            if lo15 > 0:
                n_ci15 += 1
            if lo10 > 0:
                n_ci10 += 1
            if p_p < ALPHA and lo15 > 0 and lo10 > 0:
                n_joint += 1
        sd15 = float(np.std(d15, ddof=1))
        sd10 = float(np.std(d10, ddof=1))
        power = {
            "n_unit": m,
            "method": ("точная симуляция пре-рег тестов TZ §5 при наблюдаемом эффекте: "
                       f"ресэмплинг task-пар с повтором (B={B_POWER}, seed={SEED}); в каждом — "
                       f"permutation (B={B_perm}, seed={SEED + 1}) и bootstrap CI (B={B_BOOT}, "
                       f"seed={SEED}); power = доля прохождения гейта"),
            "effect_observed_C1_C5": round(obs, 4),
            "power_perm_C1_C5": round(n_perm / B_POWER, 4),
            "effect_observed_C1_q0": round(float(np.mean(d10)), 4),
            "power_ci_C1_C5": round(n_ci15 / B_POWER, 4),
            "power_ci_C1_q0": round(n_ci10 / B_POWER, 4),
            "power_joint_ANSWER_YES": round(n_joint / B_POWER, 4),
            "sd_diff_C1_C5": round(sd15, 4),
            "sd_diff_C1_q0": round(sd10, 4),
            "mde80_normal_approx_C1_C5": round((0.8416 + 1.6449) * sd15 / np.sqrt(m), 4),
            "mde80_normal_approx_C1_q0": round((0.8416 + 1.6449) * sd10 / np.sqrt(m), 4),
        }
        c1.update({
            "power": power,
            "verdict": verdict,
            "C1_mean": round(float(np.mean(c1v)), 4),
            "C5_mean": round(float(np.mean(c5v)), 4),
            "q0_mean": round(float(np.mean(q0v)), 4),
            "diff_C1_minus_C5": {"point": round(obs, 4),
                                  "ci_low": round(b15["ci_low"], 4),
                                  "ci_high": round(b15["ci_high"], 4)},
            "diff_C1_minus_q0": {"point": round(float(np.mean(d10)), 4),
                                 "ci_low": round(b10["ci_low"], 4),
                                 "ci_high": round(b10["ci_high"], 4)},
            "permutation_p": round(perm_p, 4),
            "alpha": ALPHA, "B_boot": B_BOOT, "seed": SEED,
            "n_unit": m,
        })
    else:
        c1["verdict"] = ("NOT_RESOLVED (долг: m < 3)" if m < M_MIN
                         else "UNANSWERABLE (C1 не засчитывается: прибор некалиброван)")

    # вторичная (диагностика, не носитель вердикта)
    flip_any = {}
    for cname in ("C1", "C2", "C3", "C4", "C5", "C7"):
        vals = [r["conds"].get(f"before_site_{cname}", {}).get("flip_any")
                for r in unit if isinstance(r["conds"].get(f"before_site_{cname}"), dict)]
        if vals:
            flip_any[f"before_site_{cname}"] = round(float(np.mean(vals)), 4)

    return {"c1_screen_and_verdict": c1, "n_unit_analysis": m,
            "n_error_site": m, "flip_any_diagnostic": flip_any,
            "n_records": len(records),
            "store_status": store.get("status"), "machine": store.get("machine"),
            "revision": store.get("revision")}


def main(store_path: str | None = None, out: str | None = None) -> int:
    if store_path is None:
        store_path = os.path.join(ROOT, "results", "AT8", "AT8_7_main.json")
    if out is None:
        out = os.path.join(ROOT, "results", "AT8", "AT8_7_main_verdict.json")
    store = json.load(open(store_path))
    assert store.get("kind") == "AT8_7_main", f"не AT8_7_main стор: {store.get('kind')}"
    res = analyze(store)
    main_sha = _main_script_sha()
    script_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    art = {"kind": "AT8_7_verdict", "status": "ok",
           "analyze_machine": "at8_7-analyze-r1a",
           "machine_subrevision": ("r1a — анализ-дополнение к r1 (не пере-прогон): +power "
                                    "(TZ §5, пре-рег-обязанность), +pin main-скрипта; "
                                    "стор не перепускается (store_sha256 то же); "
                                    "machine = машина данных (стора)"),
           "script_sha256": script_sha,
           "main_script_sha256": main_sha,
           "main_script_sha_provenance": (f"git {MAIN_SCRIPT_COMMIT} (04.12 17:11), файл не "
                                           "менялся; тот же sha вшит в pushed kernel.ipynb "
                                           "(сборка 04.12 17:23). script_sha256 в сторе — "
                                           "placeholder: env ставился в runner-клетке ПОСЛЕ "
                                           "script-клетки (cell-order-баг, фикс в build_kernel)"),
           "store": os.path.relpath(store_path, ROOT),
           "store_sha256": hashlib.sha256(open(store_path, "rb").read()).hexdigest(),
           "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           **res}
    log = ExpLog()
    log(f"# AT8_7_analyze: screen={res['c1_screen_and_verdict']['screen']} "
        f"verdict={res['c1_screen_and_verdict']['verdict']} n_unit={res['n_unit_analysis']}")
    pw = res["c1_screen_and_verdict"].get("power")
    if pw:
        log(f"# power (n={pw['n_unit']}): perm C1-C5={pw['power_perm_C1_C5']} "
            f"CI15={pw['power_ci_C1_C5']} CI10={pw['power_ci_C1_q0']} "
            f"joint={pw['power_joint_ANSWER_YES']} (при наблюдаемых эффектах "
            f"{pw['effect_observed_C1_C5']}/{pw['effect_observed_C1_q0']})")
    dja(art, out)
    log(f"# вердикт: {res['c1_screen_and_verdict']['verdict']}")
    log("AT8_7_ANALYZE_DONE")
    log.write_to(os.path.join(os.path.dirname(out), "AT8_7_main_verdict.log"))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raise SystemExit(main(a.store, a.out))
