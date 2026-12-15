#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16s TRAJLENS / CALIB-FP2: калибровочный контроль прибора на ВТОРОМ FP-репликате (disk-only).

Вопрос, на который отвечает прогон (указание оператора от 15.12, «делай оба»):
видит ли прибор ЧИСТЫЙ сэмплинг-шум как дозу? FP2 — тот же FP-модель, тот же набор из 32
промптов, но НОВЫЙ поток сидов (gen2, payload-префикс "tlj2"). Поэтому d(FP2, FP) и
D_dose(FP2 vs FP) — это «доза», которую прибор обязан НЕ увидеть (в канале D_dose — ровно
в 95% поясе нуля), а расстояния между облаками FP2 и FP — это независимая оценка уровня
шума эталона, который до сих пор измерялся только одним набором сидов.

Все величины — в ТЕХ ЖЕ пространствах и метриках, что и оптика-3 (imпорт функций из
e16s_trajlens_optics.py: prep/dists/means_of/clouds), т.е. сравнение идёт в одних единицах
с опубликованными числами. Модель НЕ грузится (numpy-only на бандлах gen1+gen2).

Гейты известного ответа (ответ зафиксирован ДО данных):
  G1_repro: D_dose(Q4) пересчитанный ЭТОТ скриптом обязан воспроизвести значение из
      опубликованного артефакта оптики-3 (та же формула, те же данные) с погрешностью
      < 1e-6 отн. — ловит молчаливую подмену объекта (п.11d).
  G2_identity: D_dose(FP vs FP) = 0 ТОЧНО (тождество кода: один и тот же центр масс,
      проекция на w). Ловит случайную подмену аргументов.
  G3_token_liveness: доля токенов FP2 == FP обязана быть < 1.0 и > 0 (ни «тот же текст»,
      ни «полное расхождение» — ни то, ни другое несовместимо с независимым потоком
      сэмплинга при той же модели).
Научная ЧИТАБЕЛЬНОСТЬ (не гейт, число): D_dose(FP2) vs 0 — если |t| < 2 и |mean D(FP2)|
в ~10× меньше |mean D(Q4)|, прибор чистый шум как дозу не видит; если сравнимо с D(Q4) —
прибор «дозиметрит» шум, и все его «урон»-числа надо списывать на сэмплинг.

Запуск (после gen2; через run_one.sh — 4 облака float64 ≈ пик 4–5 GB):
  setsid nohup ./run_one.sh tl_calib_fp2 ".venv/bin/python -u experiments/e16/e16s_trajlens_calib_fp2.py" &
"""
from __future__ import annotations

import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

t0 = time.time()


def _log(m: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

import e16s_trajlens_optics as op3        # noqa: E402  (main() под guard'ом; импорт = хелперы)
from e16s_trajlens_metrics import paired  # noqa: E402

BUNDLE_DIR = Path("/data/tlj_bundles")
OUT_PATH = ROOT / "results/E16s/sb8_trajlens_calib_fp2.json"
PEAK_GB = 5.0        # 4 бандла h (336 MB f64 каждый) + prep-копии (sph, rms) ~×2
MIN_AVAIL = 10.0


def avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
    raise RuntimeError("MemAvailable не найден")


def main() -> int:
    av = avail_gb()
    assert av > PEAK_GB + MIN_AVAIL, f"avail={av:.1f}G мало для пика ~{PEAK_GB}G (п.13)"
    _log(f"avail {av:.1f} GB (пик по формуле {PEAK_GB} GB)")

    script_rel = str(Path(__file__).resolve().relative_to(ROOT))
    meta = {"script": script_rel,
            "script_sha": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
            "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip() or None,
            "seed": None, "peak_est_gb": PEAK_GB}

    # ---- данные: опубликованный optics3-артефакт (для G1) + 4 бандла ----
    opt3 = json.load(open(str(ROOT / "results/E16s/sb8_trajlens_optics3.json")))
    z = {a: np.load(BUNDLE_DIR / f"tlj_disc_{a}.npz") for a in ("FP", "FP2", "Q8", "Q4")}
    for a in z:
        _log(f"{a}: h={z[a]['h'].shape} toks={z[a]['toks'].shape}")
    assert z["FP2"]["h"].shape == z["FP"]["h"].shape, "форма h FP2 != FP — сетка не совпала"

    gam, vh64, _ = op3.load_gammas(op3.LAYERS, op3.WU_K)
    rep, n_p = {}, op3.K
    for a in ("FP", "FP2", "Q8", "Q4"):
        rep[a], n_p = op3.clouds(z[a], gam, {op3.LAYERS[-1]: vh64})
        _log(f"{a}: {n_p} промптов × {len(op3.LAYERS)} слоёв")
    assert n_p == 32, f"промптов {n_p} != 32"

    gates = {}
    rows = []
    dose_cells = []
    for L in op3.LAYERS:
        sp_here = op3.SPACES + (("wu64",) if L == op3.LAYERS[-1] else ())
        mu = {a: [op3.means_of(rep[a][L][i], sp_here) for i in range(n_p)] for a in ("FP", "FP2", "Q8", "Q4")}
        # ось дозы w — ТА ЖЕ, что в оптике-3: среднее (mu_Q4 − mu_Q8) по промптам, нормированное
        wax = {}
        for sp in sp_here:
            wv = np.mean([mu["Q4"][i][sp] - mu["Q8"][i][sp] for i in range(n_p)], axis=0)
            wax[sp] = wv / max(float(np.linalg.norm(wv)), 1e-30)

        def D_dose(arm, ref):
            return np.array([float((mu[arm][i][sp] - mu[ref][i][sp]) @ wax[sp]) for i in range(n_p)])

        def D_dose(arm, ref, sp):
            # sp явный аргумент: в первой версии sp было СВОБОДНОЙ переменной, бравшей последнее
            # значение цикла построения wax — т.е. D считался только в последнем пространстве
            # (rms / wu64), а G1 сравнивал его с опубликованными ПО-ПРОСТРАНСТВА значениями
            # (яблоко к апельсину; на реальных данных max_rel 0.979 = ровно это расхождение,
            # а не подмена объекта — поймано на G1-сравнении, до интерпретации).
            return np.array([float((mu[arm][i][sp] - mu[ref][i][sp]) @ wax[sp]) for i in range(n_p)])

        D_fp = D_dose("FP", "FP", sp_here[0])   # тождество: обязан быть ТОЧНО нулём (любое sp)

        # G2 (в первом слое): проекция нуля
        if L == op3.LAYERS[0]:
            gates["G2_identity_D_FP_is_zero"] = {"max_abs": float(np.max(np.abs(D_fp))),
                                                 "expected": 0.0,
                                                 "pass": bool(np.max(np.abs(D_fp)) == 0.0)}

        for sp in sp_here:
            D_fp2 = D_dose("FP2", "FP", sp)
            D_q4 = D_dose("Q4", "FP", sp)
            D_q8 = D_dose("Q8", "FP", sp)
            st_fp2, st_q4, st_q8 = paired(D_fp2), paired(D_q4), paired(D_q8)
            dose_cells.append({"layer": L, "space": sp,
                               "D_FP2_mean": st_fp2["mean"], "D_FP2_se": st_fp2["se"],
                               "D_FP2_t": st_fp2["t"],
                               "D_Q4_mean": st_q4["mean"], "D_Q4_t": st_q4["t"],
                               "D_Q8_mean": st_q8["mean"], "D_Q8_t": st_q8["t"]})
        # расстояния между облаками FP2 и FP в 4 метриках (попромптно → среднее).
        # rep[a][L][i] — СПИСОК по-сидов dict-представлений (см. clouds в optics3); в метрику
        # они уходят через prep_cloud (слияние K сидов в одно облако) — тот же путь, что в optics3.
        d_fp2_fp = {}
        d_fp_q4 = {}
        for i in range(n_p):
            c_fp2 = op3.prep_cloud(rep["FP2"][L][i], sp_here)
            c_fp = op3.prep_cloud(rep["FP"][L][i], sp_here)
            c_q4 = op3.prep_cloud(rep["Q4"][L][i], sp_here)
            here = op3.dists(c_fp2, c_fp, sp_here)
            here4 = op3.dists(c_q4, c_fp, sp_here)
            for k, v in here.items():
                d_fp2_fp.setdefault(k, []).append(v)
            for k, v in here4.items():
                d_fp_q4.setdefault(k, []).append(v)

        # фон плеча FP2 (even/odd расщепление его СОБСТВЕННЫХ сидов) — независимая оценка уровня шума;
        # тот же путь, что split_floor в optics3 (по-сидов dict → prep_cloud)
        floor_fp2 = {}
        for i in range(n_p):
            ev = [rep["FP2"][L][i][s] for s in range(0, op3.K, 2)]
            od = [rep["FP2"][L][i][s] for s in range(1, op3.K, 2)]
            f = op3.dists(op3.prep_cloud(ev, sp_here), op3.prep_cloud(od, sp_here), sp_here)
            for k, v in f.items():
                floor_fp2.setdefault(k, []).append(v)

        for k in (f"{sp}_{m}" for sp in sp_here for m in op3.DIST):
            m_fp2 = float(np.mean(d_fp2_fp[k]))
            m_q4 = float(np.mean(d_fp_q4[k]))
            rows.append({"layer": L, "metric": k,
                         "d_FP2_vs_FP": m_fp2,
                         "d_Q4_vs_FP": m_q4,
                         "ratio_FP2_over_Q4": m_fp2 / m_q4 if m_q4 > 1e-30 else None,
                         "floor_FP2_halves": float(np.mean(floor_fp2[k]))})

    # ---- G1: воспроизведение опубликованного D_dose(Q4) из оптики-3 (по (L, sp), яблоко к яблоку) ----
    g1_rels = []
    for r_pub in opt3["dose_rows"]:
        L, sp = r_pub["layer"], r_pub["space"]
        match = [x for x in dose_cells if x["layer"] == L and x["space"] == sp]
        if not match:
            continue
        ours = match[0]["D_Q4_mean"]
        pub = r_pub["D_Q4"]
        denom = max(abs(ours), abs(pub), 1e-30)
        g1_rels.append(abs(ours - pub) / denom)
    gates["G1_repro_D_dose_Q4_vs_optics3"] = {"max_rel_diff": float(max(g1_rels)) if g1_rels else None,
                                              "n_compared": len(g1_rels),
                                              "tol": 1e-6,
                                              "pass": bool(g1_rels and max(g1_rels) < 1e-6)}

    # ---- G3: живость токенов FP2 vs FP ----
    tok_eq = float(np.mean(z["FP2"]["toks"] == z["FP"]["toks"]))
    row_full = float(np.mean(np.all(z["FP2"]["toks"] == z["FP"]["toks"], axis=1)))
    gates["G3_token_liveness"] = {"token_level_overlap": tok_eq, "rows_fully_identical": row_full,
                                  "expected": "0 < overlap < 1 (независимый поток сэмплинга)",
                                  "pass": bool(0.0 < tok_eq < 1.0 and row_full < 0.5)}

    # ---- сводка «прибор видит шум как дозу?» (число, не вердикт словами; по ВСЕМ ячейкам (L,sp)) ----
    d_fp2_t_max = max(abs(x["D_FP2_t"]) for x in dose_cells)
    d_fp2_mean_max = max(abs(x["D_FP2_mean"]) for x in dose_cells)
    d_q4_mean_max = max(abs(x["D_Q4_mean"]) for x in dose_cells)
    worst = max(dose_cells, key=lambda x: abs(x["D_FP2_t"]))
    summary = {"D_FP2_max_abs_t": d_fp2_t_max,
               "D_FP2_max_abs_mean": d_fp2_mean_max,
               "D_Q4_max_abs_mean": d_q4_mean_max,
               "worst_cell": {k: worst[k] for k in ("layer", "space", "D_FP2_mean", "D_FP2_se", "D_FP2_t")},
               "ratio_FP2_mean_over_Q4_mean": d_fp2_mean_max / d_q4_mean_max
               if d_q4_mean_max > 1e-30 else None,
               "criterion": ("|t(D_FP2)| < 2 И |mean D_FP2| < 0.1·|mean D_Q4| ⇒ прибор чистый шум "
                             "как дозу НЕ видит (контроль проходит числом)"),
               "pass": bool(d_fp2_t_max < 2.0 and d_fp2_mean_max < 0.1 * d_q4_mean_max)}

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    art = {"schema": "E16s.trajlens.calib_fp2.v2", "kind": "fp2_calibration", "meta": meta,
           "N": n_p, "peak_rss_gb": rss, "gates": gates, "summary": summary,
           "dose_cells": dose_cells, "rows": rows,
           "note": ("D_dose(arm) = (mu_arm − mu_FP)·w, w = норм. среднее (mu_Q4−mu_Q8) по промптам; "
                    "расстояния — в тех же пространствах/метриках, что оптика-3; модель не грузилась")}
    dump_json_atomic(art, str(OUT_PATH))
    _log(f"artifact {OUT_PATH}; elapsed={time.time() - t0:.0f} с")
    for name, g in gates.items():
        _log(f"{name}: pass={g.get('pass')} { {k: v for k, v in g.items() if k not in ('expected',)} }")
    _log(f"summary: {summary}")
    print("CALIB_FP2_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
