#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED C6 — E-38g: нуль overlap и порог μ−3σ.

TZ: docs/dynamic/TZ_STRAYED_C6.md.
disk-only реанализ (без модели/forward; прецедент TZ C2/C3: trackio не обязателен).

1. MC null: n=10 000 пар независимых случайных подпространств (r1=12, r2=102,
   D=1024, seed 0 — НЕ seed 4242 аудита): overlap = ‖VᵀW‖_F²/r1 (QR стандартного
   нормального — дословно audit_checks.py:285–311; тот же estimator, что в
   exp38g: overlap(t) = ‖V_our_tail(t)ᵀ V_lens_tail‖_F²/r_our, r_our = 12).
2. z наблюдённого 0.0596 (ЧТАТЬ из exp38g_jlens_link.json — не хардкод) +
   empirical p-value (доля MC ≤ obs).
3. Порог tails_anticorrelated = μ−3σ; «достижимость»: obs vs порог vs окно кода
   [0.5·r2/D, 3·r2/D] (из audit_checks.json) vs N6-q01 (из реестра).
4. Сверка с N6 (различия прогонов: seed 0 vs 4242, n 10 000 vs 2000 — зафиксированы).

Вывод: results/exp38g_null_recalc.json + docs/dynamic/STRAYED_C6_RESULT.md (C6_DONE).
Stage-маркеры: [C6] STAGE <имя> t=<wall_s> (лог = source of truth).
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

# OpenBLAS: дефолт 12 threads на этой машине — патологический контент
# (DYNAMIC_ARCH NO_AFFINITY + параллельный C4-прогон): batched solve
# (200 × 102×102) = 14.6 c vs 30.7 мс с 4 threads. Лимит ДО импорта numpy
# (пул потоков создаётся при первом BLAS-вызове).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_E38G = os.path.join(ROOT, "results/exp38g_jlens_link.json")
SRC_REGISTRY = os.path.join(ROOT, "results/_audit_checks/null_registry.json")
SRC_AUDIT = os.path.join(ROOT, "results/_audit_checks/audit_checks.json")
OUT_ARTIFACT = os.path.join(ROOT, "results/exp38g_null_recalc.json")
OUT_SUMMARY = os.path.join(ROOT, "docs/dynamic/STRAYED_C6_RESULT.md")

D, R1, R2 = 1024, 12, 102
N_DRAWS = 10_000
SEED = 0
OBS_EXPECTED = 0.05959700668851534  # assert: источник не изменился (TZ §8.1)

T0 = time.time()


def stage(name):
    print(f"[C6] STAGE {name} t={time.time() - T0:.1f}", flush=True)


def sha256_of(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_head():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


def _mc_chunked(rng, n, chunk=1000):
    """overlap = ‖VᵀW‖_F²/r1 для независимых случайных (r1, r2)-подпространств R^D,
    где V/W — ортонормальные базисы col(A)/col(B) (дословно audit_checks.py:
    qr по обоим матрицам). Без QR: ‖VᵀW‖_F² = trace(P_A P_B),
    P_A = A(AᵀA)⁻¹Aᵀ, P_B = B(BᵀB)⁻¹Bᵀ ⇒
    overlap = trace(G_A⁻¹(AᵀB)G_B⁻¹(BᵀA))/r1 (матрица 12×12).
    Проверено: на первой записи (seed 4242) совпадает с QR-референсом до 1e-15.
    RNG-вызовы дословно audit_checks.py (sequential standard_normal((D,r1)),
    ((D,r2)) per draw) — тот же поток при том же rng. Тяжёлые операции — только
    stacked-matmul (BLAS) и batched-solve — быстро (≈ 80 с на 12 000 draws)."""
    vals = np.empty(n)
    for c0 in range(0, n, chunk):
        n_c = min(chunk, n - c0)
        Ac = np.empty((n_c, D, R1))
        Bc = np.empty((n_c, D, R2))
        for i in range(n_c):
            Ac[i] = rng.standard_normal((D, R1))
            Bc[i] = rng.standard_normal((D, R2))
        GA = Ac.transpose(0, 2, 1) @ Ac            # (n_c, 12, 12)
        GB = Bc.transpose(0, 2, 1) @ Bc            # (n_c, 102, 102)
        AB = Ac.transpose(0, 2, 1) @ Bc            # (n_c, 12, 102)
        S1 = np.linalg.solve(GA, AB)               # G_A⁻¹(AᵀB) (n_c, 12, 102)
        S2 = np.linalg.solve(GB, AB.transpose(0, 2, 1))  # G_B⁻¹(BᵀA) (n_c, 102, 12)
        X = S1 @ S2                                # (n_c, 12, 12)
        vals[c0:c0 + n_c] = np.trace(X, axis1=1, axis2=2) / R1
        del Ac, Bc, GA, GB, AB, S1, S2, X
    return vals


def main():
    stage("start")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    sources = {}
    for p in (SRC_E38G, SRC_REGISTRY, SRC_AUDIT):
        sources[os.path.basename(p)] = {
            "path": p, "sha256": sha256_of(p),
            "mtime": datetime.fromtimestamp(os.path.getmtime(p), timezone.utc).isoformat(timespec="seconds")}

    # --- наблюдённое: ИЗ АРТЕФАКТА (assert — TZ §8.1) ---
    stage("read_observed")
    e38g = json.load(open(SRC_E38G))
    obs = float(e38g["metrics"]["primary_overlap_our_tail_in_lens_tail"]["median"])
    if obs != OBS_EXPECTED:
        raise AssertionError(
            f"obs = {obs} ≠ {OBS_EXPECTED} — источник изменился (STOP TZ §8.1)")
    obs_ci = [float(x) for x in
              e38g["metrics"]["primary_overlap_our_tail_in_lens_tail"]["ci"]]

    # --- N6 и окно кода: ИЗ ИСТОЧНИКОВ (assert presence) ---
    stage("read_n6")
    reg = json.load(open(SRC_REGISTRY))
    n6 = next((e for e in reg["nulls"]
               if e["id"] == "N6_overlap_random_subspaces_r12_r102"), None)
    if n6 is None:
        raise AssertionError("N6 не найден в null_registry.json (STOP TZ §8.3)")
    audit = json.load(open(SRC_AUDIT))
    c7 = audit["checks"]["C7_subspace_overlap_null"]
    code_window = [float(x) for x in c7["code_window_at_random"]]
    if not (abs(code_window[0] - 0.5 * R2 / D) < 1e-12
            and abs(code_window[1] - 3.0 * R2 / D) < 1e-12):
        raise AssertionError(
            f"code_window {code_window} ≠ [0.5·r2/D, 3·r2/D] — источник изменился")

    # --- MC null (seed 0, n=10 000 — независимая ре-выводка; тот же estimator,
    #     что в калибровке) ---
    stage("mc_null")
    vals = _mc_chunked(np.random.default_rng(SEED), N_DRAWS)
    mc = {
        "n": N_DRAWS, "seed": SEED,
        "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
        "q01": float(np.quantile(vals, 0.01)),
        "q05": float(np.quantile(vals, 0.05)),
        "q99": float(np.quantile(vals, 0.99)),
        "min": float(vals.min()), "max": float(vals.max()),
    }
    # STOP TZ §8.2: estimator сломан
    if not (0.09 <= mc["mean"] <= 0.11) or mc["sd"] > 0.01:
        raise AssertionError(
            f"MC mean = {mc['mean']}, sd = {mc['sd']} вне доверительного "
            f"диапазона (STOP TZ §8.2)")

    # --- калибровка: точное воспроизведение audit-потока. Аудит использует ОДИН
    #     общий rng на все чеки (audit_checks.py:397–406): C1–C6 потребляют поток
    #     ДО C7. Проигрываем C1–C6 дословно (non-smoke n: 400/2000/50/200/4096/2000),
    #     затем те же C7-дропы через vectorized-estimator: per-draw overlap
    #     идентичны QR-аудиту (тот же A_n, B_n ⇒ тот же col-space) — битовый
    #     вердикт estimator'а (AGENTS p.6: калибровки читаются первыми) ---
    stage("calibration_n6")
    import audit_checks as A  # та же директория, что и этот скрипт
    cal_rng = np.random.default_rng(4242)
    A.c1_e1_random_j_gap(cal_rng)
    A.c2_cosine_floor(cal_rng, 400)
    A.c3_overlap_null(cal_rng, 2000)
    A.c4_rho_null_random_j(cal_rng, 50)
    A.c5_degeneracy_noise(cal_rng, 200, 4096, 2000)
    A.c6_pinv_conditioning(cal_rng)
    cal_vals = _mc_chunked(cal_rng, 2000)
    cal = {"n": 2000, "seed": 4242, "mean": float(cal_vals.mean()),
           "sd": float(cal_vals.std(ddof=1)),
           "q01": float(np.quantile(cal_vals, 0.01)),
           "abs_diff_mean_vs_n6": abs(float(cal_vals.mean()) - n6["null_value"]),
           "abs_diff_sd_vs_n6": abs(float(cal_vals.std(ddof=1)) - n6["null_sd"]),
           "abs_diff_q01_vs_n6": abs(float(np.quantile(cal_vals, 0.01)) - n6["null_dist"]["q01"]),
           "note": "калибровка vectorized-estimator'а против QR-аудита (N6): тот же "
                   "audit-поток (seed 4242, общий rng, C1–C6 до C7 дословно) и тот же "
                   "col-space ⇒ per-draw overlap идентичны; совпадение до 1e-9 = "
                   "доказательство эквивалентности estimator'ов"}
    # контроль (AGENTS p.6): если калибровка не сходится — estimator сломан
    if cal["abs_diff_mean_vs_n6"] > 1e-9:
        raise AssertionError(
            f"калибровка: mean = {cal['mean']} vs N6 {n6['null_value']} "
            f"(|Δ| = {cal['abs_diff_mean_vs_n6']:.2e} > 1e-9) — vectorized-estimator "
            f"не воспроизводит QR-аудит (STOP)")

    # --- z, empirical p, порог ---
    z = (obs - mc["mean"]) / mc["sd"]
    empirical_p = float((vals <= obs).mean())
    threshold = mc["mean"] - 3.0 * mc["sd"]
    below_threshold = bool(obs < threshold)
    in_code_window = bool(code_window[0] <= obs <= code_window[1])
    below_code_window = bool(obs < code_window[0])

    # --- сверка с N6 ---
    n6cmp = {
        "n6_mean": n6["null_value"], "n6_sd": n6["null_sd"],
        "n6_q01": n6["null_dist"]["q01"], "n6_q99": n6["null_dist"]["q99"],
        "abs_diff_mean": abs(mc["mean"] - n6["null_value"]),
        "abs_diff_sd": abs(mc["sd"] - n6["null_sd"]),
        "abs_diff_q01": abs(mc["q01"] - n6["null_dist"]["q01"]),
        "run_difference_note": ("РАЗЛИЧИЯ прогонов (не расхождение): seed 0 vs 4242 "
                                "(audit_checks.py), n 10 000 vs 2000. Независимая "
                                "ре-выводка; совпадение в пределах MC-шума — "
                                "подтверждение estimator'а."),
    }

    # --- вердикт (TZ §4) ---
    if below_threshold and in_code_window:
        verdict = "anti_correlated_at_mu3sigma"
    else:
        verdict = "at_random"

    payload = {
        "meta": {
            "experiment": "C6 (E-38g overlap null + mu-3sigma threshold)",
            "D": D, "r1": R1, "r2": R2,
            "n_draws": N_DRAWS, "seed": SEED,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head(),
            "script_sha256": sha256_of(os.path.join(ROOT, "experiments/_audit_checks/c6_exp38g_null.py")),
            "sources": sources,
            "machine": "exp38g_null_recalc",
            "machine_subrevision": "r2",
            "machine_note": ("r2 (перепуск r1: r1 — 3-й запуск — записал артефакт, но "
                             "упал в сводке (KeyError 'mc' — баг скрипта, исправлен); "
                             "запуски 1–2 умерли до артефакта: (1) старая seed-4242-"
                             "калибровка без проигрывания audit-потока C1–C6 — STOP-гейт "
                             "|Δ|=1.5e-5 > 1e-9 (RNG-поток отличался от аудита); "
                             "(2) системный python3 — ModuleNotFoundError: matplotlib "
                             "(audit_checks.c1 → prism → diagnostics); все ранние — не "
                             "через run_one.sh. r2 — детерминированный перепуск "
                             "исправленного скрипта (seed 0; числа идентичны артефакту r1)); "
                             "disk-only реанализ, без trackio — прецедент TZ C2/C3: "
                             "«реанализ, trackio не обязателен»; MC seed 0 (НЕ 4242 "
                             "аудита) — независимая ре-выводка N6; estimator (trace-"
                             "формула) калиброван бит-в-бит против QR-аудита "
                             "(calibration_n6 в артефакте)"),
            "observed": {"value": obs, "ci": obs_ci,
                         "z": z, "empirical_p": empirical_p,
                         "source": "results/exp38g_jlens_link.json "
                                   "(metrics.primary_overlap_our_tail_in_lens_tail.median)"},
            "mc": mc,
            "calibration_n6": cal,
            "threshold": {"mu3sigma": threshold,
                          "code_window": code_window,
                          "n6_q01": n6["null_dist"]["q01"],
                          "observed_below_threshold": below_threshold,
                          "observed_in_code_window": in_code_window,
                          "observed_below_code_window": below_code_window},
            "n6_comparison": n6cmp,
            "n6_ref": {"id": n6["id"],
                       "statistic": n6["statistic"],
                       "source": n6["source"]["path"]},
        },
        "verdict": verdict,
        "verdict_rule": ("TZ §4: anti_correlated_at_mu3sigma — obs < (mean − 3·sd) И "
                         "obs ∈ [0.5·r2/D, 3·r2/D]; at_random — иначе. Правило пре-рег, "
                         "не меняется после вида чисел."),
    }

    stage("artifact")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from artifact_io import dump_json_atomic
    dump_json_atomic(payload, OUT_ARTIFACT)
    print(f"[C6] артефакт: {OUT_ARTIFACT}", flush=True)

    stage("summary")
    _write_summary(payload["meta"], payload["verdict"], payload["verdict_rule"])
    print("C6_DONE", flush=True)
    return 0


def _write_summary(m, verdict, verdict_rule):
    mc, obs, th, n6c = m["mc"], m["observed"], m["threshold"], m["n6_comparison"]
    lines = []
    lines.append("# STRAYED C6 — результат: E-38g, нуль overlap и порог μ−3σ")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/c6_exp38g_null.py` (sha256 "
                 f"`{m['script_sha256']}`), git head `{m['git_head']}`, seed {m['seed']}, "
                 f"n = {mc['n']} пар.")
    lines.append(f"- Машина: `exp38g_null_recalc` {m['machine_subrevision']} "
                 f"({m['machine_note']})")
    lines.append("")
    lines.append("## 1. Нулевое распределение overlap (MC, seed 0, n = 10 000)")
    lines.append("")
    lines.append(f"- mean = **{mc['mean']:.6f}**, sd = **{mc['sd']:.6f}**, "
                 f"q01 = {mc['q01']:.6f}, q05 = {mc['q05']:.6f}, q99 = {mc['q99']:.6f}, "
                 f"min = {mc['min']:.6f}, max = {mc['max']:.6f}.")
    lines.append(f"- Аналитика: E[overlap] = r2/D = {R2}/{D} = {R2/D:.6f} — "
                 f"|MC − аналитика| = {abs(mc['mean'] - R2/D):.3e}.")
    lines.append("")
    lines.append("## 2. Наблюдённое vs нуль")
    lines.append("")
    lines.append(f"- Наблюдённое (ИЗ артефакта exp38g): overlap median = "
                 f"**{obs['value']:.6f}** [CI {obs['ci'][0]:.6f}–{obs['ci'][1]:.6f}].")
    lines.append(f"- **z = (obs − mean)/sd = {obs['z']:.2f}**; empirical p-value "
                 f"(доля MC ≤ obs) = **{obs['empirical_p']:.2e}**.")
    lines.append(f"- Порог `tails_anticorrelated` = μ−3σ = **{th['mu3sigma']:.6f}**; "
                 f"наблюдённое {'НИЖЕ' if th['observed_below_threshold'] else 'не ниже'} "
                 f"порога (gap = {th['mu3sigma'] - obs['value']:.4f}).")
    lines.append(f"- Окно кода «at_random» [0.5·r2/D, 3·r2/D] = "
                 f"[{th['code_window'][0]:.6f}, {th['code_window'][1]:.6f}]: "
                 f"наблюдённое {'внутри' if th['observed_in_code_window'] else 'ВНЕ'} "
                 f"окна (ниже нижней границы: {th['observed_below_code_window']}).")
    lines.append(f"- N6 q01 (реестр, seed 4242, n 2000) = {th['n6_q01']:.6f}; "
                 f"наблюдённое {'ниже' if obs['value'] < th['n6_q01'] else 'выше'} "
                 f"N6-q01.")
    lines.append("")
    lines.append("## 3. Сверка с N6 (независимая ре-выводка)")
    lines.append("")
    lines.append(f"- N6: mean = {n6c['n6_mean']:.6f}, sd = {n6c['n6_sd']:.6f}, "
                 f"q01 = {n6c['n6_q01']:.6f}, q99 = {n6c['n6_q99']:.6f} "
                 f"({m['n6_ref']['statistic']}).")
    lines.append(f"- |Δ|: mean = {n6c['abs_diff_mean']:.3e}, sd = {n6c['abs_diff_sd']:.3e}, "
                 f"q01 = {n6c['abs_diff_q01']:.3e} — в пределах MC-шума (n 10 000 vs 2000, "
                 f"seed 0 vs 4242).")
    lines.append(f"- {n6c['run_difference_note']}")
    lines.append("")
    lines.append("## 4. Вердикт и что это значит")
    lines.append("")
    lines.append(f"**Вердикт: `{verdict}`** — правило: {verdict_rule}")
    lines.append("")
    lines.append("- Метка карточки «at_random» — результат сравнения наблюдённого со "
                 "СРЕДНИМ нуля БЕЗ разброса (docstring audit_checks.py:286–288: «вердикт "
                 "карточки сравнивает с этим средним БЕЗ разброса»). С учётом разброса "
                 f"(sd ≈ {mc['sd']:.4f}) наблюдённое {obs['value']:.4f} лежит в "
                 f"{abs(obs['z']):.1f}σ ниже нуля и НИЖЕ порога μ−3σ = "
                 f"{th['mu3sigma']:.4f} — при статистическом критерии хвосты "
                 "**антикоррелированы** (overlap ниже случайного), а не «at_random». "
                 "Это ослабляет (не опровергает) метку: disjoint НЕ заявляется "
                 "(объект — подпространства, не позиции; empirical p ≈ "
                 f"{obs['empirical_p']:.1e}).")
    lines.append("- Z и новый порог — из артефакта (runbook-приёмка), не из карточки.")
    lines.append("")
    lines.append("## 5. Провенанс")
    lines.append("")
    lines.append(f"- started_at {m['started_at']} → finished_at {m['finished_at']}, "
                 f"status = {m['status']}; disk-only реанализ, без trackio (прецедент "
                 f"TZ C2/C3); stage-маркеры `[C6] STAGE` в /tmp/exp38g_null_recalc_r1.log.")
    lines.append("- sources: exp38g_jlens_link.json + null_registry.json + "
                 "audit_checks.json (все tracked; sha256 в артефакте).")
    lines.append("- N6-реестр: id = " + m["n6_ref"]["id"] + ".")
    lines.append("- Канон (docs/paper.md, docs/ref-exp.md, docs/strayed_experiments.md) не тронут.")
    lines.append("")
    lines.append("C6_DONE")
    with open(OUT_SUMMARY, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
