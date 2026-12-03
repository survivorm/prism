#!/usr/bin/env python3
"""STRAYED A6 — E-38c: negative-control синтетика и новый гейт.

TZ: docs/dynamic/TZ_STRAYED_A6.md. Machine: exp38c_gate_v2 r1.

Disk-only (кэш exp27b + синтетика + MC-нуль; без модели).

Что считается (TZ §2):
  1. Синтетика S1–S3 (прямые спектры, без J):
     S1 (separated): sigma^2_j = 0.9^j (j=1..16) — зазор >= eps на всех
        sweep-eps → оба гейта True (приёмка runbook);
     S2 (degenerate tail): sigma^2_j = 1 — gaps = 0 → оба False;
     S3 (locality): sigma^2 = [1000, 1, 0.5, 0.25, ...] — old-гейт False
        (масштаб sigma_1^2 подавляет нижние зазоры), local-гейт True
        (локальные зазоры есть) — дискриминатор old vs local.
  2. Реальные данные: per слой L ∈ {6,12,18,19,22,23} (J [32,128,128,1024]
     fp32, load_layer): ОБОИХ гейта per (t,doc):
     OLD (E-38c дословно): lam = top-16 sigma^2 (по убыв.), gaps =
       последовательные разности, gap_min = min(gaps),
       per_doc_ratio = gap_min/(EPS*sigma_1^2) (0/0 → 0.0), ratio_t =
       медиана по докам, min_ratio_t = min по t; well_separated =
       gap_min >= EPS*sigma_1^2.
     LOCAL (A6, новый): g_j = (s_j^2 - s_{j+1}^2)/(s_j^2 + s_{j+1}^2)
       (j=1..15; локальная нормировка на массу пары; 0/0 → 0.0),
       local_min = min_j g_j, per_doc_local_ratio = local_min/EPS,
       min_ratio_t_local = min_t(median_docs(...)); well_separated_local =
       local_min >= EPS.
     Вердикт (4 pre-registered исхода E-38c) — для old И local независимо.
  3. MC-нуль N4_local (зеркало протокола N4, audit_checks C5, ~2.5 мин):
     n_draws=200 (per_draw), n_dist=4096 (pool), n_sim=2000 (ресемплинг
     64×32 из pool, медиана по докам, min по t), J ~ N(0, I_{128×1024}),
     seed 42. Старый N4 — из null_registry.json (assert 1e-12), не
     пересчитывается.
Гейты (TZ §3, пре-рег):
  G1 REPRO_OLD: per слой |min_ratio_t_old − published| ≤ 1e-4 И
  fraction_well_separated_old == published (0.0, все eps, все слои).
  G2 SYNTHETIC: S1 → оба True (все eps); S2 → оба False; S3 → old False,
  local True (все eps).
  G3 NULL: N4 из реестра (assert 1e-12 vs 0.18577283430302605 /
  0.15122055209564986); N4_local посчитан, 0 < q01 < median < q99,
  все конечны.
  G4 VERDICTS_PUBLISHED: оба вердикта ∈ 4 пре-рег исходов; old == published
  (near_degeneracy) или расхождение объявлено.
  VERDICT = G1∧G2∧G3∧G4 → «gate_v2_recalculated»; иначе «GATE_FAIL: ...».

Stage-маркеры: [A6] STAGE <имя> t=<wall_s>. Trackio — обёртка
experiments/trackio_run.py (запуск только через ./run_one.sh, TZ §6).
Финальный маркер: A6_DONE.

--smoke: 1 слой (L6, 4 дока), stdout только (без записи; sanity: синтетика
S1–S3 + old-гейт — НЕ гейт; MC прогоняется с n_sim=50 для скорости).
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))
if os.path.join(ROOT, "experiments", "e31_40") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "experiments", "e31_40"))

from artifact_io import dump_json_atomic  # noqa: E402
import _e38_cache as EC  # noqa: E402

CKPT = "/data/prism_kernels/exp27b/results"
LAYERS = [6, 12, 18, 19, 22, 23]
K, D, R = 128, 1024, 16
EPS_MAIN = 0.01
EPS_SWEEP = (0.005, 0.01, 0.02)
SEED = 4242  # протокол C5 (audit_checks.py:58); зеркало N4
N_DRAWS, N_DIST, N_SIM = 200, 4096, 2000
PUB = os.path.join(ROOT, "results", "exp38c_degeneracy_preflight.json")
NULL_REG = os.path.join(ROOT, "results", "_audit_checks", "null_registry.json")
OUT = os.path.join(ROOT, "results", "exp38c_gate_v2.json")
SUMMARY = os.path.join(ROOT, "docs", "dynamic", "STRAYED_A6_RESULT.md")
SCRIPT_PATH = os.path.abspath(__file__)
E38C_SCRIPT = os.path.join(ROOT, "experiments", "e31_40",
                           "exp38c_degeneracy_preflight.py")

N4_ID = "N4_degeneracy_min_ratio_t"
N4_VAL = 0.18577283430302605
N4_Q01 = 0.15122055209564986
G1_TOL = 1e-4

MACHINE = "exp38c_gate_v2"
MACHINE_SUBREVISION = "r1"

t0 = time.time()


def stage(name):
    print(f"[A6] STAGE {name} t={time.time() - t0:.1f}", flush=True)


def _sha256_of(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _stop(msg):
    raise SystemExit(f"STOP: {msg}")


def gates_from_lam(lam):
    """Per-doc гейты на спектрах [N, R] (по убыванию, >= 0, fp64).
    Возвращает dict: per-doc (gap_min, old_ratio_main, old_ws[e],
    local_min, local_ratio_main, local_ws[e]) — ndarray [N].
    Формулы — TZ §1.4/E-38c: old: gap_min/(EPS*sigma_1^2), 0/0→0.0;
    local: g_j=(s_j^2-s_{j+1}^2)/(s_j^2+s_{j+1}^2), min_j g_j/EPS, 0/0→0.0."""
    lam = np.asarray(lam, dtype=np.float64)
    N = lam.shape[0]
    s1sq = lam[:, 0]
    gaps = lam[:, :-1] - lam[:, 1:]
    gap_min = gaps.min(axis=1)
    denom = EPS_MAIN * s1sq
    old_ratio = np.where(denom > 0, gap_min / np.where(denom > 0, denom, 1.0), 0.0)
    old_ws = {e: np.where(s1sq > 0, gap_min >= e * s1sq, False)
              for e in EPS_SWEEP}
    num = lam[:, :-1] - lam[:, 1:]
    den = lam[:, :-1] + lam[:, 1:]
    g = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    local_min = g.min(axis=1)
    local_ratio = np.full(N, 0.0)
    local_ratio[:] = local_min / EPS_MAIN
    local_ws = {e: local_min >= e for e in EPS_SWEEP}
    return {
        "gap_min": gap_min,
        "old_ratio": old_ratio,
        "old_ws": old_ws,
        "local_min": local_min,
        "local_ratio": local_ratio,
        "local_ws": local_ws,
        "s1sq": s1sq,
    }


def verdict_of(min_ratio_t, layers):
    """4 pre-registered исхода E-38c (informative = L18/L22; L23 — третий
    исход). min_ratio_t: dict слой→значение."""
    inf = {li: v for li, v in min_ratio_t.items() if li in ("18", "22")}
    all_na = all(v >= 1.0 for v in min_ratio_t.values())
    near = [li for li, v in inf.items() if v < 1.0]
    l23_app = min_ratio_t.get("23", float("inf")) < 1.0
    l1822_na = all(min_ratio_t[li] >= 1.0 for li in ("18", "22"))
    l23_arch = bool(l23_app and l1822_na)
    if all_na:
        return "non_abelian_not_applicable"
    if near:
        return "near_degeneracy"
    if l23_arch:
        return "l23_architectural"
    return "inconclusive"


def synthetic():
    """S1–S3: гейты на прямых спектрах (одна 'позиция' — N=1)."""
    res = {}
    # S1: sigma^2_j = 0.9^j (j=1..16)
    lam1 = 0.9 ** np.arange(1, 17, dtype=np.float64)
    # S2: равные
    lam2 = np.ones(16)
    # S3: [1000, 1, 0.5, 0.25, ...] — sigma^2 = [1000] + [0.5^(j-2), j=2..16]
    lam3 = np.concatenate([[1000.0], 0.5 ** np.arange(15)])
    for name, lam in (("S1", lam1), ("S2", lam2), ("S3", lam3)):
        gd = gates_from_lam(lam[None, :])
        res[name] = {
            "spectrum": [float(x) for x in lam],
            "old_min_ratio": float(gd["old_ratio"][0]),
            "local_min_ratio": float(gd["local_ratio"][0]),
            "old_ws": {str(e): bool(gd["old_ws"][e][0]) for e in EPS_SWEEP},
            "local_ws": {str(e): bool(gd["local_ws"][e][0]) for e in EPS_SWEEP},
        }
    return res


def _local_stat(J):
    """local-статистика одного дро: min_j g_j / EPS (g_j — TZ §1.4)."""
    lam = np.linalg.svd(J, compute_uv=False)[:R] ** 2
    lam = np.sort(lam)[::-1]
    num = lam[:-1] - lam[1:]
    den = lam[:-1] + lam[1:]
    g = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return g.min() / EPS_MAIN


def mc_null_local(n_draws, n_dist, n_sim, seed):
    """MC-нуль local-гейта — зеркало audit_checks C5 (протокол N4), обе
    части как в C5:
      per_draw  — n_draws независимых дро: local-статистика одного дро
                  (min_j g_j / EPS), mean/sd/min;
      matched   — pool = n_dist per-позиция дро (local-аналог per-doc ratio
                  C5); n_sim ресемплингов 64×32 из pool (медиана по докам,
                  min по t) — та же форма агрегации, что в отчёте E-38c."""
    rng = np.random.default_rng(seed)
    S, N = 64, 32
    per_draw = np.empty(n_draws)
    for i in range(n_draws):
        per_draw[i] = _local_stat(rng.standard_normal((K, D)))
    pool = np.empty(n_dist)
    for i in range(n_dist):
        pool[i] = _local_stat(rng.standard_normal((K, D)))
    sims = np.empty(n_sim)
    for s in range(n_sim):
        draw = rng.choice(pool, size=(S, N), replace=True)
        sims[s] = np.median(draw, axis=1).min()
    q = np.percentile(sims, [1, 5, 50, 95, 99])
    return {
        "per_draw": {
            "min_ratio_local": {
                "mean": float(per_draw.mean()), "sd": float(per_draw.std()),
                "min": float(per_draw.min()),
            },
        },
        "q01": float(q[0]), "q05": float(q[1]), "median": float(q[2]),
        "q95": float(q[3]), "q99": float(q[4]),
        "params": {"n_draws": n_draws, "n_dist": n_dist, "n_sim": n_sim,
                   "seed": seed, "K": K, "D": D, "R": R,
                   "eps": EPS_MAIN,
                   "protocol": ("mirror of audit_checks C5 / N4: per_draw "
                                "(n_draws draws) + resampling 64x32 from "
                                "per-position pool, median over docs, min "
                                "over t")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--subrevision", default="r1",
                    help="машинная ревизия (r1 = первый прогон; r2 = рерун "
                         "после NIT-3: per_draw-статистика (n_draws больше "
                         "не мёртвый параметр, настоящее зеркало C5); "
                         "matched-поля обязаны быть бит-идентичны r1 "
                         "(тот же сид/порядок дро — нет, перестановка "
                         "последовательности RNG: matched-значения "
                         "пересчитываются заново, детерминированы)")
    a = ap.parse_args()
    stage("start")

    # 1. N4 первым (p.6 AGENTS) + assert
    reg = json.load(open(NULL_REG, encoding="utf-8"))
    n4 = next((x for x in reg["nulls"] if x["id"] == N4_ID), None)
    if n4 is None:
        _stop(f"{N4_ID} не найден в null_registry.json")
    n4_val = float(n4["null_value"])
    n4_q01 = float(n4["null_dist"]["q01"])
    if abs(n4_val - N4_VAL) > 1e-12 or abs(n4_q01 - N4_Q01) > 1e-12:
        _stop(f"N4 изменился с момента TZ: val {n4_val} / q01 {n4_q01}")
    g3_null = True
    stage("null_n4")

    # 2. published E-38c (G1-цель)
    pub = json.load(open(PUB, encoding="utf-8"))
    layers = LAYERS if not a.smoke else [6]
    n_docs = 4 if a.smoke else None

    # 3. синтетика (G2 — полная, в любом режиме)
    syn = synthetic()
    g2 = (
        all(syn["S1"]["old_ws"][str(e)] and syn["S1"]["local_ws"][str(e)]
            for e in EPS_SWEEP)
        and all((not syn["S2"]["old_ws"][str(e)])
                and (not syn["S2"]["local_ws"][str(e)]) for e in EPS_SWEEP)
        and all((not syn["S3"]["old_ws"][str(e)])
                and syn["S3"]["local_ws"][str(e)] for e in EPS_SWEEP)
    )
    stage("synthetic")

    # 4. реальные данные: оба гейта per слой
    res = {}
    for L in layers:
        ck = EC.load_layer(L, want=("J",))
        J = ck["J"]  # [N, S, K, D] fp32
        Ndoc, S, Kk, Dd = J.shape
        del ck
        if min(Kk, Dd) < R:
            _stop(f"L{L}: min(K,D)={min(Kk, Dd)} < R={R}")
        if not torch.isfinite(J).all():
            _stop(f"L{L}: non-finite J in cache")
        if n_docs is not None:
            J = J[:n_docs]
            Ndoc = n_docs
        # SVD per t (batched по докам, fp32 — как E-38c; gaps/min — в fp32,
        # бит-реплика old-гейта для G1)
        gap_min_td = np.zeros((S, Ndoc))
        s1sq_td = np.zeros((S, Ndoc))
        lam32 = np.empty((S, Ndoc, R))
        for t in range(S):
            sv = torch.linalg.svdvals(J[:, t])  # [Ndoc, K] desc fp32
            lam_f = (sv[:, :R] ** 2)                              # fp32
            s_sorted, _ = torch.sort(lam_f, dim=-1, descending=True)  # fp32
            gaps_f = s_sorted[:, :-1] - s_sorted[:, 1:]           # fp32
            gap_min_vec = gaps_f.min(dim=-1).values               # fp32
            gap_min_td[t, :] = gap_min_vec.cpu().numpy()
            s1sq_td[t, :] = s_sorted[:, 0].cpu().numpy()
            lam32[t] = s_sorted.cpu().numpy()
        # OLD гейт — дословно E-38c (fp64-деление fp32-значений, маска 0/0→0.0)
        denom = EPS_MAIN * s1sq_td
        per_doc_ratio = gap_min_td / np.where(denom > 0, denom, 1.0)
        per_doc_ratio = np.where(denom > 0, per_doc_ratio, 0.0)
        per_doc_ratio = np.where(np.isnan(per_doc_ratio), 0.0, per_doc_ratio)
        old_ws = {e: (s1sq_td > 0) & (gap_min_td >= e * s1sq_td)
                  for e in EPS_SWEEP}
        # LOCAL гейт (A6, новый): fp64 от fp32-значений (точное преобразование)
        lam64 = lam32.astype(np.float64)  # [S, Ndoc, R] по убыванию
        num = lam64[:, :, :-1] - lam64[:, :, 1:]
        den = lam64[:, :, :-1] + lam64[:, :, 1:]
        g = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        local_min = g.min(axis=2)  # [S, Ndoc]
        local_ratio = local_min / EPS_MAIN
        local_ws = {e: local_min >= e for e in EPS_SWEEP}
        # Агрегация E-38c: медиана по докам, min по t
        old_ratio_t = np.median(per_doc_ratio, axis=1)
        local_ratio_t = np.median(local_ratio, axis=1)
        mrt_old = float(old_ratio_t.min())
        mrt_local = float(local_ratio_t.min())
        fws_old = {str(e): float(np.nanmedian(old_ws[e].mean(axis=1)))
                   for e in EPS_SWEEP}
        fws_local = {str(e): float(np.nanmedian(local_ws[e].mean(axis=1)))
                     for e in EPS_SWEEP}
        res[str(L)] = {
            "n_docs": int(Ndoc),
            "min_ratio_t_old": mrt_old,
            "min_ratio_t_local": mrt_local,
            "fraction_well_separated_old": fws_old,
            "fraction_well_separated_local": fws_local,
        }
        stage(f"layer_L{L}")

    # 5. вердикты (old И local; informative = L18/L22 — только full-режим)
    if not a.smoke:
        mrt_old = {L: res[L]["min_ratio_t_old"] for L in map(str, layers)}
        mrt_local = {L: res[L]["min_ratio_t_local"]
                     for L in map(str, layers)}
    else:
        mrt_old = {"18": 0.5, "22": 0.5, "6": res["6"]["min_ratio_t_old"],
                   "23": 0.5}
        mrt_local = {"18": 0.5, "22": 0.5, "6": res["6"]["min_ratio_t_local"],
                     "23": 0.5}
    v_old = verdict_of(mrt_old, layers)
    v_local = verdict_of(mrt_local, layers)
    pub_verdict = pub["outcomes"]["aggregate"]
    verdicts = {
        "old": v_old,
        "published": pub_verdict,
        "new": v_local,
        "old_matches_published": v_old == pub_verdict,
        "changed": v_local != v_old,
        "note": ("оба вердикта опубликованы; old = E-38c published (не "
                 "отозван — A6 добавляет second control, не заменяет); "
                 "local — второй контроль (локальная нормировка)"),
    }
    g4 = (v_old in ("non_abelian_not_applicable", "near_degeneracy",
                    "l23_architectural", "inconclusive")
          and v_local in ("non_abelian_not_applicable", "near_degeneracy",
                          "l23_architectural", "inconclusive")
          and v_old == pub_verdict)
    stage("verdicts")

    # 6. MC-нуль N4_local
    if a.smoke:
        n_dist_s, n_sim_s = 512, 50
    else:
        n_dist_s, n_sim_s = N_DIST, N_SIM
    n4_local = mc_null_local(200, n_dist_s, n_sim_s, SEED)
    g3_null = (g3_null
               and all(math.isfinite(x) for x in n4_local.values()
                       if isinstance(x, float))
               and n4_local["q01"] < n4_local["median"] < n4_local["q99"])
    # сравнение observed vs nulls
    comp_old = {L: ("below_q01" if res[L]["min_ratio_t_old"] < n4_q01
                    else "at_or_above_q01") for L in map(str, layers)}
    comp_local = {L: ("below_q01" if res[L]["min_ratio_t_local"]
                      < n4_local["q01"] else "at_or_above_q01")
                  for L in map(str, layers)}
    stage("null_mc")

    # 7. G1 (full-режим: published vs reprod)
    g1 = None
    published_comparison = {}
    if not a.smoke:
        g1 = True
        for L in layers:
            Ls = str(L)
            p_mrt = float(pub["metrics"][Ls]["min_ratio_t"])
            r_mrt = float(res[Ls]["min_ratio_t_old"])
            d = abs(r_mrt - p_mrt)
            fws_ok = all(
                res[Ls]["fraction_well_separated_old"][str(e)] == 0.0
                for e in EPS_SWEEP)
            published_comparison[Ls] = {
                "min_ratio_t_published": p_mrt,
                "min_ratio_t_recalc": r_mrt,
                "diff": d,
                "fraction_well_separated_published":
                    pub["metrics"][Ls]["fraction_well_separated"],
                "fws_match": fws_ok,
            }
            if d > G1_TOL or not fws_ok:
                g1 = False
                _stop(
                    f"G1 REPRO FAIL L{L}: diff {d:.3e} (tol {G1_TOL}) / "
                    f"fws_match {fws_ok} — реплика old-гейта неверна, "
                    f"разобрать")

    if a.smoke:
        verdict = "SMOKE_OK"
    elif g1 and g2 and g3_null and g4:
        verdict = "gate_v2_recalculated"
    else:
        verdict = f"GATE_FAIL: G1={g1} G2={g2} G3={g3_null} G4={g4}"

    if a.smoke:
        print(json.dumps({
            "smoke": True,
            "synthetic": syn,
            "L6": res["6"],
            "n4_local_smoke": n4_local,
            "g2_synthetic": g2,
        }, ensure_ascii=False, indent=1))
        if not g2:
            _stop("smoke: синтетика S1–S3 не прошла")
        stage("smoke_done")
        print("A6_DONE", flush=True)
        return

    artifact = {
        "params": {
            "layers": layers, "K": K, "D": D, "R": R,
            "eps_main": EPS_MAIN, "eps_sweep": list(EPS_SWEEP),
            "seed": SEED,
            "new_gate": ("g_j=(s_j^2-s_{j+1}^2)/(s_j^2+s_{j+1}^2), "
                         "local_min=min_j g_j, ratio=local_min/eps, "
                         "0/0->0.0 (max degeneracy), ratio_t=median_docs, "
                         "min_t"),
            "old_gate": ("gap_min/min_j(s_j^2-s_{j+1}^2), "
                         "ratio=gap_min/(eps*sigma_1^2), 0/0->0.0, "
                         "ratio_t=median_docs, min_t (E-38c дословно)"),
        },
        "synthetic": syn,
        "layers": res,
        "nulls": {
            "N4_published": {
                "null_value": n4_val,
                "q01": n4_q01,
                "q05": float(n4["null_dist"]["q05"]),
                "q95": float(n4["null_dist"]["q95"]),
                "q99": float(n4["null_dist"]["q99"]),
                "source": "null_registry.json (assert 1e-12 ok)",
            },
            "N4_local_MC": n4_local,
            "comparison": {
                "old_observed_vs_N4": comp_old,
                "local_observed_vs_N4_local": comp_local,
                "note": ("published факт: наблюдаемые 0.071-0.089 ниже "
                         "q01 нуля 0.151 (поле вырожденнее случайной "
                         "матрицы); local — см. per-слой значения"),
            },
        },
        "verdicts": verdicts,
        "published_comparison": published_comparison,
        "meta": {
            "machine": MACHINE,
            "machine_subrevision": a.subrevision,
            "machine_note": ((
                "r1 = первый прогон; "
                if a.subrevision == "r1" else
                "r2 = рерун после NIT-3 (per_draw-статистика: n_draws "
                "больше не мёртвый параметр — настоящее зеркало C5; "
                "matched-поля пересчитаны, детерминированы при seed 4242); ")
            + "disk-only: реплика "
               "old-гейта E-38c (G1 1e-4 vs published) + "
               "новый local-гейт + MC-нуль N4_local (зеркало "
               "протокола N4); оба вердикта опубликованы"),
            "started_at": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": _sha256_of(SCRIPT_PATH),
            "git_commit": _git_commit(),
            "sources": {
                f"jcache_L{L}": {
                    "path": os.path.join(CKPT, f"exp27b_jcache_L{L}.pt"),
                    "sha256": _sha256_of(os.path.join(CKPT, f"exp27b_jcache_L{L}.pt")),
                } for L in layers
            } | {
                "exp38c_artifact": {"path": os.path.relpath(PUB, ROOT),
                                    "sha256": _sha256_of(PUB)},
                "null_registry": {"path": os.path.relpath(NULL_REG, ROOT),
                                  "sha256": _sha256_of(NULL_REG)},
                "exp38c_script": {"path": "experiments/e31_40/exp38c_degeneracy_preflight.py",
                                  "sha256": _sha256_of(E38C_SCRIPT)},
                "e38_cache_loader": {"path": "experiments/e31_40/_e38_cache.py",
                                     "sha256": _sha256_of(os.path.join(ROOT, "experiments/e31_40/_e38_cache.py"))},
                "audit_checks": {"path": "results/_audit_checks/audit_checks.json",
                                 "sha256": _sha256_of(os.path.join(ROOT, "results/_audit_checks/audit_checks.json"))},
            },
        },
        "verdict": {
            "G1_repro_old": g1,
            "G1_tol": G1_TOL,
            "G2_synthetic": g2,
            "G3_null": g3_null,
            "G4_verdicts_published": g4,
            "verdict": verdict,
        },
    }
    dump_json_atomic(artifact, OUT)
    stage("artifact")

    _write_summary(artifact, g1, g2, g3_null, g4, verdict)
    stage("finish")
    print(f"[A6] SAVED {OUT}", flush=True)
    print("A6_DONE", flush=True)


def _write_summary(art, g1, g2, g3, g4, verdict):
    lines = []
    lines.append("# STRAYED A6 — результат (E-38c: negative-control "
                 "синтетика + новый гейт)")
    lines.append("")
    lines.append(f"Machine: **{art['meta']['machine']} "
                 f"{art['meta']['machine_subrevision']}** — disk-only: "
                 f"реплика old-гейта + новый local-гейт + MC-нуль. "
                 f"Артефакт: `results/exp38c_gate_v2.json`.")
    lines.append("")
    lines.append("## Синтетика (G2)")
    lines.append("| S | old min_ratio | local min_ratio | old ws (0.01) | "
                 "local ws (0.01) |")
    lines.append("|---|---|---|---|---|")
    for s in ("S1", "S2", "S3"):
        d = art["synthetic"][s]
        lines.append(f"| {s} | {d['old_min_ratio']:.5f} | "
                     f"{d['local_min_ratio']:.5f} | "
                     f"{d['old_ws']['0.01']} | {d['local_ws']['0.01']} |")
    lines.append("")
    lines.append("## Per слой: оба гейта")
    lines.append("| слой | min_ratio_old | min_ratio_local | fws_old(0.01) "
                 "| fws_local(0.01) |")
    lines.append("|---|---|---|---|---|")
    for L in art["layers"]:
        d = art["layers"][L]
        lines.append(f"| L{L} | {d['min_ratio_t_old']:.5f} | "
                     f"{d['min_ratio_t_local']:.5f} | "
                     f"{d['fraction_well_separated_old']['0.01']:.3f} | "
                     f"{d['fraction_well_separated_local']['0.01']:.3f} |")
    lines.append("")
    lines.append("## Вердикты")
    v = art["verdicts"]
    lines.append(f"- old (reprod) = **{v['old']}** (published = "
                 f"{v['published']}; совпадает: {v['old_matches_published']})")
    lines.append(f"- new (local) = **{v['new']}** (изменён: {v['changed']})")
    lines.append(f"- {v['note']}")
    lines.append("")
    lines.append("## Nulls")
    n4p = art["nulls"]["N4_published"]
    n4l = art["nulls"]["N4_local_MC"]
    lines.append(f"- N4 (published, реестр): median = {n4p['null_value']}, "
                 f"q01 = {n4p['q01']}")
    pd = n4l["per_draw"]["min_ratio_local"]
    lines.append(f"- N4_local (MC, seed {n4l['params']['seed']}): median = "
                 f"{n4l['median']}, q01 = {n4l['q01']} (per_draw: mean = "
                 f"{pd['mean']}, sd = {pd['sd']}, min = {pd['min']} — "
                 f"зеркало per_draw C5)")
    lines.append("- observed old vs N4: "
                 + ", ".join(f"L{L}: {s}" for L, s in
                             art["nulls"]["comparison"]["old_observed_vs_N4"].items()))
    lines.append("- observed local vs N4_local: "
                 + ", ".join(f"L{L}: {s}" for L, s in
                             art["nulls"]["comparison"]["local_observed_vs_N4_local"].items()))
    lines.append("")
    lines.append("## G1: воспроизведение published (old-гейт)")
    for L, c in art["published_comparison"].items():
        lines.append(f"- L{L}: {c['min_ratio_t_published']:.6f} → "
                     f"{c['min_ratio_t_recalc']:.6f} (diff "
                     f"{c['diff']:.2e}); fws_match={c['fws_match']}")
    lines.append("")
    lines.append("## Гейты (пре-рег TZ §3)")
    lines.append(f"- G1 REPRO_OLD (tol {G1_TOL}, 6 слоёв): **{g1}**")
    lines.append(f"- G2 SYNTHETIC (S1 оба True / S2 оба False / S3 old "
                 f"False+local True): **{g2}**")
    lines.append(f"- G3 NULL (N4 assert 1e-12 + N4_local посчитан): **{g3}**")
    lines.append(f"- G4 VERDICTS_PUBLISHED (оба ∈ 4 исходов, old = "
                 f"published): **{g4}**")
    lines.append(f"- **VERDICT: {verdict}**")
    lines.append("")
    lines.append("## Приёмка (runbook)")
    lines.append(f"- Контроль на синтетике: **{'прошёл' if g2 else 'НЕ прошёл'}** "
                 f"(G2).")
    lines.append(f"- На реальных данных: вердикт old = published "
                 f"(**{'воспроизведён' if v['old_matches_published'] else 'расхождение объявлено'}**); "
                 f"new = {v['new']} (расхождение с old: {v['changed']}).")
    lines.append(f"- Nul: N4 ({n4p['null_value']}) + N4_local ({n4l['median']}); "
                 f"id = {N4_ID}.")
    lines.append("")
    lines.append("## Что НЕ доказано")
    lines.append("- local-гейт — новый инструмент: его вердикт не "
                 "заменяет old (оба опубликованы); интерпретация "
                 "«локальная плотность» (σ_j²+σ_{j+1}²) — конвенция A6, "
                 "не физика.")
    lines.append("- MC-нуль N4_local — зеркало протокола N4 (ресемплинг "
                 "64×32 из pool; iid-аппроксимация, как у N4; seed 4242 = "
                 "сид C5). N4_local НЕ регистрируется в null_registry.json "
                 "в A6 (у N4 уже applies_to: [E-38c, A6]; follow-up — "
                 "отдельный шаг).")
    lines.append("")
    lines.append("A6_DONE")
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
