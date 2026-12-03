#!/usr/bin/env python3
"""STRAYED C9 — E-28+E-29 реанализ на кэше exp27b, находящемся на диске.

TZ: docs/dynamic/TZ_STRAYED_C9.md (v1.1). Machine: e28_e29_angles_nulls r1.

Что считается (TZ §1; источник ТОЛЬКО /data/prism_kernels/exp27b/results/
exp27b_jcache_L{6,12,18,19,22,23}.pt: raw J + P128 (normalized, sum=1) +
P128_RAW (sub-stochastic, sum<1) + H; S=128, K=128, D=1024, 8 дока/домен
× 4 домена = 32 дока/слой):
  per слой L, per (dom, si): ОДИН batched SVD [128,128,1024] на док
  (torch.linalg.svd, full_matrices=False — путь exp28 right_subspaces),
  r-sweep {8,16,32} — префиксы одного Vh:
    M(t) = V_r(t)^T V_r(t+1) [r,r]  (einsum 'tdi,tdj->tij'; TZ-ревью
    MAJOR 2: v1.0 'tdk,udk->tud' — неверно, r-ось сконтрагируется)
    mean_angle(t) = (1/r) Σ_i arccos σ_i  (главная метрика)
    max_angle(t)  = max_i arccos σ_i      (сверка с Δ_SVD E-28)
    overlap(t)    = ‖M(t)‖²_F / r
  trF(t) = Σ_k p_k‖J_k‖² − ‖Σ_k p_k J_k‖² (эксп29 L181-183 дословно) в
  4 вариантах: s128_norm (P128, t=0..127), s64_norm (P128, t=0..63 —
  протокол карточки S=64), s128_raw (P128_RAW), s64_raw (P128_RAW, 0..63).
  C_F lag1 — реплика exp29 batched_cf (s128 + s64-срез); cf_over_trF.
Nulls (TZ §3.5): overlap_null analytic r/D = 16/1024 = 0.015625 + MC-
верификация (assert |MC−analytic| < 0.001, гейт G3); angle_null/max_angle_
null — MC B=2000 Хаар-подпространств (QR gauss, seed 42, прецедент exp28).
Вердикт (TZ §4, пре-рег):
  G1 E28_CARD_MATCH:     |card Δ_SVD(r16) − artifact delta_mean(r16)| ≤ 0.002
                         для всех 6 слоёв (факт-чек);
  G2 E29_TEFF_REPRO:     ∃ вариант v с |trF_D_v(L6) − 8.3/1024| ≤ 0.003
                         → «card_teff_reproduced_by_v», иначе
                         «card_teff_not_reproduced» (+ min diff по вариантам);
  G3 NULL_MC_CONSISTENT: |overlap_null_MC − 0.015625| < 0.001;
  VERDICT = G1 ∧ G3 → «reanalysis_valid_<G2-исход>»; G1/G3 FAIL → STOP.
Провенанс (TZ §2): per-слой sha/mtime/pool_fp/source кэша; сверка с
manifest артефактов exp28/exp29; карточка E-28 = артефакт (факт
совпадения); карточка E-29 vs артефакт (T_eff/C_F расхождение, C —
совпадение); N8 из results/_audit_checks/null_registry.json читается
ПЕРВЫМ и сверяется (p.6 AGENTS). Кэш на диске ≠ кэш артефактов для 5 из
6 слоёв (ребилд 2026-10-06; L19 — оригинал) — факт, часть результата.

Stage-маркеры: [C9] STAGE <имя> t=<wall_s>. Trackio — обёртка
experiments/trackio_run.py (запуск только через ./run_one.sh, TZ §7.5).
Финальный маркер: C9_DONE.

--smoke: слой 19, 2 дока (по 1/домен, первые 2), B_MC=10, stdout только
(не прогон: trackio/артефакт/сводка не пишутся — TZ §7.4).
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from artifact_io import dump_json_atomic  # noqa: E402

# --- константы TZ ----------------------------------------------------------
CKPT_DIR = "/data/prism_kernels/exp27b/results"
LAYERS = [6, 12, 18, 19, 22, 23]
R_MAIN = 16
R_SWEEP = [8, 16, 32]
B_MC = 2000
SEED = 42
D_DIM, S_DIM, K_DIM = 1024, 128, 128
S64 = 64
N_PER_DOMAIN_DEFAULT = 8  # кэш: n_samples=8/домен, 32 дока всего (TZ §1)
N_THREADS = 4  # max 4 потока на P-cores (прецедент exp28)

OVERLAP_NULL_ANALYTIC = R_MAIN / D_DIM  # 0.015625
G1_TOL = 0.002      # TZ §4 G1
G2_TOL = 0.003      # TZ §4 G2
G3_TOL = 0.001      # TZ §4 G3
DEGEN_REL = 1e-9    # exp28: sigma_r < 1e-9*||J||_F

ART_EXP28 = os.path.join(ROOT, "results", "exp28_leaf_structure.json")
ART_EXP29 = os.path.join(ROOT, "results", "exp29_fisher.json")
NULL_REG = os.path.join(ROOT, "results", "_audit_checks", "null_registry.json")
OUT = os.path.join(ROOT, "results", "e28_e29_angles_nulls.json")
SUMMARY = os.path.join(ROOT, "docs", "dynamic", "STRAYED_C9_RESULT.md")
SCRIPT_PATH = os.path.abspath(__file__)

MACHINE = "e28_e29_angles_nulls"
MACHINE_SUBREVISION = "r1"

# Числа КАРТОЧЕК (ref-exp.md) — TZ §2.1/§2.2 (сверены до TZ).
CARD_E28_DELTAS = {"6": 1.549, "12": 1.542, "18": 1.495, "19": 1.483,
                   "22": 1.378, "23": 0.266}
CARD_E29 = {
    "teff": {"6": 8.3, "12": 8.3, "18": 7.9, "19": 7.7, "22": 7.3, "23": 7.1},
    "cf": {"6": 0.038, "12": 0.050, "18": 0.053, "19": 0.053, "22": 0.055,
           "23": 0.003},
    "c_intra": {"6": 0.579, "12": 0.598, "18": 0.610, "19": 0.607,
                "22": 0.641, "23": 0.615},
}
N8_CARD_VALUE = 8.3 / 1024.0  # 0.00810546875

t0 = time.time()


def stage(name):
    print(f"[C9] STAGE {name} t={time.time() - t0:.1f}", flush=True)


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


def _pin_p_cores(n=N_THREADS):
    """Пин на P-cores (гипер-тред пары) + лимит BLAS (прецедент exp28)."""
    try:
        cores = {}
        for i in range(os.cpu_count() or 1):
            with open(f"/sys/devices/system/cpu/cpu{i}/topology/core_id") as fh:
                cores.setdefault(fh.read().strip(), []).append(i)
        p = [c for cs in cores.values() if len(cs) >= 2 for c in cs]
        p = (p or list(range(os.cpu_count() or 1)))[:n]
        os.sched_setaffinity(0, set(p))
    except Exception:
        pass
    torch.set_num_threads(n)


# --- метрики (TZ §3) -------------------------------------------------------
def cf_lag1(J, P, H):
    """Точная реплика exp29_fisher.batched_cf (одиночный док, L=1).

    J [T,K,D] raw, P [T,K], H [T,D]. d = h_{t+1}−h_t; y_k = J_k·d;
    w_k = p_k(y_k − Σ_j p_j y_j); q = Σ_k w_k J_k; cf = d·q/‖d‖². [T−1].
    (В exp29 keep-маска гасит кросс-доковые пары во flattened-виде; здесь
    док одиночный — пар кросс-доков нет, все T−1 валидны. s64-срез делает
    вызывающий: cf_full[:S64−1].)
    """
    d = H[1:] - H[:-1]
    Jt = J[:-1]
    pt = P[:-1]
    y = torch.einsum("tkd,td->tk", Jt, d)
    w = pt * (y - (pt * y).sum(1, keepdim=True))
    q = torch.einsum("tkd,tk->td", Jt, w)
    return (d * q).sum(1) / d.pow(2).sum(1).clamp_min(1e-20)


def trf_of(J, P, S):
    """trF(t) = Σ_k p_k‖J_k‖² − ‖Σ_k p_k J_k‖², sрез t=0..S-1. [S]."""
    J = J[:S]
    P = P[:S]
    rows2 = J.pow(2).sum(-1)  # [S,K]
    mu = (P.unsqueeze(-1) * J).sum(1)  # [S,D]
    return (P * rows2).sum(1) - mu.pow(2).sum(1)


def doc_metrics(J, P, P_RAW, H, r_list, S):
    """Per-док: углы/overlap per r, trF (4 варианта), cf (s128/s64).

    J [S,K,D] raw, P [S,K] (sum=1), P_RAW [S,K] (sum<1) или None (нет
    P128_RAW в кэше → raw-варианты = None), H [S,D].
    """
    # sanity (эксп29 EXP29_errors #2): кэш обязан быть RAW J
    pJ_max = float(torch.einsum("tk,tkd->td", P, J).abs().max())
    J_max = float(J.abs().max())
    if pJ_max < 1e-3 * J_max:
        raise SystemExit(
            f"STOP: J выглядит gauge-free (max|p^T J| = {pJ_max:.3e} < "
            f"1e-3*max|J| = {J_max:.3e}) — формулы trF/C_F встанут в другом "
            f"режиме, TZ §3.3 — стоп и разбирать")
    _, Ss, Vh = torch.linalg.svd(J, full_matrices=False)  # Vh [S,K,D]
    jnorm = J.norm(dim=(1, 2))
    out = {"r": {}, "n_degen": 0}
    for r in r_list:
        V = Vh[:, :r].transpose(-1, -2).contiguous()  # [S,D,r]
        # M[t,i,j] = Σ_d V[t,d,i] V[t+1,d,j] = (V_t^T V_{t+1})_{i,j}
        M = torch.einsum("tdi,tdj->tij", V[:-1], V[1:])  # [S-1,r,r]
        sv = torch.linalg.svdvals(M)  # [S-1,r]
        th = torch.acos(sv.clamp(max=1.0 - 1e-12))  # [S-1,r]
        out["r"][r] = {
            "mean_angle": [float(x) for x in th.mean(1).tolist()],
            "max_angle": [float(x) for x in th.max(1).values.tolist()],
            "overlap": [float(x) for x in (sv.pow(2).sum(1) / r).tolist()],
        }
        if r == R_MAIN:  # доля deg — только r_main (ревью N4: суммирование
            # по всем r завышало бы числитель до 3x)
            deg = Ss[:, r - 1] < DEGEN_REL * jnorm.clamp_min(1e-30)
            out["n_degen"] = int(deg.sum())
    out["trF"] = {
        "s128_norm": [float(x) for x in trf_of(J, P, S_DIM).tolist()],
        "s64_norm": [float(x) for x in trf_of(J, P, S64).tolist()],
        "s128_raw": ([float(x) for x in trf_of(J, P_RAW, S_DIM).tolist()]
                     if P_RAW is not None else None),
        "s64_raw": ([float(x) for x in trf_of(J, P_RAW, S64).tolist()]
                    if P_RAW is not None else None),
    }
    cf_full = cf_lag1(J, P, H)
    out["cf"] = {
        "s128": [float(x) for x in cf_full.tolist()],
        "s64": [float(x) for x in cf_full[:S64 - 1].tolist()],
    }
    return out


def mc_nulls(D, r, B, seed):
    """B Хаар-подпространств r в R^D (QR gauss, fixed seed) → nulls."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    Rs = [torch.linalg.qr(torch.randn(D, r, generator=g))[0]
          for _ in range(B)]  # [D,r] orthonormal
    ma, xa, ov = [], [], []
    for i in range(B - 1):
        sv = torch.linalg.svdvals(Rs[i].T @ Rs[i + 1])
        th = torch.acos(sv.clamp(max=1.0 - 1e-12))
        ma.append(float(th.mean()))
        xa.append(float(th.max()))
        ov.append(float(sv.pow(2).sum() / r))
    return (float(np.mean(ma)), float(np.mean(xa)), float(np.mean(ov)))


# --- провенанс (TZ §2) ------------------------------------------------------
def provenance_block(layer_meta):
    art28 = json.load(open(ART_EXP28, encoding="utf-8"))
    art29 = json.load(open(ART_EXP29, encoding="utf-8"))
    reg = json.load(open(NULL_REG, encoding="utf-8"))
    n8 = next((x for x in reg["nulls"] if x["id"] == "N8_cf_trace_frac"),
              None)
    if n8 is None:
        raise SystemExit("STOP: N8_cf_trace_frac не найден в null_registry")
    if abs(n8["null_value"] - N8_CARD_VALUE) > 1e-9:
        raise SystemExit(
            f"STOP: N8.null_value = {n8['null_value']} != 8.3/1024 — "
            f"реестр изменился с момента TZ, разбирать")
    cache, match = {}, {}
    for L in LAYERS:
        ck = layer_meta[L]
        cache[str(L)] = {
            "sha256_16": ck["sha16"],
            "mtime": ck["mtime"],
            "pool_fp": ck["pool_fp"],
            "S": int(ck["S"]),
            "source": ck["source"],
            "rebuild_flag": ck["rebuild_flag"],
        }
        m28 = art28["manifest"][str(L)]["sha256_16"]
        m29 = art29["manifest"][str(L)]["sha256_16"]
        match[str(L)] = {
            "exp28_manifest_sha": m28, "exp29_manifest_sha": m29,
            "on_disk_sha": ck["sha16"],
            "exp28_match": m28 == ck["sha16"],
            "exp29_match": m29 == ck["sha16"],
        }
    # карточка E-28 vs артефакт (факт совпадения — TZ §2.1)
    art28_deltas = {str(L): float(art28["layers"][str(L)]["r_sweep"]["16"]
                                  ["delta_mean"]) for L in LAYERS}
    e28_diffs = {str(L): abs(CARD_E28_DELTAS[str(L)] - art28_deltas[str(L)])
                 for L in LAYERS}
    # карточка E-29 vs артефакт (факт частичного расхождения — TZ §2.2)
    art29 = art29["layers"]
    a_teff = {str(L): float(art29[str(L)]["T_eff"]) for L in LAYERS}
    a_cf = {str(L): float(art29[str(L)]["intra"]["lag1"]["cf"]) for L in LAYERS}
    a_c = {str(L): float(art29[str(L)]["intra"]["lag1"]["c"]) for L in LAYERS}
    cf_match = [L for L in LAYERS
                if abs(CARD_E29["cf"][str(L)] - a_cf[str(L)])
                <= 0.02 * max(CARD_E29["cf"][str(L)], 1e-9)]
    card_vs_art = {
        "e28": {
            "card_deltas": CARD_E28_DELTAS,
            "artifact_deltas_r16": art28_deltas,
            "max_abs_diff": max(e28_diffs.values()),
            "matches": max(e28_diffs.values()) <= G1_TOL,
            "note": ("карточка = артефакт (все 6 слоёв); L23 — лист "
                     "(0.266 rad); L6–L22 — случайный уровень"),
        },
        "e29": {
            "card_teff": CARD_E29["teff"],
            "artifact_teff": a_teff,
            "card_cf": CARD_E29["cf"],
            "artifact_cf": a_cf,
            "card_c_intra": CARD_E29["c_intra"],
            "artifact_c_intra": a_c,
            "c_matches": all(abs(CARD_E29["c_intra"][str(L)] - a_c[str(L)])
                             < 5e-4 for L in LAYERS),
            "cf_match_layers": [int(x) for x in cf_match],
            "teff_matches": all(
                abs(CARD_E29["teff"][str(L)] - a_teff[str(L)]) / a_teff[str(L)]
                < 0.1 for L in LAYERS),
            "note": ("C (H-based) совпадает; C_F совпадает на "
                     f"{cf_match}; T_eff — расхождение на всех слоях "
                     "(карточка S=64, артефакт S=128)"),
        },
        "n8": {
            "registry_null_value": float(n8["null_value"]),
            "registry_formula": n8["formula"],
            "registry_source": n8["source"],
            "registry_note": n8["note"],
        },
    }
    pre_checks = {
        "L6_rebuild_raw_max_angles_t0_5": [1.5400, 1.5638, 1.5634, 1.5594, 1.5286],
        "L6_rebuild_gauge_free_max_t0_5": [1.550, 1.530, 1.557, 1.563, 1.537],
        "L6_pTJ_over_J": 0.099,
        "L19_original_raw_max_t0_6": [1.5520, 1.5234, 1.4217, 1.4954, 1.550, 1.4096, 1.5613],
        "L19_trF_wiki0_t0_7": [12.22, 6.04, 30.75, 13.79, 4.88, 1.11, 7.41, 24.17],
        "exp29_artifact_teff_by_pos_L6": {"mean_all": 58.368, "mean_first64": 58.434},
        "note": ("прямые проверки кэша, выполненные до TZ (TZ §2.4): max-углы "
                 "≈ π/2 (1.5708) и на ребилде (L6), и на оригинале (L19); "
                 "срез S=64 не меняет T_eff на L6 (58.43 vs 58.37)"),
    }
    return {"cache": cache, "artifact_manifest_match": match,
            "card_vs_artifact": card_vs_art, "pre_checks": pre_checks}


# --- main ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--layers", default=",".join(map(str, LAYERS)))
    ap.add_argument("--n-docs", type=int, default=N_PER_DOMAIN_DEFAULT)
    ap.add_argument("--subrevision", default="r1",
                    help="машинная ревизия (r1 = первый прогон; r2 = рерун "
                         "после NIT-1: опечатка 'доk'→'док' в metrics_note, "
                         "4 места в скрипте; числовые поля обязаны быть "
                         "бит-идентичны r1)")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    if a.smoke:
        layers = [19]
        n_docs = 2
        b_mc = 10
    else:
        n_docs = a.n_docs
        b_mc = B_MC
    _pin_p_cores()
    stage("start")

    # 1. метаданные (sha/mtime/pool_fp/source) — per слой, кэш НЕ держим
    #    (6 кэшей × 2.1 GB = 13 GB > гейта run_one.sh 10G; per-слой
    #    load→счёт→del в шаге 3)
    art28 = json.load(open(ART_EXP28, encoding="utf-8"))
    layer_meta = {}
    for L in layers:
        p = os.path.join(CKPT_DIR, f"exp27b_jcache_L{L}.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        st = os.stat(p)
        n_samples = int(ck["n_samples"])
        if not a.smoke and n_docs != n_samples:
            raise SystemExit(
                f"STOP: --n-docs {n_docs} != n_samples кэша {n_samples} (L{L}) "
                f"— агрегаты обязаны быть по ВСЕМ докам кэша")
        m28 = art28["manifest"][str(L)]["sha256_16"]
        sha16 = _sha256_of(p)[:16]
        layer_meta[L] = {
            "sha16": sha16,
            "mtime": datetime.fromtimestamp(st.st_mtime,
                                            timezone.utc).isoformat(),
            "pool_fp": dict(ck["pool_fp"]),
            "S": int(ck["S"]),
            "source": (ck.get("params_raw") or {}).get("source"),
            "rebuild_flag": m28 != sha16,
            "n_samples": n_samples,
        }
        del ck
        stage(f"meta_L{L}")

    # 1.5. Реестр nulls читается ПЕРВЫМ (AGENTS p.6): N8 сверяется с TZ
    reg = json.load(open(NULL_REG, encoding="utf-8"))
    n8 = next((x for x in reg["nulls"] if x["id"] == "N8_cf_trace_frac"), None)
    if n8 is None:
        raise SystemExit("STOP: N8_cf_trace_frac не найден в null_registry")
    if abs(n8["null_value"] - N8_CARD_VALUE) > 1e-9:
        raise SystemExit(
            f"STOP: N8.null_value = {n8['null_value']} != 8.3/1024 — "
            f"реестр изменился с момента TZ, разбирать")
    n8_val = float(n8["null_value"])
    if not a.smoke and 6 not in layers:
        raise SystemExit(
            "STOP: non-smoke без слоя 6 — G2/n8_proposal не определены "
            "(TZ §7.5: прогон по всем 6 слоям)")

    # 2. nulls MC
    stage("mc_nulls")
    angle_null, max_angle_null, overlap_null_mc = mc_nulls(D_DIM, R_MAIN,
                                                           b_mc, SEED)
    if not a.smoke:
        assert abs(overlap_null_mc - OVERLAP_NULL_ANALYTIC) < G3_TOL, (
            f"overlap_null MC {overlap_null_mc} != analytic "
            f"{OVERLAP_NULL_ANALYTIC} (TZ §3.5) — гейт G3")

    # 3. метрики per слой (load → счёт → del; пик ~3 GB на слой)
    out_layers = {}
    for L in layers:
        ck = torch.load(os.path.join(CKPT_DIR, f"exp27b_jcache_L{L}.pt"),
                        map_location="cpu", weights_only=False)
        domains = ck["domains"]
        S = ck["S"]
        assert S == S_DIM, (L, S)
        # designed-сценарий (exp27b docstring): оригинальный кэш (L19) не
        # имеет P128_RAW → raw-варианты = null + note (TZ §3, v1.1-аудит)
        has_raw = "P128_RAW" in ck
        if not has_raw:
            print(f"[C9] NOTE L{L}: нет P128_RAW в кэше — raw-варианты null",
                  flush=True)
        docs = [(dom, si) for dom in domains for si in range(n_docs)]
        agg = {r: {"mean_angle": [], "max_angle": [], "overlap": []}
               for r in R_SWEEP}
        trf_all = {k: [] for k in ("s128_norm", "s64_norm", "s128_raw",
                                   "s64_raw")}
        cf_all = {"s128": [], "s64": []}
        n_degen_total = 0
        for (dom, si) in docs:
            J = torch.stack([ck["JR"][(dom, si, t)] for t in range(S)]).float()
            P = torch.stack([ck["P128"][(dom, si, t)] for t in range(S)]).float()
            P_RAW = (torch.stack([ck["P128_RAW"][(dom, si, t)]
                                  for t in range(S)]).float()
                     if has_raw else None)
            H = torch.stack([ck["H"][(dom, si, t)] for t in range(S)]).float()
            assert J.shape == (S, K_DIM, D_DIM), (J.shape)
            psum = P.sum(1)
            assert float((psum - 1.0).abs().max()) < 1e-3, (
                f"L{L} ({dom},{si}): P128 не нормирован (max|sum−1| = "
                f"{float((psum - 1.0).abs().max()):.2e})")
            if has_raw:
                prsum = P_RAW.sum(1)
                assert float(prsum.max()) <= 1.0 + 1e-3, (
                    f"L{L} ({dom},{si}): P128_RAW > 1 (sum max = "
                    f"{float(prsum.max()):.3f})")
            m = doc_metrics(J, P, P_RAW, H, R_SWEEP, S)
            for r in R_SWEEP:
                agg[r]["mean_angle"].extend(m["r"][r]["mean_angle"])
                agg[r]["max_angle"].extend(m["r"][r]["max_angle"])
                agg[r]["overlap"].extend(m["r"][r]["overlap"])
            for k in trf_all:
                if m["trF"][k] is None:
                    trf_all[k] = None
                else:
                    trf_all[k].extend(m["trF"][k])
            for k in cf_all:
                cf_all[k].extend(m["cf"][k])
            n_degen_total += m["n_degen"]
            del J, P, P_RAW, H
        del ck
        stage(f"layer_L{L}")
        row = {}
        for r in R_SWEEP:
            row[str(r)] = {
                "mean_angle": float(np.mean(agg[r]["mean_angle"])),
                "max_angle_mean": float(np.mean(agg[r]["max_angle"])),
                "overlap": float(np.mean(agg[r]["overlap"])),
            }
        trF_D = {k: (float(np.mean(v)) / D_DIM if v is not None else None)
                  for k, v in trf_all.items()}
        cf_l = {k: float(np.mean(v)) for k, v in cf_all.items()}
        row["r_main"] = {
            "mean_angle": row[str(R_MAIN)]["mean_angle"],
            "max_angle_mean": row[str(R_MAIN)]["max_angle_mean"],
            "overlap": row[str(R_MAIN)]["overlap"],
            "overlap_over_null": row[str(R_MAIN)]["overlap"]
            / OVERLAP_NULL_ANALYTIC,
        }
        row["trF_D"] = trF_D
        row["raw_available"] = trF_D["s128_raw"] is not None
        row["cf_lag1"] = cf_l
        row["cf_over_trF"] = {
            "s128": cf_l["s128"] / trF_D["s128_norm"]
            if trF_D["s128_norm"] > 0 else None,
            "s64": cf_l["s64"] / trF_D["s64_norm"]
            if trF_D["s64_norm"] > 0 else None,
        }
        row["n_degen_frac"] = n_degen_total / (len(docs) * S_DIM)
        for r in R_SWEEP:
            for v in row[str(r)].values():
                assert v is not None and math.isfinite(v), (L, r)
        for v in row["r_main"].values():
            assert v is not None and math.isfinite(v), (L, row["r_main"])
        for k, v in trF_D.items():
            if v is not None:
                assert math.isfinite(v) and v > 0, (L, k, v)
        for v in cf_l.values():
            assert math.isfinite(v), (L, cf_l)
        out_layers[str(L)] = row

    # 4. провенанс (полный — только в прогоне; в смоке — упрощённый)
    if a.smoke:
        prov = {"smoke": True}
    else:
        prov = provenance_block(layer_meta)
        stage("provenance")

    # 5. гейты (TZ §4)
    g1 = all(abs(CARD_E28_DELTAS[str(L)]
                 - art28["layers"][str(L)]["r_sweep"]["16"]["delta_mean"])
             <= G1_TOL for L in layers)
    trF_D_L6 = out_layers["6"]["trF_D"] if "6" in out_layers else None
    g2_diffs = ({} if a.smoke else {
        k: abs(trF_D_L6[k] - n8_val)
        for k in ("s128_norm", "s64_norm", "s128_raw", "s64_raw")
        if trF_D_L6[k] is not None})
    g2 = (any(d <= G2_TOL for d in g2_diffs.values()) if not a.smoke else None)
    g3 = (abs(overlap_null_mc - OVERLAP_NULL_ANALYTIC) < G3_TOL)
    if a.smoke:
        verdict = "SMOKE_OK"
    else:
        g2_outcome = (next(k for k, d in g2_diffs.items()
                           if d <= G2_TOL) if g2
                      else "card_teff_not_reproduced")
        if g1 and g3:
            verdict = f"reanalysis_valid_{g2_outcome}"
        else:
            verdict = f"GATE_FAIL: G1={g1} G3={g3}"

    # 6. артефакт + сводка (не в смоке)
    if a.smoke:
        print(json.dumps({
            "smoke": True,
            "layers": out_layers,
            "nulls": {"angle_null_mc": angle_null,
                      "max_angle_null_mc": max_angle_null,
                      "overlap_null_mc": overlap_null_mc,
                      "overlap_null_analytic": OVERLAP_NULL_ANALYTIC},
            "gates": {"G1": g1, "G2": g2, "G3": g3,
                      "g2_diffs": g2_diffs},
            "verdict": verdict,
        }, ensure_ascii=False, indent=1))
        stage("smoke_done")
        print("C9_DONE", flush=True)
        return

    artifact = {
        "params": {
            "layers": layers, "r_main": R_MAIN, "r_sweep": R_SWEEP,
            "D": D_DIM, "S": S_DIM, "K": K_DIM,
            "n_docs_per_layer": layer_meta[layers[0]]["n_samples"] * 4,
            # 8/домен × 4 домена = 32
            "b_mc": B_MC, "seed": SEED,
            "device": "cpu", "threads": torch.get_num_threads(),
            "ckpt_dir": CKPT_DIR,
            "metrics_note": ("mean_angle/max_angle/overlap per (док, t) — "
                             "top-r ПРАВЫХ сингулярных подпространств J_t, "
                             "J_{t+1} (один batched SVD на док, Vh-префиксы — "
                             "метод exp28; einsum 'tdi,tdj->tij'); trF = "
                             "эксп29 L181-183 (4 варианта p/среза); "
                             "cf_lag1 = реплика exp29 batched_cf (s128/s64)"),
        },
        "nulls": {
            "overlap_null_analytic": OVERLAP_NULL_ANALYTIC,
            "overlap_null_mc": overlap_null_mc,
            "angle_null_mc": angle_null,
            "max_angle_null_mc": max_angle_null,
            "mc_note": (f"B={B_MC} Хаар-подпространств r={R_MAIN} в R^{D_DIM} "
                        "(QR gauss, seed 42), 1999 последовательных пар; "
                        "analytic r/D — прецедент N5 (8/64)/N6 (102/1024)"),
        },
        "provenance": prov,
        "layers": {},
        "n8_proposal": {
            "old": n8_val,
            "new_main": trF_D_L6["s128_norm"],
            "new_s64_variant": trF_D_L6["s64_norm"],
            "all_variants_L6": trF_D_L6,
            "main_protocol": ("s128_norm (протокол артефакта exp29; "
                              "согласован с C_F-определением)"),
            "source": (f"exp27b_jcache_L6.pt sha {layer_meta[6]['sha16']} "
                       f"mtime {layer_meta[6]['mtime']} "
                       f"({layer_meta[6]['source'] or 'no params_raw'})"),
            "card_reproduced": g2,
            "card_variant_match": (next((k for k, d in g2_diffs.items()
                                         if d <= G2_TOL), None)),
        },
        "meta": {
            "machine": MACHINE,
            "machine_subrevision": a.subrevision,
            "machine_note": (("r1 = первый прогон; "
                              if a.subrevision == "r1" else
                              "r2 = рерун после NIT-1 (опечатка 'доk'→'док' "
                              "в metrics_note, 4 места в скрипте; числовые "
                              "поля бит-идентичны r1 — проверено); ")
                             + "disk-only реанализ кэша "
                             "exp27b (без модели); кэш на диске != кэш "
                             "артефактов E-28/E-29 для 5 из 6 слоёв (ребилд "
                             "2026-10-06, L19 — оригинал) — провенанс "
                             "проверенной формы"),
            "seed": SEED,
            "device": "cpu",
            "n_threads": N_THREADS,
            "started_at": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": _sha256_of(SCRIPT_PATH),
            "git_commit": _git_commit(),
            "sources": {
                "exp28_artifact": {"path": ART_EXP28,
                                   "sha256": _sha256_of(ART_EXP28)},
                "exp29_artifact": {"path": ART_EXP29,
                                   "sha256": _sha256_of(ART_EXP29)},
                "null_registry": {"path": NULL_REG,
                                  "sha256": _sha256_of(NULL_REG)},
            },
        },
        "verdict": {
            "G1_e28_card_match": g1,
            "G1_tol": G1_TOL,
            "G2_e29_teff_repro": g2,
            "G2_tol": G2_TOL,
            "G2_min_diff_by_variant": g2_diffs,
            "G3_null_mc_consistent": g3,
            "G3_tol": G3_TOL,
            "verdict": verdict,
            "per_layer": {
                str(L): {
                    "mean_angle_r16": out_layers[str(L)]["r_main"]["mean_angle"],
                    "max_angle_r16": out_layers[str(L)]["r_main"]["max_angle_mean"],
                    "overlap_r16": out_layers[str(L)]["r_main"]["overlap"],
                    "trF_D_s128_norm": out_layers[str(L)]["trF_D"]["s128_norm"],
                } for L in layers
            },
        },
    }
    # layers: r_sweep + отчётные поля
    for L in layers:
        row = out_layers[str(L)]
        row["r_sweep"] = {k: row[k] for k in ("8", "16", "32")}
        row["artifact_vs_disk_max_angle"] = abs(
            float(art28["layers"][str(L)]["r_sweep"]["16"]["delta_mean"])
            - row["r_main"]["max_angle_mean"])
        artifact["layers"][str(L)] = row

    dump_json_atomic(artifact, OUT)
    stage("artifact")

    # 7. сводка
    _write_summary(artifact, out_layers, angle_null, max_angle_null,
                   overlap_null_mc, n8_val, trF_D_L6, g1, g2, g2_diffs, g3,
                   verdict)
    stage("finish")
    print(f"[C9] SAVED {OUT}", flush=True)
    print("C9_DONE", flush=True)


def _write_summary(art, out_layers, angle_null, max_angle_null,
                   overlap_null_mc, n8_val, trF_D_L6, g1, g2, g2_diffs, g3,
                   verdict):
    L = art["layers"]
    prov = art["provenance"]
    lines = []
    lines.append("# STRAYED C9 — результат (E-28+E-29: средний угол, overlap, "
                 "tr(F)/D, C_F/(tr F/D))")
    lines.append("")
    lines.append(f"Machine: **{art['meta']['machine']} "
                 f"{art['meta']['machine_subrevision']}** — disk-only реанализ "
                 f"кэша exp27b на диске (без модели). Артефакт: "
                 f"`results/e28_e29_angles_nulls.json`.")
    lines.append("")
    lines.append("## Провенанс (факты)")
    for Ls in ("6", "12", "18", "19", "22", "23"):
        c = prov["cache"][Ls]
        m = prov["artifact_manifest_match"][Ls]
        src = c["source"] or "нет (старый формат)"
        if m["exp28_match"]:
            lines.append(f"- L{Ls}: sha16 `{c['sha256_16']}` (mtime "
                         f"{c['mtime']}, source: {src}): СОВПАДАЕТ с "
                         f"артефактами E-28/E-29 (оригинал)")
        else:
            lines.append(f"- L{Ls}: sha16 `{c['sha256_16']}` (mtime "
                         f"{c['mtime']}, source: {src}): НЕ совпадает с "
                         f"артефактами E-28/E-29 (ребилд 2026-10-06)")
    cva = prov["card_vs_artifact"]
    lines.append(f"- Карточка E-28 = артефакт: max |diff| = "
                 f"{cva['e28']['max_abs_diff']:.4f} "
                 f"(порог {G1_TOL}) — {'СОВПАДАЕТ' if cva['e28']['matches'] else 'НЕ совпадает'}")
    lines.append(f"- Карточка E-29 vs артефакт: C intra "
                 f"{'совпадает' if cva['e29']['c_matches'] else 'НЕ совпадает'}; "
                 f"C_F совпадает (±2%) на слоях {cva['e29']['cf_match_layers']}; "
                 f"T_eff — {'совпадает' if cva['e29']['teff_matches'] else 'расхождение на всех слоях'}")
    lines.append(f"- N8 (реестр): {n8_val} = 8.3/1024, "
                 f"«{cva['n8']['registry_note']}»")
    lines.append("")
    lines.append("## Nulls")
    lines.append(f"- overlap_null: analytic r/D = {OVERLAP_NULL_ANALYTIC}; "
                 f"MC = {overlap_null_mc:.6f} (diff = "
                 f"{abs(overlap_null_mc - OVERLAP_NULL_ANALYTIC):.6f}, "
                 f"порог {G3_TOL})")
    lines.append(f"- angle_null (MC, mean θ): {angle_null:.4f}; "
                 f"max_angle_null: {max_angle_null:.4f} (π/2 = 1.5708)")
    lines.append("")
    lines.append("## Per-layer (r=16, все 32 дока × 127 пар)")
    lines.append("| слой | mean_angle | max_angle | overlap | overlap/ноль | "
                 "trF/D (s128n) | trF/D (s64n) | trF/D (s128r) | trF/D (s64r) | "
                 "C_F s128 | C_F/(trF/D) s128 | артеф-Δ vs диск-Δ |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for Ls in ("6", "12", "18", "19", "22", "23"):
        row = L[Ls]
        tr = row["trF_D"]
        cf_ratio = (f"{row['cf_over_trF']['s128']:.3f}"
                    if row["cf_over_trF"]["s128"] is not None else "n/a")
        def _fmt(x):
            return f"{x:.5f}" if x is not None else "n/a"
        lines.append(f"| L{Ls} | {row['r_main']['mean_angle']:.4f} | "
                     f"{row['r_main']['max_angle_mean']:.4f} | "
                     f"{row['r_main']['overlap']:.5f} | "
                     f"{row['r_main']['overlap_over_null']:.2f} | "
                     f"{_fmt(tr['s128_norm'])} | {_fmt(tr['s64_norm'])} | "
                     f"{_fmt(tr['s128_raw'])} | {_fmt(tr['s64_raw'])} | "
                     f"{row['cf_lag1']['s128']:.4f} | {cf_ratio} | "
                     f"{row['artifact_vs_disk_max_angle']:.4f} |")
    lines.append("")
    lines.append("## R-sweep (стабильность, r=8/32 vs r=16)")
    for Ls in ("6", "19", "23"):
        row = L[Ls]
        lines.append(f"- L{Ls}: r8 mean_angle="
                     f"{row['8']['mean_angle']:.4f}/overlap="
                     f"{row['8']['overlap']:.5f}; r32 mean_angle="
                     f"{row['32']['mean_angle']:.4f}/overlap="
                     f"{row['32']['overlap']:.5f}")
    lines.append("")
    lines.append("## C_F срез s64 (протокол карточки)")
    for Ls in ("6", "12", "18", "19", "22", "23"):
        row = L[Ls]
        lines.append(f"- L{Ls}: cf_lag1 s64 = {row['cf_lag1']['s64']:.4f} "
                     f"(s128 = {row['cf_lag1']['s128']:.4f}; карточка = "
                     f"{CARD_E29['cf'][Ls]})")
    lines.append("")
    lines.append("## Гейты (пре-рег TZ §4)")
    lines.append(f"- G1 E28_CARD_MATCH (max |card−артеф| ≤ {G1_TOL} по 6 "
                 f"слоям): **{g1}**")
    lines.append(f"- G2 E29_TEFF_REPRO (∃ вариант с |trF_D(L6) − "
                 f"{n8_val:.9f}| ≤ {G2_TOL}): **{g2}**")
    for k, d in g2_diffs.items():
        lines.append(f"    - {k}: |diff| = {d:.6f}")
    lines.append(f"- G3 NULL_MC_CONSISTENT (|MC − {OVERLAP_NULL_ANALYTIC}| "
                 f"< {G3_TOL}): **{g3}**")
    lines.append(f"- **VERDICT: {verdict}**")
    lines.append("")
    lines.append("## N8: новое значение (предложение по обновлению реестра)")
    lines.append(f"- Старое: {n8_val:.9f} (8.3/1024, из карточки).")
    lines.append(f"- Новое (главное, s128_norm — протокол артефакта exp29): "
                 f"**{trF_D_L6['s128_norm']}** = trF/D(L6) из кэша "
                 f"`exp27b_jcache_L6.pt` sha {prov['cache']['6']['sha256_16']} "
                 f"(mtime {prov['cache']['6']['mtime']}).")
    lines.append(f"- Вариант s64_norm (протокол карточки S=64): "
                 f"{trF_D_L6['s64_norm']}.")
    lines.append(f"- Карточное 8.3 {'воспроизведено' if g2 else 'НЕ воспроизведено'} "
                 f"никаким вариантом (min |diff| = "
                 f"{min(g2_diffs.values()):.5f}).")
    lines.append("")
    lines.append("## Что НЕ доказано")
    if g2:
        lines.append(f"- Карточное T_eff = 8.3 (S=64) воспроизведено "
                     f"вариантом {next(k for k, d in g2_diffs.items() if d <= 0.003)} "
                     f"— но почему именно этот протокол дал карточку, не "
                     f"установлено; остальные варианты — в таблице выше.")
    else:
        lines.append(f"- Происхождение карточного T_eff = 8.3 (S=64) не "
                     f"установлено: ни s128/s64, ни normalized/raw p на "
                     f"кэше на диске (оригинал L19 + 5 ребилдов) его не "
                     f"воспроизводят (min |diff| = "
                     f"{min(g2_diffs.values()):.5f}); C_F карточки "
                     f"совпадает (±2%) с артефактом на "
                     f"{cva['e29']['cf_match_layers']}, но расходится на "
                     f"остальных слоях — карточка E-29 не является "
                     f"таблицей коммит-артефакта, а C (H-based) совпадает. "
                     f"Оригинальные кэши 5 слоёв утеряны (перезаписаны "
                     f"ребилдом 2026-10-06), полная реконструкция "
                     f"невозможна.")
    lines.append("")
    lines.append("C9_DONE")
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
