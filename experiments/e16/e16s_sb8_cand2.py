#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CAND-2 (SB8): геометрические/топологические метрики из docs/E16_metric_candidates.md
(классы 2 и 4 документа) в деле на сторе sb3a_layers (состояния 25 позиций, FP vs Q).

Вопрос: «ломает ли» Q (4-bit group-wise) геометрию траекторий состояний относительно
FP, и насколько? ВАЖНО: наша поправка применяется к postnorm-состоянию, поэтому эти
метрики измеряют УРОН (Q vs FP), а не поправку — это диагностический срез.

Метрики:
  M5_SPECTRAL (эффективный ранг / спектральная энтропия):
    per слой l: центрированный SVD подвыборки N=2048 строк (стратифицированно по
    документам: до 4 строк из каждого, детерминированно); p_i = σ_i / Σσ;
    энтропия Шеннона H (nat), концентрация p2_sum = Σp_i² (больше = концентрированнее),
    effective_rank = (Σσ)²/Σσ², noise_floor = σ_min/σ_1.
  M4_CURVATURE (кривизна / зигзаги):
    per пара позиций (l, l+1): медиана cos(Δh_l, Δh_{l+1}) по строкам,
    где Δh_l = h_{l+1} − h_l; длина пути Σ_l ||Δh_l|| по строкам (медиана Q/FP);
    «дёрганость» = медиана ||Δ²h_l|| / ||Δh_l||.
  M6_MAHALANOBIS (расстояние до опорного многообразия):
    per слой l: μ_l = среднее FP-состояний; top-k=64 главных компонент по
    центрированным FP-состояниям (подвыборка 4096 строк для SVD);
    D_M(x) = ||P_kᵀ (x − μ_l)|| — расстояние до k-мерного подпространства главных
    компонент (полная 1024-мерная Махаланобис с обратным ковариационным
    вырождена — декларируем подпространственную версию).
    Распределение D_M для FP-строк и Q-строк: медиана + IQR.

Гейты (известные ответы, 11d; падают до чисел):
  G1 спектр: conference-матрица 3x3 с нулевыми кол-средними
    [[1,2,-3],[2,-3,1],[-3,1,2]]: XᵀX = 14I - 7·(внедиаг) -> σ=[√21,√21,0];
    H = ln2 = 0.693147 nat; p2_sum = 0.5; effective_rank = 2; noise_floor ≈ 0.
  G2 кривизна: прямая h_l = l·v -> cos = 1 точно, path_length = 24·||v||;
  G3 Махаланобис: D_M(μ) = 0 точно;
  G4 ортогональные шаги: cos = 0;
  G5 подписи осей (правило 16): layers == list(range(25)) и n_pos == sum(T_d − rowmin);
  G6 вырожденный вход: нулевая матрица -> entropy = None + флаг (не NaN, не краш).

Память (13): стор fp16 3.15G держим как есть, кастуем по одному слою (126MB).
PEAK_GB = 4.5, гейт avail >= 10G.
Маркер: CAND2_DONE.
"""
import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

STORE = "/data/e16s_sb3a/sb3a_layers.pt"
N_SUB = 2048          # подвыборка для спектральных метрик
N_PCA = 4096          # подвыборка для PCA
K_PC = 64             # размер подпространства для Mahalanobis
SEED = 0
PEAK_GB = 4.5
MIN_AVAIL_GB = 10.0

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
A = ap.parse_args()
OUT = Path(A.out or "/home/survivor/work/prism/results/E16s/sb8_cand2_r1.json")
t0 = time.time()
TIO = None


def _log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def peak_rss_gb():
    try:
        return round(int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1048576.0, 2)
    except Exception:
        return -1.0


def avail_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    return 0.0


def tio_init(config):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", "/home/survivor/work/prism/.trackio")
        TIO = trackio.init(project="prism", name="sb8_cand2_r1", group="E16s", config=config)
        TIO.log({"t": 0.0, "stage": "init"}, step=0)
    except Exception as E:
        _log(f"trackio: недоступен ({E}) — прогон без тайм-меток")
        TIO = None


def tio_stage(name):
    t = round(time.time() - t0, 1)
    if TIO is not None:
        try:
            TIO.log({"stage": name, "stage_s": t}, step=t)
        except Exception as E:
            _log(f"trackio.log: {E}")


def spectral_metrics(X):
    """X: (N, D) fp32. Возвращает H (nat), H2, effective_rank, noise_floor или
    degenerate-флаг (G6: нулевая матрица -> None + флаг, не NaN)."""
    Xc = X - X.mean(0)
    s = torch.linalg.svdvals(Xc)
    s_sum = float(s.sum())
    if s_sum <= 0.0:
        return {"H_nat": None, "H2": None, "effective_rank": None, "noise_floor": None,
                "degenerate": True}
    p = s / s_sum
    H = float(-(p * torch.log(p)).sum())
    p2 = float((p * p).sum())
    effrank = s_sum ** 2 / float((s * s).sum())
    nf = float(s.min() / s.max()) if float(s.max()) > 0 else None
    return {"H_nat": round(H, 5), "p2_sum": round(p2, 6), "effective_rank": round(effrank, 3),
            "noise_floor": round(nf, 6), "degenerate": False}


def mahalanobis_subspace(X_fp_all, X_q_all, n_pca=N_PCA, k_pc=K_PC, seed=SEED):
    """X_fp_all, X_q_all: (n, D). Возвращает (D_M_fp медиана/IQR, D_M_q медиана/IQR).
    Подпространственная версия: D_M(x) = ||P_kᵀ(x − μ)||, P_k — top-k главных компонент
    по FP-подвыборке."""
    n, D = X_fp_all.shape
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=gen)[:n_pca]
    Xs = X_fp_all[idx].double()
    mu = X_fp_all.mean(0).double()
    Xc = Xs - mu
    # SVD центрированной подвыборки: правые сингулярные векторы = главные компоненты
    _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
    P = Vh[:k_pc].T                                            # (D, k)
    d_fp = ( (X_fp_all.double() - mu) @ P ).norm(dim=1)
    d_q = ((X_q_all.double() - mu) @ P).norm(dim=1)
    q25_fp, q50_fp, q75_fp = torch.quantile(d_fp.double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
    q25_q, q50_q, q75_q = torch.quantile(d_q.double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
    return {"fp_median": round(float(q50_fp), 4), "fp_iqr": [round(float(q25_fp), 4), round(float(q75_fp), 4)],
            "q_median": round(float(q50_q), 4), "q_iqr": [round(float(q25_q), 4), round(float(q75_q), 4)],
            "q_over_fp_median_ratio": round(float(q50_q) / float(q50_fp), 4)}


def main():
    av = avail_gb()
    _log(f"MEM | avail={av:.1f}G gate={MIN_AVAIL_GB:.1f}G peak_est={PEAK_GB}G")
    if av < MIN_AVAIL_GB:
        raise SystemExit(f"FATAL: avail {av:.1f}G < {MIN_AVAIL_GB}G (PEAK≈{PEAK_GB}G)")

    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    hF = st["h_F"]          # (25, n_pos, D) fp16
    hQ = st["h_Q"]
    Td = [int(t) for t in st["T_d"]]
    layers = [int(x) for x in st["layers"]]
    n_pos, D = hF.shape[1], hF.shape[2]

    # G5: подписи осей (правило 16)
    assert layers == list(range(25)), f"G5: labels {layers[:5]}... != 0..24"
    assert n_pos == sum(max(0, t - 2) for t in Td), "G5: n_pos != sum(T_d - rowmin)"
    _log(f"G5 подписи осей: layers==0..24 OK, n_pos={n_pos} = sum(T_d-2) OK")

    res = {"run": OUT.stem, "started_at": datetime.now(timezone.utc).isoformat(),
           "machine": "sb8_cand2", "revision": "r1",
           "store": STORE,
           "n_pos": n_pos, "n_docs": len(Td), "D": D,
           "n_sub": N_SUB, "n_pca": N_PCA, "k_pc": K_PC, "seed": SEED,
           "script": str(Path(__file__).resolve()),
           "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
           "git_commit": os.popen("git -C /home/survivor/work/prism rev-parse HEAD").read().strip()[:12],
           "question": "ломает ли Q (4-bit) геометрию траекторий состояний (FP vs Q); "
                       "метрики измеряют урон, не поправку (поправка — postnorm)"}

    # ---------------- G1: спектр синтетика (ТОЧНЫЕ ответы) ----------------
    # X = [[1,2,-3],[2,-3,1],[-3,1,2]]: средние по столбцам = 0 -> Xc = X;
    # XᵀX = [[14,-7,-7],[-7,14,-7],[-7,-7,14]]: собственные значения {21, 21, 0}
    # (вектор 111 даёт 0, два ортогональных дают 21) -> σ = [√21, √21, ~0];
    # p ≈ [0.5, 0.5, 0] => H = ln2, p2_sum = 0.5, effrank = 2, noise_floor ≈ 0.
    Xsyn = torch.tensor([[1.0, 2.0, -3.0], [2.0, -3.0, 1.0], [-3.0, 1.0, 2.0]])
    g1 = spectral_metrics(Xsyn)
    assert abs(g1["H_nat"] - math.log(2.0)) < 1e-3, f"G1 H: {g1['H_nat']} vs ln2"
    assert abs(g1["p2_sum"] - 0.5) < 1e-3, f"G1 p2_sum: {g1['p2_sum']} vs 0.5"
    assert abs(g1["effective_rank"] - 2.0) < 0.05, f"G1 effrank: {g1['effective_rank']}"
    assert g1["noise_floor"] < 1e-6, f"G1 noise_floor: {g1['noise_floor']} (ожид ~0)"
    _log(f"G1 спектр-синтетика (conference 3x3): H={g1['H_nat']} (ожид ln2={math.log(2.0):.5f}) "
         f"p2_sum={g1['p2_sum']} (ожид 0.5) effrank={g1['effective_rank']} (ожид 2) "
         f"nf={g1['noise_floor']:.2e} (ожид ~0)")

    # ---------------- G6: вырожденный вход ----------------
    g6 = spectral_metrics(torch.zeros(8, 4))
    assert g6["degenerate"] is True and g6["H_nat"] is None
    _log("G6 вырожденный вход: zero-matrix -> degenerate=True, H=None (не NaN) OK")

    # ---------------- G2/G4: кривизна синтетика ----------------
    v = torch.randn(16)
    L = 25
    H_line = torch.stack([t * v for t in range(L)])          # прямая
    dH = H_line[1:] - H_line[:-1]                            # (24, 16), все = v
    cos_adj = ((dH[1:] * dH[:-1]).sum(1)
               / (dH[1:].norm(dim=1) * dH[:-1].norm(dim=1)))
    path = dH.norm(dim=1).sum()                              # сумма норм по шагам
    g2 = {"max_dev_cos_from_1": float((cos_adj - 1.0).abs().max()),
          "path_length": float(path), "expected": float(24 * v.norm())}
    assert g2["max_dev_cos_from_1"] < 1e-6 and abs(g2["path_length"] - g2["expected"]) < 1e-4
    _log(f"G2 прямая: max|cos-1|={g2['max_dev_cos_from_1']:.2e} path={g2['path_length']:.4f} "
         f"(ожид. {g2['expected']:.4f})")
    # G4: 3 ПОПАРНО ортогональных шага в R^4: s0=e0-e1, s1=e2-e3, s2=(1,1,1,1)
    # (проверено численно ДО кодирования: все попарные cos = 0.0;
    #  предыдущая версия "e1-e0, e2-e1, e3-e2" была неверна: cos(e1-e0,e2-e1) = -0.5)
    s0 = torch.tensor([1.0, -1.0, 0.0, 0.0])
    s1 = torch.tensor([0.0, 0.0, 1.0, -1.0])
    s2 = torch.tensor([1.0, 1.0, 1.0, 1.0])
    h0 = torch.zeros(4)
    H_orth = torch.stack([h0, h0 + s0, h0 + s0 + s1, h0 + s0 + s1 + s2])
    dH2 = H_orth[1:] - H_orth[:-1]                           # (3, 4) = [s0, s1, s2]
    cos_orth = (dH2[1:] * dH2[:-1]).sum(1) / (dH2[1:].norm(dim=1) * dH2[:-1].norm(dim=1))
    g4 = {"max_abs_cos": float(cos_orth.abs().max())}
    assert g4["max_abs_cos"] < 1e-6, f"G4: {g4}"
    _log(f"G4 ортогональные шаги: max|cos|={g4['max_abs_cos']:.2e} (ожидаем 0)")

    # ---------------- стратифицированная подвыборка строк ----------------
    # строки concaten'я документов: берём до 4 первых строк из каждого документа
    # (первые ROWMIN=2 токена документа отброшены экстракцией — строка 0 документа
    # = токен 2)
    bounds, o = [], 0
    for t in Td:
        Ld = max(0, t - 2)
        bounds.append((o, o + Ld))
        o += Ld
    sub_idx = []
    for a, b in bounds:
        sub_idx.extend(range(a, min(b, a + 4)))
    sub_idx = torch.tensor(sub_idx[:N_SUB], dtype=torch.long)
    _log(f"подвыборка: {len(sub_idx)} строк из {len(Td)} документов (до 4 на документ)")

    tio_stage("spectral_start")
    # ---------------- M5: спектр per слой ----------------
    spec = {}
    for l in range(25):
        Xf = hF[l, sub_idx].float()
        Xq = hQ[l, sub_idx].float()
        spec[str(l)] = {"FP": spectral_metrics(Xf), "Q": spectral_metrics(Xq)}
        if l % 5 == 0:
            _log(f"M5 слой {l}: FP H={spec[str(l)]['FP']['H_nat']} effrank="
                 f"{spec[str(l)]['FP']['effective_rank']} | Q H={spec[str(l)]['Q']['H_nat']} "
                 f"effrank={spec[str(l)]['Q']['effective_rank']}")
    res["M5_spectral"] = spec
    tio_stage("curvature_start")

    # ---------------- M4: кривизна (per пара позиций, per строка) ----------------
    # траектория = ГЛУБИНА слоёв при фиксированной строке: h[l][r] по l=0..24.
    # Δh_l[r] = h[l+1][r] − h[l][r]; cos между Δh_l и Δh_{l+1} ПО СТРОКЕ.
    curv = {}
    for l in range(23):   # пары (l, l+1) для l=0..22 (нужны h[l], h[l+1], h[l+2])
        A = hF[l + 1].float() - hF[l].float()       # Δh_l   (n, D)
        B = hF[l + 2].float() - hF[l + 1].float()   # Δh_{l+1} (n, D)
        AQ = hQ[l + 1].float() - hQ[l].float()
        BQ = hQ[l + 2].float() - hQ[l + 1].float()
        nA, nB = A.norm(dim=1), B.norm(dim=1)
        nAQ, nBQ = AQ.norm(dim=1), BQ.norm(dim=1)
        # policy 0/0 (п.17): строки с выроженным шагом исключаются, счётчик публикуется
        okf = (nA > 1e-6) & (nB > 1e-6)
        okq = (nAQ > 1e-6) & (nBQ > 1e-6)
        cos_f = ((A * B).sum(1) / (nA * nB))[okf]
        cos_q = ((AQ * BQ).sum(1) / (nAQ * nBQ))[okq]
        jerk_f = ((B - A).norm(dim=1) / nA)[okf]
        jerk_q = ((BQ - AQ).norm(dim=1) / nAQ)[okq]
        curv[str(l)] = {
            "cos_fp_median": round(float(np.median(cos_f.numpy())), 5) if cos_f.numel() else None,
            "cos_q_median": round(float(np.median(cos_q.numpy())), 5) if cos_q.numel() else None,
            "jerk_fp_median": round(float(np.median(jerk_f.numpy())), 5) if jerk_f.numel() else None,
            "jerk_q_median": round(float(np.median(jerk_q.numpy())), 5) if jerk_q.numel() else None,
            "degenerate_rows_fp": int((~okf).sum()),
            "degenerate_rows_q": int((~okq).sum()),
        }
        if l % 6 == 0:
            _log(f"M4 пара {l}->{l+1}: cos FP={curv[str(l)]['cos_fp_median']} "
                 f"Q={curv[str(l)]['cos_q_median']} | jerk FP={curv[str(l)]['jerk_fp_median']} "
                 f"Q={curv[str(l)]['jerk_q_median']}")
        del A, B, AQ, BQ, nA, nB, nAQ, nBQ, okf, okq, cos_f, cos_q, jerk_f, jerk_q
    res["M4_curvature"] = curv

    # длина пути (per строка, медиана по строкам; ratio Q/FP)
    plen_f, plen_q = [], []
    for l in range(24):
        plen_f.append(((hF[l + 1].float() - hF[l].float()).norm(dim=1)))
        plen_q.append(((hQ[l + 1].float() - hQ[l].float()).norm(dim=1)))
    plen_f = torch.stack(plen_f, 0).sum(0)
    plen_q = torch.stack(plen_q, 0).sum(0)
    res["M4_path_length"] = {
        "fp_median": round(float(np.median(plen_f.numpy())), 4),
        "q_median": round(float(np.median(plen_q.numpy())), 4),
        "q_over_fp_median_ratio": round(float(np.median(plen_q.numpy()) / np.median(plen_f.numpy())), 4),
        "rowwise_ratio_median": round(float(np.median((plen_q / plen_f.clamp_min(1e-12)).numpy())), 4)}
    _log(f"M4 path-length: FP={res['M4_path_length']['fp_median']} Q={res['M4_path_length']['q_median']} "
         f"ratio={res['M4_path_length']['q_over_fp_median_ratio']}")
    tio_stage("mahalanobis_start")

    # ---------------- M6: Mahalanobis (подпространство top-k) ----------------
    mah = {}
    for l in range(25):
        Xf = hF[l].float()
        Xq = hQ[l].float()
        mah[str(l)] = mahalanobis_subspace(Xf, Xq)
        _log(f"M6 слой {l}: D_M FP медиана={mah[str(l)]['fp_median']} "
             f"Q медиана={mah[str(l)]['q_median']} ratio={mah[str(l)]['q_over_fp_median_ratio']}")
        del Xf, Xq
    res["M6_mahalanobis_subspace_top64"] = mah

    # ---------------- финиш ----------------
    res["gates"] = {"G1_spectral": g1, "G2_line": g2, "G4_orthogonal": g4,
                    "G5_axis_fingerprints": {"layers_ok": True, "n_pos_ok": True},
                    "G6_degenerate": {"degenerate_flag": g6["degenerate"]}}
    res["gates_failed"] = []
    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["wall_s"] = round(time.time() - t0, 1)
    res["peak_rss_gb"] = peak_rss_gb()
    res["status"] = "ok"
    res["device"] = "cpu"

    import sys
    sys.path.insert(0, "/home/survivor/work/prism")
    from tools.artifact_io import dump_json_atomic
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(res, OUT)
    _log(f"WROTE {OUT} peak_rss_gb={res['peak_rss_gb']}")
    if TIO is not None:
        try:
            TIO.log({"status": "ok", "finished_at": res["finished_at"]}, step=res["wall_s"])
            TIO.finish()
        except Exception as E:
            _log(f"trackio.finish: {E}")


if __name__ == "__main__":
    try:
        tio_init({"started_at": datetime.now(timezone.utc).isoformat(), "device": "cpu",
                  "model": "Qwen3.5-0.8B (4-bit group-wise 128)", "revision": "r1",
                  "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                  "seed": SEED})
        main()
    except SystemExit:
        raise
    except Exception as E:
        _log(f"CRASH: {E!r}")
        try:
            if TIO is not None:
                TIO.log({"status": "crash", "error": repr(E)}, step=round(time.time() - t0, 1))
                TIO.finish()
        except Exception:
            pass
        raise
    print("CAND2_DONE")
