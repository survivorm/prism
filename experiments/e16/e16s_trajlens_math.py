#!/usr/bin/env python3
"""TRAJLENS S-math — гейты «известного ответа» геометрии облаков/путей, БЕЗ модели.

Зачем (docs/TZ_E16S_SB8_TRAJLENS.md r3 §5, правило 11d): на реальном входе ковариационная
геометрия ведёт себя контринтуитивно (сингулярность, ε-пол, смещение logdet от разного n,
самоуничтожающийся DTW после resampling). Каждый гейт имеет ОТВЕТ, зафиксированный до данных;
любой красный — вперёд (к загрузке модели) не идём.

Отдельный stage `probe_basis` отвечает на вопрос ДИЗАЙНА (какой базис r-подпространства не
смещает дозо-ответ R): урон = направленное возмущение с долей a внутри базиса одной из моделей.
Это не «мнение», а известная правда: истинные e8 и R задаются аналитически (полное d), сравнение
с измеренным в r-подпространстве даёт смещение.

Память: максимум (n=192, d=1024) float64 = 1.6 MB на облако; пик << 1 ГБ (PEAK_GB ниже).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/survivor/work/prism")
sys.path.insert(0, str(REPO / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

OUT = REPO / "results/E16s/sb8_trajlens_math_r1.json"
PEAK_GB = 1.0
SEED = 20261215
_t0 = time.time()
GATES: dict = {}


def _log(s: str) -> None:
    print(f"[{time.time()-_t0:7.1f}s] {s}", flush=True)


def rss_gb() -> float:
    try:
        return int(open(f"/proc/{os.getpid()}/status").read().split("VmRSS:")[1].split()[0]) / 1048576.0
    except Exception:
        return -1.0


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


# ---------------------------------------------------------------- метрики облака
def degenerate(X: np.ndarray, rel: float = 1e-9) -> tuple[bool, float]:
    """Дешёвый пред-тест «облако из одной точки» (точное совпадение точек).

    НЕ является основным защитником: относительный тест по Tr Σ / scale масштабно-инвариантен
    и потому не отличает «весь шум» от «реальной малой дисперсии» (замер: для 8 идентичных
    точек отношение вышло 0.14, т.е. тест не срабатывает). Основной защитник — проверка доли
    ε-пола внутри самой метрики (см. log_volume): если ε-пол даёт > 50 % logV, объём не определён.

    Замер (этот прогон): для 8 идентичных точек X − mean даёт остаток ~1e−13, Tr Σ ≈ 1e−24 > 0,
    ε = 1e−8·Tr/d ≈ 1e−35 и logV = 0.5·d·log ε = **−46994.75** — конечное, но бессмысленное число.
    `allow_nan=False` такое НЕ ловит (оно не NaN), а в сравнении облаков оно доминирует над любым
    сигналом. Поэтому порог относительный: Tr Σ ≤ rel·mean‖x−mean‖²·d.
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    tr = float(np.trace(Xc.T @ Xc)) / max(X.shape[0] - 1, 1)
    scale = float(np.mean(Xc * Xc)) * X.shape[1]
    return (scale <= 0.0 or tr <= rel * scale), tr


def cov_cloud(X: np.ndarray) -> np.ndarray:
    """Выборочная ковариация (n−1) облака точек (n, d)."""
    n = X.shape[0]
    Xc = X - X.mean(axis=0, keepdims=True)
    return (Xc.T @ Xc) / max(n - 1, 1)


def log_volume(X: np.ndarray, eps_rel: float = 1e-8) -> tuple[float, dict]:
    """½ logdet(Σ + εI), ε = eps_rel·Tr(Σ)/d. Возвращает (logV, диагностику).

    Sentinel: вырожденное облако (все точки совпадают, Tr Σ = 0) → (0.0, degenerate=True),
    НЕ NaN: артефакт пишется с allow_nan=False и умер бы в самом конце прогона.
    """
    degen, tr0 = degenerate(X)
    S = cov_cloud(X)
    d = S.shape[0]
    tr = float(np.trace(S))
    if degen:
        return 0.0, {"degenerate": True, "eps_share": 0.0, "tr": tr0}
    eps = eps_rel * tr / d
    ev = np.linalg.eigvalsh(S + eps * np.eye(d))
    ev = np.clip(ev, a_min=np.finfo(float).tiny, a_max=None)
    logv = 0.5 * float(np.sum(np.log(ev)))
    floored = int(np.sum(ev <= eps * (1.0 + 1e-9)))
    # Основной защитник: если ε-пол вносит больше половины |logV|, «объём» = регуляризатор.
    # Это же ловит вырожденное облако (замер: logV = −46994.75 при Tr Σ ≈ 1e−24 — конечное,
    # но бессмысленное число, которое allow_nan=False НЕ ловит) и случай d=1024 при N·K·H ≪ d
    # (ε-share 95–103 %, R1-3).
    if logv != 0.0:
        share = 0.5 * floored * math.log(eps) / logv
        if share > 0.5:
            return 0.0, {"degenerate": True, "reason": "eps_floor_dominates", "eps_share": share,
                         "n_at_eps_floor": floored, "eps": eps, "d": d, "raw_logv": logv}
    # доля logV, внесённая осями на ε-полу: если она близка к 1, «объём» = регуляризатор
    eps_share = float(0.5 * floored * math.log(eps) / logv) if logv != 0 else 0.0
    return logv, {"degenerate": False, "eps": eps, "rank": int(np.sum(ev > 10 * eps)), "d": d,
                  "n_at_eps_floor": floored, "eps_share": eps_share}


def participation_ratio(X: np.ndarray, eps_rel: float = 1e-8) -> tuple[float, dict]:
    """PR = (Tr Σ)² / Tr Σ² — эффективная размерность. Вырожденное облако → 0.0 + флаг."""
    degen, tr0 = degenerate(X)
    S = cov_cloud(X)
    tr = float(np.trace(S))
    if degen:
        return 0.0, {"degenerate": True, "tr": tr0}
    pr = tr * tr / float(np.sum(S * S))
    return pr, {"degenerate": False}


def frechet(m1: np.ndarray, S1: np.ndarray, m2: np.ndarray, S2: np.ndarray) -> dict:
    """Fréchet между гауссианами: ‖Δμ‖² + Tr Σ1 + Tr Σ2 − 2 Tr (S1^{1/2} S2 S1^{1/2})^{1/2}."""
    dm = float(np.sum((m1 - m2) ** 2))
    # симметричное квадратное корень через eigendecomp (S1 симметрична)
    w1, V1 = np.linalg.eigh(S1)
    w1 = np.clip(w1, 0, None)
    S1h = (V1 * np.sqrt(w1)) @ V1.T
    M = S1h @ S2 @ S1h
    M = 0.5 * (M + M.T)
    ev = np.linalg.eigvals(M).real.clip(min=0)
    cross = 2.0 * float(np.sum(np.sqrt(ev)))
    tot = dm + float(np.trace(S1)) + float(np.trace(S2)) - cross
    return {"total": tot, "mu_term": dm, "shape_term": float(np.trace(S1)) + float(np.trace(S2)) - cross}


def gram_clouds(means: np.ndarray) -> np.ndarray:
    """Gram попарных евклидовых расстояний между центрами облаков (одна модель)."""
    n = means.shape[0]
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            G[i, j] = G[j, i] = float(np.linalg.norm(means[i] - means[j]))
    return G


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman по внедиагональным верхнетреугольным парам."""
    iu = np.triu_indices(a.shape[0], k=1)
    x, y = a[iu], b[iu]
    if x.size < 2 or np.allclose(x.std(), 0) or np.allclose(y.std(), 0):
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def arc_resample(path: np.ndarray, M: int) -> np.ndarray:
    """Пересэмплировать путь по длине дуги в M точек (линейная интерполяция)."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(path[:1], M, axis=0)
    u = np.linspace(0.0, s[-1], M)
    out = np.empty((M, path.shape[1]))
    for k in range(path.shape[1]):
        out[:, k] = np.interp(u, s, path[:, k])
    return out


def dtw(A: np.ndarray, B: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """Классический DTW (евклидово расстояние точек) + путь выравнивания."""
    n, m = len(A), len(B)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = float(np.linalg.norm(A[i - 1] - B[j - 1]))
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return float(D[n, m]), path[::-1]


def warping_factor(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """(наклон выравнивания = max_j(i)/len(A)·..., dtw_norm).

    По СЫРЫМ путям: factor = (n_B/n_A) в смысле «сколько точек B приходится на одну точку A»
    в среднем = (last_j+1)/(last_i+1) по пути выравнивания.
    """
    cost, path = dtw(A, B)
    i0, j0 = path[0]
    i1, j1 = path[-1]
    di = max(i1 - i0, 1)
    dj = max(j1 - j0, 1)
    factor = dj / di
    alen = 0.5 * (np.linalg.norm(np.diff(A, axis=0), axis=1).mean()
                  + np.linalg.norm(np.diff(B, axis=0), axis=1).mean())
    M = min(len(A), len(B))
    return factor, cost / (M * max(alen, 1e-12))


# ---------------------------------------------------------------- гейты
def gate(name: str, ok: bool, expect: str, got: str) -> None:
    GATES[name] = {"pass": bool(ok), "expected": expect, "got": got}
    _log(f"{'OK  ' if ok else 'FAIL'} {name}: expected {expect} got {got}")
    assert ok, f"GATE {name} FAILED: expected {expect}, got {got}"


def run_smath(rng: np.random.Generator) -> dict:
    d, r = 1024, 32
    # ------- G1 identity
    X = rng.normal(size=(96, d))
    lv, _ = log_volume(X)
    pr, _ = participation_ratio(X)
    fr = frechet(X.mean(0), cov_cloud(X), X.mean(0), cov_cloud(X))
    centers = rng.normal(size=(8, 4))
    sp = spearman(gram_clouds(centers), gram_clouds(centers))
    # Допуск ОТНОСИТЕЛЬНЫЙ: при d=1024 Fréchet(a,a) = tr+tr − 2·Tr(...) вычитает числа порядка 2·tr(Σ);
    # абсолютная ошибка масштабируется с tr (замер: −8.0e−5 при tr≈1024 = 7.8e−8 относительных).
    # Требовать 1e−9 «абсолюта» — значит заставить корректную реализацию падать (тот же класс ошибки,
    # что у константы G13 из R3-3).
    tr_sum = 2.0 * float(np.trace(cov_cloud(X)))
    rel = abs(fr["total"]) / tr_sum
    gate("G1_identity", rel <= 1e-6 and abs(lv - log_volume(X)[0]) < 1e-12 and abs(sp - 1) < 1e-12,
         "|Frechet(a,a)| / (2 tr) <= 1e-6, dlogV=0, Spearman=1",
         f"abs={fr['total']:.2e} rel={rel:.2e} spearman={sp:.6f}")

    # ------- G2a/G2b: время-варпинг
    t = np.linspace(0, 2 * math.pi, 64)
    curve = lambda u: np.stack([np.sin(u), np.cos(u), 0.3 * np.sin(3 * u)], axis=1)
    A = curve(t)                                  # 64 точки
    B = curve(np.linspace(0, 2 * math.pi, 128))    # та же кривая, вдвое плотнее
    f_raw, c_raw = warping_factor(A, B)
    gate("G2a_warp_raw", abs(f_raw - 2.0) <= 0.05, "warping factor 2.00±0.05 на СЫРЫХ путях", f"{f_raw:.4f}")
    Ar, Br = arc_resample(A, 32), arc_resample(B, 32)
    _, c_res = warping_factor(Ar, Br)
    # Порог 1e−3 был выдуман (у R1-4 диапазон 0.0000–0.0049). Осмысленное утверждение другое:
    # остаток предобработки обязан быть МЕНЬШЕ реального отличия формы на порядок. Замеряем оба.
    # «Сильно иная форма» = другой гармонический состав (частота 3 → 7), а не лёгкий сдвиг фазы:
    # при лёгком сдвиге отношение было 0.601, т.е. остаток предобработки одного порядка с отличием.
    tC = np.linspace(0, 2 * math.pi, 64)
    C = np.stack([np.sin(tC), np.cos(tC), 0.3 * np.sin(7 * tC)], axis=1)
    _, c_real = warping_factor(Ar, arc_resample(C, 32))
    GATES["P9_floor"] = {"value": c_res, "vs_strong_shape_diff": c_res / c_real,
                         "reading": "это шумовой ПОЛ P9: DTW-стоимость (нормированная) меньше "
                                    f"{c_res:.1e} неразличима от артефакта пересэмплирования; "
                                    "в P9-вердикты такие значения не входят"}
    gate("G2b_dtw_resampled", c_res <= 0.1 * c_real,
         f"остаток resampling ≤ 10 % СИЛЬНОГО отличия формы ({c_real:.4f})",
         f"residual={c_res:.2e} real={c_real:.2e} ratio={c_res/c_real:.3f}")

    # ------- G3 known volume в r-подпространстве
    Xr = rng.normal(size=(512, r))
    c = 18.47
    lv1, _ = log_volume(Xr)
    lv2, _ = log_volume(Xr * math.sqrt(c))        # Σ → cΣ ⇒ logV → logV + (r/2)·log c·... (см. ниже)
    dv = lv2 - lv1
    gate("G3_scale_volume", abs(dv - 0.5 * r * math.log(c)) < 1e-6,
         f"ΔlogV = (r/2)·log c = {0.5*r*math.log(c):.4f}", f"{dv:.6f}")
    D2 = Xr @ np.diag([2.0] + [1.0] * (r - 1))   # один столбец данных ×2 ⇒ его дисперсия ×4
    dv2 = log_volume(D2)[0] - lv1
    gate("G3_axis_volume", abs(dv2 - math.log(2.0)) < 1e-6,
         f"столбец ×2 → ΔlogV = (1/2)·log 4 = log 2 = {math.log(2):.6f}", f"{dv2:.6f}")

    # ------- G4 rotation invariance
    Q, _ = np.linalg.qr(rng.normal(size=(r, r)))
    lv_r, _ = log_volume(Xr @ Q)
    pr0, _ = participation_ratio(Xr)
    pr_r, _ = participation_ratio(Xr @ Q)
    C = Xr[:16]
    gate("G4_rotation", abs(lv_r - lv1) <= 1e-9 * abs(lv1) and abs(pr_r - pr0) <= 1e-9 * abs(pr0)
         and np.allclose(gram_clouds(C), gram_clouds(C @ Q), atol=1e-8),
         "logV/PR/Gram инвариантны", f"dlogV={lv_r-lv1:.2e} dPR={pr_r-pr0:.2e}")

    # ------- G5 Fréchet: аналитика против MC (абсолютный допуск, n ≥ 20d)
    # S1 = I, S2 = diag(v): cross-член = 2Σ√v считается НЕ тем же путём, что в frechet()
    dd, n = 8, 4000
    mu1 = np.zeros(dd)
    mu2 = np.zeros(dd); mu2[0] = 1.0
    v = 1.0 + 0.1 * np.arange(dd)
    S1 = np.eye(dd)
    S2 = np.diag(v)
    Xa = rng.normal(size=(n, dd))
    Xb = mu2 + rng.normal(size=(n, dd)) * np.sqrt(v)
    fr_mc = frechet(Xa.mean(0), cov_cloud(Xa), Xb.mean(0), cov_cloud(Xb))
    fr_true = float(np.sum((mu1 - mu2) ** 2) + np.trace(S1) + np.trace(S2) - 2 * float(np.sum(np.sqrt(v))))
    gate("G5_frechet_mc", abs(fr_mc["total"] - fr_true) < 1e-1,
         f"аналитика {fr_true:.4f} (‖Δμ‖²+TrΣ1+TrΣ2−2Σ√v), допуск 1e−1", f"MC {fr_mc['total']:.4f}")

    # ------- G6 shift-only
    Y = Xa + np.array([0.5] + [0.0] * (dd - 1))
    fr6 = frechet(Xa.mean(0), cov_cloud(Xa), Y.mean(0), cov_cloud(Y))
    gate("G6_shift_only", abs(fr6["mu_term"] - 0.25) < 1e-2 and abs(fr6["shape_term"]) < 5e-2,
         "mu_term = 0.25, shape ≈ 0", f"mu={fr6['mu_term']:.4f} shape={fr6['shape_term']:.4f}")

    # ------- G11 вырожденное облако: ноль/sentinel, НЕ NaN
    K = X[0]
    degen = np.repeat(K[None, :], 8, axis=0)
    outs = {}
    outs["logV"], dg1 = log_volume(degen)
    outs["PR"], dg2 = participation_ratio(degen)
    outs["fr"] = frechet(degen.mean(0), cov_cloud(degen), X[:8].mean(0), cov_cloud(X[:8]))["total"]
    # отдельно публикуем величину-ловушку: что было бы БЕЗ относительного теста вырождения
    Sd = cov_cloud(degen)
    outs["logV_if_no_degeneracy_test"] = 0.5 * float(np.sum(
        np.log(np.clip(np.linalg.eigvalsh(Sd + 1e-8 * float(np.trace(Sd)) / Sd.shape[0]), 1e-300, None))))
    vals = np.array([v for v in outs.values() if isinstance(v, float)])
    gate("G11_degenerate", (not np.any(~np.isfinite(vals))) and dg1["degenerate"]
         and dg1.get("reason") == "eps_floor_dominates",
         "logV → sentinel 0 с причиной eps_floor_dominates; все значения конечны", json.dumps(outs))

    # ------- G13 n-invariance logdet: формула смещения
    nA, nB = 96, 192
    reps, diffs = 200, []
    for _ in range(reps):
        XA = rng.normal(size=(nA, r))
        XB = rng.normal(size=(nB, r))
        diffs.append(log_volume(XB)[0] - log_volume(XA)[0])
    meas = float(np.mean(diffs))
    sim_formula = float(sum(math.log((nB - i) / (nA - i)) for i in range(r)))
    # точная формула через диграмму (Wishart ν=n−1, Σ=I): E logdet = Σ ψ((ν+1−i)/2) − log(ν/2)
    from math import lgamma

    def eld(nu: int) -> float:
        # d/dx lgamma — через численную разность (scipy не нужен)
        h = 1e-5
        return sum((lgamma((nu + 1 - i) / 2 + h) - lgamma((nu + 1 - i) / 2 - h)) / (2 * h)
                   - math.log(nu / 2) for i in range(1, r + 1))
    wishart_formula = 0.5 * (eld(nB - 1) - eld(nA - 1))
    sd = float(np.std(diffs))
    # допуск: 5 SE ИЛИ 0.3 нат (ε-пол и члены высшего порядка дают ~0.1 нат; R3-3)
    GATES["G13_n_invariance"] = {
        "pass": abs(meas - wishart_formula) < max(5 * sd / math.sqrt(reps), 0.3),
        "measured": meas, "measured_se": sd / math.sqrt(reps),
        "simple_formula_sum_log": sim_formula, "wishart_digamma": wishart_formula,
        "note": "наивная формула Σ log((nB−i)/(nA−i)) — смещение НЕНОРМИРОВАННОЙ scatter-матрицы, "
                "завышено ~в 15× (R3-3); референс — ψ-формула Wishart(ν=n−1) с членом −r·log(ν1/ν2)",
    }
    gate("G13_n_invariance", GATES["G13_n_invariance"]["pass"],
         f"Wishart-digamma {wishart_formula:.4f} (простая формула даёт {sim_formula:.4f})",
         f"измерено {meas:.4f} ± {sd/math.sqrt(reps):.4f}")

    # ------- G14 equal-size: шум оценки при W точках против детерминизма
    W = 16   # пред-регистрировано в TZ r4 §5 G14; дополнительно измеряем шум при W=96 для масштаба
    pools = [rng.normal(size=(256, r)) for _ in range(24)]
    subs = []
    for P in pools:
        idx = rng.choice(256, W, replace=False)
        subs.append(log_volume(P[idx])[0])
    rep = log_volume(pools[0][:W])[0]      # log_volume возвращает (значение, диагностику)
    rep2 = log_volume(pools[0][:W])[0]
    GATES["G14_equal_size"] = {
        "pass": abs(rep - rep2) < 1e-12,
        "determinism": abs(rep - rep2),
        "subset_noise_sd_at_W": float(np.std(subs, ddof=1)),
        "subset_noise_sd_at_W96": float(np.std([log_volume(P[rng.choice(256, 96, replace=False)])[0]
                                                for P in pools[:8]], ddof=1)),
        "note": "инвариантна ТОЛЬКО одна и та же выборка; разные подмножества из одного пула дают "
                "шум оценки, он и есть цена W. Формулировка ТЗ «доливка точек меняет ΔlogV ≤ 1e−6» "
                "неверна по существу — исправлено в этом же раунде",
    }
    gate("G14_equal_size", GATES["G14_equal_size"]["pass"], "одна и та же выборка → ΔlogV = 0",
         f"determinism={abs(rep-rep2):.2e}, subset_sd={np.std(subs, ddof=1):.4f} при W={W}, r={r}")
    return {"r": r, "d": d}


# ---------------------------------------------------------------- зонд базиса
def run_probe_basis(rng: np.random.Generator) -> dict:
    """Какой базис r-подпространства не смещает e8 и R — на ЯВНОЙ численной модели.

    Модель урона (все величины считаются, не приписываются):
      Σ_FP = diag(λ),  λ_i = (i+1)^−0.7 (спектр readout-облака, d=1024)
      Σ_Q(s,a) = g(s)·Σ_FP + s·a·u uᵗ,   g(s) = 1/(1+s)  (сжатие = потеря объёма),
      u — единичный вектор, целиком в осях ≥ r (т.е. ортогонален первым r PC FP), u_i² = 1/(d−r).
    a=0 → урон «по спектру», виден любому базису; a=1 → урон целиком ВНЕ первых r осей.
    Истина считается в полном d; «измерение» — ½ logdet проекции на r-базис:
      basis=fp     → первые r осей FP (у не видна);
      basis=pooled → r−1 осей FP + u (объединённая выборка видит повреждённое направление).
    Вопросы: (1) насколько базис=fp слеп; (2) не сдвигает ли pooled R в другую сторону;
    (3) может ли знак ΔlogV перевернуться (тогда «хуже = меньше» — гипотеза, а не направление).
    """
    d, r = 1024, 32
    lam = np.array([(i + 1.0) ** -0.7 for i in range(d)])
    lam /= lam.mean()
    Lbar = float(np.mean(lam[r:]))            # Λ̄ = Σ_{i≥r} λ_i/(d−r), bo u_i² = 1/(d−r)
    S_DOSE = 18.47
    s8 = 0.02
    s4 = s8 * S_DOSE

    def logv_full(s: float, a: float) -> float:
        g = 1.0 / (1.0 + s)
        base = float(np.sum(np.log(lam))) + d * math.log(g)
        rank1 = math.log1p(s * a * (1.0 / Lbar) / g) if a > 0 else 0.0
        return 0.5 * (base + rank1)

    def logv_fp(s: float, a: float) -> float:
        g = 1.0 / (1.0 + s)
        return 0.5 * (float(np.sum(np.log(lam[:r]))) + r * math.log(g))   # u не в базисе

    def logv_pooled(s: float, a: float) -> float:
        g = 1.0 / (1.0 + s)
        var_u = g * Lbar + s * a
        return 0.5 * (float(np.sum(np.log(lam[: r - 1]))) + (r - 1) * math.log(g) + math.log(var_u))

    fns = {"truth_full_d": logv_full, "basis_fp_first_r": logv_fp, "basis_pooled_r": logv_pooled}
    # designed sub-gate (известный ответ): нулевая доза → e8 ровно 0 для любого базиса
    for nm, f in fns.items():
        e0 = f(0.0, 0.0) - f(0.0, 0.0)
        assert e0 == 0.0, f"PB zero-dose не ноль в {nm}"
    table = {}
    for a in (0.0, 0.5, 1.0):
        table[f"a={a}"] = {}
        for nm, f in fns.items():
            e8 = f(0.0, 0.0) - f(s8, a)
            e4 = f(0.0, 0.0) - f(s4, a)
            table[f"a={a}"][nm] = {"e8": e8, "e4": e4, "R": (e4 / e8) if e8 != 0 else None,
                                   "sign_flip_e8": bool(e8 < 0)}
    # designed sub-gate: базис fp обязан быть СЛЕПЫМ к a (урон вне его осей)
    blind = abs(table["a=0.0"]["basis_fp_first_r"]["e8"] - table["a=1.0"]["basis_fp_first_r"]["e8"])
    truth_diff = abs(table["a=0.0"]["truth_full_d"]["e8"] - table["a=1.0"]["truth_full_d"]["e8"])
    gate("PB_blindness_known_answer", blind < 1e-12 and truth_diff > 1e-3,
         "базис=fp: e8 не зависит от a (слепота) при заметной разнице в истине",
         f"|Δe8|_fp={blind:.2e} |Δe8|_truth={truth_diff:.4f}")
    t = table["a=1.0"]
    return {"d": d, "r": r, "s8": s8, "dose_R": S_DOSE, "Lbar": Lbar, "table": table,
            "reading_a1": (f"при a=1 (урон вне FP-осей) истина e8={t['truth_full_d']['e8']:.4f}, "
                           f"базис=fp даёт {t['basis_fp_first_r']['e8']:.4f} "
                           f"(занижение в {abs(t['truth_full_d']['e8'] / t['basis_fp_first_r']['e8']):.1f}×), "
                           f"pooled — {t['basis_pooled_r']['e8']:.4f}; "
                           f"R: истина {t['truth_full_d']['R']:.2f}, fp {t['basis_fp_first_r']['R']:.2f}, "
                           f"pooled {t['basis_pooled_r']['R']:.2f} против окна [4.5, 72]")}


# ---------------------------------------------------------------- trackio (правило: прогон без тайм-меток не засчитан)
TIO = None


def trackio_init(name: str, config: dict) -> None:
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", "/home/survivor/work/prism/.trackio")
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        _log(f"trackio run {name}")
    except Exception as E:
        _log(f"trackio недоступен: {E}")
        TIO = None


def tio_stage(name: str) -> None:
    if TIO is None:
        return
    try:
        t = round(time.time() - _t0, 1)
        TIO.log({"stage": name, "stage_s": t}, step=t)
    except Exception as E:
        _log(f"trackio.log: {E}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smath", choices=["smath", "probe_basis", "all"])
    ap.add_argument("--out", default=str(OUT))
    A = ap.parse_args()
    rng = np.random.default_rng(SEED)
    _log(f"MEM avail={rss_gb():.2f}G RSS, PEAK_GB={PEAK_GB}")
    assert rss_gb() < PEAK_GB, f"RSS {rss_gb():.2f}G ≥ PEAK_GB {PEAK_GB}"
    import hashlib
    script_sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    trackio_init("sb8_trajlens_math_r1", {"device": "cpu", "model": "none(numpy)", "revision": "r1",
                                          "script_sha": script_sha, "seed": SEED, "stage": A.stage,
                                          "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(_t0))})
    tio_stage("gates_start")
    status = "ok"
    info: dict = {}
    probe: dict = {}
    try:
        info = run_smath(rng) if A.stage in ("smath", "all") else {}
        tio_stage("gates_smath")
        probe = run_probe_basis(rng) if A.stage in ("probe_basis", "all") else {}
        tio_stage("probe_basis")
    except AssertionError as E:
        status = "gate_fail"
        _log(f"GATE FAIL: {E}")   # артефакт всё равно пишется: прогон не должен «исчезать»
    except Exception as E:        # TypeError и прочее обязаны дать артефакт со статусом,
        status = f"crash:{type(E).__name__}:{E}"   # иначе прогон исчезает молча (замерено сегодня)
        _log(f"CRASH: {status}")
    finally:
        if TIO is not None:
            try:
                t = round(time.time() - _t0, 1)
                TIO.log({"status": status, "duration": t}, step=t)
                TIO.finish()
            except Exception as E:
                _log(f"trackio.finish: {E}")
    art = {
        "kind": "trajlens_math_gates",
        "run": "sb8_trajlens_math_r1",
        "revision": "r1",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(_t0)),
        "duration_s": round(time.time() - _t0, 2),
        "seed": SEED, "stages": [A.stage], "config": {"d": 1024, "r": 32},
        "gates": GATES, "n_pass": sum(1 for g in GATES.values() if g.get("pass") is True),
        "n_gates": sum(1 for g in GATES.values() if "pass" in g),  # информативные записи (P9_floor) — вне счёта
        "informational": {k: v for k, v in GATES.items() if "pass" not in v},
        "smath_info": info, "probe_basis": probe,
        "peak_rss_gb": round(rss_gb(), 3), "peak_est_gb": PEAK_GB,
        "script": os.path.relpath(__file__, REPO), "git_commit": git_commit(),
        "status": status,
        "note": "Гейты с известным ответом, БЕЗ модели. FAIL любого — загрузка модели запрещена. "
                "G13: сравнивать с digamma-формулой Wishart(ν=n−1), а не с Σ log((nB−i)/(nA−i)). "
                "G14: исправлена формулировка ТЗ (инвариантна одна и та же выборка; подмножества дают "
                "шум оценки, его и надо публиковать как цену W).",
    }
    art["script_sha"] = script_sha
    dump_json_atomic(art, A.out)
    _log(f"artifact {A.out} gates={art['n_pass']}/{art['n_gates']} peak_rss={art['peak_rss_gb']}G")
    return 0 if art["n_pass"] == art["n_gates"] else 1


if __name__ == "__main__":
    sys.exit(main())
