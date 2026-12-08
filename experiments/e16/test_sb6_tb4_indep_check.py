#!/usr/bin/env python3
"""Тесты TB4-REDUNDANCY (sb6_tb4_indep_check.py).

Проверяют не «похоже ли число», а что независимость путей настоящая:
  * рез по границам доков (офсет-баг, на котором уже падал r5);
  * ratio-of-totals тождественно = среднему по позициям (иначе B/C меряют не то, что A);
  * аналитический delta-SE совпадает с бутстрап-SE на синтетике с ICC>0 (иначе (C) —decoratio);
  * scipy-путь даёт CI, согласованный с ручным циклом (контракт vectorized/paired не нарушен);
  * позиционный SE МЕЛЬШЕ докового ровно тогда, когда есть доковый случайный эффект — т.е.
    чувствительный контроль реально различает оси кластеризации, а не всегда «проходит».
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sb6_tb4_indep_check as M  # noqa: E402


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def _mk(n_docs=40, seed=0, icc=0.05):
    """Синтетика с доковым случайным эффектом: Δ_i = μ + u_i + ε, u_i ~ N(0, icc·σ)."""
    rng = np.random.default_rng(seed)
    lens = rng.integers(18, 62, size=n_docs)
    base, other = [], []
    for i, L in enumerate(lens):
        u = rng.normal(0, math.sqrt(icc))
        base.append(rng.normal(0.5, 0.2, size=L))
        other.append(rng.normal(0.5 - (0.04 + u), 0.2, size=L))
    return np.concatenate(base), np.concatenate(other), [int(x) for x in lens]


def test_doc_sums_cuts_exact():
    b, o, dp = _mk(7, seed=1)
    S, O, L = M.doc_sums(b.tolist(), o.tolist(), dp)
    off = 0
    for i, d in enumerate(dp):
        assert _close(S[i], sum(b[off:off + d])), (i, S[i])
        assert _close(O[i], sum(o[off:off + d])), (i, O[i])
        assert L[i] == d
        off += d
    assert off == len(b)


def test_doc_sums_rejects_bad_coverage():
    b, o, dp = _mk(5, seed=2)
    try:
        M.doc_sums(b.tolist(), o.tolist(), dp[:-1])       # покрыли не все позиции
    except AssertionError as e:
        assert "рез не по границам" in str(e)
    else:
        raise AssertionError("недокументальный хвост обязан был утонуть в assert")


def test_ratio_of_totals_identity():
    """ratio-of-totals по документам == среднее по позициям. Иначе B/C проверяют не тот оценщик."""
    b, o, dp = _mk(23, seed=3)
    S, O, L = M.doc_sums(b.tolist(), o.tolist(), dp)
    r = float(M.stat_ratio(S, O, L))
    direct = float((b - o).mean())
    assert _close(r, direct, 1e-12), (r, direct)


def test_delta_se_matches_bootstrap_se():
    """(C) аналитика против ручного кластерного бутстрапа — два разных источника дисперсии."""
    b, o, dp = _mk(120, seed=4, icc=0.05)
    S, O, L = M.doc_sums(b.tolist(), o.tolist(), dp)
    rng = np.random.default_rng(7)
    k = S.size
    draws = [float(M.stat_ratio(S[idx], O[idx], L[idx]))
             for idx in (rng.integers(0, k, size=k) for _ in range(4000))]
    se_boot = float(np.std(draws, ddof=1))
    se_delta = M.se_delta_ratio(S, O, L)
    rel = abs(se_delta - se_boot) / se_boot
    assert rel < 0.10, (se_delta, se_boot, rel)


def test_delta_se_larger_than_iid_when_icc_positive():
    """Смысл кластеризации: при ICC>0 доковой SE обязан быть больше позиционного."""
    b, o, dp = _mk(80, seed=5, icc=0.08)
    S, O, L = M.doc_sums(b.tolist(), o.tolist(), dp)
    se_doc = M.se_delta_ratio(S, O, L)
    se_pos = M.se_positions_iid(b.tolist(), o.tolist())
    assert se_doc > 1.1 * se_pos, (se_doc, se_pos)


def test_delta_se_equals_iid_when_no_doc_effect():
    """Предельный случай: ICC=0 ⇒ доковая и позиционная кластеризации дают одну и ту же SE."""
    rng = np.random.default_rng(11)
    dp = [40] * 30
    b = rng.normal(0.5, 0.2, size=sum(dp))
    o = rng.normal(0.46, 0.2, size=sum(dp))
    S, O, L = M.doc_sums(b.tolist(), o.tolist(), dp)
    # при равных длинах доков ratio-of-totals = среднее, и доковая SE = позиционной точности
    se_doc = M.se_delta_ratio(S, O, L)
    se_pos = M.se_positions_iid(b.tolist(), o.tolist())
    assert abs(se_doc - se_pos) / se_pos < 0.05, (se_doc, se_pos)


def test_scipy_ci_agrees_with_manual_loop():
    """Контракт scipy (vectorized + paired + kwarg axis) против ручного цикла по тому же числу."""
    b, o, dp = _mk(60, seed=6, icc=0.05)
    S, O, L = M.doc_sums(b.tolist(), o.tolist(), dp)
    lo_s, hi_s, se_s = M.boot_scipy(S, O, L, nboot=6000, seed=99)
    rng = np.random.default_rng(123)
    k = S.size
    draws = np.array([float(M.stat_ratio(S[idx], O[idx], L[idx]))
                      for idx in (rng.integers(0, k, size=k) for _ in range(6000))])
    lo_m, hi_m = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    w = hi_m - lo_m
    assert abs(lo_s - lo_m) < 0.15 * w and abs(hi_s - hi_m) < 0.15 * w, (lo_s, hi_s, lo_m, hi_m)
    assert abs(se_s - float(draws.std(ddof=1))) / float(draws.std(ddof=1)) < 0.10


def test_zero_control_identical_arrays():
    b, _, dp = _mk(30, seed=8)
    S, O, L = M.doc_sums(b.tolist(), b.tolist(), dp)
    assert float(M.stat_ratio(S, O, L)) == 0.0
    lo, hi, se = M.boot_scipy(S, O, L, nboot=500, seed=5)
    assert lo == hi == se == 0.0


def test_positions_iid_se_is_plain_mean_se():
    x = np.array([0.1, -0.2, 0.3, 0.0, 0.4])
    assert _close(M.se_positions_iid((x + 1).tolist(), x.tolist()),
                  float(np.std(np.ones(5), ddof=1) / math.sqrt(5)))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for f in fns:
        try:
            f()
            print(f"ok   {f.__name__}")
        except Exception as e:
            fails += 1
            print(f"FAIL {f.__name__}: {type(e).__name__}: {e}")
    print(f"{len(fns) - fails}/{len(fns)} passed")
    raise SystemExit(1 if fails else 0)
