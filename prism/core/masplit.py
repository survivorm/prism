"""MA-split cross-term machine C(k,W) + G8' identity (TZ T4.1-2 §2.1 D3).

Source: docs/TZ_T4_1_2_arch.md r2 D3; math = `pair_stats` of
experiments/t4/t4_1_cross.py (T4.1-1, artifact results/e64/T4_1_CROSS.json),
with ONE change per TZ r2 (review R1 Q4, accepted): the cos denominator uses
an explicit zero-row guard — cos(a,b) = <a,b>/(|a|*|b|) when |a|*|b| > 0, else
0.0 — instead of the `max(., 1e-12)` clamp. Mathematically exact per
TZ v1.6-1.2 F4 (cos -> 0 on zero rows) and avoids the G12 AP1 antipattern
(`max(.,1e-` in a denominator). On the published T4.1-1 data the clamp never
triggered (rows are unit-norm), so the guard is numerically equivalent to the
published implementation; the behavioral anchor pins that.

G8' identity: R = R_s + R_r + C holds EXACTLY (u = s + r by construction),
so the gate checks the arithmetic, not the data (formula = T4.1-1 g8_prime).

Behavioral anchor (TZ r2 §2.1 D3, review R1 F4): core `ma_cross_term` must
agree with T4.1-1 `pair_stats` on one fixed input (wiki_0 L23_u row-renorm,
W=16, k=1..24) to max|delta| < 1e-13 over all six fields — enforced by the
experiment script self-test, not by this module.

Known-answer (fixed BEFORE data, TZ r2 §2.1 D3): G8' relative residual < 1e-12
on random input; constant series => C == 0 for all k; zero series => all
statistics 0, no NaN/inf. Registered in prism/invariants.py::INVARIANTS.
"""
from __future__ import annotations

import numpy as np

from .field import smooth_ma

__all__ = ["ma_cross_term", "g8p_worst"]


def ma_cross_term(u: np.ndarray, W: int, kmax: int) -> dict[int, dict[str, float]]:
    """Per-k {R, R_s, R_r, C, C_dot, C_cos} for the split s = smooth_ma(u, W),
    r = u - s.

    Args:
        u: [T, D] float64; row-unit-norm applied by the CALLER (as in T4.1-1:
           row-renorm is a data-load step, not part of the machine).
        W: MA window (effective taps -(W//2-1)..+(W//2), erratum v1.6-1.4).
        kmax: lags k = 1..kmax.

    Returns: dict keyed by k; each value has R, R_s, R_r, C (sums),
    C_dot = C/(T-k), C_cos = per-pair cosine mean over both cross directions
    (zero rows contribute 0, see module docstring).
    """
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError(f"u must be [T, D], got shape {u.shape}")
    T = u.shape[0]
    if not (1 <= kmax < T):
        raise ValueError(f"kmax must be in [1, {T - 1}], got {kmax}")
    s = smooth_ma(u, W)
    r = u - s
    out: dict[int, dict[str, float]] = {}
    for k in range(1, kmax + 1):
        R = float(np.sum(u[:-k] * u[k:]))
        Rs = float(np.sum(s[:-k] * s[k:]))
        Rr = float(np.sum(r[:-k] * r[k:]))
        C = float(np.sum(s[:-k] * r[k:]) + np.sum(r[:-k] * s[k:]))
        dot1 = (s[:-k] * r[k:]).sum(axis=1)
        dot2 = (r[:-k] * s[k:]).sum(axis=1)
        n1 = np.linalg.norm(s[:-k], axis=1) * np.linalg.norm(r[k:], axis=1)
        n2 = np.linalg.norm(r[:-k], axis=1) * np.linalg.norm(s[k:], axis=1)
        # explicit zero-row guard (TZ r2, review R1 Q4): cos -> 0 where
        # the product of norms is 0; divide only where n > 0 (no max(.,eps)).
        c1 = np.where(n1 > 0.0, dot1 / np.where(n1 > 0.0, n1, 1.0), 0.0)
        c2 = np.where(n2 > 0.0, dot2 / np.where(n2 > 0.0, n2, 1.0), 0.0)
        ccos = float(c1.sum() + c2.sum()) / (T - k)
        out[k] = dict(R=R, R_s=Rs, R_r=Rr, C=C, C_dot=C / (T - k), C_cos=ccos)
    return out


def g8p_worst(u: np.ndarray, stats: dict[int, dict[str, float]],
              tol: float = 1e-12) -> tuple[float, dict[int, float]]:
    """G8' relative residual per k and its max (formula = T4.1-1 g8_prime):
    |R - R_s - R_r - C| / max(|R|,|R_s|,|R_r|,|C|,R(0)), R(0) = sum(u*u).
    The identity holds exactly for the split, so this checks the arithmetic.
    Raises nothing; the caller gates on tol (TZ r2 §3.2: worst < 1e-12/doc).
    """
    R0 = float(np.sum(np.asarray(u, dtype=np.float64) ** 2))
    worst = 0.0
    res: dict[int, float] = {}
    for k, v in stats.items():
        resid = abs(v["R"] - v["R_s"] - v["R_r"] - v["C"])
        denom = max(abs(v["R"]), abs(v["R_s"]), abs(v["R_r"]), abs(v["C"]), R0)
        rel = resid / denom if denom > 0 else 0.0
        res[k] = rel
        worst = max(worst, rel)
    return worst, res
