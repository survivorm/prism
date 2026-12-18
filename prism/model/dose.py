"""Оценщики дозы (dose estimators) линии E16s — dose-subtraction repair.

u_hat(x) — оценка урона дозы u = h_Q - h_F (postnorm state-space) по
статическим строкам; ремонт = h' = h - u_hat(h).

Источник (правило «повторяемое уносится в ядро», docs/RULES_CORE.md п.1):
побайтовое портирование блока оценщиков из
`experiments/e16/e16s_sb9_trajrepair_gen.py` (свежий верифицированный
экземпляр: исполнен в SB9 r1, артефакт results/E16s/sb9_trajrepair_gen_r1.json).
Все пять копий в `experiments/e16/e16s_{econ2,sb8_econ2,universal_metrics,
sb9_trajrepair_gen,sb9rf_gen}.py` побайтово идентичны между собой (diff
2026-12-17); dense-блок — копия `e16s_sb8_cand1.py` (fit L375-419,
solve_spd L133). TZ: docs/TZ_E16S_SB9_TRAJREPAIR.md §7 («Ядро»).

Known-answer тесты (ответы зафиксированы ДО данных): `tests/test_dose.py`.

Предусловие dtype: все опубликованные прогоны фитают на float64-данных
(`xf, uf = ...double()`); формулы перенесены побайтово, поведение на
float32-входе НЕ гарантируется и НЕ проверяется.

Torch-зависимый модуль — не входит в лёгкий бандл (Kaggle/TPU, CPU-only),
примечание в карте prism/review.md.
"""

from __future__ import annotations

import torch

__all__ = ["Bias", "Diag", "RankK", "DenseRidge", "solve_spd", "fit_dense", "dense_apply"]


class Bias:
    """u_hat(x) = c, c = mean_fit(u).  (D params)"""

    def fit(self, x, u):
        self.c = u.mean(0)
        return self

    def __call__(self, x):
        return self.c.expand_as(x)


class Diag:
    """u_hat(x) = d*x + c (с центрированием — не через 0).  (2D params)"""

    def fit(self, x, u):
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.d = (xc * (u - mu)).sum(0) / (xc * xc).sum(0).clamp_min(1e-30)
        self.c = mu - self.d * mx
        return self

    def __call__(self, x):
        return x * self.d + self.c


class RankK:
    """Поправка, ограниченная top-K собственными направлениями состояния.

    u_hat(x) = ((x-mx) @ P) @ A + c, P = top-K PC состояния.
    (K*D + K*K params)
    """

    def __init__(self, kmax=256, ridge=1e-6):
        self.kmax, self.ridge = kmax, ridge

    def fit(self, x, u):
        n = x.shape[0]
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.mx = mx
        Cxx = xc.T @ xc / n
        _, V = torch.linalg.eigh(Cxx)
        K = max(16, min(self.kmax, x.shape[1], n // 8))
        P = V[:, -K:]
        Cpp = P.T @ Cxx @ P
        self.P = P
        self.A = torch.linalg.solve(Cpp + self.ridge * torch.eye(K, dtype=torch.float64),
                                    P.T @ (xc.T @ (u - mu) / n))
        self.c = mu
        self.K = K
        return self

    def __call__(self, x):
        return ((x - self.mx) @ self.P) @ self.A + self.c


def solve_spd(G, rhs):
    """Cholesky-решение SPD-системы (dense ridge). Копия cand1 L133."""
    L = torch.linalg.cholesky(G)
    return torch.cholesky_solve(rhs, L)


def fit_dense(xf, uf, lam):
    """Дозе-ридж cand1 L375-419: u_hat(x) = x@B + b, нормальные уравнения
    (D+1)x(D+1), float64. Возвращает (B (D,D), b (D,))."""
    D = xf.shape[1]
    G = torch.zeros(D + 1, D + 1, dtype=torch.float64)
    G[0, 0] = float(xf.shape[0])
    G[0, 1:] = xf.sum(0)
    G[1:, 0] = xf.sum(0)
    G[1:, 1:] = xf.T @ xf
    rhs = torch.cat([uf.sum(0).unsqueeze(0), xf.T @ uf], 0)
    sc = float(G.diagonal()[1:].mean())
    G = G + lam * sc * torch.eye(D + 1, dtype=torch.float64)
    w = solve_spd(G, rhs)
    return w[1:].contiguous(), w[0]


def dense_apply(B, b, x):
    return x @ B + b


class DenseRidge:
    """u_hat(x) = x@B + b, ridge λ — тот же fit/__call__-интерфейс, что у
    Bias/Diag/RankK. Тонкая обёртка над `fit_dense`/`dense_apply`
    (поведение идентично функциям: B, b = fit_dense(x, u, lam))."""

    def __init__(self, lam: float = 0.1):
        self.lam = lam

    def fit(self, x, u):
        self.B, self.b = fit_dense(x, u, self.lam)
        return self

    def __call__(self, x):
        return dense_apply(self.B, self.b, x)
