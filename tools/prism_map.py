#!/usr/bin/env python
"""prism_map — переиспользуемая математика переноса Q→F (дельта/чорд-карта) + интервенция среза.

Один источник истины для SB3a/SB4/SB5 и будущих depth-transfer экспериментов (вынесено из heredoc
по требованию оператора 04.12: повторяющуюся математику — в ./tools модуль, оттестировать 1 раз).

Ключевой факт (прецедент 04.12, стоил прогона): решать надо ДЕНЬТУ
    Δ̂ = (G_tr+λI)⁻¹ (B_tr−G_tr),   A = Δ̂ + I,   применение pred = h @ A
а НЕ абсолютную A_abs = (G_tr+λI)⁻¹ B_tr. Алгебраически A == A_abs, но residual-stream Gram сильно
вырождена (deff≈7 при D=1024) ⇒ абсолютное решение неустойчиво ДАЖЕ в fp64 (r2→0.07), а дельта
(малая цель B_tr−G_tr) устойчива (r2≈1). Ловится тестом test_chord_stable_vs_absolute.

Gram/solve — float64. Матрица карты остаётся [D,D]; применение к активации — slice_transform (тест).
"""
from __future__ import annotations
import math
import torch

LAM_REL = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)   # chord-сетка (= LAM_GRID_REL sb2_sweep)


def _lam_abs(A, lam_rel):
    return float(lam_rel * A.diagonal().mean())


def _solve(At, Bt, lam_rel):
    I = torch.eye(At.shape[0], dtype=At.dtype)
    return torch.linalg.solve(At + _lam_abs(At, lam_rel) * I, Bt)


def fold_grams(hF, hQ, te):
    """Test-грамма фолда (fp64): G=⟨h_Q⟩, B=⟨h_Q,h_F⟩, sst=‖h_F(te)‖² (как sb3a.fold_grams)."""
    hf, hq = hF[te].double(), hQ[te].double()
    return {"G": hq.T @ hq, "B": hq.T @ hf, "sst": float((hf ** 2).sum())}


def sse_gramm(A, G_k, B_k, sst_k):
    """SSE_k(A)=||Y-XA||^2 = sst - 2 tr(A^T B) + tr(A^T G A) (сверено с прямым ||h@A-h_F||^2)."""
    return sst_k - 2.0 * float((A * B_k).sum()) + float((A.T * (G_k @ A).T).sum())


def chord_fit(fold_Gs, lam_grid=LAM_REL):
    """fold_Gs: list {G,B,sst} (test-граммы; Σ = полный Gram). Дельта-карта per fold + λ по pooled-LOO-R².
    Возврат (list[A_i:(D,D) fp64], best_lam, r2_loo_best). A применяется как h @ A."""
    G = sum(f["G"] for f in fold_Gs)
    B = sum(f["B"] for f in fold_Gs)
    sst = sum(f["sst"] for f in fold_Gs)
    I = torch.eye(G.shape[0], dtype=torch.float64)
    grid = {}
    for lam in lam_grid:
        sse = 0.0
        for f in fold_Gs:
            gtr = G - f["G"]; btr = B - f["B"]
            sse += sse_gramm(_solve(gtr, btr - gtr, lam) + I, f["G"], f["B"], f["sst"])
        grid[lam] = 1.0 - sse / sst if sst > 0 else float("nan")
    best = max(grid, key=lambda k: grid[k] if math.isfinite(grid[k]) else -1e9)
    A = [_solve(G - f["G"], (B - f["B"]) - (G - f["G"]), best) + I for f in fold_Gs]
    return A, float(best), grid[best]


def slice_transform(z, idx, M):
    """Замена строкового среза idx (slice, длины n) в z[B,T,D].
    M=[D,D] карта -> z[:,idx] @ M^T (трансформация); M=[n,D] (n!=D) -> подстановка как есть (oracle).
    Остальные позиции побитово равны. Одна точка истины интервенции (unit-test фиксирует)."""
    zs = z[:, idx]                       # [B, n, D]
    n = zs.shape[1]
    D = z.shape[-1]
    Mm = M.to(z.dtype)
    if Mm.dim() == 2 and Mm.shape[0] == D and Mm.shape[1] == D and n != D:
        zt = zs @ Mm.T                   # карта [D,D]
    elif Mm.dim() == 2 and Mm.shape[0] == n and Mm.shape[1] == D:
        zt = Mm.unsqueeze(0).expand(z.shape[0], -1, -1)   # oracle-векторы
    elif Mm.dim() == 2 and Mm.shape[0] == D and Mm.shape[1] == D:
        zt = zs @ Mm.T                   # n==D: трактуем как карту (oracle с n==D редок)
    else:
        raise ValueError("slice_transform: M shape " + str(tuple(Mm.shape)) + " not (D,D) nor (n,D)")
    start = idx.start or 0
    parts = []
    if start > 0:
        parts.append(z[:, :start])
    parts.append(zt)
    end = start + n
    if end < z.shape[1]:
        parts.append(z[:, end:])
    return torch.cat(parts, dim=1)


def distance_matched_null(W, Q):
    """null = I + (W-I)@Q, Q ортогональная => ||null-I||_F == ||W-I||_F (тот же операторный масштаб)."""
    I = torch.eye(W.shape[0], dtype=W.dtype, device=W.device)
    return I + (W - I) @ Q


def isometric(Q):
    """max|Q^T Q - I| (0 ⇒ точно ортогональная)."""
    return float((Q.T @ Q - torch.eye(Q.shape[0], dtype=Q.dtype, device=Q.device)).abs().max())
