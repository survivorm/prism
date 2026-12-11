#!/usr/bin/env python3
"""Минимальная воспроизводимость: почему residual ≠ 0 при идеальной карте.

Детерминированный fixture (без rng), D=4, обе алгебраически эквивалентные формы остатка
печатаются раздельно: E_a = Y − X − X·Δ  и  E_b = Y − X·(I+Δ). Если они расходятся —
дело не в матеметике скрипта, а в арифметике/порядке операций.
"""
import importlib.util as iu
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import prism_map as PM      # noqa: E402

_spec = iu.spec_from_file_location("h1mod", str(HERE / "e16s_sb5_h1_thin.py"))
H1 = iu.module_from_spec(_spec)
_spec.loader.exec_module(H1)

D, N = 4, 40


class Idx:
    def __init__(self, t):
        self.t = t

    def __getitem__(self, i):
        return self.t[i]


torch.manual_seed(0)
X = torch.randn(N, D, dtype=torch.float64)
Y = X.clone()
hQ, hF = Idx(X), Idx(Y)
folds = [{"test": torch.arange(j * N // 4, (j + 1) * N // 4)} for j in range(4)]
for f in folds:
    f.update(PM.fold_grams(hF, hQ, f["test"]))

Gd = sum(f["G"] for f in folds)
Bd = sum(f["B"] for f in folds)
I = torch.eye(D, dtype=torch.float64)
f0 = folds[0]
Gtr, Btr = Gd - f0["G"], Bd - f0["B"]
Delta = PM._solve(Gtr, Btr - Gtr, 1e-4)
A = Delta + I
print(f"‖Btr − Gtr‖ = {float((Btr - Gtr).norm()):.3e}   ‖Δ‖_F = {float(Delta.norm()):.3e}"
      f"   Δ==0? {bool((Delta == 0).all())}   A==I? {bool((A == I).all())}")

te = f0["test"]
Xc = hQ[te].double()
Yc = hF[te].double()
print(f"Xc==Yc? {bool((Xc == Yc).all())}   ‖Xc‖ = {float(Xc.norm()):.6e}")
E_a = Yc - Xc - Xc @ Delta
E_b = Yc - Xc @ A
print(f"‖E_a‖² = {float((E_a ** 2).sum()):.6e}   ‖E_b‖² = {float((E_b ** 2).sum()):.6e}")
print(f"E_a==E_b? {bool((E_a == E_b).all())}")

d = H1.per_direction(hF, hQ, folds, 1e-4)
print(f"per_direction: Σerr = {float(d['err'].sum()):.6e}  Σsig = {float(d['sig'].sum()):.6e}"
      f"  Σdmap = {float(d['dmap'].sum()):.6e}")
print(f"r2[:4] = {[round(float(v), 6) for v in d['r2'][:4]]}")
