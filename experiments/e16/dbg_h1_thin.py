#!/usr/bin/env python3
"""Диагностика: почему err_j ≠ 0 при Y = X ( гейт test_e16s_sb5_h1_thin.py, кейс 3).

Шаги: (1) Δ должен быть 0; (2) E должен быть 0; (3) err/sig совпадают ⇒ карта не та.
Пишет числа, ничего не чинит.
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

D, N = 32, 1200


class Idx:
    def __init__(self, t):
        self.t = t

    def __getitem__(self, i):
        return self.t[i]


torch.manual_seed(0)
g = torch.cat([torch.full((D // 2,), 1e-4), torch.full((D // 2,), 1.0)])
X = torch.randn(N, D, dtype=torch.float64) * g.sqrt()
Y = X.clone()
hQ, hF = Idx(X), Idx(Y)
folds = [{"test": torch.arange(j * N // 4, (j + 1) * N // 4)} for j in range(4)]
for f in folds:
    f.update(PM.fold_grams(hF, hQ, f["test"]))

G = sum(f["G"] for f in folds)
B = sum(f["B"] for f in folds)
I = torch.eye(D, dtype=torch.float64)
print(f"‖B − G‖_F = {float((B - G).norm()):.6e}   ‖G‖_F = {float(G.norm()):.6e}"
      f"   отнош = {float((B - G).norm()) / float(G.norm()):.3e}")
for lam in (1e-4, 1e-6):
    lam_abs = PM._lam_abs(G, lam)
    dmap_all = 0.0
    for f in folds:
        A = PM._solve(G - f["G"], (B - f["B"]) - (G - f["G"]), lam) + I
        dmap_all += float(((A - I) ** 2).sum())
        te = f["test"]
        E = hF[te].double() - hQ[te].double() @ (A - I)
        print(f"  λ_rel={lam}: λ_abs={lam_abs:.3e} Σ‖Δ‖²={dmap_all:.6e} "
              f"Σ‖E‖²(фолд)={float((E ** 2).sum()):.6e}  Σ‖X_te‖²={float((hQ[te].double() ** 2).sum()):.6e}")

# явная проверка: что даёт _solve на нулевой правой части
Z = torch.zeros(D, D, dtype=torch.float64)
print("‖_solve(G, 0, λ)‖ =", float(PM._solve(G, Z, 1e-4).norm()))
print("_lam_abs(G,1e-4) =", PM._lam_abs(G, 1e-4), " tr(G)/D =", float(G.diagonal().sum()) / D)

d = H1.per_direction(hF, hQ, folds, 1e-4)
print(f"\nper_direction: Σerr={float(d['err'].sum()):.6e}  Σsig={float(d['sig'].sum()):.6e}"
      f"  Σdmap={float(d['dmap'].sum()):.6e}")
print(f"  dmap (энергия Δ) должна быть 0 при Y=X: max={float(d['dmap'].max()):.3e}")

# --- КТО такие hF[te] и hQ[te]?
te = folds[0]["test"]
a = hF[te].double(); b = hQ[te].double()
print(f"\nhF[te] type={type(a)} shape={tuple(a.shape)} dtype={a.dtype}")
print(f"hQ[te] type={type(b)} shape={tuple(b.shape)} dtype={b.dtype}")
print(f"‖hF[te] − hQ[te]‖ = {float((a-b).norm()):.6e}   все равны? {bool((a==b).all())}")
print(f"X[te] vs Y[te]:  равны? {bool((X[te]==Y[te]).all())}")
E = a - b @ (torch.zeros(D, D, dtype=torch.float64))
print(f"‖E‖²={float((E**2).sum()):.6e}  ‖a‖²={float((a**2).sum()):.6e}")

# --- реплика цикла per_direction, построчно
Gd, Bd = sum(f["G"] for f in folds), sum(f["B"] for f in folds)
gv, V = torch.linalg.eigh(Gd)
Id = torch.eye(D, dtype=torch.float64)
for f in folds[:1]:
    A = PM._solve(Gd - f["G"], (Bd - f["B"]) - (Gd - f["G"]), 1e-4) + Id
    Delta = A - Id
    te = f["test"]; idx = te[0:300]
    Xc = hQ[idx].double(); Yc = hF[idx].double()
    print(f"\nreplica: ‖Delta‖_F={float(Delta.norm()):.6e}  max|Delta|={float(Delta.abs().max()):.6e}")
    print(f"  ‖Xc@Delta‖={float((Xc@Delta).norm()):.6e}   ‖Yc‖={float(Yc.norm()):.6e}")
    E1 = Yc - Xc @ Delta
    E2 = Yc - Xc @ A
    print(f"  ‖E(Y−XΔ)‖²={float((E1**2).sum()):.6e}   ‖E(Y−XA)‖²={float((E2**2).sum()):.6e}")
    print(f"  Yc==Xc? {bool((Yc==Xc).all())}   A==I? {bool((A==Id).all())}")

# --- микро-тест операции: X @ 0 и вычитание, fp64, CPU
print("\n=== микро-тест fp64 matmul/вычитание ===")
Xs = torch.arange(6, dtype=torch.float64).reshape(2, 3) + 1.0
Z = torch.zeros(3, 3, dtype=torch.float64)
print("Xs =", Xs.tolist())
print("Xs@Z =", (Xs @ Z).tolist(), " нули?", bool((Xs @ Z == 0).all()))
print("Xs - Xs@Z == Xs ?", bool(((Xs - Xs @ Z) == Xs).all()))
big = torch.randn(300, 32, dtype=torch.float64)
Z32 = torch.zeros(32, 32, dtype=torch.float64)
r = big - big @ Z32
print(f"big: ‖r‖={float(r.norm()):.6e}  ‖big‖={float(big.norm()):.6e}  равны? {bool((r==big).all())}")
print("threads =", torch.get_num_threads())
r2 = big.clone()
r2 -= big @ Z32
print(f"через -= : ‖r2‖={float(r2.norm()):.6e}  равны? {bool((r2==big).all())}")

print("\n=== реплика с печатью слагаемых ===")
for f in folds[:1]:
    A = PM._solve(Gd - f["G"], (Bd - f["B"]) - (Gd - f["G"]), 1e-4) + Id
    Delta = A - Id
    te = f["test"]
    Xc = hQ[te].double(); Yc = hF[te].double()
    XD = Xc @ Delta
    E1 = Yc - XD
    print(f"  ‖Yc‖={float(Yc.norm()):.6e} ‖Xc‖={float(Xc.norm()):.6e} ‖XD‖={float(XD.norm()):.6e}")
    print(f"  ‖E1‖={float(E1.norm()):.6e}  E1==Yc? {bool((E1==Yc).all())}  E1==0? {bool((E1==0).all())}")
    print(f"  Yc is Xc? {Yc.data_ptr()==Xc.data_ptr()}  Yc==Xc? {bool((Yc==Xc).all())}")
    print(f"  Delta.dtype={Delta.dtype} Xc.dtype={Xc.dtype} contiguous={Xc.is_contiguous()},{Delta.is_contiguous()}")
    E3 = Yc - Xc
    print(f"  ‖Yc−Xc‖={float(E3.norm()):.6e}")
    E4 = Yc - (Xc @ Delta.contiguous())
    print(f"  ‖Yc − Xc@Δcontig‖={float(E4.norm()):.6e}")
    print(f"  Δ из _solve: это копия или view? storage_offset={Delta.storage_offset()} stride={Delta.stride()[:2]}")
