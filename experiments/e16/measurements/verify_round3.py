#!/usr/bin/env python
"""Раунд 3: (1) точная верификация var-формулы (без путаницы с bias),
(2) честный bad-leverage эксперимент (leverage считается явно),
(3) 4.5 «выравнивание спектра» — рабочим порогом маски."""
import math
import numpy as np
rng = np.random.default_rng(11)

# ---------- (1) var без D, отдельным чистым прогоном ----------
D, n, lam, sig2 = 30, 2000, 0.8, 0.05
g = np.sort(rng.uniform(0.05, 4.0, D))[::-1]
X = rng.normal(0, 1, (n, D)) * np.sqrt(g)
XtX = X.T @ X
ev = np.linalg.eigvalsh(XtX)[::-1]
w_emp = ev / (ev + lam)
var_formula_noD = float((sig2 * w_emp ** 2 / ev).sum())
var_formula_D = D * var_formula_noD
Y0 = X @ np.zeros((D, D))                      # A★=0 ⇒ Â unbiased* ⇒ E‖Â‖² = var
acc = []
for _ in range(200):
    Y = rng.normal(0, math.sqrt(sig2), (n, D))
    acc.append(np.linalg.solve(XtX + lam * np.eye(D), X.T @ Y))
acc = np.stack(acc)
mc_var = float((acc ** 2).sum(axis=(1, 2)).mean())     # = E‖Â−EÂ‖² ≈ E‖Â‖² при A★=0
print(f"(1) MC E‖Â‖² (A★=0) = {mc_var:.5f}")
print(f"    σ²Σw²/g = {var_formula_noD:.5f}   D·σ²Σw²/g = {var_formula_D:.5f}")
print(f"    ⇒ множитель D: {'ЛИШНИЙ (формула ревьюера завышает в D раз)' if abs(mc_var-var_formula_noD)<abs(mc_var-var_formula_D) else 'ВЕРЕН'}",
      flush=True)

# ---------- (2) bad leverage: leverage считаем явно, сравнение по нормированному сдвигу ----------
n2, dd = 400, 2
Xd = rng.normal(0, 1, (n2, dd)); bt = np.array([1.0, 2.0])
Yd = Xd @ bt + rng.normal(0, .1, n2)
Xd = np.hstack([Xd, np.ones((n2, 1))]); bt3 = np.array([1.0, 2.0, 0.0])
H = Xd @ np.linalg.solve(Xd.T @ Xd, Xd.T)
h = np.diag(H)
def huber_irls(Xa, Ya, iters=50, c=1.345):
    b = np.linalg.lstsq(Xa, Ya, rcond=None)[0]
    ww = np.ones(len(Ya))
    for _ in range(iters):
        r = Ya - Xa @ b
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = r / (c * s)
        ww = np.where(np.abs(u) <= 1, 1.0, 1.0 / np.maximum(np.abs(u), 1e-12))
        W = np.sqrt(ww)[:, None]
        b = np.linalg.lstsq(Xa * W, Ya.ravel() * W.ravel(), rcond=None)[0]
    return b, ww, r, s
b0 = np.linalg.lstsq(Xd, Yd, rcond=None)[0]
print(f"(2) baseline ‖β̂−β‖: LS={np.linalg.norm(b0-bt3):.4f}", flush=True)
for name, xi, yi in [("on-line  (x=30σ, y=βᵗx)", np.array([30., 0.5, 1.]), None),
                     ("off-line (x=30σ, y=βᵗx+10)", np.array([30., 0.5, 1.]), 10.0),
                     ("vertical (x обычный, y+60)", None, 60.0)]:
    Xc, Yc = Xd.copy(), Yd.copy()
    j = 0 if xi is not None else 5
    if xi is not None:
        Xc[j] = xi; Yc[j] = float(xi @ bt3) + (yi or 0.0)
    else:
        Yc[j] = Yd[j] + yi
    Hc = Xc @ np.linalg.solve(Xc.T @ Xc, Xc.T); hj = float(Hc[j, j])
    ls = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    rb, wrb, r, s = huber_irls(Xc, Yc)
    print(f"    {name:<30} h_jj={hj:.3f}  сдвиг LS={np.linalg.norm(ls-b0):.4f} "
          f"Huber={np.linalg.norm(rb-b0):.4f}  w_hub(выброс)={wrb[j]:.4f}  "
          f"|r_j|/(1.345s)={abs(r[j])/(1.345*s):.1f}", flush=True)

# ---------- (3) 4.5: маска, которая РЕАЛЬНО обнуляет мелкие недиагонали ----------
def erank(A):
    p = np.clip(np.linalg.eigvalsh(A), 1e-12, None); p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))
G = np.array([[5.0, 4.90, 0.02], [4.90, 5.0, 0.03], [0.02, 0.03, 0.4]])
print(f"(3) G λ={np.round(np.linalg.eigvalsh(G)[::-1],4)} eff.rank={erank(G):.4f}")
for thr in (0.0, 0.05, 0.1):
    Msk = (np.abs(G) > thr) | np.eye(3, dtype=bool)
    Gc = G * Msk
    mn = float(np.linalg.eigvalsh(Gc).min())
    er = erank(Gc) if mn > 0 else float('nan')
    print(f"    thr={thr}: обнулено элементов={int((~Msk).sum())}, λ_min={mn:+.4f}, "
          f"eff.rank={er if er==er else 'nan (не PSD)'}", flush=True)
