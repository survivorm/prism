#!/usr/bin/env python
"""Раунд 4 — решающие проверки трёх споров:
(1) D-множитель в var: дискриминатор — один и тот же спектр/σ²/n при D=2 и D=40
    (D входит в сумму по столбцам карты, значит E‖Â‖² ∝ D; вопрос — есть ли он ещё и в формуле);
(2) bounded-influence (Krasker–Welsch) против Huber на bad leverage: вес выброса;
(3) 4.5: есть ли konfiguracja, где сжатие недиагоналей РЕАЛЬНО раздувает eff.rank."""
import math
import numpy as np

# ---------- (1) ДИСКРИМИНАТОР D ----------
print("=== (1) var: E‖Â‖² при A★=0, один спектр/σ²/n, D=2 vs D=40 ===")
spec = np.array([4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.1])
lam, sig2, n, reps = 0.8, 0.05, 3000, 300
for D in (2, 40):
    g = np.resize(spec, D) if D <= len(spec) else np.tile(spec, D // len(spec) + 1)[:D]
    mc = []
    for r in range(reps):
        rg = np.random.default_rng(1000 + r)
        X = rg.normal(0, 1, (n, D)) * np.sqrt(g)        # фиксированный спектр ковариации
        XtX = X.T @ X
        ev = np.linalg.eigvalsh(XtX)[::-1]
        w = ev / (ev + lam)
        Y = rg.normal(0, math.sqrt(sig2), (n, D))       # A★ = 0
        A = np.linalg.solve(XtX + lam * np.eye(D), X.T @ Y)
        mc.append(float((A ** 2).sum()))
    mc = float(np.mean(mc))
    f_noD = float((sig2 * w ** 2 / ev).sum())
    # E‖Â‖² = Σ_j Σ_i w_i²σ²/ev_i = D × (Σ_i w_i²σ²/ev_i), т.к. суммируем по D столбцам
    f_with_D = D * f_noD
    print(f"  D={D:<3} MC={mc:.5f}  Σ_i(σ²w²/g)={f_noD:.5f}  D·Σ_i={f_with_D:.5f}  "
          f"⇒ формула для E‖Â‖²: {'D·Σ (как у ревьюера)' if abs(mc-f_with_D)<abs(mc-f_noD) else 'Σ без D'}",
          flush=True)
print("  примечание: R_Frob = Σ_i[(1−w)²δ² + var_i], где var_i уже суммирует по столбцам ⇒ D законен;"
      " MSE_на_направление = σ²w²/g без D ⇒ regret-отношение инвариантно к этому выбору.", flush=True)

# ---------- (2) Krasker–Welsch vs Huber на bad leverage ----------
print("\n=== (2) KW bounded-influence против Huber (bad leverage) ===")
rg = np.random.default_rng(3)
n2 = 400
Xd = rg.normal(0, 1, (n2, 2)); bt = np.array([1.0, 2.0])
Yd = Xd @ bt + rg.normal(0, .1, n2)
Xd = np.hstack([Xd, np.ones((n2, 1))]); bt3 = np.array([1.0, 2.0, 0.0])
xo = np.array([30.0, 0.5]); Xc = np.vstack([np.append(xo, 1.0), Xd])
Yc = np.concatenate([[float(xo @ bt[:2] + 10.0)], Yd])     # off-line: y не на линии
def ols(Xa, Ya): return np.linalg.lstsq(Xa, Ya, rcond=None)[0]
def huber(Xa, Ya, iters=60, c=1.345):
    b = ols(Xa, Ya); ww = np.ones(len(Ya))
    for _ in range(iters):
        r = Ya - Xa @ b
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = r / (c * s); ww = np.where(np.abs(u) <= 1, 1.0, 1.0 / np.maximum(np.abs(u), 1e-12))
        W = np.sqrt(ww)[:, None]; b = ols(Xa * W, Ya.ravel() * W.ravel())
    return b, ww
def kw(Xa, Ya, iters=60, c=2.5):
    """Krasker–Welsch (оценка через взвешенный LS с w=(c/‖z‖)², z-скейлинг по COV):
       итеративно w_i = min(1, (c/‖(x_i−x̄, y_i−ȳ)/scale‖)²) — bounded influence по x и y."""
    b = ols(Xa, Ya)
    for _ in range(iters):
        z = np.column_stack([Xa @ b - Ya, Xa - Xa.mean(0)])       # residual + x-уклон
        sc = 1.4826 * np.median(np.abs(z - np.median(z, 0)), 0) + 1e-12
        u = np.linalg.norm(z / sc, axis=1)
        ww = np.minimum(1.0, (c / np.maximum(u, 1e-12)) ** 2)
        W = np.sqrt(ww)[:, None]
        b = ols(Xa * W, Ya.ravel() * W.ravel())
    return b, ww
b_clean = ols(Xd, Yd)
ls = ols(Xc, Yc); hb, wh = huber(Xc, Yc); kb, wk = kw(Xc, Yc)
H = Xc @ np.linalg.solve(Xc.T @ Xc, Xc.T); hj = float(H[0, 0])
print(f"  leverage h_11={hj:.3f}; baseline LS на чистых ‖β̂−β‖={np.linalg.norm(b_clean-bt3):.4f}")
print(f"  сдвиг относительно CLEAN-фита:  LS={np.linalg.norm(ls-b_clean):.4f}  "
      f"Huber={np.linalg.norm(hb-b_clean):.4f}  KW={np.linalg.norm(kb-b_clean):.4f}")
print(f"  вес выброса: Huber={wh[0]:.4f} (не подавлен по x)  KW={wk[0]:.4f} (подавлен по x)")

# ---------- (3) eff.rank после сжатия: поиск реальной konfiguracji ----------
print("\n=== (3) сжатие недиагоналей: раздувание eff.rank ===")
def erank(A):
    p = np.clip(np.linalg.eigvalsh(A), 1e-12, None); p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))
rg = np.random.default_rng(5)
for trial in range(4):
    d = 6
    M0 = rg.normal(0, 1, (d, d)); G = M0 @ M0.T
    G = G / np.trace(G) * d
    band = np.array([[abs(i - j) <= 1 for j in range(d)] for i in range(d)], dtype=float)
    Gb = G * band
    mn_b = float(np.linalg.eigvalsh(Gb).min())
    thr = np.median(np.abs(G - np.diag(np.diag(G))))
    Gt = G * ((np.abs(G) > thr) | np.eye(d, dtype=bool))
    mn_t = float(np.linalg.eigvalsh(Gt).min())
    print(f"  #{trial}: λ_min(G)={np.linalg.eigvalsh(G).min():.4f} eff={erank(G):.3f} | "
          f"band: λ_min={mn_b:+.4f}{' (PSD сломана)' if mn_b<0 else ''} eff="
          f"{erank(Gb) if mn_b>0 else float('nan'):.3f} | "
          f"threshold: λ_min={mn_t:+.4f}{' (PSD сломана)' if mn_t<0 else ''} eff={erank(Gt):.3f}",
          flush=True)
