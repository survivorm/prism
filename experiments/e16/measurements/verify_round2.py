#!/usr/bin/env python
"""Раунд 2: уточнение спорных пунктов. Проверяется (a) формула ревьюера §2.1/2.2,
(b) df-трейсер корректно, (c) 4.5-контрпример ревьюера «G=I ⇒ G∘M=M», (d) bad-leverage
против Huber-IRLS в корректной постановке (off-line leverage)."""
import math
import numpy as np
rng = np.random.default_rng(7)

# ---------- (a) var: есть ли множитель D? ----------
D, n, lam, sig2 = 30, 3000, 0.8, 0.05
g = np.sort(rng.uniform(0.05, 4.0, D))[::-1]
w = g / (g + lam)
d2 = rng.uniform(0.05, 0.9, D)          # δ_i² = ||Δ_i||² (строки в базисе G)
Delta = np.zeros((D, D))
for i in range(D):
    Delta[i, i] = math.sqrt(d2[i])      # симметричный случай, Δ = A★ (A0=0)
mc_b, mc_v, reps = 0.0, 0.0, 300
for _ in range(reps):
    X = rng.normal(0, 1, (n, D)) * np.sqrt(g)
    Y = X @ Delta + rng.normal(0, math.sqrt(sig2), (n, D))
    A = np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y)
    # bias-часть: среднее по MC; var-часть: разброс вокруг MC-среднего
    mc_b += float((((A - Delta) ** 2).sum()))
mc_mean = mc_b / reps
# точная дисперсия: var = tr(Cov(vec Â)) = σ² Σ_i w_i²/g_i  (D множителей НЕТ)
var_noD = float((sig2 * w ** 2 / g).sum())
var_D = D * var_noD
# MC-дисперсия отдельным прогоном
acc = []
for _ in range(reps):
    X = rng.normal(0, 1, (n, D)) * np.sqrt(g)
    Y = X @ Delta + rng.normal(0, math.sqrt(sig2), (n, D))
    acc.append(np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y))
acc = np.stack(acc); mc_var = float(((acc - acc.mean(0)) ** 2).sum(axis=(1, 2)).mean())
bias_sq_exact = float((((lam / (g + lam)) ** 2) * d2).sum())
print(f"(a) bias² exact={bias_sq_exact:.4f}   MC(bias²+var)={mc_mean:.4f}")
print(f"    var: σ²Σw²/g={var_noD:.4f}  vs  MC-disp={mc_var:.4f}  vs  D·σ²Σw²/g={var_D:.4f}")
print(f"    вывод: множитель D в var {'ЛИШНИЙ' if abs(mc_var-var_noD) < abs(mc_var-var_D) else 'НУЖЕН'}",
      flush=True)

# ---------- (b) df: эмпирический tr(S) на той же выборке ----------
X = rng.normal(0, 1, (n, D)) * np.sqrt(g)
XtX = X.T @ X
ev = np.linalg.eigvalsh(XtX)[::-1]
S = np.linalg.solve(XtX + lam * np.eye(D), XtX)
trS = float(np.trace(S))
w_emp = ev / (ev + lam)
print(f"(b) tr(S)={trS:.4f}  Σ_i ev_i/(ev_i+λ)={w_emp.sum():.4f}  "
      f"Σ_i g_i/(g_i+λ)={w.sum():.4f}  D·tr(S)={D*trS:.2f}", flush=True)
# эмпирическая проверка «df = насколько фит ближе к данным, чем Y»:
Y = rng.normal(0, 1, (n, D))
F = X @ np.linalg.solve(XtX + lam * np.eye(D), X.T @ Y)
print(f"    ⟨Y−F, Y⟩/‖Y‖²={float(((Y-F)*Y).sum()/(Y*Y).sum()):.4f} "
      f"(≈ tr(S)/n={trS/n:.4f} на один столбец; на D столбцов df={D*trS:.2f} из nD={n*D})", flush=True)

# ---------- (c) 4.5: корректны ли контрпримеры ревьюера ----------
Mb = np.array([[1., 1., 0.], [1., 1., 1.], [0., 1., 1.]])
I3 = np.eye(3)
print(f"(c) G=I: G∘M = diag(M) = {np.diag(I3*Mb)} → λ_min={np.linalg.eigvalsh(I3*Mb).min():.1f} "
      f"⇒ контрпример ревьюера «при G=I получаем M» НЕВЕРЕН", flush=True)
G1 = np.array([[1., .9, .9], [.9, 1., .9], [.9, .9, 1.]])   # PSD (компаунд-симметрия)
print(f"    G PSD (λ_min={np.linalg.eigvalsh(G1).min():.3f}) ∘ band-маска → "
      f"λ_min={np.linalg.eigvalsh(G1*Mb).min():.4f} "
      f"{'<0: PSD НАРУШЕНА (опасение верно)' if np.linalg.eigvalsh(G1*Mb).min()<0 else 'осталась PSD'}",
      flush=True)
# «выравнивание спектра» — отдельный замер: eff.rank до/после сжатия мелких недиагоналей
def erank(A):
    p = np.clip(np.linalg.eigvalsh(A), 1e-12, None); p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))
G2 = np.array([[5., 4.9, .02], [4.9, 5., .03], [.02, .03, .4]])
Msk = (np.abs(G2) > 0.1)
Gc = G2 * Msk
ev_before = np.linalg.eigvalsh(G2)[::-1]; ev_after = np.linalg.eigvalsh(np.clip(Gc, 1e-12, None))[::-1] \
    if np.linalg.eigvalsh(Gc).min() > 0 else np.linalg.eigvalsh(Gc + 1e-6*np.eye(3))[::-1]
print(f"    eff.rank {erank(G2):.3f} → {erank(Gc+1e-6*np.eye(3)):.3f}; спектр был "
      f"{np.round(ev_before,3)} стал {np.round(ev_after,3)} ⇒ "
      f"«оцениваемые» тонкие направления появились искусственно", flush=True)

# ---------- (d) bad leverage против Huber-IRLS: корректная постановка (off-line) ----------
def fit(Xd, Yd, robust=False, iters=40):
    b = np.linalg.lstsq(Xd, Yd, rcond=None)[0]
    if not robust:
        return b, np.ones(len(Yd))
    for _ in range(iters):
        r = Yd - Xd @ b
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = r / (1.345 * s)
        ww = np.where(np.abs(u) <= 1, 1.0, 1.0 / np.abs(u))   # ψ(u)/u
        W = np.sqrt(ww)[:, None]
        b = np.linalg.lstsq(Xd * W, Yd * W.ravel(), rcond=None)[0]
    return b, ww
N = 300
X0 = rng.normal(0, 1, (N, 2)) * np.array([1.0, 1.0])
bt = np.array([1.0, 2.0]); Y0 = X0 @ bt + rng.normal(0, .1, N)
base_ls, _ = fit(X0, Y0); base_rb, _ = fit(X0, Y0, True)
for name, xout, yout in [("off-line leverage", np.array([50.0, 1.0]), None),
                         ("on-line leverage", np.array([50.0, 100.0]), None),
                         ("vertical", None, 80.0)]:
    Xc, Yc = X0.copy(), Y0.copy()
    if xout is not None:
        Xc[0] = xout; Yc[0] = Xc[0] @ bt if yout is None else float(xout @ bt + 40.0)
    else:
        Yc[7] = Y0[7] + yout
    ls, wls = fit(Xc, Yc); rb, wrb = fit(Xc, Yc, True)
    print(f"(d) {name:<17} сдвиг LS={np.linalg.norm(ls-base_ls):.4f} "
          f"Huber={np.linalg.norm(rb-base_rb):.4f}; "
          f"вес Huber у выброса={wrb[0]:.3f} (1.0 = не подавлен)", flush=True)
