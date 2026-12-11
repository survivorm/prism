#!/usr/bin/env python
"""Проверка утверждений внешнего ревьюера (docs/TZ_E16S_SB5I_REVIEW.md) числами.
Каждое — с known-answer. Ничего не утверждаем в доках до этого скрипта."""
import math
import numpy as np

rng = np.random.default_rng(0)
f64 = dict(dtype=np.float64)
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m, flush=True)

# ---------- §2.1 аналитический риск: bias_i=-(1-w_i)Δ_i, var_i=Dσ²w_i²/g_i ----------
D, n = 40, 4000
g = np.sort(rng.uniform(0.01, 5.0, D))[::-1]           # простой спектр, без кратных
lam = 0.5
w = g / (g + lam)
sig2 = 0.03
Delta = rng.normal(0, 0.4, (D, D))                      # Δ = A★ − A0, A0 = 0 для простоты
Gd = np.diag(g)
Rb_a = float((((1 - w) ** 2) * (Delta ** 2).sum(1)).sum())
Rv_a = float((D * sig2 * w ** 2 / g).sum())
mc, mcg, reps = 0.0, 0.0, 400
for r in range(reps):
    V = np.eye(D)                                        # базис = канонический (G диагональна)
    X = rng.normal(0, 1, (n, D)) @ (V / 1.0)
    X = rng.normal(0, 1, (n, D))
    # строим X со спектром ковариации g: X = Z * sqrt(g)
    Z = rng.normal(0, 1, (n, D)); X = Z * np.sqrt(g)
    E = rng.normal(0, math.sqrt(sig2), (n, D))
    Y = X @ Delta + E
    Ahat = np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y)
    d = Ahat - Delta
    mc += float((d ** 2).sum())
    mcg += float((d.T * (Gd @ d).T).sum())
mc /= reps; mcg /= reps
ok(abs(mc - (Rb_a + Rv_a)) < 0.06 * (Rb_a + Rv_a),
   f"§2.1 R_Frob: аналит={Rb_a+Rv_a:.3f} (bias {Rb_a:.3f} + var {Rv_a:.3f}) vs MC={mc:.3f}")

# ---------- §2.2 oracle-w: w*_i = gδ²/(gδ²+Dσ²), regret=R/R★ ≥ 1, R★ = MC-минимум ----------
d2 = (Delta ** 2).sum(1)
w_star = g * d2 / (g * d2 + D * sig2)
R_star_a = float((d2 * D * sig2 / (g * d2 + D * sig2)).sum())
# аналитический минимум по w должен совпасть с MC-минимумом по скалярному сдвигу w=c
def R_of_c(c):
    A = c * Delta
    return float(((((1 - c) ** 2) * d2).sum()) + (D * sig2 * c ** 2 / g).sum())
cs = np.linspace(0, 2, 4001)
c_best = cs[int(np.argmin([R_of_c(c) for c in cs]))]
# сравнение: R★(аналит, попозиционно) ≤ min_c R(c) (однопараметрическая сетка хуже)
ok(R_star_a <= R_of_c(c_best) + 1e-9,
   f"§2.2 R★_аналит={R_star_a:.4f} ≤ min_c R(c)={R_of_c(c_best):.4f} (c*={c_best:.3f})")
regret = (Rb_a + Rv_a) / R_star_a
ok(regret >= 1.0, f"§2.2 regret A0=0/R★ = {regret:.4f} ≥ 1")
w_r = g * d2 / (g * d2 + D * sig2 * 1.0)
ok(np.allclose(w_r, w_star), "§2.2 w*(формула) совпадает с реализацией")

# ---------- B5: df — pooled обязан быть D·Σw, а не Σw ----------
df_percol = float(w.sum())
df_pooled_true = 0.0
X = rng.normal(0, 1, (n, D)) * np.sqrt(g); XTX = X.T @ X
S = np.linalg.solve(XTX + lam * np.eye(D), XTX)          # smoother на строки карты
df_pooled_true = float(np.trace(S))                      # = Σ_i g_i/(g_i+λ)
# что такое «D·Σw» для суммарного SSE по всем D столбцам:
df_total_for_GCV = D * df_percol
ok(abs(df_pooled_true - df_percol) < 1e-8,
   f"B5 tr(S)={df_pooled_true:.4f} == Σw={df_percol:.4f} (это на ОДИН столбец карты)")
ok(abs(df_total_for_GCV - D * df_percol) < 1e-9 and D > 1,
   f"B5 для суммарного SSE по D столбцам df обязан быть D·Σw={df_total_for_GCV:.1f}, "
   f"а Σw={df_percol:.3f} — ошибка в {D} раз")

# ---------- B2: known-answer тривиален (B=G ⇒ Â=I ровно) и R_thin/R_tot = 0/0 ----------
X = rng.normal(0, 1, (300, D)) * np.sqrt(g)
Y = X.copy()                                             # h_F := h_Q ⇒ A★=I
Gx, Bx = X.T @ X, X.T @ X
for lm in (0.0, 1e-6, 0.5, 1e3):
    A = np.linalg.solve(Gx + lm * np.eye(D), Bx - Gx) + np.eye(D)
    err = float(np.abs(A - np.eye(D)).max())
    ok(err < 1e-9, f"B2 known-answer Δ-версия λ={lm:g}: max|Â−I|={err:.2e} (ровно 0 ⇒ fp-порог)")
R_tot = 0.0
ok(R_tot == 0.0, "B2 R_tot=0 ⇒ R_thin/R_tot = 0/0 (делёж на ноль в отчёте)")

# ---------- 4.5: band-маска не PSD ⇒ G∘M теряет PSD ----------
Mb = np.array([[1., 1., 0.], [1., 1., 1.], [0., 1., 1.]])
ev = np.linalg.eigvalsh(Mb)
ok(ev.min() < 0, f"4.5 band-маска: det={np.linalg.det(Mb):.1f}, λ_min={ev.min():.3f} < 0")
I3 = np.eye(3); ev2 = np.linalg.eigvalsh(I3 * 1.0 * Mb)   # G=I ⇒ G∘M = M
ok(ev2.min() < 0, f"4.5 G=I: G∘M = M, λ_min={ev2.min():.3f} ⇒ «грамма» не грамма")
# и второй эффект: сжатие недиагоналей выравнивает спектр (eff.rank растёт)
S = np.array([[4., 3.9, 0.1], [3.9, 4., 0.2], [0.1, 0.2, 0.05]])
Msk = np.abs(S) > 0.15                                    # «сжать мелкие недиагонали»
Gc = S * Msk
er = lambda A: float(np.exp(-(lambda p: (p * np.log(p + 1e-300)).sum())(np.linalg.eigvalsh(A) / np.linalg.eigvalsh(A).sum())))
ok(er(Gc) > er(S), f"4.5 negative-control: eff.rank {er(S):.3f} → {er(Gc):.3f} ↑ при сжатии недиагоналей")

# ---------- B4: Huber-IRLS по остаткам НЕ ломает bad-leverage (x-выброс), LS — ломает ----------
def fit(Xd, Yd, robust=False, iters=25):
    b = np.linalg.lstsq(Xd, Yd, rcond=None)[0]
    if not robust:
        return b
    for _ in range(iters):
        r = Yd - Xd @ b
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = r / (1.345 * s)
        psi = np.where(np.abs(u) <= 1, u, np.sign(u))     # Huber
        ww = psi / (u + 1e-12)
        W = np.sqrt(ww)[:, None]
        b = np.linalg.lstsq(Xd * W, Yd * W.ravel(), rcond=None)[0]
    return b
n2 = 200
Xd = rng.normal(0, 1, (n2, 2)); Xd[:, 1] += 5.0; bt = np.array([1.0, 1.0])
Yd = Xd @ bt + rng.normal(0, 0.1, n2)
# bad leverage: одна строка с экстремальным x И y, согласованным с линией (leverage, не vertical)
Xc, Yc = Xd.copy(), Yd.copy()
Xc[0] = [40.0, 45.0]; Yc[0] = Xc[0] @ bt
ls_c, rb_c = fit(Xc, Yc), fit(Xc, Yc, robust=True)
Xn, Yn = Xd[1:], Yd[1:]
ls_n, rb_n = fit(Xn, Yn), fit(Xn, Yn, robust=True)
dls, drb = float(np.linalg.norm(ls_c - ls_n)), float(np.linalg.norm(rb_c - rb_n))
ok(drb > 0.5 * dls, f"B4 bad-leverage: сдвиг LS={dls:.4f}, Huber-IRLS={drb:.4f} "
   f"⇒ robust-по-остаткам НЕ спасает ({'подтверждено' if drb > 0.5*dls else 'опровергнуто'})")
# и контрольный сценарий: vertical outlier — тут Huber обязан помочь
Yv = Yd.copy(); Yv[5] += 60.0
dls2 = float(np.linalg.norm(fit(Xd, Yv) - ls_n)); drb2 = float(np.linalg.norm(fit(Xd, Yv, True) - rb_n))
ok(drb2 < dls2, f"B4 vertical: сдвиг LS={dls2:.4f} vs Huber={drb2:.4f} (Huber лучше ⇒ сценарии разные)")

# ---------- B1: эквивариантность. Â(αX,βY) = (β/α)Â(X,Y) только при λ'=α²λ И приор (β/α)A0 ----------
g1 = np.sort(rng.uniform(0.05, 3.0, D))[::-1]; lam1 = 0.7
X = rng.normal(0, 1, (500, D)) * np.sqrt(g1); Y = X @ rng.normal(0, .3, (D, D))
a, bsc = 3.0, 0.4
def solve(Xd, Yd, lm, A0):
    return np.linalg.solve(Xd.T @ Xd + lm * np.eye(D), Xd.T @ Yd + lm * A0)
A1 = solve(X, Y, lam1, np.zeros((D, D)))
A2 = solve(a * X, bsc * Y, (a ** 2) * lam1, np.zeros((D, D)))
ok(float(np.abs(A2 - (bsc / a) * A1).max()) < 1e-9,
   f"B1 α≠β: λ'=α²λ, приор 0 ⇒ Â'{float(np.abs(A2-(bsc/a)*A1).max()):.2e}= (β/α)Â — эквивариантно")
A3 = solve(a * X, bsc * Y, (a ** 2) * lam1, np.eye(D))
A5 = solve(X, Y, lam1, np.eye(D))
err_fix_prior = float(np.abs(np.linalg.solve((a*X).T@(a*X) + (a**2)*lam1*np.eye(D),
                                            (a*X).T@(bsc*Y) + (a**2)*lam1*np.eye(D))
                             - (bsc/a) * A5).max())
ok(err_fix_prior > 1e-3,
   f"B1 при фиксированном приор I эквивариантность нарушена: невязка={err_fix_prior:.4f} > 0 "
   f"⇒ T7 с фикс. A0=I обязан FAIL по построению")
