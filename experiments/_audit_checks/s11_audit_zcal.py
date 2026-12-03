"""Аудит калибровки оси A S11 r2c: заявлено z_d ~ N(0,1+1/P) и Z_norm >= 1.645 = alpha 0.05.
Проверяем MC: фактический alpha, фактическая мощность при объявленном mde, честный mde."""
import numpy as np
rng = np.random.default_rng(12345)

def z_of(X, perms):
    m = perms.mean()
    s = perms.std(ddof=1)
    return None if s == 0 else (X - m)/s

def run(mu_over_sd, P=8, n=8, N=20000):
    """E[phi_fact]=mu, sd=1; perms ~ N(0,1) (нуль: перестановки не знают о сдвиге)."""
    hits = 0
    deltas = []
    for _ in range(N):
        X = rng.normal(mu_over_sd, 1.0, n)
        zs = []
        for i in range(n):
            perms = rng.normal(0.0, 1.0, P)
            zs.append(z_of(X[i], perms))
        zs = np.array([z for z in zs if z is not None])
        if len(zs) < 2:
            continue
        Z = zs.mean()*np.sqrt(len(zs))
        Zn = Z/np.sqrt(1+1/P)
        d = np.median(X - 0.0)  # медиана per-doc разности (mu)
        deltas.append(d)
        if Zn >= 1.645 and d >= 0.03:
            hits += 1
    return hits/N, np.mean(deltas)

print("=== alpha при mu=0 (заявлено 0.05; mde-гейт снят: считаем только Z_norm) ===")
for n in (8, 18, 40):
    hits = 0
    N = 20000
    for _ in range(N):
        zs = []
        for i in range(n):
            X = rng.normal(0, 1.0)
            perms = rng.normal(0.0, 1.0, 8)
            s = perms.std(ddof=1)
            if s > 0:
                zs.append((X - perms.mean())/s)
        Z = np.mean(zs)*np.sqrt(len(zs))
        Zn = Z/np.sqrt(1+1/8)
        if Zn >= 1.645:
            hits += 1
    print(f"  n={n:2d}: фактический alpha = {hits/N:.4f}   (заявлено 0.05; Z_norm знаменатель sqrt(1+1/P)={np.sqrt(1.125):.3f})")

print("\n=== мощность при объявленном mde (mu = 2.4866*sd*sqrt(1+1/P)/sqrt(n), sd=1) ===")
for n in (18, 40):
    mde = 2.4866*np.sqrt(1+1/8)/np.sqrt(n)
    p, _ = run(mde, n=n, N=6000)
    print(f"  n={n:2d}: mde_объявл={mde:.4f}  мощность={p:.3f} (заявлено 0.80)")

print("\n=== честный mde (мощность 0.80 при фактическом тесте), n=18/40 ===")
for n in (18, 40):
    lo, hi = 0.0, 0.5
    for _ in range(14):
        mid = (lo+hi)/2
        p, _ = run(mid, n=n, N=3000)
        lo, hi = (mid, hi) if p < 0.80 else (lo, mid)
    print(f"  n={n:2d}: mde_честн={lo:.4f} (объявлено {2.4866*np.sqrt(1+1/8)/np.sqrt(n):.4f})")
