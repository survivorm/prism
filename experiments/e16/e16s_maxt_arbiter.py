# -*- coding: utf-8 -*-
"""Арбитраж двух конструкций max-T до 4σ: SIM=2000, ПАРАМЕТРИЧЕСКИ согласованные прогоны
+ точный критерий Мак-Нимара вместо несочетанного сравнения двух долей.

Основание (замечание Q1 внешнего ревью METRICS_MACHINE_REVIEW_R1, sha df8029f29135…):
прошлая формулировка «fixed-se оказалась либеральной» опиралась на |0.078−0.048|=0.030 при
объединённом se 0.0153, т.е. 1.96σ при n=500 — это 2σ-заключение, а не приговор.

Две вещи, которых не было в прошлой версии:
  1) обе конструкции считаются на ОДНИХ И ТЕХ ЖЕ данных (одна и та же D0, один и тот же
     seed множителей), поэтому сравнение ПОПАРНОЕ и правильная ошибка разности — не
     sqrt(p1(1-p1)/n + p2(1-p2)/n), а по дискордантным парам (McNemar);
  2) SIM=2000 (было 500).
Tstar векторизован по бутстреп-основанию (без python-цикла по b), иначе 2000×4×400 итераций
не успевают никогда.
"""
import math
import numpy as np

B, N, P, SIM, ALPHA = 400, 24, 6, 2000, 0.05
PM, WA, WB = 0.723607, -0.618034, 1.618034   # Маммен: E w=0, E w^2=1, E w^3=1


def maxT(D, mode, B_boot=B, seed=1):
    """Скорректированные max-T p. mode='fixed_se' — знаменатель наблюдённое se;
    'replicate_sd' — знаменатель se самой множаемой реплики (студентизированный wild)."""
    n, p = D.shape
    rng = np.random.default_rng(seed)
    se = np.maximum(D.std(axis=0, ddof=1) / math.sqrt(n), 1e-300)
    t_obs = np.abs(D.mean(axis=0)) / se
    W = np.where(rng.random((B_boot, n)) < PM, WA, WB)
    Dw = D[None, :, :] * W[:, :, None]                       # (B, n, p)
    mu = Dw.mean(axis=1)
    if mode == 'fixed_se':
        den = se[None, :]
    else:
        den = np.maximum(Dw.std(axis=1, ddof=1) / math.sqrt(n), 1e-300)
    Tstar = np.max(np.abs(mu / den), axis=1)                 # (B,)
    return (1.0 + (Tstar[None, :] >= t_obs[:, None]).sum(axis=1)) / (B_boot + 1.0)


def mcnemar(b01, b10, n):
    """Точный двусторонний p Мак-Нимара по биномиальному распределению от n01+n10."""
    m = b01 + b10
    if m == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(math.comb(m, i) for i in range(k + 1)) * 0.5 ** m
    return min(1.0, 2.0 * tail)


def main():
    rng = np.random.default_rng(11)
    MODES = ('replicate_sd', 'fixed_se')
    rej = {m: [] for m in MODES}          # отвержения под глобальной H0 (FWER-события)
    pw = {m: [] for m in MODES}           # отвержения под альтернативой (мощность)
    frac = {m: 0.0 for m in MODES}
    minp = {m: [] for m in MODES}
    for s in range(SIM):
        D0 = rng.normal(size=(N, P))
        D1 = D0.copy()
        D1[:, 0] += 0.9                   # сдвиг одной меры: t ≈ 4.4 при n=24
        for m in MODES:
            pa0, pa1 = maxT(D0, m, seed=s), maxT(D1, m, seed=s)
            rej[m].append(int(pa0.min() < ALPHA))
            pw[m].append(int(pa1[0] < ALPHA))
            frac[m] += float((pa0 < ALPHA).mean())
            minp[m].append(float(pa0.min()))
    print(f"симуляций={SIM}, n={N}, p={P}, B={B}, α={ALPHA}, сравнение ПОПАРНОЕ (McNemar)")
    print(f"{'конструкция':>14} {'FWER':>18} {'доля p<0.05 (не критерий)':>26} "
          f"{'мощность':>10} {'медиана min p':>14}")
    for m in MODES:
        r = np.array(rej[m], float)
        f = r.mean()
        print(f"{m:>14} {f:>11.4f}±{math.sqrt(f*(1-f)/SIM):.3f} {frac[m]/SIM:>26.4f} "
              f"{np.mean(pw[m]):>10.3f} {np.median(minp[m]):>14.3f}")
    for lab, store in (('FWER', rej), ('мощность', pw)):
        a, b = np.array(store[MODES[0]], float), np.array(store[MODES[1]], float)
        d = a - b
        b01, b10 = int((d > 0).sum()), int((d < 0).sum())
        se_d = math.sqrt(max(b01 + b10, 1)) / SIM
        print(f"\n{lab}: разность ({MODES[0]} − {MODES[1]}) = {d.mean():+.4f} ± {se_d:.4f}"
              f"  |d|/se = {abs(d.mean())/se_d:.2f}σ")
        print(f"   дискордантные пары: {MODES[0]} отвергает / {MODES[1]} нет = {b01};"
              f" наоборот = {b10}; McNemar p = {mcnemar(b01, b10, SIM):.2e}")
    print("\nкритерий: конструкция с FWER, неотличимым от α (McNemar p>0.05 против другой),"
          " предпочтительнее; при равенстве — та, у которой мощность выше")
    print("MAXT_COMPARE2_DONE")


if __name__ == '__main__':
    main()
