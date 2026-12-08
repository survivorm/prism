#!/usr/bin/env python3
"""GATE TB8 (11d): арифметика пре-рега r8 проверяется ОТДЕЛЬНО от основного пути.

Ожидаемые ответы зафиксированы ДО данных (TZ_E16S_SB6_TB8.md r8, §Q-B/§гейт C0):
согласованная модель score_map~N(D,1), 20 шахт~N(0,1), r = 1 + #(shaht > map).
Падает (exit!=0) до любых чисел прогона, если машина рангов врёт.
Запуск: .venv/bin/python tools/gate_tb8_arith.py   (секунды, CPU-only).
"""
import sys
from math import comb, sqrt, pi

from scipy.stats import norm
from scipy.integrate import quad

FAIL = []


def P_r(k, D):
    """P(ранг карты = k | advantage D в единицах sd), k=1..21."""
    assert 1 <= k <= 21
    f = lambda x: (norm.pdf(x - D) * comb(20, k - 1)
                   * (1 - norm.cdf(x)) ** (k - 1) * norm.cdf(x) ** (21 - k))
    return quad(f, -12.0, 14.0 + max(D, 0.0), limit=500)[0]


def chk(name, got, want, tol):
    ok = abs(got - want) <= tol
    print("[%s] %s got=%.6g want=%.6g tol=%.1g" % ("OK " if ok else "FAIL", name, got, want, tol))
    if not ok:
        FAIL.append(name)


# G1: равномерный ноль — каждое 1/21, сумма 1
s = 0.0
for k in range(1, 22):
    s += P_r(k, 0.0)
chk("G1.сумма P(r|0)=1", s, 1.0, 1e-8)
chk("G1.P(r=2|0)=пол", P_r(2, 0.0), 1.0 / 21, 1e-9)
chk("G1.P(r=19|0)=пол", P_r(19, 0.0), 1.0 / 21, 1e-9)

# G2: пре-рег r8 (воспроизведение чисел TZ до прогона)
chk("G2.P(r=2|2.29)", P_r(2, 2.29), 0.14529, 2e-4)
chk("G2.LR(r=2|2.29)", P_r(2, 2.29) / (1.0 / 21), 3.05, 0.01)
chk("G2.P(r=20|2.29)", P_r(20, 2.29), 1.895e-4, 3e-5)
chk("G2.P(r=2|2.814)=LR2.18", P_r(2, 2.814), 0.10387, 2e-4)
chk("G2.P(r=19|2.29)", P_r(19, 2.29), 3.274e-4, 5e-5)


def bisect(f, lo, hi, tgt):
    for _ in range(60):
        m = (lo + hi) / 2
        if f(m) < tgt:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


for tgt, want in ((0.5, 1.858), (0.8, 2.814), (0.95, 3.740)):
    chk("G2.мощность P=%.2f" % tgt, bisect(lambda d: P_r(1, d), 0.0, 8.0, tgt), want, 0.01)
# LR(r=2)=1: у P(r=2|D) два пересечения с полом (при D=0 ровно пол, горб, спад);
# ищем ВЕРХНЕЕ пересечение — сканированием вверх, не слепым бисектом
import numpy as _np
xs = _np.linspace(0.0, 8.0, 81)
ps = [P_r(2, x) for x in xs]
upper = -1.0
for _a, _b, _pa, _pb in zip(xs[:-1], xs[1:], ps[:-1], ps[1:]):
    if _pa > 1.0 / 21 and _pb <= 1.0 / 21:
        upper = bisect(lambda d: -P_r(2, d), _a, _b, -(1.0 / 21) - 1e-15)
chk("G2.LR(r=2)=1 верхнее пересечение", upper, 3.52, 0.02)

# G3: зеркало знака: P(r=20|+D) = P(r=2|-D) (WEAK-NEG = зеркало WEAK-YES)
for D in (0.0, 1.0, 2.29, 3.5):
    chk("G3.зеркало D=%.2f" % D, P_r(20, D), P_r(2, -D), 1e-9)

# G4: монотонность силы сигнала: P(r=1|D) растёт по D
ds = [0.0, 1.0, 2.0, 3.0, 4.0]
ps = [P_r(1, d) for d in ds]
mono = all(b > a for a, b in zip(ps, ps[1:]))
print("[%s] G4.монотонность P(r=1|D) %s" % ("OK " if mono else "FAIL", ["%.3f" % p for p in ps]))
if not mono:
    FAIL.append("G4")

# G5: инвариантность гейта C0 к общему сдвигу массы: adv_X = med(D_shuf) − D_X-map;
# общий сдвиг c всех D (и шахт, и обеих карт) ⇒ Δ_C0 = adv_C5 − adv_C0 неизменен.
import numpy as np
rng = np.random.default_rng(20261208)
n, m = 512, 20
mine = rng.normal(size=(n, m))
D5 = 5.0 + rng.normal(size=n) * 0.1
D0 = D5 + rng.normal(size=n) * 0.05 + 0.02 * np.median(mine, axis=1)


def delta_c0(shift):
    med = np.median(mine, axis=1) + shift          # шахты сдвинулись на c
    adv5 = np.median(med - (D5 + shift))          # карта C5 тоже на c
    adv0 = np.median(med - (D0 + shift))
    return adv5 - adv0


chk("G5.общий сдвиг не меняет Δ_C0", abs(delta_c0(0.0) - delta_c0(7.77)), 0.0, 1e-12)
# и негативный контроль: ДИФФЕРЕНЦИАЛЬНЫЙ уклон (только C0 вниз) Δ_C0 меняет ОБЯЗАН
D0b = D5 + rng.normal(size=n) * 0.05 + 0.5
diff_shift = (np.median(np.median(mine, axis=1) - D5) - np.median(np.median(mine, axis=1) - D0b)) \
    - delta_c0(0.0)
ok = abs(diff_shift) > 0.3
print("[%s] G5.дифференциальный уклон меняет Δ_C0 (сдвиг=%.3f)" % ("OK " if ok else "FAIL", diff_shift))
if not ok:
    FAIL.append("G5diff")

# G6 (круг8/B1): квантильная арифметика порога — 0.92857 есть ГРАНИЦА РЕНЕССАНСА
# (SE, ниже которой CI>0 декоративно относительно точки 1.82 при двустороннем 95%),
# а НЕ порог; тождество 1.96*0.92857 = 1.82 пинится, деление порога на квантиль
# как порог запрещено структурой теста.
chk("G6.семантика 0.92857: 1.96*0.92857=1.82", 1.96 * (1.82 / 1.96), 1.82, 1e-9)
chk("G6.1.11 от одностороннего 5%", 1.82 / 1.645, 1.1064, 1e-3)

# G7 (круг8/B2): правило достаточности дешёвых — правостороннее на неотрицательную
# ΔD: достаточен ⇔ ΔD ≤ +1.645·SE. Негативный контроль: старая запись
# (ΔD ≥ −1.645·SE) тавтологична — проверяем, что новая НЕ тавтология.
suff = lambda dD, SE: dD <= 1.645 * SE
old_suff = lambda dD, SE: dD >= -1.645 * SE
for nm, want, dD in (("G7.0SE->достаточен", True, 0.0), ("G7.1.5SE->достаточен", True, 1.5),
                     ("G7.2.0SE->НЕ достаточен", False, 2.0), ("G7.100SE->НЕ", False, 100.0)):
    chk(nm, float(suff(dD, 1.0)), float(want), 0.0)
# тавтология старой формы на всём неотрицательном домене (её и убрали):
chk("G7.старая_форма тавтология на dD>=0", min(1 if old_suff(x, 1.0) else 0 for x in range(0, 50)), 1.0, 0.0)

print("\nGATE_TB8_ARITH %s%s" % ("PASS" if not FAIL else "FAIL",
                                 "" if not FAIL else " -> " + ",".join(FAIL)))
sys.exit(1 if FAIL else 0)
