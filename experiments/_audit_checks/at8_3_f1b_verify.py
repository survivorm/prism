"""Верификация F1b (CE counterfactual) из AT8_3_SELFREVIEW — disk-only."""
import json
import numpy as np
from math import comb

ROOT = __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", ".."))
s = json.load(open(f"{ROOT}/results/AT8/AT8_3_LOCALIZATION_store.json"))
docs = sorted(k for k in s if k != "__config__")
NDOCS = len(docs)

RNG = np.random.default_rng(0)


def two_sided_binom(k, n):
    # точный двухсторонний p (2*min-хвост)
    p = 0.0
    for x in range(0, min(k, n - k) + 1):
        p += comb(n, x)
    return min(2 * p / 2 ** n, 1.0)


def bootstrap_ci(vals, B=20000):
    a = np.asarray(vals, dtype=float)
    means = [RNG.choice(a, size=len(a), replace=True).mean() for _ in range(B)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def ce_series(doc, n, cond):
    return np.asarray(s[doc]["series"][n][cond]["ce"], dtype=float)


def delta(d_lo, d_hi, n, cond_a, cond_b):
    """per-doc mean/median ΔCE = ce_a[t] - ce_b[t], t = cut + 9n + d, d in [lo, hi]"""
    per_doc_mean, per_doc_med = [], []
    for dn in docs:
        v = s[dn]
        cut = v["cut"]
        ca = ce_series(dn, n, cond_a)
        cb = ce_series(dn, n, cond_b)
        t0 = cut + 9 * int(n[1:])
        vals = ca[t0 + d_lo:t0 + d_hi + 1] - cb[t0 + d_lo:t0 + d_hi + 1]
        per_doc_mean.append(float(np.mean(vals)))
        per_doc_med.append(float(np.median(vals)))
    return np.array(per_doc_mean), np.array(per_doc_med)


print("=== F1b: CE counterfactual, выровненные по индексу позиции ===")
for n in ["n2", "n4", "n8", "n16"]:
    print(f"--- {n} ---")
    for label, lo, hi in [("[0,3]", 0, 3), ("[4,31]", 4, 31), ("[32,64]", 32, 64)]:
        m_la, md_la = delta(lo, hi, n, "loop", "fillerA")
        m_lb, md_lb = delta(lo, hi, n, "loop", "fillerB")
        m_ab, md_ab = delta(lo, hi, n, "fillerA", "fillerB")
        line = []
        for tag, m in [("LA", m_la), ("LB", m_lb), ("AB", m_ab)]:
            neg = int(np.sum(m < 0))
            p = two_sided_binom(neg, NDOCS)
            ci = bootstrap_ci(m)
            line.append(f"{tag}: mean={m.mean():.3f} ({neg}/16, p={p:.4f}) CI[{ci[0]:.3f},{ci[1]:.3f}]")
        print(f"  d{label}: " + " | ".join(line))

# доменные медианы n16 d[4,31] (loop - fillerA)
print()
print("доменные медианы n16 d[4,31] (loop - fillerA, per-doc mean):")
m_la, _ = delta(4, 31, "n16", "loop", "fillerA")
dom = {}
for dn in docs:
    dom.setdefault(s[dn]["domain"], []).append(m_la[docs.index(dn)])
for dname, vals in sorted(dom.items()):
    print(f"  {dname}: median={np.median(vals):.3f} | per-doc: " +
          " ".join(f"{v:+.3f}" for v in vals))
pos = [f"{dn} {v:+.3f}" for dn, v in zip(docs, m_la) if v > 0]
print("  положительные доки:", pos if pos else "нет")

# доза: среднее + CI (уже выше), и null n8
print()
print("null n8 d[4,31]:")
m_ab, _ = delta(4, 31, "n8", "fillerA", "fillerB")
neg = int(np.sum(m_ab < 0))
print(f"  mean={m_ab.mean():.3f} ({neg}/16, p={two_sided_binom(neg, NDOCS):.4f})")
