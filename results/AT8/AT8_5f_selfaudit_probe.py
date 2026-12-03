#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT8_5f/5g/5h строгий self-audit — НЕЗАВИСИМЫЙ disk-only пересчёт (свой код,
без импорта AT8_5f). Блоки:
 A. сторы: tensor_sha256, lengths, finiteness, C2 (docs == 5c)
 B. масштабы: s_i (L5D из 5d-артефакта; min(D)-кроссчек), формула
 C. R4: N̄_open (vs 5d-null, 1e-6), N̄_int (4 пары), Δ paired, CI, ratio-boot, вердикт
 D. R5: Δdoc/Δcont, S(d), d*, seam_loc, exp-fit, механизм, C3 (окно + full-array)
 E. R6: macro_r/t (12 клеток), PASS, S-профили, C3 (все дозы + full-array)
 F. машина/провенанс: sha claims/сторов, input-sha, tz-sha, machine-поля, правило 10
Все сравнения с claims — точное совпадение (det-алгоритмы, тот же seed).
"""
import hashlib
import json
import math
import sys

import numpy as np

ROOT = "/home/survivor/work/prism"
R = ROOT + "/results/AT8"
S5C = R + "/AT8_5c_store.json"
S5D = R + "/AT8_5d_store.json"
S5E = R + "/AT8_5e_store.json"
S5D_ART = R + "/AT8_5d_CE_CONTENT.json"
STORES = {"r4": R + "/AT8_5f_R4_store.json",
          "r5": R + "/AT8_5f_R5_store.json",
          "r6": R + "/AT8_5f_R6_store.json"}
CLAIMS = {"r4": R + "/AT8_5f_R4_VERDICT.json",
          "r5": R + "/AT8_5f_R5_VERDICT.json",
          "r6": R + "/AT8_5f_R6_VERDICT.json"}
TZ = {"r4": ROOT + "/docs/TZ_AT8_5f.md",
      "r5": ROOT + "/docs/TZ_AT8_5g.md",
      "r6": ROOT + "/docs/TZ_AT8_5h.md"}
PIN = {"5c": "6d207fca42840f1224b26c6f9456599f7b67f013f902d2f8cc66221afac9bb2a",
       "5d": "fde91c71eb45c538a4b39225fea05af3aa57a8196368dbc36ecfe5d7902cf370",
       "5e": "54cc532e30b5280e12e45df29922ee6e56fef362c6aba6e5e826d2337c574866"}
LWIN, LCONT, B, SEED, MIN_S = 32, 36, 10000, 0, 0.05
SUB = sys.argv[1] if len(sys.argv) > 1 else "r1.1"  # ожидаемая machine_subrevision claim'ов

N_FAIL = 0


def chk(block, name, ok, detail=""):
    global N_FAIL
    ok = bool(ok)
    if not ok:
        N_FAIL += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {block} / {name}"
          + (f" — {detail}" if detail else ""))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def my_boot(vals, seed):
    """Точная реплика boot_ci: default_rng(seed), integers(0,n,(B,n)), percentile."""
    v = np.asarray(vals, dtype="float64")
    idx = np.random.default_rng(seed).integers(0, len(v), size=(B, len(v)))
    means = v[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)),
            float(v.mean()))


def feq(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def leq(a, b, tol=1e-12):
    """список/массив на список — поэлементно."""
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol))


# ============================= A. сторы =============================
s5c, s5d, s5e = load(S5C), load(S5D), load(S5E)
art5d = load(S5D_ART)
L5D = int(art5d["geometry"]["d_com"]) + 1
Ds = [d["D"] for d in s5c["docs"].values()]
chk("A", "L5D = d_com+1 = 109", L5D == 109, f"d_com={art5d['geometry']['d_com']}")
chk("A", "min(D) 32 доков = 109 (источники 5d/5e и L5D совпадают)", min(Ds) == 109)

stores = {}
for ph in ("r4", "r5", "r6"):
    st = load(STORES[ph])
    stores[ph] = st
    h = hashlib.sha256()
    for k in sorted(st["conds_ce"]):
        h.update(k.encode())
        h.update(np.asarray(st["conds_ce"][k], dtype="float64").tobytes())
    chk("A", f"{ph}: tensor_sha256", h.hexdigest() == st["tensor_sha256"],
        f"{h.hexdigest()[:12]}")
    chk("A", f"{ph}: partial=False, n_fwd=len(conds_ce)",
        st["partial"] is False and st["n_fwd"] == len(st["conds_ce"]),
        f"n_fwd={st['n_fwd']}")
    docs = st["docs"]
    bad = [n for n in docs
           if any(docs[n][k] != s5c["docs"][n][k]
                  for k in ("T", "cut", "D", "sha", "domain"))]
    chk("A", f"{ph}: C2 — 32 дока идентичны 5c-стору", len(docs) == 32 and not bad,
        f"bad={bad[:3]}")
    cc = st["conds_ce"]
    finite = all(np.all(np.isfinite(np.asarray(v, dtype="float64"))) for v in cc.values())
    chk("A", f"{ph}: все CE конечны", finite)

# lengths
st4, st5, st6 = stores["r4"], stores["r5"], stores["r6"]
cc4, cc5, cc6 = st4["conds_ce"], st5["conds_ce"], st6["conds_ce"]
docs = sorted(st4["docs"])
ok = True
for n in (8, 16):
    for d in docs:
        T = st4["docs"][d]["T"]
        for off in (1, 2, 3, 4):
            if len(cc4[f"{d}|nb{off}|{n}"]) != T + 9 * n - 1:
                ok = False
chk("A", "R4: lengths = T+9n-1 (256)", ok)
ok = True
for d in docs:
    T, cut = st5["docs"][d]["T"], st5["docs"][d]["cut"]
    for cell in ("p_doc", "r_doc"):
        if len(cc5[f"{d}|{cell}|4"]) != cut + 36 + (T - cut) - 1:  # = T+36-1
            ok = False
    for cell in ("p_cont", "r_cont"):
        if len(cc5[f"{d}|{cell}|4"]) != cut + 72 - 1:  # len(seq)=cut+72
            ok = False
chk("A", "R5: lengths = T+36-1 (doc) / cut+71 (cont)", ok)
ok = True
for n in (2, 4, 8, 16):
    for d in docs:
        T = st6["docs"][d]["T"]
        for k in ("ph1", "ph2", "ph3"):
            if len(cc6[f"{d}|{k}|{n}"]) != T + 9 * n - 1:
                ok = False
chk("A", "R6: lengths = T+9n-1 (384)", ok)
chk("A", "R4: ключи = 32×4×2",
    set(cc4) == {f"{d}|nb{o}|{n}" for d in docs for o in (1, 2, 3, 4) for n in (8, 16)})
chk("A", "R5: ключи = 32×4",
    set(cc5) == {f"{d}|{c}|4" for d in docs for c in ("p_doc", "r_doc", "p_cont", "r_cont")})
chk("A", "R6: ключи = 32×3×4",
    set(cc6) == {f"{d}|{k}|{n}" for d in docs for k in ("ph1", "ph2", "ph3")
                 for n in (2, 4, 8, 16)})

# ============================= B. масштабы (s_i) =============================
si = {}
for d in docs:
    T, cut = st4["docs"][d]["T"], st4["docs"][d]["cut"]
    ctrl = np.asarray(s5c["conds_ce"][f"{d}|ctrl|0"], dtype="float64")
    assert ctrl.size == T - 1
    ic = cut + np.arange(L5D) - 1
    assert ic.max() < ctrl.size
    si[d] = max(float(np.mean(ctrl[ic][8:])), MIN_S)
chk("B", "s_i: формула max(mean(ctrl[ic][8:]), 0.05), ic=cut+arange(109)-1",
    all(si[d] > 0 for d in docs),
    f"min={min(si.values()):.5f} max={max(si.values()):.5f}")
chk("B", "s_i: floor 0.05 не активен ни у одного дока (честная шкала)",
    all(si[d] > MIN_S for d in docs), f"n_floor={sum(1 for d in docs if si[d] == MIN_S)}")

# ============================= C. R4 =============================
c4 = load(CLAIMS["r4"])
seam = slice(8, 24)
pairs = (("nb1", "nb2"), ("nb2", "nb3"), ("nb3", "nb4"), ("nb4", "nb1"))
res4 = {}
for n in (8, 16):
    L = 9 * n
    per = {}
    for (a, b) in pairs:
        vals = []
        for d in docs:
            ca = np.asarray(cc4[f"{d}|{a}|{n}"], dtype="float64")
            cb = np.asarray(cc4[f"{d}|{b}|{n}"], dtype="float64")
            idx = st4["docs"][d]["cut"] + L + np.arange(L5D) - 1
            vals.append(float(np.mean(ca[idx[seam]] - cb[idx[seam]]) / si[d]))
        per[f"{a}-{b}"] = vals
    open_vals = []
    for d in docs:
        ca = np.asarray(s5c["conds_ce"][f"{d}|text|{n}"], dtype="float64")
        cb = np.asarray(s5c["conds_ce"][f"{d}|textB|{n}"], dtype="float64")
        idx = st4["docs"][d]["cut"] + L + np.arange(L5D) - 1
        open_vals.append(float(np.mean(ca[idx[seam]] - cb[idx[seam]]) / si[d]))
    res4[n] = (per, open_vals)

for n in (8, 16):
    per, open_vals = res4[n]
    lo, hi, nbar_open_mean = my_boot(open_vals, SEED + 1)
    se = float(np.std(open_vals, ddof=1) / math.sqrt(32))
    ref = float(art5d["null"][str(n)]["n_mean"])
    chk("C", f"R4 n={n}: N̄_open == claim",
        feq(nbar_open_mean, c4["res"][str(n)]["nbar_open"]) and
        feq(lo, c4["res"][str(n)]["nbar_open_ci95"][0]) and
        feq(hi, c4["res"][str(n)]["nbar_open_ci95"][1]) and
        feq(se, c4["res"][str(n)]["nbar_open_se"]) and
        leq(open_vals, c4["res"][str(n)]["nbar_open_per_doc"]),
        f"{nbar_open_mean:+.6f} [{lo:+.4f},{hi:+.4f}] se={se:.4f}")
    chk("C", f"R4 n={n}: N̄_open == 5d-null (ноль, 1e-6)", abs(nbar_open_mean - ref) <= 1e-6,
        f"|Δ|={abs(nbar_open_mean - ref):.2e} (ref {ref:+.6f})")
    for (a, b) in pairs:
        v = per[f"{a}-{b}"]
        lo_i, hi_i, mean_i = my_boot(v, SEED + 2)
        chk("C", f"R4 n={n}: N̄_int {a}-{b} == claim",
            feq(mean_i, c4["res"][str(n)]["nbar_int"][f"{a}-{b}"]["macro"]) and
            feq(lo_i, c4["res"][str(n)]["nbar_int"][f"{a}-{b}"]["ci95"][0]) and
            feq(hi_i, c4["res"][str(n)]["nbar_int"][f"{a}-{b}"]["ci95"][1]) and
            leq(v, c4["per_doc"][str(n)][f"{a}-{b}"]),
            f"{mean_i:+.6f} [{lo_i:+.4f},{hi_i:+.4f}]")
    # ratio bootstrap (точный rng-поток: 10000 вызовов integers(0,32,32))
    rng = np.random.default_rng(SEED)
    ratio_b = []
    for _ in range(B):
        ib = rng.integers(0, 32, 32)
        num = float(np.mean(np.asarray(per["nb1-nb2"])[ib]))
        den = float(np.mean(np.asarray(open_vals)[ib]))
        if abs(den) > 1e-6:
            ratio_b.append(num / den)
    rb = np.asarray(ratio_b)
    r12 = c4["res"][str(n)]["ratio_12"]
    chk("C", f"R4 n={n}: ratio_12 == claim (value/CI/n_samples)",
        feq(r12["value"], float(np.mean(np.asarray(per["nb1-nb2"]))) / nbar_open_mean) and
        feq(r12["ci95"][0], np.percentile(rb, 2.5)) and
        feq(r12["ci95"][1], np.percentile(rb, 97.5)) and
        r12["n_ratio_samples"] == len(rb),
        f"r={r12['value']:+.4f} [{r12['ci95'][0]:+.4f},{r12['ci95'][1]:+.4f}] "
        f"n={r12['n_ratio_samples']}, power={r12['power']}")
    # парный контраст (первичная статистика M3)
    diff = np.asarray(per["nb1-nb2"]) - np.asarray(open_vals)
    lo, hi, mean = my_boot(diff.tolist(), SEED)
    se = float(np.std(diff, ddof=1) / math.sqrt(32))
    dp = c4["res"][str(n)]["delta_paired"]
    chk("C", f"R4 n={n}: Δ paired == claim",
        feq(mean, dp["macro"]) and feq(lo, dp["ci95"][0]) and feq(hi, dp["ci95"][1])
        and feq(se, dp["se"]) and leq(diff, dp["per_doc"]),
        f"Δ={mean:+.6f} [{lo:+.6f},{hi:+.6f}] se={se:.4f}")
    chk("C", f"R4 n={n}: sd_ratio == claim",
        feq(c4["res"][str(n)]["sd_ratio"],
            float(np.std(np.asarray(per['nb1-nb2']), ddof=1) /
                  np.std(np.asarray(open_vals), ddof=1))),
        f"sd_ratio={c4['res'][str(n)]['sd_ratio']:.4f}")


def dver(k):
    lo, hi = c4["res"][k]["delta_paired"]["ci95"]
    if lo > 0.0:
        return "NOT_CONTRACTED"
    if hi < 0.0:
        return "CONTRACTED"
    return "UNKNOWN_POWER"


v8, v16 = dver("8"), dver("16")
verdict = v8 if v8 == v16 else ("UNKNOWN_POWER" if "UNKNOWN_POWER" in (v8, v16) else "MIXED")
chk("C", "R4: вердикт пересчёт == claim", verdict == c4["verdict"],
    f"v8={v8}, v16={v16} → {verdict}")

# ============================= D. R5 =============================
c5 = load(CLAIMS["r5"])
L = 36
d_doc, d_ref, d_cont, S = [], [], [], []
max_dev = 0.0
full_eq_p = full_eq_r = True
for d in docs:
    T, cut = st5["docs"][d]["T"], st5["docs"][d]["cut"]
    cpd = np.asarray(cc5[f"{d}|p_doc|4"], dtype="float64")
    crd = np.asarray(cc5[f"{d}|r_doc|4"], dtype="float64")
    cpc = np.asarray(cc5[f"{d}|p_cont|4"], dtype="float64")
    crc = np.asarray(cc5[f"{d}|r_cont|4"], dtype="float64")
    p2 = np.asarray(s5d["p2_connds_ce"][f"{d}|P2|4"], dtype="float64")
    rnd = np.asarray(s5e["conds_ce"][f"{d}|rand|4"], dtype="float64")
    i32 = cut + L + np.arange(LWIN) - 1
    i36 = cut + L + np.arange(LCONT) - 1
    here = float(np.mean(cpd[i32] - crd[i32]) / si[d])
    ref = float(np.mean(p2[i32] - rnd[i32]) / si[d])
    max_dev = max(max_dev, abs(here - ref))
    d_doc.append(here)
    d_ref.append(ref)
    d_cont.append(float(np.mean(cpc[i36] - crc[i36]) / si[d]))
    S.append(crc[i36] - cpc[i36])
    full_eq_p = full_eq_p and bool(np.array_equal(cpd, p2))
    full_eq_r = full_eq_r and bool(np.array_equal(crd, rnd))
S = np.asarray(S, dtype="float64")
lo, hi, mean = my_boot(d_doc, SEED)
chk("D", "R5: Δdoc == claim",
    feq(mean, c5["delta_doc"]["macro"]) and feq(lo, c5["delta_doc"]["ci95"][0])
    and feq(hi, c5["delta_doc"]["ci95"][1]) and leq(d_doc, c5["delta_doc"]["per_doc"]),
    f"Δdoc={mean:+.6f} [{lo:+.4f},{hi:+.4f}]")
lo, hi, mean = my_boot(d_cont, SEED + 1)
chk("D", "R5: Δcont == claim",
    feq(mean, c5["delta_cont"]["macro"]) and feq(lo, c5["delta_cont"]["ci95"][0])
    and feq(hi, c5["delta_cont"]["ci95"][1]) and leq(d_cont, c5["delta_cont"]["per_doc"]),
    f"Δcont={mean:+.6f} [{lo:+.4f},{hi:+.4f}]")
# C3: окно + полный bit-identity
chk("D", "R5: C3 max per-doc dev == 0.0 (claim и пересчёт)",
    max_dev == 0.0 and c5["c3_crosscheck"]["max_per_doc_dev"] == 0.0,
    f"max_dev={max_dev:.3e}")
chk("D", "R5: C3 macro_5e_n4/macro_here == claim",
    feq(np.mean(d_ref), c5["c3_crosscheck"]["macro_5e_n4"])
    and feq(np.mean(d_doc), c5["c3_crosscheck"]["macro_here"]),
    f"5e_n4={np.mean(d_ref):+.4f} here={np.mean(d_doc):+.4f}")
chk("D", "R5: p_doc == 5d P2|4 ПОБайтово (32/32)", full_eq_p)
chk("D", "R5: r_doc == 5e rand|4 ПОБайтово (32/32)", full_eq_r)
# S(d)
rng = np.random.default_rng(SEED)
idxb = rng.integers(0, 32, (B, 32))
means_b = S[idxb].mean(axis=1)
prof = S.mean(axis=0)
ci_lo = np.percentile(means_b, 2.5, axis=0)
ci_hi = np.percentile(means_b, 97.5, axis=0)
d_star = int(np.argmax(prof))
smax = float(prof.max())
seam_loc = (d_star <= 2 and smax > 0.0
            and bool(all(ci_lo[i] <= 0.0 <= ci_hi[i] for i in range(8, LCONT)))
            and bool(all(ci_hi[i] < 0.5 * smax for i in range(8, LCONT))))
sp = c5["S_profile"]
chk("D", "R5: S(d) mean/CI/d* == claim",
    leq(prof, sp["mean"]) and leq(ci_lo, sp["ci_lo"]) and leq(ci_hi, sp["ci_hi"])
    and d_star == sp["d_star"],
    f"d*={d_star}, S̄[0]={prof[0]:.4f}, S̄[8]={prof[8]:.4f}, "
    f"CI_hi[8]={ci_hi[8]:.4f}, 0.5·max={0.5*smax:.4f}")
chk("D", "R5: seam_localized == claim", seam_loc == sp["seam_localized_profile"],
    f"seam_loc={seam_loc}")
# exp-fit (детерминированный curve_fit)
from scipy.optimize import curve_fit  # noqa: E402
dd = np.arange(LCONT, dtype="float64")
popt, _ = curve_fit(lambda x, A_, tau, c: A_ * np.exp(-x / tau) + c, dd, prof,
                    p0=[float(prof.max() - prof.min()), 3.0, float(prof.min())],
                    bounds=([-np.inf, 0.1, -np.inf], [np.inf, 100.0, np.inf]),
                    maxfev=20000)
r2 = 1.0 - float(np.sum((prof - (popt[0] * np.exp(-dd / popt[1]) + popt[2])) ** 2)) / \
     float(np.sum((prof - prof.mean()) ** 2))
ef = sp["exp_fit"]
chk("D", "R5: exp-fit A/τ/c/r2 == claim",
    feq(popt[0], ef["A"]) and feq(popt[1], ef["tau"]) and feq(popt[2], ef["c"])
    and feq(r2, ef["r2"]),
    f"A={popt[0]:.4f} τ={popt[1]:.6f} c={popt[2]:.4f} r2={r2:.4f} "
    f"(τ на нижней границе 0.1: {popt[1] <= 0.1 + 1e-9})")
chk("D", "R5: tau_at_lower_bound-флаг == факт (r1.2+) / отсутствует (r1.1)",
    (ef.get("tau_at_lower_bound") == (popt[1] <= 0.1 + 1e-9)) if SUB == "r1.2"
    else ("tau_at_lower_bound" not in ef),
    f"flag={ef.get('tau_at_lower_bound', 'нет')} at_bound={popt[1] <= 0.1 + 1e-9}")
# механизм
lo_c, hi_c, mean_c = my_boot(d_cont, SEED + 1)
lo_d, hi_d, mean_d = my_boot(d_doc, SEED)
mech = ("ATTRACTOR" if (hi_c < 0.0 and lo_d > 0.0)
        else "DRIFT" if (hi_d < 0.0 and lo_c > 0.0)
        else "NEUTRAL" if (lo_d <= 0.0 <= hi_d and lo_c <= 0.0 <= hi_c)
        else "MIXED")
chk("D", "R5: механизм == claim", mech == c5["verdict_mechanism"],
    f"{mech} (Δcont CI_hi={hi_c:+.4f} < 0; Δdoc CI_lo={lo_d:+.4f} > 0)")
chk("D", "R5: profile == claim",
    ("SEAM_LOCALIZED_PROFILE" if seam_loc else "NO_SEAM_PROFILE") == c5["verdict_profile"])

# ============================= E. R6 =============================
c6 = load(CLAIMS["r6"])


def rand_ref(n, name):
    src = s5e if n < 16 else s5c
    return np.asarray(src["conds_ce"][f"{name}|rand|{n}"], dtype="float64")


def text_ref(n, name):
    return np.asarray(s5c["conds_ce"][f"{name}|text|{n}"], dtype="float64")


c3 = {}
full_eq2 = {n: True for n in (2, 4, 8, 16)}
for n in (2, 4, 8, 16):
    L = 9 * n
    devs = []
    for d in docs:
        cph = np.asarray(cc6[f"{d}|ph2|{n}"], dtype="float64")
        p2 = np.asarray(s5d["p2_connds_ce"][f"{d}|P2|{n}"], dtype="float64")
        rnd = rand_ref(n, d)
        i32 = st6["docs"][d]["cut"] + L + np.arange(LWIN) - 1
        here = float(np.mean(cph[i32] - rnd[i32]) / si[d])
        ref = float(np.mean(p2[i32] - rnd[i32]) / si[d])
        devs.append(abs(here - ref))
        full_eq2[n] = full_eq2[n] and bool(np.array_equal(cph, p2))
    c3[n] = max(devs)
    chk("E", f"R6: C3 n={n} max dev == claim == 0.0",
        max(devs) == 0.0 and c6["c3_crosscheck"][str(n)]["max_per_doc_dev"] == 0.0,
        f"max_dev={max(devs):.3e}")
    chk("E", f"R6: ph2|{n} == 5d P2|{n} ПОБайтово (32/32)", full_eq2[n])

res6 = {}
for k in ("ph1", "ph2", "ph3"):
    res6[k] = {}
    for n in (2, 4, 8, 16):
        L = 9 * n
        vr, vt = [], []
        for d in docs:
            cph = np.asarray(cc6[f"{d}|{k}|{n}"], dtype="float64")
            i32 = st6["docs"][d]["cut"] + L + np.arange(LWIN) - 1
            vr.append(float(np.mean(cph[i32] - rand_ref(n, d)[i32]) / si[d]))
            vt.append(float(np.mean(cph[i32] - text_ref(n, d)[i32]) / si[d]))
        lo_r, hi_r, mean_r = my_boot(vr, SEED + n)
        lo_t, hi_t, mean_t = my_boot(vt, SEED + 100 + n)
        rk = c6["res"][k][str(n)]
        chk("E", f"R6: {k} n={n} macro_r/macro_t == claim",
            feq(mean_r, rk["macro_r"]) and feq(lo_r, rk["ci95_r"][0])
            and feq(hi_r, rk["ci95_r"][1]) and leq(vr, rk["per_doc_r"])
            and feq(mean_t, rk["macro_t"]) and feq(lo_t, rk["ci95_t"][0])
            and feq(hi_t, rk["ci95_t"][1]),
            f"r={mean_r:+.4f} [{lo_r:+.4f},{hi_r:+.4f}] t={mean_t:+.4f} "
            f"[{lo_t:+.4f},{hi_t:+.4f}]")
        res6[k][n] = (lo_r, hi_r, mean_r, lo_t, hi_t, mean_t)

passes = {k: res6[k][2][0] > 0.0 for k in ("ph1", "ph2", "ph3")}
chk("E", "R6: PASS(n=2) == claim", passes == c6["passes"], str(passes))
n_other = int(passes["ph1"]) + int(passes["ph3"])
verdict6 = ("PHRASE_GENERALIZES" if n_other >= 2
            else "PARTIAL" if n_other == 1 else "PHRASE_SPECIFIC")
chk("E", "R6: вердикт пересчёт == claim", verdict6 == c6["verdict"], verdict6)

# S-профили (n=2)
for k in ("ph1", "ph2", "ph3"):
    Sv = []
    for d in docs:
        cph = np.asarray(cc6[f"{d}|{k}|2"], dtype="float64")
        rnd = rand_ref(2, d)
        i32 = st6["docs"][d]["cut"] + 18 + np.arange(LWIN) - 1
        Sv.append(rnd[i32] - cph[i32])
    Sv = np.asarray(Sv, dtype="float64")
    rng = np.random.default_rng(SEED)
    idxb = rng.integers(0, 32, (B, 32))
    means_b = Sv[idxb].mean(axis=1)
    prof = Sv.mean(axis=0)
    ci_lo = np.percentile(means_b, 2.5, axis=0)
    ci_hi = np.percentile(means_b, 97.5, axis=0)
    d_star = int(np.argmax(prof))
    smax = float(prof.max())
    sol = (d_star <= 2 and smax > 0.0
           and bool(all(ci_lo[i] <= 0.0 <= ci_hi[i] for i in range(8, LWIN)))
           and bool(all(ci_hi[i] < 0.5 * smax for i in range(8, LWIN))))
    pk = c6["S_profiles"][k]
    chk("E", f"R6: S({k}) mean/CI/d*/flag == claim",
        leq(prof, pk["mean"]) and leq(ci_lo, pk["ci_lo"]) and leq(ci_hi, pk["ci_hi"])
        and d_star == pk["d_star"] and sol == pk["seam_localized_profile"],
        f"d*={d_star}, S̄[d*]={prof[d_star]:.4f}, sol={sol}")
    dd2 = np.arange(LWIN, dtype="float64")
    popt, _ = curve_fit(lambda x, A_, tau, c: A_ * np.exp(-x / tau) + c, dd2, prof,
                        p0=[float(prof.max() - prof.min()), 3.0, float(prof.min())],
                        bounds=([-np.inf, 0.1, -np.inf], [np.inf, 100.0, np.inf]),
                        maxfev=20000)
    r2 = 1.0 - float(np.sum((prof - (popt[0] * np.exp(-dd2 / popt[1]) + popt[2])) ** 2)) / \
         float(np.sum((prof - prof.mean()) ** 2))
    ef = pk["exp_fit"]
    chk("E", f"R6: exp-fit {k} A/τ/c/r2 == claim",
        feq(popt[0], ef["A"]) and feq(popt[1], ef["tau"]) and feq(popt[2], ef["c"])
        and feq(r2, ef["r2"]),
        f"τ={popt[1]:.6f} (на границе: {popt[1] <= 0.1 + 1e-9}) r2={r2:.4f}")
    chk("E", f"R6: {k} tau_at_lower_bound-флаг == факт (r1.2+) / отсутствует (r1.1)",
        (ef.get("tau_at_lower_bound") == (popt[1] <= 0.1 + 1e-9)) if SUB == "r1.2"
        else ("tau_at_lower_bound" not in ef),
        f"flag={ef.get('tau_at_lower_bound', 'нет')}")

# ============================= F. машина / провенанс =============================
for ph in ("r4", "r5", "r6"):
    cl = load(CLAIMS[ph])
    st = stores[ph]
    # точечно:
    store_name = f"AT8_5f_{ph.upper()}_store"
    chk("F", f"{ph}: claim.stores[{store_name}] == sha256(диск)",
        cl["stores"][store_name] == sha256_file(STORES[ph]))
    for iname, pth, pin in (("AT8_5c_store", S5C, PIN["5c"]),
                            ("AT8_5d_store", S5D, PIN["5d"]),
                            ("AT8_5e_store", S5E, PIN["5e"])):
        if iname in cl["stores"]:
            chk("F", f"{ph}: input {iname} sha == pin == диск",
                cl["stores"][iname] == pin == sha256_file(pth))
    chk("F", f"{ph}: machine-поля (claim {SUB} / стор r1)",
        cl["machine"] in ("at8_5f-r1", "at8_5g-r1", "at8_5h-r1")
        and cl["machine_subrevision"] == SUB
        and cl["store_subrevision"] == "r1"
        and st["machine_subrevision"] == "r1",
        f"{cl['machine']}/claim {cl['machine_subrevision']}/store {st['machine_subrevision']}")
    # tz-sha: pin = TZ в момент прогона (исторический факт, не текущий файл):
    # R4/R5 — v1.0 (shas из таблицы ревью), R6 — v1.1 (0e7f3c8d…; финальный dump
    # после правки ТЗ). Текущий sha — инфа.
    TZ_EXPECT = {"r4": "004639e222a18c91b628c8dfd8a89e025657d933152463eef37f4d072407fdbb",
                 "r5": "68729a2b89b4513c59bf3ff03c812a5749b759020e4a559a47ef9117a1aadd8b",
                 "r6": "0e7f3c8d78c208f92b750eb6c04fb179c9028374fbc21be6bbca1c16eef42e96"}
    chk("F", f"{ph}: store.tz_sha256 == TZ в момент прогона (v1.0/v1.1)",
        st["tz_sha256"] == TZ_EXPECT[ph],
        f"store={st['tz_sha256'][:12]} | текущий TZ sha={sha256_file(TZ[ph])[:12]}")
chk("F", "R4/R5 store script_sha256 = reviewed a5147df6",
    st4["script_sha256"].startswith("a5147df655f8")
    and st5["script_sha256"].startswith("a5147df655f8"))
chk("F", "R4-стор geometry.win = [0,31] (r1-метаданные; окно анализа — в claim/ТЗ)",
    st4["geometry"]["win"] == [0, 31], str(st4["geometry"]["win"]))
if SUB == "r1.2":
    chk("F", "r1.2: R4 claim descriptors.win_note присутствует",
        "win_note" in c4.get("descriptors", {}), str(c4.get("descriptors", {}).get("win_note", "")[:60]))
chk("F", "R6 store script_sha256 = снапшот финального dump (≠ a5147df6, зафиксирован)",
    st6["script_sha256"].startswith("394edf3e"), st6["script_sha256"][:12])

print()
print(f"=== SELF-AUDIT: {'PASS' if N_FAIL == 0 else f'FAIL ({N_FAIL} сбоев)'} ===")
sys.exit(0 if N_FAIL == 0 else 1)
