#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT8_5d REAUDIT — disk-only probe (independent recompute from stores + MARGINAL diagnostics).

Run from repo root:  .venv/bin/python /tmp/at85d_reaudit_probe.py
Read-only: results/AT8/{AT8_5d_store,AT8_5c_store}.json + artifact.
Output: stdout + /tmp/at85d_reaudit_probe.json
"""
import hashlib
import json
import os
import time

import numpy as np
from math import erf
from scipy import stats
from scipy.stats import binom

ROOT = "/home/survivor/work/prism"
OUT_JSON = "/tmp/at85d_reaudit_probe.json"

A5C_SHA = "6d207fca42840f1224b26c6f9456599f7b67f013f902d2f8cc66221afac9bb2a"
DOSES = (2, 4, 8, 16)
SEAM, TAIL = (8, 23), (24, 31)
SEED = 0
B_POS = 2000
MIN_S = 0.05

t0 = time.time()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


p5d = os.path.join(ROOT, "results/AT8/AT8_5d_store.json")
p5c = os.path.join(ROOT, "results/AT8/AT8_5c_store.json")
sha5d, sha5c = sha256_file(p5d), sha256_file(p5c)
assert sha5c == A5C_SHA, "5c store sha mismatch"
s5d = json.load(open(p5d, encoding="utf-8"))
s5c = json.load(open(p5c, encoding="utf-8"))
h = hashlib.sha256()
for k in sorted(s5d["p2_connds_ce"]):
    h.update(k.encode())
    h.update(np.asarray(s5d["p2_connds_ce"][k], dtype="float64").tobytes())
tensor_ok = h.hexdigest() == s5d["p2_tensor_sha256"]
h = hashlib.sha256()
for k in sorted(s5c["conds_ce"]):
    h.update(k.encode())
    h.update(np.asarray(s5c["conds_ce"][k], dtype="float64").tobytes())
tensor5c_ok = h.hexdigest() == s5c["tensor_sha256"]
print(f"[1] sha: 5d={sha5d[:16]} 5c={sha5c[:16]} tensor5d_ok={tensor_ok} tensor5c_ok={tensor5c_ok}")

docs = s5c["docs"]
cc5c, cc5d = s5c["conds_ce"], s5d["p2_connds_ce"]

# ---------- 2. INDEPENDENT recompute of observables (own indexing, TZ §5) ----------
names = sorted(docs)
L = min(docs[n]["D"] for n in names)
geo = {}
mats = {t: {n: [] for n in DOSES} for t in ("dP2T", "dT", "dloopP2", "dS", "N")}
sI = {}
for name in names:
    g = docs[name]
    T, cut, D = g["T"], g["cut"], g["D"]
    assert D == T - T // 2 - 1, f"{name}: D mismatch"
    geo[name] = g
    ctrl = np.asarray(cc5c[f"{name}|ctrl|0"], dtype="float64")
    assert ctrl.size == T - 1
    ic = cut + np.arange(L) - 1
    s_i = max(float(np.mean(ctrl[ic][8:])), MIN_S)
    sI[name] = s_i
    for n in DOSES:
        exp_len = T + 9 * n - 1
        p2 = np.asarray(cc5d[f"{name}|P2|{n}"], dtype="float64")
        arrs = {t: np.asarray(cc5c[f"{name}|{t}|{n}"], dtype="float64")
                for t in ("loop", "text", "textB", "shuf")}
        assert p2.size == exp_len, f"{name} P2 n{n}: {p2.size} != {exp_len}"
        for t in arrs:
            assert arrs[t].size == exp_len, f"{name} {t} n{n}: {arrs[t].size}"
        idx = cut + 9 * n + np.arange(L) - 1
        mats["dP2T"][n].append((p2[idx] - arrs["text"][idx]) / s_i)
        mats["dT"][n].append((arrs["loop"][idx] - arrs["text"][idx]) / s_i)
        mats["dloopP2"][n].append((arrs["loop"][idx] - p2[idx]) / s_i)
        mats["dS"][n].append((arrs["loop"][idx] - arrs["shuf"][idx]) / s_i)
        mats["N"][n].append((arrs["text"][idx] - arrs["textB"][idx]) / s_i)
for t in mats:
    for n in DOSES:
        mats[t][n] = np.asarray(mats[t][n])
print(f"[2] observables: L={L} (d_com={L-1}), docs={len(names)}")


def win_mean(mat, lo, hi):
    return np.asarray([float(x[lo:hi + 1].mean()) for x in mat])


def flip_null_p95(v, n_perm=2000, seed=SEED):
    v = np.asarray(v, dtype="float64")
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, v.size))
    means = (signs * v).mean(axis=1)
    means = means - means.mean()
    return float(np.percentile(np.abs(means), 95))


def winsor5(v):
    lo, hi = np.percentile(v, [5, 95])
    return np.clip(v, lo, hi)


def boot_ci(v, rng, n_boot=10000):
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------- 3. cross-check with artifact (rng stream exactly as compute_stats) ----------
art = json.load(open(os.path.join(ROOT, "results/AT8/AT8_5d_CE_CONTENT.json"), encoding="utf-8"))
art_ok = {}
for n in DOSES:
    nd = win_mean(mats["N"][n], *SEAM)
    a = art["null"][str(n)]
    art_ok[f"null{n}"] = [abs(flip_null_p95(winsor5(nd)) - a["theta_robust"]) < 1e-12,
                          abs(flip_null_p95(nd) - a["theta_raw"]) < 1e-12,
                          abs(nd.mean() - a["n_mean"]) < 1e-12]
rng = np.random.default_rng(SEED)
for n in DOSES:
    pd = win_mean(mats["dP2T"][n], *SEAM)
    a = art["h1"][str(n)]
    st = stats.binomtest(int(np.sum(pd > 0)), int(np.sum(pd != 0)), 0.5)
    clo, chi = boot_ci(pd, rng)
    ok = (abs(pd.mean() - a["macro_mean"]) < 1e-12 and abs(np.median(pd) - a["median"]) < 1e-12
          and int(np.sum(pd > 0)) == a["k_pos"] and abs(clo - a["ci_lo"]) < 1e-12
          and abs(chi - a["ci_hi"]) < 1e-12 and abs(st.pvalue - a["p"]) < 1e-12
          and all(abs(x - y) < 1e-12 for x, y in zip(pd, a["pd"])))
    art_ok[f"h1_{n}"] = ok
for key, n in (("primary", 8), ("report", 16)):
    Ds, Dt = win_mean(mats["dP2T"][n], *SEAM), win_mean(mats["dP2T"][n], *TAIL)
    a = art["h2"][key]
    rng2 = np.random.default_rng(SEED)  # _paired_flip_test: own rng per call
    sgn = rng2.choice(np.array([-1.0, 1.0]), size=(2000, len(Ds)))
    m1 = (sgn * Ds).mean(axis=1) - (sgn * Dt).mean(axis=1)
    m1 = m1 - m1.mean()
    p = float((np.abs(m1) >= abs(float(Ds.mean() - Dt.mean()))).mean())
    art_ok[f"h2_{key}"] = (abs(float(Ds.mean() - Dt.mean()) - a["paired_D"]) < 1e-12
                           and abs(p - a["paired_p"]) < 1e-12
                           and int(np.sum(Ds < Dt)) == a["n_cross"])
order = [("dloopP2", x) for x in DOSES] + [("dS", x) for x in DOSES]
for key, (tag, nn) in zip(art["h3"]["cells"].keys(), order):
    pd = win_mean(mats[tag][nn], *SEAM)
    a = art["h3"]["cells"][key]
    rng3 = np.random.default_rng(SEED)
    for nnn in DOSES:
        boot_ci(win_mean(mats["dP2T"][nnn], *SEAM), rng3)
    for tt, nnn in order:
        if (tt, nnn) == (tag, nn):
            break
        boot_ci(win_mean(mats[tt][nnn], *SEAM), rng3)
    clo, chi = boot_ci(pd, rng3)
    art_ok[f"h3_{key}"] = (abs(clo - a["ci_lo"]) < 1e-12 and abs(chi - a["ci_hi"]) < 1e-12
                           and abs(pd.mean() - a["mean"]) < 1e-12)
art_ok = {k: [bool(x) for x in v] if isinstance(v, list) else bool(v) for k, v in art_ok.items()}
bad = [k for k, v in art_ok.items() if (not all(v) if isinstance(v, list) else not v)]
print(f"[3] artifact cross-check: {len(art_ok)} blocks, mismatches: {len(bad)} {bad}")

# ---------- 4. per-position maps ----------
def perpos_map(mat, n):
    m = mats[mat][n]
    mu = m.mean(axis=0)
    neg = (m < 0).mean(axis=0)
    rngp = np.random.default_rng(SEED)
    idx = rngp.integers(0, m.shape[0], size=(B_POS, m.shape[0]))
    ci_lo = np.percentile(m[idx].mean(axis=1), 2.5, axis=0)
    ci_hi = np.percentile(m[idx].mean(axis=1), 97.5, axis=0)
    return mu, neg, ci_lo, ci_hi


pp = {}
for n in DOSES:
    mu, neg, clo, chi = perpos_map("dP2T", n)
    pp[f"dP2T_{n}"] = dict(mu=[round(float(x), 5) for x in mu],
                           negfrac=[round(float(x), 3) for x in neg],
                           ci_lo=[round(float(x), 5) for x in clo],
                           ci_hi=[round(float(x), 5) for x in chi],
                           max_neg_d=int(np.argmin(mu)),
                           d_CI_excl0=[int(d) for d in range(L) if chi[d] < 0])
for n in DOSES:
    mu, neg, clo, chi = perpos_map("dloopP2", n)
    pp[f"dloopP2_{n}"] = dict(mu=[round(float(x), 5) for x in mu],
                              d_CI_excl0=[int(d) for d in range(L) if chi[d] < 0])
    mu, neg, clo, chi = perpos_map("dS", n)
    pp[f"dS_{n}"] = dict(mu=[round(float(x), 5) for x in mu],
                         d_CI_excl0=[int(d) for d in range(L) if chi[d] < 0])
print("[4] per-position maps")
for n in DOSES:
    d = pp[f"dP2T_{n}"]
    ex = d["d_CI_excl0"]
    print(f"    n={n}: max_neg d={d['max_neg_d']} (mu={d['mu'][d['max_neg_d']]:.4f}); "
          f"CI<0: W0={sum(1 for x in ex if x <= 7)} W_seam={sum(1 for x in ex if 8 <= x <= 23)} "
          f"W_tail={sum(1 for x in ex if x >= 24)} total={len(ex)}")

# ---------- 5. per-doc W_seam by dose ----------
pd_seam = {n: win_mean(mats["dP2T"][n], *SEAM) for n in DOSES}
perdoc = {}
for i, name in enumerate(names):
    row = {str(n): round(float(pd_seam[n][i]), 5) for n in DOSES}
    row["signs"] = "".join("-" if pd_seam[n][i] < 0 else "+" for n in DOSES)
    row["domain"] = geo[name]["domain"]
    perdoc[name] = row
kpos = {n: int(np.sum(pd_seam[n] > 0)) for n in DOSES}
nzero = {n: int(np.sum(pd_seam[n] == 0)) for n in DOSES}
sign_pat = {}
for row in perdoc.values():
    sign_pat[row["signs"]] = sign_pat.get(row["signs"], 0) + 1
print(f"[5] k_pos: {kpos}; zero: {nzero}; sign patterns: {sign_pat}")

# ---------- 6. dose-response ----------
rho_doc = {f"{a}x{b}": round(float(stats.spearmanr(pd_seam[a], pd_seam[b]).statistic), 4)
           for a, b in ((2, 8), (2, 16), (4, 8), (4, 16))}
mag = {n: dict(macro=round(float(pd_seam[n].mean()), 5),
               median=round(float(np.median(pd_seam[n])), 5),
               sd=round(float(pd_seam[n].std()), 5)) for n in DOSES}
print(f"[6] spearman: {rho_doc}")
print(f"    magnitude: {mag}")

# ---------- 7. math_3 + null outliers ----------
nd_seam = {n: win_mean(mats["N"][n], *SEAM) for n in DOSES}
null_rank = {}
for n in DOSES:
    order2 = np.argsort(nd_seam[n])
    null_rank[str(n)] = [[names[i], round(float(nd_seam[n][i]), 4)] for i in order2[:3]]
ix3 = names.index("math_3")
m3 = {str(n): dict(dP2T=round(float(pd_seam[n][ix3]), 5), N=round(float(nd_seam[n][ix3]), 5))
      for n in DOSES}
print(f"[7] math_3: {m3}")
print(f"    null top3: {null_rank}")

# ---------- 8. windows per dose ----------
w0 = {str(n): round(float(win_mean(mats["dP2T"][n], 0, 7).mean()), 5) for n in DOSES}
wf = {str(n): round(float(win_mean(mats["dP2T"][n], 8, 31).mean()), 5) for n in DOSES}
print(f"[8] W0 macro: {w0}; W_full macro: {wf}")

# ---------- 9. power of rule (a) ----------
power, need = {}, {}
for n in DOSES:
    mu, sd = float(pd_seam[n].mean()), float(pd_seam[n].std())
    p_neg = 0.5 * (1 + erf(mu / (sd * 2 ** 0.5))) if sd > 0 else 1.0
    p_pass = float(binom.cdf(9, 32, 1 - p_neg))
    need_n = None
    for N in range(32, 401):
        if float(binom.cdf(int(0.28 * N), N, 1 - p_neg)) >= 0.9:
            need_n = N
            break
    power[str(n)] = dict(p_neg=round(p_neg, 4), E_kpos=round(32 * (1 - p_neg), 2),
                         P_pass_a=round(p_pass, 4), kpos=kpos[n],
                         p_obs=round(float(stats.binomtest(kpos[n], 32, 0.5).pvalue), 6))
    need[str(n)] = need_n
print(f"[9] power: {power}")
print(f"    N for P(a)>=0.9: {need}")

# ---------- 10. s_i ----------
s_floor = sum(1 for v in sI.values() if v <= MIN_S + 1e-12)
smin, smax = min(sI.values()), max(sI.values())
macro_nofloor = {}
for n in DOSES:
    vals = []
    for name in names:
        ctrl = np.asarray(cc5c[f"{name}|ctrl|0"], dtype="float64")
        T, cut = geo[name]["T"], geo[name]["cut"]
        ic = cut + np.arange(L) - 1
        s_raw = float(np.mean(ctrl[ic][8:]))
        p2 = np.asarray(cc5d[f"{name}|P2|{n}"], dtype="float64")
        tx = np.asarray(cc5c[f"{name}|text|{n}"], dtype="float64")
        idx = cut + 9 * n + np.arange(L) - 1
        vals.append(float(np.mean((p2[idx] - tx[idx]) / s_raw)))
    macro_nofloor[str(n)] = round(float(np.mean(vals)), 5)
print(f"[10] s_i: min={smin:.4f} max={smax:.4f} floor={s_floor}/32; macro no-floor: {macro_nofloor}")

# ---------- 11. K* per dose (holdout, diagnostic only) ----------
kstar = {}
for n in DOSES:
    mu, _, _, _ = perpos_map("dP2T", n)
    ref = float(np.mean(np.abs(mu[8:17])))
    K = 8
    for Kk in range(8, 25):
        if float(np.mean(np.abs(mu[8:Kk]))) >= 0.5 * ref:
            K = Kk
    kstar[str(n)] = K
print(f"[11] K* per dose: {kstar}")

# ---------- 12. H2 per-position ----------
h2pp = {}
for n in (2, 4, 8, 16):
    Ds, Dt = win_mean(mats["dP2T"][n], *SEAM), win_mean(mats["dP2T"][n], *TAIL)
    h2pp[str(n)] = dict(D=round(float(Ds.mean() - Dt.mean()), 5), n_cross=int(np.sum(Ds < Dt)))
h2pp["perpos_n8_d20_39"] = [round(float(x), 5) for x in mats["dP2T"][8].mean(axis=0)[20:40]]
print(f"[12] H2: {h2pp}")

# ---------- 13. per-domain ----------
domtab = {}
for dom in sorted({geo[n]["domain"] for n in names}):
    ix = [i for i, n in enumerate(names) if geo[n]["domain"] == dom]
    domtab[dom] = {str(n): dict(macro=round(float(np.mean(pd_seam[n][ix])), 4),
                                kpos=int(np.sum(pd_seam[n][ix] > 0)),
                                vals=[round(float(x), 3) for x in pd_seam[n][ix]]) for n in DOSES}
print("[13] per-domain (8 docs each):")
for dom, tab in domtab.items():
    print("    " + dom + ": " + "  ".join(
        f"n{n}: m={tab[str(n)]['macro']:+.3f} k+={tab[str(n)]['kpos']}/8" for n in DOSES))

# ---------- 14. covariate ----------
t8seam = []
for name in names:
    T, cut = geo[name]["T"], geo[name]["cut"]
    tx8 = np.asarray(cc5c[f"{name}|text|8"], dtype="float64")
    idx8 = cut + 9 * 8 + np.arange(L) - 1
    t8seam.append(float(np.mean(tx8[idx8[8:24]]) / sI[name]))
rho_cov = float(stats.spearmanr(np.asarray(t8seam), pd_seam[8]).statistic)
print(f"[14] rho covariate recomputed={rho_cov:.4f} (artifact {art['covariate']['rho']})")

# ---------- 15. loop vs P2 phrase comparison ----------
loop_ids = [561, 523, 668, 381, 5467, 506, 279, 5926, 13]
p2_ids = [561, 6236, 668, 381, 5467, 303, 279, 13592, 13]
shared = sum(1 for a, b in zip(loop_ids, p2_ids) if a == b)
print(f"[15] loop vs P2: {shared}/9 shared; diff positions "
      f"{[i for i, (a, b) in enumerate(zip(loop_ids, p2_ids)) if a != b]}")

# ---------- 16. per-position null ----------
null_pp = {str(n): [round(float(x), 5) for x in mats["N"][n].mean(axis=0)[0:32]] for n in DOSES}

# ---------- 17. context occupancy of the P2 block ----------
occ = {}
for n in DOSES:
    for d in (0, 8, 15, 23, 24, 31):
        ctx = 127 + 18 * n + d
        occ[f"n{n}_d{d}"] = round(18 * n / ctx, 4)
print(f"[17] P2 block share of context (max-cut approx): {occ}")

json.dump(dict(sha5d=sha5d, sha5c=sha5c, tensor5d_ok=tensor_ok, tensor5c_ok=tensor5c_ok,
               art_ok=art_ok, perpos=pp, perdoc=perdoc, kpos=kpos, nzero=nzero,
               sign_pat=sign_pat, rho_doc=rho_doc, mag=mag, math3=m3, null_rank=null_rank,
               w0=w0, wf=wf, power=power, need=need, s_floor=s_floor,
               smin=round(smin, 5), smax=round(smax, 5), macro_nofloor=macro_nofloor,
               kstar=kstar, h2pp=h2pp, domtab=domtab, rho_cov=rho_cov, null_pp=null_pp,
               sI={k: round(v, 5) for k, v in sI.items()}, occ=occ),
          open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\nDONE wall={time.time() - t0:.1f}s -> {OUT_JSON}")
