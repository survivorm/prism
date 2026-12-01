#!/usr/bin/env python
"""S11 v3 r3: юниты + негативные тесты гейтов (ТЗ §9 P2).

Запуск: python experiments/_audit_checks/s11_v3_units.py
Маркер: S11_V3_UNITS_DONE (в stdout).
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "s11"))
import s11_v3_influence as M  # noqa: E402
import s11_pool_structure as PS  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    status = "ok" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILS.append(name)


# --- 1. bucket / cnt_t / resid -------------------------------------------------
check("bucket B1", M.bucket(1) == "B1")
check("bucket B2", M.bucket(2) == "B2" and M.bucket(3) == "B2")
check("bucket B3", M.bucket(4) == "B3" and M.bucket(10) == "B3")

ids = [1, 2, 1, 3, 1, 2, 4, 1]
t = 7
cm = M.cnt_t_map(ids, t)
check("cnt_t", cm[1] == 4 and cm[2] == 2 and cm[3] == 1 and cm[4] == 1)
check("resid j=0 (tok=1, window excl j)", M.resid_of(ids, t, 0) == 3)
check("resid j=3 (tok=3, no repeats)", M.resid_of(ids, t, 3) == 0)
# окно [t-32, t] excl j: 40x[5], t=30, j=30 => k in [0,30], k!=30 => 30
check("resid window boundary", M.resid_of([5] * 40, 30, 30) == 30)


# --- 2. pick_substitute (ЕДИНАЯ формула, детерминизм) --------------------------
cand_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 10, 20, 21, 22]  # t=15
t2 = 15
jp1 = M.pick_substitute(cand_ids, t2, 12, "docA")  # tok=10, cnt=3 => B2
jp2 = M.pick_substitute(cand_ids, t2, 12, "docA")
check("substitute deterministic", jp1 == jp2)
check("substitute same bucket", jp1 is not None and M.bucket(M.cnt_t_map(cand_ids, t2)[jp1]) == "B2"
      and jp1 != 10, f"jp={jp1}")
check("substitute from C_t", jp1 in set(cand_ids[: t2 + 1]))
# единственный B1-токен => нет кандидата
check("no_bucket_substitute (unique B1)", M.pick_substitute([10, 10, 10, 20], 3, 3, "x") is None)
# B1 с другими B1-кандидатами
check("substitute B1 works", M.pick_substitute([7, 8, 9], 2, 0, "x") in (8, 9))


# --- 3. pick_swap_k / pick_n2 ----------------------------------------------------
k = M.pick_swap_k([100, 200, 300, 400, 500], 4, 0, "d")
check("swap_k nearest right", k == 1)
k2 = M.pick_swap_k([100, 200, 300, 400, 500], 4, 4, "d")
check("swap_k nearest left", k2 == 3)
n2 = M.pick_n2([1, 2, 3], 2, 0, "d", 1000)
check("n2 not in C_t", n2 not in {1, 2, 3})


# --- 4. bag_ce (N1) ---------------------------------------------------------------
ids4 = [5, 6, 5, 7, 8, 9]
t4 = 4  # C_t = [5,6,5,7,8], y = 9
cm4 = M.cnt_t_map(ids4, t4)
inf_b = M.bag_ce(ids4, t4, 2, 6, 9, cm4)  # tok=5 (cnt=2), jp=6
check("bag_ce degenerate (y not in {tok,jp})", abs(inf_b) < 1e-12)
inf_b2 = M.bag_ce(ids4, t4, 2, 6, 5, cm4)
check("bag_ce nonzero when y==tok", inf_b2 != 0.0)


# --- 5. _exact_wilcoxon (R-конвенция) -------------------------------------------------
p, n, z = M._exact_wilcoxon([1.0, 1.0, 1.0, 1.0])
check("wilcoxon n=4 all +", abs(p - 0.125) < 1e-12, f"p={p}")
p, n, z = M._exact_wilcoxon([1.0, 1.0, 1.0])
check("wilcoxon n=3 all +", abs(p - 0.25) < 1e-12, f"p={p}")
p, n, z = M._exact_wilcoxon([0.0, 0.0, 0.0])
check("wilcoxon all zeros", p == 1.0 and n == 0 and z == 3)
p, n, z = M._exact_wilcoxon([1.0, -1.0, 1.0, -1.0])
check("wilcoxon tie symmetric (E=5, |w-5|>=0)", abs(p - 1.0) < 1e-12, f"p={p}")
p, n, z = M._exact_wilcoxon([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
check("wilcoxon n=8 all +", abs(p - 2 / 256) < 1e-12, f"p={p}")
p, n, z = M._exact_wilcoxon([1.0, 2.0, -1.0])
# ранги: |1|=1(|2|... ) — |1|,|1|,|2|: ранги 1,1 -> 1.5,1.5; 2 -> 3. W+ = 1.5+3 = 4.5; E = 3;
# все 8 подмножеств сумм: 0,1.5,1.5,3,3,4.5,4.5,6; |w-3|>=1.5: 0,1.5,1.5,4.5,4.5,6 => 6/8 = 0.75
check("wilcoxon mixed n=3", abs(p - 0.75) < 1e-12, f"p={p}")


# --- 6. global_sign_perm_test -------------------------------------------------------
S, p, nt = M.global_sign_perm_test([(0, 1, 1.0, 1.0), (1, 1, 1.0, 1.0)], [0, 1])
check("gsp 2 docs same sign", nt == 4 and abs(p - 0.5) < 1e-12, f"p={p}")
S, p, nt = M.global_sign_perm_test([(0, 1, 1.0, 1.0), (1, 1, -1.0, 1.0)], [0, 1])
check("gsp 2 docs mixed (S_obs=0 => p=1)", abs(p - 1.0) < 1e-12, f"p={p}")
S, p, nt = M.global_sign_perm_test([(0, 1, 1.0, 1.0), (1, 2, 1.0, 1.0), (2, 3, 1.0, 1.0)], [0, 1, 2])
check("gsp 3 docs all +", nt == 8 and abs(p - 0.25) < 1e-12, f"p={p}")
S, p, nt = M.global_sign_perm_test([(0, 1, 2.0, 2.0)], [0])
check("gsp 1 doc p=1", p == 1.0, f"p={p}")
# стандартизация: delta/m_d
S, p, nt = M.global_sign_perm_test([(0, 1, 1.0, 0.5), (0, 2, 1.0, 0.5), (1, 1, -1.0, 0.5)], [0, 1])
# doc_sum: doc0 = 1/0.5 + 1/0.5 = 4; doc1 = -1/0.5 = -2; S_obs = 2; шаблоны: (4,-2)->2, (-4,-2)->-6,
# (4,2)->6, (-4,2)->-2 => |S|: 2,6,6,2 => >= 2: все 4 => p = 1.0
check("gsp standardized", abs(p - 1.0) < 1e-12, f"p={p} S={S}")


# --- 7. _spearman_exact_p -------------------------------------------------------------
d6 = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
m6 = [5.0, 3.0, 1.5, 1.0, 0.5, 0.3]
rho, p = M._spearman_exact_p(d6, m6)
check("spearman monotone decreasing", abs(rho + 1.0) < 1e-12 and abs(p - 2 / 720) < 1e-12,
      f"rho={rho}, p={p}")
rho, p = M._spearman_exact_p(d6, [5.0, 3.0, 1.5, 1.0, 0.5, 100.0])
check("spearman non-decreasing p>0.05", p > 0.05, f"rho={rho}, p={p}")


# --- 8. coef_mde ---------------------------------------------------------------------
for n in (3, 4, 5, 6, 7):
    c = M.coef_mde(n)
    check(f"coef({n}) frozen", abs(c - M.COEF_FROZEN[n]) < 1e-4, f"c={c}")


# --- 9. mc_mde_global (воспроизводимость) -----------------------------------------------
sd_d = {1: 2.0, 2: 1.5, 4: 1.0, 8: 0.8, 16: 0.5, 32: 0.4}
m_d = {1: 5.0, 2: 3.0, 4: 1.5, 8: 1.0, 16: 0.5, 32: 0.3}
units = [(d_, dd) for d_ in range(10) for dd in (1, 2, 4)]
mc1 = M.mc_mde_global(sd_d, m_d, units, list(range(10)), B=300, seed=123)
mc2 = M.mc_mde_global(sd_d, m_d, units, list(range(10)), B=300, seed=123)
check("mc reproducible", mc1[0] == mc2[0], f"mde={mc1[0]}")
check("mc mde > 0", mc1[0] is not None and mc1[0] > 0, f"mde={mc1[0]}")


# --- 10. analyze: синтезированные вердикты ------------------------------------------------
def synth(scale_by_d, neg_d=None):
    """10 docs; для каждого d: ВСЕ 10 docs с парой (n_pair=10); low: -(scale+1)-0.1·(doc%2),
    high: -scale+0.1·(doc%2) (=> Δ = 1+0.2·(doc%2) ∈ {0.8, 1.2}, sd > 0);
    neg_d: high = -(2*scale+1)+0.1·(doc%2) (=> Δ < 0)."""
    meas = []
    docs = list(range(10))
    for d in (1, 2, 4, 8, 16, 32):
        scale = scale_by_d[d]
        for doc in docs:
            e = 0.1 * (doc % 2)
            for t in (128, 224):
                j = t + 1 - d
                base = {"doc": doc, "t": t, "d": d, "j": j, "tok": 1, "y": 2, "w": "low",
                        "resid": 0, "cnt_t": 1, "bucket": "B1", "ce0": 2.0, "jp": 3}
                meas.append({**base, "inf_main": float(-(scale + 1.0) - e),
                             "inf_idrem": -(scale + 1.0), "inf_n2": -scale, "inf_n3": -scale,
                             "inf_bag": 0.0, "kl_main": 0.1})
                hi_val = float(-(2 * scale + 1) + e) if neg_d == d else float(-scale + e)
                meas.append({**base, "w": "high", "resid": 1, "cnt_t": 2, "bucket": "B2",
                             "inf_main": hi_val, "inf_idrem": hi_val, "inf_n2": -scale,
                             "inf_n3": -scale, "inf_bag": 0.0, "kl_main": 0.1})
    return meas, docs


scales = {1: 5.0, 2: 3.0, 4: 1.5, 8: 1.0, 16: 0.5, 32: 0.3}
meas, docs = synth(scales)
res = M.analyze(meas, docs, is_pilot=False)
check("synthetic YES", res["verdict"] == "YES",
      f"verdict={res['verdict']} reason={res.get('verdict_reason')}")
check("synthetic p_global min", abs(res["p_global"] - 2 / 1024) < 1e-12, f"p={res['p_global']}")
check("synthetic tested=6", res["n_tested"] == 6, f"tested={res['tested']}")

meas, docs = synth(scales, neg_d=8)
res = M.analyze(meas, docs, is_pilot=False)
check("synthetic UNDETERMINED (mixed sign)", res["verdict"] == "UNDETERMINED",
      f"verdict={res['verdict']} reason={res.get('verdict_reason')}")

# NO: Δ=0 на всех d (high == low per d), med_abs по d (G6 проходит), mde_global мало
meas0 = []
for d in (1, 2, 4, 8, 16, 32):
    scale = scales[d]
    for doc in range(10):
        for t in (128, 224):
            j = t + 1 - d
            for w_, r_, c_, b_ in (("low", 0, 1, "B1"), ("high", 1, 2, "B2")):
                meas0.append({"doc": doc, "t": t, "d": d, "j": j, "tok": 1, "y": 2, "w": w_,
                              "resid": r_, "cnt_t": c_, "bucket": b_, "ce0": 2.0, "jp": 3,
                              "inf_main": float(-(scale + 1.0)), "inf_idrem": -(scale + 1.0),
                              "inf_n2": -scale, "inf_n3": -scale, "inf_bag": 0.0, "kl_main": 0.1})
res0 = M.analyze(meas0, list(range(10)), is_pilot=False, mde_global=0.0001)
check("synthetic NO", res0["verdict"] == "NO",
      f"verdict={res0['verdict']} reason={res0.get('verdict_reason')}")

# пилот: verdict pilot_no_verdict + mde_global (MC с уменьшенным B)
old_b = M.B_MC
M.B_MC = 300
try:
    res_p = M.analyze(meas, docs, is_pilot=True,
                      mc_units=[(d_, dd) for d_ in range(6, 16) for dd in (1, 2, 4, 8, 16)])
finally:
    M.B_MC = old_b
check("pilot verdict", res_p["verdict"] == "pilot_no_verdict")
check("pilot mde_global present", res_p["pilot"]["mde_global"] is not None,
      f"mde={res_p['pilot']['mde_global']}")


# --- 11. негативные тесты гейтов -----------------------------------------------------------
import numpy as _np  # noqa: E402


def make_fake_forward(poison_n0=False):
    """Фейк forward_ce_kl: ce = 2.0 + 0.001*ids[t+1]; poison_n0: +1e-7 на 2-м вызове per t
    (N0-forward). logp — заглушка (kl_div патчится отдельно)."""

    def fake(model, torch, ids, t, device):
        if not hasattr(model, "call_log"):
            model.call_log = {}
        model.call_log[t] = model.call_log.get(t, 0) + 1
        n = model.call_log[t]
        ce = 2.0 + 0.001 * ids[t + 1]
        if poison_n0 and n == 2:
            ce = ce + 1e-7

        class L:
            pass
        return ce, L()

    return fake


LONG_IDS = list(range(400))
LONG_T = 330
from types import SimpleNamespace  # noqa: E402
FAKE_TK = SimpleNamespace(vocab_size=50000)

# G1: N0-forward отравлен => RuntimeError (INSTRUMENT_DEFECT)
m_fake = SimpleNamespace()
orig_fwd, orig_kl = M.forward_ce_kl, M.kl_div
M.forward_ce_kl = make_fake_forward(poison_n0=True)
M.kl_div = lambda a, b, t: 0.1
try:
    try:
        M.measure_doc(m_fake, None, FAKE_TK, LONG_IDS, 0, "cpu", LONG_T, lambda s: None)
        check("G1 negative test (poisoned N0)", False, "no error")
    except RuntimeError as e:
        check("G1 negative test (poisoned N0)", "G1/G3" in str(e), str(e)[:60])
finally:
    M.forward_ce_kl, M.kl_div = orig_fwd, orig_kl

# G2: substitute из чужого бакета => AssertionError
m_fake2 = SimpleNamespace()
M.forward_ce_kl = make_fake_forward()
M.kl_div = lambda a, b, t: 0.1
orig_pick = M.pick_substitute


def bad_pick(ids, t, j, doc_id):
    cm = M.cnt_t_map(ids, t)
    for v, c in cm.items():
        if c == 1 and v != ids[j]:
            return v
    return orig_pick(ids, t, j, doc_id)


M.pick_substitute = bad_pick
try:
    ids_g2 = list(range(400))
    ids_g2[128] = 5
    ids_g2[50] = 5  # cnt_t(5) = 2 => B2 на j=128 (d=1, t=128)
    try:
        M.measure_doc(m_fake2, None, FAKE_TK, ids_g2, 0, "cpu", LONG_T, lambda s: None)
        check("G2 negative test (foreign bucket)", False, "no error")
    except AssertionError as e:
        check("G2 negative test (foreign bucket)", "G2" in str(e), str(e)[:60])
finally:
    M.pick_substitute = orig_pick

# G6: med_abs(1) < 3*med_abs(32) => INSTRUMENT_DEFECT
meas_g6, docs_g6 = synth({d: 0.3 for d in (1, 2, 4, 8, 16, 32)})
res_g6 = M.analyze(meas_g6, docs_g6, is_pilot=False)
check("G6 negative test (no decay)", res_g6["verdict"] == "INSTRUMENT_DEFECT",
      f"verdict={res_g6['verdict']}")

# G8: wrong pool sha => SystemExit
orig_sha = PS.POOL_SHA
PS.POOL_SHA = "deadbeef" * 8
try:
    try:
        PS.load_pool(os.getcwd())
        check("G8 negative test (bad sha)", False, "no error")
    except SystemExit:
        check("G8 negative test (bad sha)", True)
finally:
    PS.POOL_SHA = orig_sha

# --- итог ---------------------------------------------------------------------------
if FAILS:
    print(f"S11_V3_UNITS_FAILED: {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("S11_V3_UNITS_DONE")
