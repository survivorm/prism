#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT8_5d машина r1.3: disk-only реанализ (P1–P6, docs/dynamic/AT8_5d_RECOMMENDATIONS.md §7).

Правило 10 (AGENTS): изменение правил = новая ревизия машины + disk-only реанализ +
публикация ОБОИХ вердиктов. Store/форварды НЕ перепускаются. Sторы только чтение:
AT8_5d_store.json (fde91c71…), AT8_5c_store.json (6d207fca… — pinned).

PRE-REGISTERED PRAVILA r1.3 (r1.2 = MARGINAL·PRESENT·SOLITON_PRESENT, воспроизводится
функциями машины AT8_5d.build_obs/compute_stats/decide и сверяется с артефактом):

 R1 (P1): A = shuf−text, B = loop−shuf, C = loop−P2 — публикуются и вердиктируются
    по отдельности (W_seam, per-doc means, по каждой дозе); A = ΔP2T + dloopP2 − dS.
    H1_final = min(H1, A) в порядке NULL < MARGINAL < CONFIRMED. ΔP2T — сводка.
 R2 (P2): (a) заменяется стратификацией по наблюдаемому A (порог −0.05 — предзапись,
    snooping-риск зафиксирован в ответах): S1 = {A < −0.05}, S2 = {A ≥ −0.05}.
    (a') = |mean(ΔP2T per-doc в страте)| > θ_robust в КАЖДОЙ страте с размером ≥ 4
    (страт <4 — report-only, не фейлят). Публикуется размер подмножества, на котором
    держится знак (responder share n_neg/32 + Clopper–Pearson CI).
 R3 (P5): мощность как предусловие: p_neg = Φ(−|mu|/(sd·√2)) по per-doc ΔP2T (W_seam),
    E_kpos = 32·(1−p_neg); если E_kpos > 12 (порог — предзапись) → sign_test_unfit:
    сигн-тест по всем 32 докам непригоден, (a') — primary, сигн-тест report-only.
 R4 (P6): (b) — симметрично, вердикт по RAW/RAW (предзапись): |macro_raw| > θ_raw;
    winsor-вариант (|macro_w5| > θ_robust) публикуется. θ на обоих вариантах.
 R5: (c) boot CI_hi < 0 (B=10000, seed 0, per-doc W_seam mean) и (d) median < 0 —
    без изменений с r1.2.
 R6 (P4): specificity-гейт: |macro_raw| ≥ 2·|N̄| на каждой дозе, N̄ = raw mean per-doc
    null N̄(W_seam) = (text−textB)/s_i (поле null[n].n_mean, как в RECOMMENDATIONS §5:
    0.0081/0.0314/0.0894/0.1587 → отношения 11.8/7.5/2.5/0.83). Winsor-вариант
    отношения публикуется как диагностика.
 R7: dose pass = (a')∧(b)∧(c)∧(d)∧(P4); CONTENT: CONFIRMED ≥3/4, MARGINAL 2/4,
    NULL ≤1/4 (как r1.2).
 R8 (P3): dose-гейт (отдельный компонент): |macro_raw| неубывающий по n с допуском
    падения ≤20 % на каждом шаге (2→4→8→16); DOSE_STABLE / DOSE_LIMITED.
 R9: A_verdict: (b_A) |macro_A| > θ_rob, (c_A) CI_hi_A < 0, (d_A) median_A < 0,
    (a_A) sigн-тест (k_pos≤9, p<0.05) — если P5 unfit и для A, (a_A) report-only и
    из pass исключается.
 R10: B/C — per-dose клетки (mean, CI B=10000 seed 0, contains_0, sign,
    |macro|/θ_rob); PRESENT, если CI исключает 0 на ≥3/4 доз (как H3).
 R11: H2 (localization) и H3 (soliton) — без изменений (из r1.2-репродуции).
 R12: вердикт r1.3 = "{H1_final}·{loc}·{soliton}·DOSE_{STABLE|LIMITED}".

Само-аудит: (i) r1.2 воспроизводится функциями машины и сверяется с артефактом
(вердикт + per-dose поля); (ii) A = dP2T + dloopP2 − dS сверяется с прямым
(per-doc) вычислением (shuf−text)/s_i; (iii) |N̄_w5| сверяется с 0.0081/0.0315/
0.0883/0.1587; (iv) идентичность сторов по sha (файл-sha 5d=fde91c71, 5c=6d207fca).
"""
import json
import os
import sys
import time

import numpy as np
from scipy import special as sps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments", "at8"))

import AT8_5 as A5  # noqa: E402
import AT8_5d as A5D  # noqa: E402

S5D = os.path.join(ROOT, "results", "AT8", "AT8_5d_store.json")
S5C = os.path.join(ROOT, "results", "AT8", "AT8_5c_store.json")
ART = os.path.join(ROOT, "results", "AT8", "AT8_5d_CE_CONTENT.json")
OUT = os.path.join(ROOT, "results", "AT8", "AT8_5d_r13_REANALYSIS.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_5d_r13_reanalyze.log")
DOSES = A5D.DOSES
SEAM = A5D.SEAM
SEED = A5D.SEED
N_BOOT = A5D.N_BOOT
MACHINE = "at8_5d-r1"
SUBREV = "r1.3"
A_THRESH = -0.05          # R2: порог страт (предзапись)
STRAT_MIN = 4             # R2: минимальный размер страта для фейла (предзапись)
P5_THRESH = 12.0          # R3: порог E_kpos (предзапись)
P4_RATIO = 2.0            # R6: |macro| ≥ 2·|N̄|
P3_TOL = 0.80             # R8: допуск падения ≤20 %
NBAR_REF = {2: 0.0081, 4: 0.0315, 8: 0.0883, 16: 0.1587}      # RECOMMENDATIONS §5 (округление)

_log_buf = []


def logline(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    _log_buf.append(line)


def win_mean(mat, lo, hi):
    return np.asarray([float(x[lo:hi + 1].mean()) for x in mat], dtype="float64")


def winsor_doc(v):
    v = np.asarray(v, dtype="float64")
    lo, hi = np.percentile(v, [5, 95])
    return np.clip(v, lo, hi)


def binom_ci(n_neg, n):
    """Clopper–Pearson 95% CI доли «ответчиков» (доки с ΔP2T < 0)."""
    from scipy.stats import binomtest
    iv = binomtest(int(n_neg), int(n), 0.5).proportion_ci(confidence_level=0.95)
    return float(iv.low), float(iv.high)


def e_kpos(pd):
    """R3: E[k_pos] при пулированном эффекте (normal approx на наблюдаемых mu/sd)."""
    mu, sd = float(pd.mean()), float(pd.std())
    if sd <= 0:
        return 32.0 if mu < 0 else 0.0, 1.0 if mu < 0 else 0.0
    p_neg = 0.5 * (1.0 + sps.erf(mu / (sd * 2 ** 0.5)))
    return float(32 * (1.0 - p_neg)), p_neg


def main():
    t0 = time.time()
    logline(f"AT8_5d машина {MACHINE} subrev {SUBREV}: disk-only reanalysis (P1–P6)")
    with open(S5D, encoding="utf-8") as f:
        s5d = json.load(f)
    with open(S5C, encoding="utf-8") as f:
        s5c = json.load(f)
    with open(ART, encoding="utf-8") as f:
        art = json.load(f)
    logline(f"store 5d sha={(s5d.get('script_sha256') or s5d.get('script_sha', 'n/a'))[:16]} "
            f"p2_ce={len(s5d['p2_connds_ce'])} | 5c-стор: docs={len(s5c['docs'])} "
            f"ce={len(s5c['conds_ce'])}")

    # ---- R11-проверка 0: идентичность сторов (претензия на «те же данные»)
    import hashlib
    def _file_sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    sha5d, sha5c = _file_sha(S5D), _file_sha(S5C)
    assert sha5d.startswith("fde91c71"), f"5d-стор изменился: {sha5d[:8]}"
    assert sha5c.startswith("6d207fca"), f"5c-стор != pinned: {sha5c[:8]}"
    logline(f"store-ша: 5d={sha5d[:8]} 5c={sha5c[:8]} (pinned, совпадение)")
    assert len(s5c["conds_ce"]) == 576, f"5c-стор: {len(s5c['conds_ce'])} условий != 576"
    assert len(s5d["p2_connds_ce"]) == 128, "5d-стор: P2-условий != 128"

    # ---- воспроизведение r1.2 функциями машины
    problems = []
    rows = A5D.build_obs(s5d, s5c, problems)
    assert not problems, f"build_obs: {problems[:3]}"
    res12 = A5D.compute_stats(rows)
    all_hard_ok = True
    v12, why12 = A5D.decide(res12, all_hard_ok, problems)
    logline(f"r1.2 (функции машины): {v12} ({why12})")
    assert v12 == art["verdict"], \
        f"r1.2-репродукция {v12} != артефакт {art['verdict']} — стоп"
    # per-dose сверка r1.2 с артефактом (макро, k_pos, CI, pass)
    r12_check = {}
    for n in DOSES:
        d12, d_art = res12["h1"][str(n)], art["h1"][str(n)]
        ok = (abs(d12["macro_mean"] - d_art["macro_mean"]) < 1e-12
              and d12["k_pos"] == d_art["k_pos"]
              and abs(d12["ci_hi"] - d_art["ci_hi"]) < 1e-12
              and d12["pass_"] == d_art["pass_"])
        r12_check[str(n)] = ok
        assert ok, f"r1.2-репродукция n={n} расходится с артефактом"
    logline(f"r1.2 per-dose сверка с артефактом: {r12_check}")

    # ---- матрицы
    dP2T, dT, dloopP2, dS, nN = (rows[k] for k in ("dP2T", "dT", "dloopP2", "dS", "nN"))
    A = {n: dP2T[n] + dloopP2[n] - dS[n] for n in DOSES}   # shuf−text = ΔP2T + dloopP2 − dS
    # само-аудит (ii): A = прямое (shuf−text)/s_i из сторов
    cc5c = s5c["conds_ce"]
    geo = rows["geo"]
    L = rows["d_com"] + 1
    for n in DOSES:
        direct = []
        for name in sorted(geo):
            _T_, cut = geo[name]["T"], geo[name]["cut"]
            ctrl = np.asarray(cc5c[f"{name}|ctrl|0"], dtype="float64")
            ic = cut + np.arange(L) - 1
            s_i = max(float(np.mean(ctrl[ic][8:])), A5D.MIN_S)
            a_s = np.asarray(cc5c[f"{name}|shuf|{n}"], dtype="float64")
            a_t = np.asarray(cc5c[f"{name}|text|{n}"], dtype="float64")
            idx = cut + A5D.P2_LEN * n + np.arange(L) - 1
            direct.append((a_s[idx] - a_t[idx]) / s_i)
        direct = win_mean(np.asarray(direct, dtype="float64"), SEAM[0], SEAM[1])
        dev = float(np.max(np.abs(win_mean(A[n], SEAM[0], SEAM[1]) - direct)))
        assert dev < 1e-12, f"A-идентичность n={n}: max dev {dev}"
    logline("A = dP2T + dloopP2 − dS == прямое (shuf−text)/s_i: 1e-12 OK")

    out = dict(
        machine=MACHINE, machine_subrevision=SUBREV,
        rules="r1.3 = P1–P6 (RECOMMENDATIONS §7) + уточнения ответов (R2 порог −0.05 и "
              "responder share, R3 порог 12 — предзаписи); R1–R12 в docstring скрипта",
        stores=dict(s5d_file_sha=sha5d, s5c_file_sha=sha5c),
        r12=dict(verdict=v12, why=why12, per_dose=r12_check,
                 content=res12["h1"]["content"], n_pass=res12["h1"]["n_pass"],
                 loc=("PRESENT" if res12["h2"]["primary"]["present"] else "ABSENT"),
                 soliton=res12["h3"]["soliton"]),
        doses={}, A={}, B={}, C={}, dose_gate=None, h1_final=None,
        verdict_r13=None, verdicts_published=[v12, None],
        wall_s=None,
    )

    # ---- null: N̄ per dose (R6): независимый пересчёт (text−textB)/s_i + кросс-чек
    nbar_raw, nbar_w5 = {}, {}
    for n in DOSES:
        vals = []
        for name in sorted(geo):
            _T, cut = geo[name]["T"], geo[name]["cut"]
            ctrl = np.asarray(cc5c[f"{name}|ctrl|0"], dtype="float64")
            ic = cut + np.arange(L) - 1
            s_i = max(float(np.mean(ctrl[ic][8:])), A5D.MIN_S)
            tx = np.asarray(cc5c[f"{name}|text|{n}"], dtype="float64")
            tb = np.asarray(cc5c[f"{name}|textB|{n}"], dtype="float64")
            idx = cut + A5D.P2_LEN * n + np.arange(L) - 1
            w = idx[SEAM[0]:SEAM[1] + 1]   # W_seam, как в build_obs
            vals.append(float((tx[w] - tb[w]).mean()) / s_i)
        vals = np.asarray(vals, dtype="float64")
        nbar_raw[n] = float(vals.mean())
        nbar_w5[n] = float(winsor_doc(vals).mean())
        dev = abs(nbar_raw[n] - res12["null"][str(n)]["n_mean"])
        assert dev < 1e-9, f"N̄ n={n}: пересчёт {nbar_raw[n]} != машина {res12['null'][str(n)]['n_mean']}"
        assert abs(abs(nbar_raw[n]) - NBAR_REF[n]) < 2e-3, \
            f"|N̄| n={n} = {abs(nbar_raw[n]):.4f} != {NBAR_REF[n]} (RECOMMENDATIONS §5)"
    logline("|N̄| (null n_mean) = " + " / ".join(f"{abs(nbar_raw[n]):.4f}" for n in DOSES)
            + " (кросс-чек §5 OK, машина==пересчёт 1e-9)")

    rng = np.random.default_rng(SEED)

    def dose_block(pd, null_th, n):
        """Общий блок правил для одного контраста (R2–R6)."""
        pd = np.asarray(pd, dtype="float64")
        macro = float(pd.mean())
        macro_w5 = float(winsor_doc(pd).mean())
        med = float(np.median(pd))
        ci = A5.boot_ci(pd, rng, N_BOOT)
        st = A5.sign_test(pd)
        e_k, p_neg = e_kpos(pd)
        block = dict(
            macro=macro, macro_w5=macro_w5, median=med,
            ci_lo=ci["lo"], ci_hi=ci["hi"], k_pos=int(st["k"]),
            sign_p=float(st["p"]),
            e_kpos=round(e_k, 2), p_neg=round(p_neg, 4),
            sign_test_unfit=bool(e_k > P5_THRESH),
            theta_robust=null_th["theta_robust"], theta_raw=null_th["theta_raw"],
            specificity_raw=abs(macro) / abs(nbar_raw[n]) if nbar_raw[n] != 0 else None,
            specificity_w5=abs(macro) / abs(nbar_w5[n]) if nbar_w5[n] != 0 else None,
        )
        return block, (macro, macro_w5, med, ci, st, e_k)

    for n in DOSES:
        th = res12["null"][str(n)]
        # --- H1: ΔP2T
        pd12 = win_mean(dP2T[n], SEAM[0], SEAM[1])
        blk, (macro, macro_w5, med, ci, st, e_k) = dose_block(pd12, th, n)
        # R2: стратификация по A
        A_doc = win_mean(A[n], SEAM[0], SEAM[1])
        s1 = A_doc < A_THRESH
        strata = {}
        a_ok = True
        for label, mask in (("S1_A_lt_-0.05", s1), ("S2_A_ge_-0.05", ~s1)):
            vals = pd12[mask]
            rec = dict(n_docs=int(mask.sum()),
                       macro=float(vals.mean()) if mask.sum() else None)
            if rec["n_docs"] >= STRAT_MIN:
                rec["pass"] = bool(abs(vals.mean()) > th["theta_robust"])
                a_ok = a_ok and rec["pass"]
            else:
                rec["pass"] = None  # report-only
            strata[label] = rec
        n_neg = int(np.sum(pd12 < 0))
        ci_lo_b, ci_hi_b = binom_ci(n_neg, 32)
        # R4: (b) — raw/raw (предзапись); winsor — report
        b_raw = bool(abs(macro) > th["theta_raw"])
        b_w5 = bool(abs(macro_w5) > th["theta_robust"])
        c_ci = bool(ci["hi"] < 0)
        d_med = bool(med < 0)
        p4 = bool(abs(macro) >= P4_RATIO * abs(nbar_raw[n]))
        pass_ = bool(a_ok and b_raw and c_ci and d_med and p4)
        out["doses"][str(n)] = dict(
            dP2T=blk,
            a_strat=strata, a_pass=bool(a_ok),
            responder=dict(n_neg=n_neg, share=n_neg / 32.0,
                           ci_lo=ci_lo_b, ci_hi=ci_hi_b),
            b_raw=b_raw, b_winsor_report=b_w5,
            c_ci=c_ci, d_median=d_med, p4_specificity=p4,
            pass_=pass_)
        # --- P1: A (shuf−text)
        pdA = A_doc
        blkA, (mA, mA_w5, medA, ciA, stA, e_kA) = dose_block(pdA, th, n)
        aA_sign = bool(stA["k"] <= A5D.K_SIGN_MAX and stA["p"] < A5D.ALPHA)
        aA_report_only = bool(e_kA > P5_THRESH)
        aA_pass = aA_sign if not aA_report_only else None
        passA = bool((aA_pass if aA_pass is not None else True)
                     and (abs(mA) > th["theta_robust"])
                     and ciA["hi"] < 0 and medA < 0)
        out["A"][str(n)] = dict(macro=blkA["macro"], macro_w5=blkA["macro_w5"],
                                median=blkA["median"], ci_lo=blkA["ci_lo"],
                                ci_hi=blkA["ci_hi"], k_pos=blkA["k_pos"],
                                sign_p=blkA["sign_p"], e_kpos=blkA["e_kpos"],
                                a_sign=aA_sign, a_sign_report_only=aA_report_only,
                                b=bool(abs(mA) > th["theta_robust"]),
                                c_ci=bool(ciA["hi"] < 0), d_median=bool(medA < 0),
                                pass_=passA)
        # --- P1: B (loop−shuf), C (loop−P2) — H3-стиль
        for key, mat in (("B", dS), ("C", dloopP2)):
            pdB = win_mean(mat[n], SEAM[0], SEAM[1])
            ciB = A5.boot_ci(pdB, rng, N_BOOT)
            stB = A5.sign_test(pdB)
            out[key].setdefault(str(n), {})
            out[key][str(n)] = dict(
                macro=float(pdB.mean()), ci_lo=ciB["lo"], ci_hi=ciB["hi"],
                k_pos=int(stB["k"]), p=float(stB["p"]),
                contains_0=bool(ciB["lo"] <= 0.0 <= ciB["hi"]),
                mean_over_theta_robust=round(abs(float(pdB.mean())) / th["theta_robust"], 4)
                if th["theta_robust"] > 0 else None)

    # --- вердикты
    n_pass = sum(1 for n in DOSES if out["doses"][str(n)]["pass_"])
    h1 = "CONFIRMED" if n_pass >= 3 else ("MARGINAL" if n_pass == 2 else "NULL")
    nA = sum(1 for n in DOSES if out["A"][str(n)]["pass_"])
    hA = "CONFIRMED" if nA >= 3 else ("MARGINAL" if nA == 2 else "NULL")
    order = {"NULL": 0, "MARGINAL": 1, "CONFIRMED": 2}
    h1_final = h1 if order[h1] <= order[hA] else hA
    out["h1_final"] = dict(H1=h1, H1_n_pass=n_pass, A=hA, A_n_pass=nA,
                           final=h1_final,
                           rule="R1: min(H1, A) в порядке NULL<MARGINAL<CONFIRMED")

    # --- B/C verdict (R10)
    for key in ("B", "C"):
        k_present = sum(1 for n in DOSES if not out[key][str(n)]["contains_0"])
        out[key]["verdict"] = "PRESENT" if k_present >= 3 else "ABSENT"
        out[key]["n_present"] = k_present

    # --- P3 dose-гейт (R8)
    mags = [abs(out["doses"][str(n)]["dP2T"]["macro"]) for n in DOSES]
    steps = []
    ok3 = True
    for (n1, n2, v1, v2) in zip(DOSES, DOSES[1:], mags, mags[1:]):
        ok = bool(v2 >= P3_TOL * v1)
        ok3 = ok3 and ok
        steps.append(dict(step=f"{n1}->{n2}", v1=round(v1, 4), v2=round(v2, 4), pass_=ok))
    out["dose_gate"] = dict(verdict="DOSE_STABLE" if ok3 else "DOSE_LIMITED",
                            rule="R8: |macro| неубывающий, допуск падения <=20 % (предзапись)",
                            steps=steps)

    loc = out["r12"]["loc"]
    sol = out["r12"]["soliton"]
    v13 = f"{h1_final}·{loc}·{sol}·{out['dose_gate']['verdict']}"
    out["verdict_r13"] = v13
    out["verdicts_published"] = [v12, v13]
    out["wall_s"] = round(time.time() - t0, 1)
    out["note"] = ("r1.3 — ревизия правил (P1–P6), данные те же (store не перепускается); "
                   "r1.2 = MARGINAL·PRESENT·SOLITON_PRESENT остаётся опубликованным "
                   "(правило 10). Trackio: disk-only reanalysis ~секунды, wall_s в "
                   "артефакте (exemption, как мета-артефакты E-40).")

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        return o

    sys.path.insert(0, ROOT)
    from tools.artifact_io import dump_json_atomic as dja
    dja(_clean(out), OUT)
    logline(f"артефакт → {OUT}")
    logline(f"VERDICT r1.2: {v12}")
    logline(f"VERDICT r1.3: {v13}")
    logline(f"wall {out['wall_s']} s")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(_log_buf) + "\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
