#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S11 шаг A (model-free): ОРТОГОНАЛЬНОСТЬ наблюдаемых `inf`/`kl`/`margin` + что даёт композит.

Вход (только чтение): results/local_probe/s11_v3_probe_rep.json
  (36 клеток (doc,t,d) × k_rep=4 реплики: inf[k], kl[k], margin[k], ce0, margin0, w, resid, status).
Контекст: docs/dynamic/S11_V3_PROBE_REP_REPORT.md (зонд реплик: σ_b > порога, k_треб = ∞).
Вопрос (гипотеза архитектора): мощность может добавить не усреднение РЕПЛИК, а несколько
ОРТОГОНАЛЬНЫХ НАБЛЮДАЕМЫХ; композит снижает σ_b только если ошибки наблюдаемых слабо
коррелированы. Считаем числами: (1) корреляции уровней (все 36 клеток, руки, и ПО d),
(2) корреляции ошибок (шум замены), (3) σ_b/σ_w/CV_b по d и рукам, (4) ортогонализация
(остатки OLS — глобально и по d), (5) m_треб, (6) знак и шкала.

Соглашения (жёстко, чтобы не смешивать статистики — AGENTS.md п.1):
  σ_w      = sqrt(mean_{c∈группа} var_c(ddof=1)) — ВСЕГДА внутри той же группы (arm×d), что и σ_b;
             GATE: для d|all совпадает с σ_within зонда (1e-9) — provenance, не доверие;
  σ_b      = sd(средних по клеткам группы, ddof=1) — ИМЕННО эта статистика входит в mde/порог,
             поэтому CV_b = σ_b/median|mean| и m_треб считаются от неё (одна статистика с двух сторон);
  ANOVA-σ_b = sqrt(max(0, var(means) − σ_w²/n)) — только диагностика (как в отчёте зонда);
  CV_thr   = 0.1·sqrt(5)/1.6625 = 0.13449… (порог mde80 при n=5);
  m_треб   = σ_w²/(thr² − σ_b²) для σ_mean(m)=sqrt(σ_b²+σ_w²/m) ≤ thr, None(=∞) при σ_b ≥ thr;
  композиты (все — на стандартизованных глобальным sd значениях, т.е. безразмерные):
    z_comp  = mean(z_inf, z_kl, z_margin)             — «наивный» композит (как в ТЗ шага A);
    z_align = mean(z_inf, −z_kl, −z_margin)           — знак-согласованный с inf (знаки взяты ИЗ
              корреляций уровня, т.е. data-driven: если наблюдаемые про один и тот же целевой логит,
              их надо складывать с согласованными знаками — это честный тест «сложения информации»);
    z_orth  = mean(z_inf, z_e_margin, z_e_kl), e_* — остатки OLS y~inf (глобальный фит по 36 клеткам).

Только numpy/scipy, без модели и форвардов. Артефакт — dump_json_atomic (allow_nan=False).
Финальный маркер: S11_OBS_ORTHOGONALITY_DONE.
"""
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402

IN = ROOT / "results/local_probe/s11_v3_probe_rep.json"
OUT = ROOT / "results/local_probe/s11_obs_orthogonality.json"
LOG = ROOT / "logs/S11/s11_obs_orthogonality.log"
IN_SHA_EXPECT = "e8ca6bc8f8b73bb7484ce0413dcd080499d59b95391d8b65fccba894a6b85c9d"  # отчёт зонда §0
OBS = ("inf", "kl", "margin")
OBS_ORTH = ("inf", "e_margin", "e_kl")
COMPS = ("z_comp", "z_align", "z_orth")
D_GRID = (1, 8, 32)
FLOOR_REL, N_DOCS_MDE, COEF_MDE80 = 0.1, 5, 1.6625
CV_THR = FLOOR_REL * math.sqrt(N_DOCS_MDE) / COEF_MDE80

_T0 = datetime.now(timezone.utc)


def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f(x):
    """numpy/float → python float; нефинитное → None (JSON строгий: allow_nan=False)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def fs(v, spec=".4f"):
    """Формат для лога: None → ''."""
    return "" if v is None else format(v, spec)


def corr_pair(x, y):
    """Pearson r/p + Spearman rho/p; при n<3 или нулевой дисперсии — None (не додумывать)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(x.size)
    out = {"n": n, "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return out
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)
    out.update(pearson_r=f(pr[0]), pearson_p=f(pr[1]),
               spearman_rho=f(sr[0]), spearman_p=f(sr[1]))
    return out


def corr_matrix(d, names):
    m = {}
    for i, a in enumerate(names):
        for b in names[i:]:
            m[f"{a}~{b}"] = corr_pair(d[a], d[b])
    return m


def ols(y, x):
    """OLS y = a + b·x. Возвращает a,b,R²,r,p,n и остаток."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(x.size)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    pr = stats.pearsonr(x, y)
    return {"n": n, "a": f(a), "b": f(b), "r2": f(r2),
            "pearson_r": f(pr[0]), "pearson_p": f(pr[1]), "resid": res}


def bundle(vals, sig_w):
    """σ_b/σ_w/median|·|/CV_b/m_треб для набора средних ОДНОЙ группы (σ_w — из той же группы)."""
    v = np.asarray(vals, dtype=float)
    n = int(v.size)
    out = {"n_cells": n, "sd_means": None, "sigma_b_anova": None, "sigma_w": f(sig_w),
           "median_abs_mean": f(np.median(np.abs(v))) if n else None,
           "cv_b": None, "cv_b_limit_inf_m": None, "cv_b_anova": None,
           "sigma_b_over_thresh": None, "m_required": None, "m_required_ceil": None}
    if n == 0:
        return out
    med = float(np.median(np.abs(v)))
    thr = CV_THR * med
    if n >= 2:
        sd = float(np.std(v, ddof=1))
        out["sd_means"] = f(sd)
        out["cv_b"] = f(sd / med) if med > 0 else None
        out["cv_b_limit_inf_m"] = out["cv_b"]
        out["sigma_b_over_thresh"] = f(sd / thr) if thr > 0 else None
        if sig_w is not None:
            sig_b = math.sqrt(max(0.0, float(np.var(v, ddof=1)) - float(sig_w) ** 2 / n))
            out["sigma_b_anova"] = f(sig_b)
            out["cv_b_anova"] = f(sig_b / med) if med > 0 else None
            if thr > 0 and thr ** 2 - sd ** 2 > 0:
                mreq = float(sig_w) ** 2 / (thr ** 2 - sd ** 2)
                out["m_required"] = f(mreq)
                out["m_required_ceil"] = int(math.ceil(mreq))
    return out


def std_series(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std(ddof=1), float(x.mean()), float(x.std(ddof=1))


def sig_w_of(reps):
    """σ_w = sqrt(mean_cells var_c(ddof=1)); reps — список массивов реплик (k_rep каждый)."""
    return float(np.sqrt(np.mean([np.var(r, ddof=1) for r in reps])))


def make_comps(X, mu, sd, signs):
    """X — (n,3,k) реплики трёх наблюдаемых; mu/sd — по наблюдаемым (3,).
    Возвращает z_comp = mean(z_inf,z_kl,z_margin), z_align = mean(z_inf,s_kl·z_kl,s_mg·z_margin),
    z_inf (для отсчёта масштаба сигнала)."""
    Zg = {o: (X[:, j, :] - mu[j]) / sd[j] for j, o in enumerate(OBS)}
    zc = np.mean([Zg[o] for o in OBS], axis=0)
    za = np.mean([Zg["inf"], signs["kl"] * Zg["kl"], signs["margin"] * Zg["margin"]], axis=0)
    return {"z_comp": zc, "z_align": za, "z_inf": Zg["inf"]}


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    logf = open(LOG, "w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"[S11_ORTH] start {_T0.isoformat(timespec='seconds')}")
    in_sha = sha256_of(IN)
    script_sha = sha256_of(Path(__file__))
    log(f"[S11_ORTH] input  {IN.relative_to(ROOT)} sha256={in_sha}")
    log(f"[S11_ORTH] script sha256={script_sha}")
    log(f"[S11_ORTH] CV_b threshold = {FLOOR_REL}*sqrt({N_DOCS_MDE})/{COEF_MDE80} = {CV_THR:.6f}")
    if in_sha != IN_SHA_EXPECT:
        log(f"[S11_ORTH] GATE_FAIL: input sha256 {in_sha} != published {IN_SHA_EXPECT} — STOP")
        logf.close()
        sys.exit(3)

    src = json.loads(IN.read_text(encoding="utf-8"))
    rows = sorted(src["rows"], key=lambda r: (r["doc"], r["t"], r["d"]))
    k_rep = int(src["k_rep"])
    assert src["n_cells"] == len(rows) == 36, (src["n_cells"], len(rows))
    assert all(r["status"] == "ok" for r in rows), "не все клетки ok"
    assert all(len(r[o]) == k_rep and r["k_eff"] == k_rep for r in rows for o in OBS), "k_eff != k_rep"

    dev_mean = max(abs(float(np.mean(r[o])) - r[f"{o}_mean"]) for r in rows for o in OBS)
    log(f"[S11_ORTH] GATE_MEAN max|mean(rep) − *_mean| = {dev_mean:.3e}")
    assert dev_mean < 1e-12, dev_mean

    cells = [{o: np.asarray(r[o], dtype=float) for o in OBS} for r in rows]
    meta = [{"doc": r["doc"], "t": r["t"], "d": r["d"], "w": r["w"], "resid": r["resid"],
             "ce0": f(r["ce0"]), "margin0": f(r["margin0"]),
             **{f"{o}_mean": f(r[f"{o}_mean"]) for o in OBS}} for r in rows]
    D = np.array([r["d"] for r in rows])
    W = np.array([r["w"] for r in rows])
    all_mask = np.ones(len(rows), bool)

    # ================= 1. УРОВНИ =================
    lvl = {o: np.array([r[f"{o}_mean"] for r in rows], dtype=float) for o in OBS}
    levels = {"marginal_note": ("уровни — средние по k_rep; корреляции публикуются на трёх разрезах, "
                                "т.к. шкала |inf| различается по d в ~200× (d=1 vs d=32)"),
              "slices": {}}
    slices = [("all", all_mask), ("high", W == "high"), ("low", W == "low")]
    slices += [(f"d={d}", D == d) for d in D_GRID]
    for tag, mask in slices:
        sub = {o: lvl[o][mask] for o in OBS}
        pm = corr_matrix(sub, OBS)
        levels["slices"][tag] = {"n": int(mask.sum()), "pearson": pm,
                                 "spearman": {k: v["spearman_rho"] for k, v in pm.items()}}
    log("\n=== 1. УРОВНИ (средние по клеткам) ===")
    for tag, blk in levels["slices"].items():
        log(f"-- {tag}: n={blk['n']}")
        for k, v in blk["pearson"].items():
            log(f"   {k:18s} n={v['n']:<3d} r={fs(v['pearson_r'])} p={fs(v['pearson_p'],'.3g')} "
                f"rho={fs(v['spearman_rho'])} p_s={fs(v['spearman_p'],'.3g')}")

    # ================= 2. ШУМ ЗАМЕНЫ =================
    devs = {o: np.concatenate([c[o] - c[o].mean() for c in cells]) for o in OBS}
    n_within = int(devs["inf"].size)
    within_pear = corr_matrix(devs, OBS)
    sig_w = {o: sig_w_of([c[o] for c in cells]) for o in OBS}
    sig_w_devrms = {o: float(np.sqrt(np.mean([np.var(c[o], ddof=0) for c in cells]))) for o in OBS}

    gate_w = []
    for d in D_GRID:
        sel = [c for c, dd in zip(cells, D) if dd == d]
        for o in ("inf", "margin"):
            mine = sig_w_of([c[o] for c in sel])
            pub = src["aggregates"][f"{d}|all"][o]["sd_within"]
            assert abs(mine - pub) < 1e-9, (d, o, mine, pub)
            gate_w.append({"d": d, "observable": o, "mine": f(mine), "published": f(pub),
                           "abs_diff": f(abs(mine - pub))})

    log(f"\n=== 2. ШУМ ЗАМЕНЫ (dev = x_rep − mean_cells, пул {n_within} строк) ===")
    log(f"GATE_SIGMA_W vs зонд: max|diff| = {max(g['abs_diff'] for g in gate_w):.2e} (порог 1e-9) — OK")
    for k, v in within_pear.items():
        log(f"   {k:18s} n={v['n']:<4d} r={fs(v['pearson_r'])} p={fs(v['pearson_p'],'.3g')} "
            f"rho={fs(v['spearman_rho'])}")
    for o in OBS:
        log(f"   sigma_within[{o:6s}] = {sig_w[o]:.6f}   (dev-RMS {sig_w_devrms[o]:.6f})")

    # --- композиты: z_comp (наивный), z_align (знаки из корреляций с inf), z_orth (см. §4) ---
    zs, scale = [], {}
    for o in OBS:
        z, mu, sd = std_series(np.concatenate([c[o] for c in cells]))
        scale[o] = {"mean": f(mu), "sd": f(sd)}
        zs.append(z.reshape(len(cells), k_rep))
    Zc = np.mean(zs, axis=0)
    z_inf_mean = zs[0].reshape(len(rows), k_rep).mean(axis=1)
    X3 = np.array([np.stack([c[o] for o in OBS]) for c in cells])          # (36,3,k)
    mu_g = X3.reshape(-1, 3).mean(0)
    sd_g = X3.reshape(-1, 3).std(0, ddof=1)
    signs = {"kl": None, "margin": None}  # заполняется ниже (после корреляций уровня)
    sign_kl = -1.0 if levels["slices"]["all"]["pearson"]["inf~kl"]["pearson_r"] < 0 else 1.0
    sign_mg = -1.0 if levels["slices"]["all"]["pearson"]["inf~margin"]["pearson_r"] < 0 else 1.0
    signs.update({"kl": sign_kl, "margin": sign_mg})
    Za = np.mean([zs[0], sign_kl * zs[1], sign_mg * zs[2]], axis=0)
    rho_pairs = [within_pear["inf~kl"]["pearson_r"], within_pear["inf~margin"]["pearson_r"],
                 within_pear["kl~margin"]["pearson_r"]]
    assert all(r is not None for r in rho_pairs), "rho ошибок не определилась — STOP"
    rho_bar = float(np.mean([r for r in rho_pairs if r is not None]))
    # для z_align ошибки складываются как s_i·dev_i ⇒ pairwise ρ → s_i·s_j·ρ_ij
    sgn = {"inf": 1.0, "kl": sign_kl, "margin": sign_mg}
    pairs_sig = [("inf", "kl"), ("inf", "margin"), ("kl", "margin")]
    rho_align = float(np.mean([sgn[a] * sgn[b] * within_pear[f"{a}~{b}"]["pearson_r"] for a, b in pairs_sig]))
    m_eff_align = 3 / (1 + 2 * rho_align)
    log(f"   sigma_within[z_comp]  = {sig_w_of([Zc[i] for i in range(len(rows))]):.6f}  "
        f"rho_bar(ошибки, исходные знаки) = {rho_bar:.4f}")
    log(f"   sigma_within[z_align] = {sig_w_of([Za[i] for i in range(len(rows))]):.6f}  "
        f"rho_bar_align = {rho_align:.4f}  m_eff(k=3) = {m_eff_align:.4f}  "
        f"(знаки: kl×{sign_kl:+.0f}, margin×{sign_mg:+.0f})")

    # ================= 3. МЕЖКЛЕТОЧНАЯ КОМПОНЕНТА (σ_b, CV_b) =================
    series = dict(lvl)
    series.update({"z_comp": Zc.mean(axis=1), "z_align": Za.mean(axis=1)})
    reps_of = {o: [c[o] for c in cells] for o in OBS}
    reps_of.update({"z_comp": [Zc[i] for i in range(len(rows))],
                    "z_align": [Za[i] for i in range(len(rows))]})
    between = {}
    for tag, mask in (("all", all_mask), ("high", W == "high"), ("low", W == "low")):
        between[tag] = {}
        for d in D_GRID:
            m = mask & (D == d)
            if m.sum() == 0:
                continue
            idx = np.flatnonzero(m)
            between[tag][str(d)] = {}
            for o in ("inf", "kl", "margin", "z_comp", "z_align"):
                sw = sig_w_of([reps_of[o][i] for i in idx]) if len(idx) >= 2 else None
                between[tag][str(d)][o] = bundle(series[o][m], sw)
    log("\n=== 3. МЕЖКЛЕТОЧНАЯ КОМПОНЕНТА (σ_b = sd средних; σ_w — из той же группы) ===")
    log(f"{'d':>3} {'arm':>5} {'coll':>8} {'n':>3} {'sd_b':>9} {'sd_b_ANOVA':>10} {'sigma_w':>9} "
        f"{'med|mean|':>9} {'CV_b':>7} {'ok':>3} {'sd_b/thr':>8} {'m_req':>8}")
    for tag in ("all", "high", "low"):
        for d in D_GRID:
            for o in ("inf", "kl", "margin", "z_comp", "z_align"):
                b = between[tag].get(str(d), {}).get(o)
                if b is None:
                    continue
                ok = "" if b["cv_b"] is None else ("YES" if b["cv_b"] <= CV_THR else "no")
                log(f"{d:>3} {tag:>5} {o:>8} {b['n_cells']:>3} {fs(b['sd_means'],'.4f'):>9} "
                    f"{fs(b['sigma_b_anova'],'.4f'):>10} {fs(b['sigma_w'],'.4f'):>9} "
                    f"{fs(b['median_abs_mean'],'.4f'):>9} {fs(b['cv_b'],'.3f'):>7} {ok:>3} "
                    f"{fs(b['sigma_b_over_thresh'],'.2f'):>8} "
                    f"{('inf' if b['m_required'] is None else fs(b['m_required'],'.1f')):>8}")

    # --- 3b. композиты с ВНУТРИ-d стандартизацией: сопоставимый масштаб с одиночной наблюдаемой
    # (CV_b инвариантен к масштабу одной наблюдаемой, но НЕ к сдвигу: глобальная стандартизация
    # оставляет в z компоненты сдвиг (mean_d − mean_global)/sd_global, который на d=32 в ~85×
    # больше самой внутригрупповой шкалы ⇒ CV_b такого композита несопоставим с CV_b(inf).
    # Поэтому публикуются ОБА семейства + измеренные смещения.) ---
    comp_d, between_d = {}, {}
    for d in D_GRID:
        idx = np.flatnonzero(D == d)
        Xg = X3[idx]
        flat = Xg.reshape(-1, 3)
        mu_d = flat.mean(0)
        sd_d = flat.std(0, ddof=1)
        comp_d[str(d)] = {"idx": idx, "G": make_comps(Xg, mu_d, sd_d, signs),
                          "mu": [f(v) for v in mu_d], "sd": [f(v) for v in sd_d],
                          "global_offsets": {(o): f((mu_d[j] - mu_g[j]) / sd_g[j])
                                             for j, o in enumerate(OBS)},
                          "global_offset_scale": f(float(np.max(np.abs((mu_d - mu_g) / sd_g)))),
                          "in_group_scale_of_signal": {
                              o: f(np.median(np.abs(flat[:, j])) / sd_g[j]) for j, o in enumerate(OBS)}}
        between_d[str(d)] = {}
        for tag, mask in (("all", all_mask), ("high", W == "high"), ("low", W == "low")):
            sel = [j for j, i in enumerate(idx) if mask[i]]
            if not sel:
                continue
            between_d[str(d)][tag] = {}
            for name in ("z_comp", "z_align", "z_inf"):
                G = comp_d[str(d)]["G"][name][sel]
                between_d[str(d)][tag][name] = bundle(G.mean(1), sig_w_of(list(G)))
    log("\n=== 3b. КОМПОЗИТЫ С ВНУТРИ-d СТАНДАРТИЗАЦИЕЙ (сопоставимый CV_b) ===")
    log(f"{'d':>3} {'arm':>5} {'coll':>9} {'n':>3} {'sd_b':>9} {'sigma_w':>9} {'med|mean|':>9} "
        f"{'CV_b':>7} {'ok':>3} {'sd_b/thr':>8} {'m_req':>8}")
    for d in ("1", "8", "32"):
        for tag in ("all", "high", "low"):
            for name in ("z_inf", "z_comp", "z_align"):
                b = between_d[d].get(tag, {}).get(name)
                if b is None:
                    continue
                ok = "" if b["cv_b"] is None else ("YES" if b["cv_b"] <= CV_THR else "no")
                log(f"{d:>3} {tag:>5} {name:>9} {b['n_cells']:>3} {fs(b['sd_means'],'.4f'):>9} "
                    f"{fs(b['sigma_w'],'.4f'):>9} {fs(b['median_abs_mean'],'.4f'):>9} "
                    f"{fs(b['cv_b'],'.3f'):>7} {ok:>3} {fs(b['sigma_b_over_thresh'],'.2f'):>8} "
                    f"{('inf' if b['m_required'] is None else fs(b['m_required'],'.1f')):>8}")
    log("-- измеренные смещения глобальной шкалы (mean_d − mean_global)/sd_global и внутригрупповая "
        "шкала сигнала median|x|/sd_global:")
    for d in ("1", "8", "32"):
        c = comp_d[d]
        log(f"   d={d:>2} offsets={ {o: round(v, 3) for o, v in c['global_offsets'].items()} } "
            f"in-group signal={ {o: round(v, 4) for o, v in c['in_group_scale_of_signal'].items()} }")

    # ================= 4. ОРТОГОНАЛИЗАЦИЯ (остатки OLS) =================
    orth = {"global": {}, "by_d": {}}
    for tag, yname, xname in (("margin~inf", "margin", "inf"), ("kl~inf", "kl", "inf"),
                              ("kl~margin", "kl", "margin")):
        fit = ols(lvl[yname], lvl[xname])
        e = fit["resid"]
        eb = bundle(e, None)
        base = bundle(lvl[yname], None)
        other = "kl" if yname == "margin" else "margin"
        c_other = corr_pair(e, lvl[other])
        orth["global"][tag] = {
            "y": yname, "x": xname, "n": fit["n"], "a": fit["a"], "b": fit["b"],
            "r2": fit["r2"], "pearson_r": fit["pearson_r"], "pearson_p": fit["pearson_p"],
            "sd_e": eb["sd_means"], "median_abs_e": eb["median_abs_mean"],
            "cv_b_e": eb["cv_b"], "sd_b_over_thresh_e": eb["sigma_b_over_thresh"],
            "corr_e_with": other, "corr_e_with_r": c_other["pearson_r"],
            "corr_e_with_p": c_other["pearson_p"], "corr_e_with_rho": c_other["spearman_rho"],
            "corr_e_with_n": c_other["n"],
            "base_sd_means": base["sd_means"], "base_median_abs_mean": base["median_abs_mean"],
            "base_cv_b": base["cv_b"], "base_sd_b_over_thresh": base["sigma_b_over_thresh"],
            "sd_e_over_base_sd": f(abs(eb["sd_means"] / base["sd_means"])),
            "median_e_over_base_median": f(abs(eb["median_abs_mean"] / base["median_abs_mean"])),
            "note_global": "фит по 36 клеткам СМЕШИВАЕТ шкалы d (130×) — читать вместе с by_d"}
        for d in D_GRID:
            m = D == d
            fit_d = ols(lvl[yname][m], lvl[xname][m])
            idx = np.flatnonzero(m)
            res_reps = [cells[i][yname] - (fit_d["a"] + fit_d["b"] * cells[i][xname]) for i in idx]
            eb_d = bundle(fit_d["resid"], sig_w_of(res_reps))
            base_d = bundle(lvl[yname][m], sig_w_of([cells[i][yname] for i in idx]))
            orth["by_d"].setdefault(str(d), {})[tag] = {
                "y": yname, "x": xname, "n": fit_d["n"], "a": fit_d["a"], "b": fit_d["b"],
                "r2": fit_d["r2"], "pearson_r": fit_d["pearson_r"], "pearson_p": fit_d["pearson_p"],
                "sd_e": eb_d["sd_means"], "sigma_w_e": eb_d["sigma_w"],
                "median_abs_e": eb_d["median_abs_mean"], "cv_b_e": eb_d["cv_b"],
                "sd_b_over_thresh_e": eb_d["sigma_b_over_thresh"],
                "m_required_e": eb_d["m_required"],
                "base_sd_means": base_d["sd_means"], "base_cv_b": base_d["cv_b"],
                "base_sd_b_over_thresh": base_d["sigma_b_over_thresh"],
                "sd_e_over_base_sd": f(abs(eb_d["sd_means"] / base_d["sd_means"])),
                "median_e_over_base_median": f(abs(eb_d["median_abs_mean"] / base_d["median_abs_mean"]))}
    log("\n=== 4. ОРТОГОНАЛИЗАЦИЯ (OLS; global = 36 клеток, by_d = 12 клеток) ===")
    for tag, v in orth["global"].items():
        log(f"-- GLOBAL {tag}: n={v['n']} b={fs(v['b'])} a={fs(v['a'])} R2={fs(v['r2'])} "
            f"r={fs(v['pearson_r'])} p={fs(v['pearson_p'],'.3g')}")
        log(f"   sd_e={fs(v['sd_e'])} med|e|={fs(v['median_abs_e'])} CV_b(e)={fs(v['cv_b_e'],'.3f')} "
            f"CV_b(base)={fs(v['base_cv_b'],'.3f')} sd_e/sd_base={fs(v['sd_e_over_base_sd'],'.3f')} "
            f"med_e/med_base={fs(v['median_e_over_base_median'],'.3f')} "
            f"sd_e/thr={fs(v['sd_b_over_thresh_e'],'.2f')} "
            f"corr(e,{v['corr_e_with']})={fs(v['corr_e_with_r'])} p={fs(v['corr_e_with_p'],'.3g')}")
    log(f"{'d':>3} {'fit':>12} {'b':>9} {'R2':>6} {'sd_e':>9} {'CV_b(e)':>8} {'CV_b(base)':>10} "
        f"{'med_e/med_b':>11} {'sd_e/thr':>8} {'m_req(e)':>8}")
    for d in ("1", "8", "32"):
        for tag, v in orth["by_d"][d].items():
            log(f"{d:>3} {tag:>12} {fs(v['b'],'.4f'):>9} {fs(v['r2'],'.3f'):>6} "
                f"{fs(v['sd_e'],'.4f'):>9} {fs(v['cv_b_e'],'.3f'):>8} {fs(v['base_cv_b'],'.3f'):>10} "
                f"{fs(v['median_e_over_base_median'],'.3f'):>11} "
                f"{fs(v['sd_b_over_thresh_e'],'.2f'):>8} "
                f"{('inf' if v['m_required_e'] is None else fs(v['m_required_e'],'.1f')):>8}")

    # 4b. композит ортогонализованных {inf, e_margin, e_kl}
    a_m, b_m = orth["global"]["margin~inf"]["a"], orth["global"]["margin~inf"]["b"]
    a_k, b_k = orth["global"]["kl~inf"]["a"], orth["global"]["kl~inf"]["b"]
    rm = [c["margin"] - (a_m + b_m * c["inf"]) for c in cells]
    rk = [c["kl"] - (a_k + b_k * c["inf"]) for c in cells]
    zs_o = []
    for col in (np.concatenate([c["inf"] for c in cells]), np.concatenate(rm), np.concatenate(rk)):
        z, _, _ = std_series(col)
        zs_o.append(z.reshape(len(cells), k_rep))
    Zo = np.mean(zs_o, axis=0)
    devs_o = {"inf": devs["inf"], "e_margin": np.concatenate([v - v.mean() for v in rm]),
              "e_kl": np.concatenate([v - v.mean() for v in rk])}
    within_orth = corr_matrix(devs_o, OBS_ORTH)
    series["z_orth"] = Zo.mean(axis=1)
    reps_of["z_orth"] = [Zo[i] for i in range(len(rows))]
    between_orth = {}
    for d in D_GRID:
        m = D == d
        idx = np.flatnonzero(m)
        between_orth[str(d)] = bundle(series["z_orth"][m], sig_w_of([Zo[i] for i in idx]))
    log("\n=== 4b. КОМПОЗИТ ОРТОГОНАЛИЗОВАННЫХ {inf, e_margin, e_kl} ===")
    for k, v in within_orth.items():
        log(f"   dev {k:22s} n={v['n']:<4d} r={fs(v['pearson_r'])} rho={fs(v['spearman_rho'])}")
    log(f"   sigma_within: e_margin={sig_w_of(rm):.6f} e_kl={sig_w_of(rk):.6f} "
        f"z_orth={sig_w_of([Zo[i] for i in range(len(rows))]):.6f}")
    for d in D_GRID:
        b = between_orth[str(d)]
        log(f"   d={d:>2} n={b['n_cells']:>2} sd_b={fs(b['sd_means'])} med|m|={fs(b['median_abs_mean'])} "
            f"CV_b={fs(b['cv_b'],'.3f')} sd_b/thr={fs(b['sigma_b_over_thresh'],'.2f')} "
            f"m_req={'inf' if b['m_required'] is None else fs(b['m_required'],'.1f')}")

    # ================= 5. СКОЛЬКО НАБЛЮДАЕМЫХ НУЖНО =================
    k_obs = 3
    rho_curve = []
    for rho in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
        m_eff = k_obs / (1 + (k_obs - 1) * rho)
        per_d = {}
        for d in D_GRID:
            b = between["all"][str(d)]["inf"]
            sb, sw, med = b["sd_means"], b["sigma_w"], b["median_abs_mean"]
            if sb is None or sw is None or med is None or med <= 0 or sb <= 0:
                per_d[str(d)] = None
                continue
            thr = CV_THR * med
            sd_mean_k3 = math.sqrt(sb ** 2 + sw ** 2 / m_eff)
            per_d[str(d)] = {"sigma_mean_k3": f(sd_mean_k3), "cv_b_k3": f(sd_mean_k3 / med),
                             "cv_b_le_thr": bool(sd_mean_k3 <= thr),
                             "m_required": f(sw ** 2 / (thr ** 2 - sb ** 2)) if thr > sb else None}
        rho_curve.append({"rho_error": rho, "m_eff_k3": f(m_eff), "per_d": per_d})
    m_required = {"inf": {}, "kl": {}, "margin": {}, "z_comp": {}, "z_align": {}, "z_orth": {},
                  "z_comp_d": {}, "z_align_d": {}, "z_inf_d": {}}
    for d in D_GRID:
        for tag, nm in (("z_comp_d", "z_comp"), ("z_align_d", "z_align"), ("z_inf_d", "z_inf")):
            m_required[tag][str(d)] = between_d[str(d)]["all"][nm]
    for tag in m_required:
        if tag == "z_orth":
            m_required[tag] = between_orth
            continue
        if tag not in between["all"]["1"]:
            continue  # z_*_d берутся из between_d (внутри-d стандартизация)
        m_required[tag] = {str(d): between["all"][str(d)][tag] for d in D_GRID}
    log("\n=== 5. m_треб (независимые наблюдаемые; m=∞ ⇔ σ_b ≥ порог) ===")
    log(f"{'coll':>8} {'d':>3} {'n':>3} {'sd_b':>9} {'sigma_w':>9} {'med|m|':>9} {'CV_b':>7} "
        f"{'sd_b/thr':>8} {'m_треб':>8}")
    for tag, row in m_required.items():
        for d in ("1", "8", "32"):
            b = row[str(d)]
            log(f"{tag:>8} {d:>3} {b['n_cells']:>3} {fs(b['sd_means']):>9} {fs(b['sigma_w']):>9} "
                f"{fs(b['median_abs_mean']):>9} {fs(b['cv_b'],'.3f'):>7} "
                f"{fs(b['sigma_b_over_thresh'],'.2f'):>8} "
                f"{('inf' if b['m_required'] is None else fs(b['m_required'],'.1f')):>8}")
    log("-- траектория по ρ ошибок (k=3 наблюдаемых, шкала inf, d|all):")
    for r in rho_curve:
        parts = [(f"d{d}:CV={fs(r['per_d'][d]['cv_b_k3'],'.4f')}(ok={r['per_d'][d]['cv_b_le_thr']})"
                  if r["per_d"][d] is not None else f"d{d}:n/a") for d in ("1", "8", "32")]
        log(f"   rho={r['rho_error']:.2f} m_eff={r['m_eff_k3']:.3f}  " + "  ".join(parts))

    # ================= 6. ЗНАК И ШКАЛА =================
    sgnv = np.sign(lvl["inf"]) * np.sign(lvl["margin"])
    sign_block = {"n": int(sgnv.size), "agree_frac": f(float((sgnv > 0).mean())),
                  "disagree_frac": f(float((sgnv < 0).mean())), "n_zero": int((sgnv == 0).sum()),
                  "same_cells_as_probe": True, "by_d": {}}
    for d in D_GRID:
        m = D == d
        mi, mm, mk = (np.median(np.abs(lvl[k][m])) for k in ("inf", "margin", "kl"))
        sign_block["by_d"][str(d)] = {
            "n": int(m.sum()), "sign_agree_frac": f(float((sgnv[m] > 0).mean())),
            "median_abs_inf": f(mi), "median_abs_margin": f(mm), "median_abs_kl": f(mk),
            "ratio_margin_over_inf": f(abs(mm / mi)),
            # сжатие шкалы композита относительно inf (сигнал «съедается» усреднением)
            "median_abs_z_comp_over_z_inf": f(abs(np.median(np.abs(series["z_comp"][m])) /
                                                 np.median(np.abs(z_inf_mean[m])))),
            "median_abs_z_align_over_z_inf": f(abs(np.median(np.abs(series["z_align"][m])) /
                                                  np.median(np.abs(z_inf_mean[m]))))}
    log("\n=== 6. ЗНАК/ШКАЛА (те же 36 клеток, что в зонде) ===")
    log(f"sign(inf)==sign(margin): {fs(sign_block['agree_frac'],'.4f')} (n={sign_block['n']}, "
        f"disagree={fs(sign_block['disagree_frac'],'.4f')})")
    for d in ("1", "8", "32"):
        b = sign_block["by_d"][d]
        log(f"   d={d:>2} n={b['n']:>2} agree={fs(b['sign_agree_frac'],'.3f')} "
            f"med|inf|={fs(b['median_abs_inf'])} med|margin|={fs(b['median_abs_margin'])} "
            f"med|kl|={fs(b['median_abs_kl'])} ratio_mg/inf={fs(b['ratio_margin_over_inf'],'.3f')} "
            f"med|z_comp|/med|z_inf|={fs(b['median_abs_z_comp_over_z_inf'],'.3f')} "
            f"med|z_align|/med|z_inf|={fs(b['median_abs_z_align_over_z_inf'],'.3f')}")

    payload = {
        "source": "s11_obs_orthogonality",
        "kind": "audit_check_model_free",
        "machine": "s11_obs_orthogonality",
        "machine_subrevision": "r5",
        "machine_history": ("r1 σ_w брался глобальным (смешение групп с разной шкалой) — баг; "
                            "r2 σ_w из той же группы + семейство внутри-d стандартизации; "
                            "r3 KeyError в m_required (упал, артефакта нет); r4 полные числа; "
                            "r5 = r4 + метка ревизии (числа те же: вход/код детерминированы)"),
        "verdict_rule": ("CV_b := sd(cell means)/median|mean| vs 0.134 = 0.1*sqrt(5)/1.6625 "
                         "(порог mde80 при n=5); m_required = sigma_w^2/(thr^2-sb^2), null (=∞) при "
                         "sb>=thr; σ_b — одна и та же статистика (sd средних), σ_w — из той же "
                         "группы arm×d, что и σ_b"),
        "input": str(IN.relative_to(ROOT)), "input_sha256": in_sha,
        "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": script_sha,
        "started_at": _T0.isoformat(timespec="seconds"),
        "cv_b_threshold": f(CV_THR), "floor_rel": FLOOR_REL, "n_docs_mde": N_DOCS_MDE,
        "coef_mde80_n5": COEF_MDE80,
        "k_rep": k_rep, "n_cells": len(rows),
        "arms": {"high": int((W == "high").sum()), "low": int((W == "low").sum())},
        "n_per_d_arm": {f"{d}|{w}": int(((D == d) & (W == w)).sum()) for d in D_GRID
                        for w in ("high", "low")},
        "cells": meta,
        "levels": levels,
        "within": {"n_rows": n_within, "pearson_dev": within_pear,
                   "sigma_within": {o: f(v) for o, v in sig_w.items()},
                   "sigma_within_dev_rms": {o: f(v) for o, v in sig_w_devrms.items()},
                   "sigma_within_estimator": "sqrt(mean_cells var_c(ddof=1)) — сверено с зондом 1e-9",
                   "gate_sigma_w_vs_probe": gate_w,
                   "std_scale": scale,
                   "composite_z_comp": {
                       "definition": "mean по 3 наблюдаемым, стандартизованным глобальным sd (ddof=1)",
                       "sigma_within": f(sig_w_of([Zc[i] for i in range(len(rows))])),
                       "rho_pairs_raw_sign": rho_pairs, "rho_bar_error": f(rho_bar),
                       "m_eff_k3": f(3 / (1 + 2 * rho_bar))},
                   "composite_z_align": {
                       "definition": "mean(z_inf, sign_kl·z_kl, sign_margin·z_margin), знаки из r уровня",
                       "signs": {"kl": sign_kl, "margin": sign_mg},
                       "sigma_within": f(sig_w_of([Za[i] for i in range(len(rows))])),
                       "rho_bar_aligned": f(rho_align), "m_eff_k3": f(m_eff_align)}},
        "between": between,
        "between_composite_std_d": between_d,
        "composite_std_scale_check": {
            "why": ("CV_b сопоставим только при масштабе из той же группы: глобальная "
                    "стандартизация оставляет сдвиг (mean_d−mean_global)/sd_global; "
                    "публикуются оба семейства"),
            "by_d": {d: {"mu": comp_d[d]["mu"], "sd": comp_d[d]["sd"],
                         "global_offsets": comp_d[d]["global_offsets"],
                         "global_offset_scale": comp_d[d]["global_offset_scale"],
                         "in_group_scale_of_signal": comp_d[d]["in_group_scale_of_signal"]}
                     for d in ("1", "8", "32")}},
        "within_orth": within_orth,
        "between_composite_orth": between_orth,
        "sigma_within_orth": {"e_margin": f(sig_w_of(rm)), "e_kl": f(sig_w_of(rk)),
                              "z_orth": f(sig_w_of([Zo[i] for i in range(len(rows))]))},
        "orthogonalization": orth,
        "m_required": {"rule": "sigma_mean(m)=sqrt(sb^2+sw^2/m) <= CV_THR*median|mean|",
                       "per_observable": m_required,
                       "rho_curve_k3": rho_curve,
                       "note_rho_to_1": ("при коллинеарности ошибок (rho→1) m_eff→1, σ_w композита "
                                         "не падает ⇒ m_required не улучшается; при sb>=thr "
                                         "m_required = ∞ при любом числе наблюдаемых")},
        "sign": sign_block,
        "marker": "S11_OBS_ORTHOGONALITY_DONE",
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        if isinstance(x, (np.floating, float)):
            return f(float(x))
        if isinstance(x, np.integer):
            return int(x)
        return x

    payload = clean(payload)
    dump_json_atomic(payload, OUT)
    log(f"\n[ARTIFACT] {OUT.relative_to(ROOT)} sha256={sha256_of(OUT)}")
    log(f"[S11_ORTH] wall={(datetime.now(timezone.utc) - _T0).total_seconds():.1f}s")
    log("S11_OBS_ORTHOGONALITY_DONE")
    logf.close()


if __name__ == "__main__":
    main()
