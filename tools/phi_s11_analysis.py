"""S11: машина вердикта по артефакту. Написана ДО данных: правило не подбирается задним числом.

Ревизии машины (TZ_S11_fix_r2c.md §6.1): machine = "phi_s11_verdict",
machine_subrevision ∈ {r1, r1b, r2c}; публикуются все три JSON.
  --machine r1   — текущее дерево (до первого сработавшего шага): гейты G1..G6, H_merged,
                   H_imp, H_sink, H_dist, «не разрешено (мощность)», «эффект не обнаружен».
                   Битово прежний вердикт (регресс U8).
  --machine r1b  — дерево r1 + требование разрешения к нулевым исходам (MDE из артефакта):
                   у gpt2 H_merged -> «не идентифицировано: |Δ|=… при MDE_80_sign=…»;
                   строка verdict_total НЕ содержит слов «не подтверждена» (формулировка §12).
  --machine r2c  — новое дерево (§6.3):
     шаг 0  гейты прибора G1_sel_size, G2_vs_s7, G3_fp32, G4a_chain, G6_grid_complete
             (G4a_chain = identity≡eager + multiset_dev + восстановление Δ_true; G5a — алиас,
             в gates не входит; G7_dose — модельный отклик, не приборный гейт)
     шаг 1  разрешение: по модели sd_perm, sd_shape, n_model, mde_80_perm, mde_80_t,
             mde_80_sign, Z, Z_norm, Δ; если mde_80_perm > 0.10 -> ось A «не идентифицировано: MDE=…»
     шаг 2  ось A (perm_w4, primary): Z_norm ≥ 1.645 И Δ ≥ 0.03 -> H_alloc;
             Z_norm < 1.645 И mde_80_perm ≤ 0.03 -> H_alloc_null; иначе «не идентифицировано (MDE=…)»
             (perm_w4k — второй исход, публикуется; расхождение печатается)
     шаг 3  ось B: |Δ_shape| ≥ max(0.03, mde_80_t) И p ≤ 0.10 -> T35_shape;
             null-исход требует mde_80_t ≤ 0.03
     шаг 4  вторичное (публикуется, вердикта не даёт)
     шаг 5  агрегат: 3/3 одинаковых -> универсальный; 2/3 -> «модельно-зависимо»; <2 разрешённых
             -> «вердикта нет»; усечение -> «частичный прогон»

Запуск: .venv/bin/python tools/phi_s11_analysis.py [--machine r1|r1b|r2c] [--json ...]
"""
import argparse
import hashlib
import json
import os
import sys
from math import comb, erf, sqrt as _sqrt

import numpy as np
from scipy import stats as _spstats

AP = argparse.ArgumentParser()
AP.add_argument("--machine", default="r1", choices=["r1", "r1b", "r2c"])
AP.add_argument("--json", default=None)
AP.add_argument("--s7", default="results/kaggle_out/phi-s7/results/theory_phi/s7.json")
AP.add_argument("--out", default=None)
AP.add_argument("--boot", type=int, default=20000)
A = AP.parse_args()

if A.json is None:
    A.json = ("results/kaggle_out/phi-s11/results/theory_phi/s11.json" if A.machine in ("r1", "r1b")
              else "results/kaggle_out/phi-s11r2c/results/theory_phi/s11r2c.json")
if A.out is None:
    A.out = f"results/local_probe/s11_analysis_{A.machine}.json"

MACHINE = "phi_s11_verdict"
SUBREV = A.machine

KS = ["1", "2", "4", "8"]
K_MAIN = "4"
THRESH = 0.03            # порог медианы |Δ|
SIGN_REQ = 1.0           # 8/8 документов (p_sign = 0.0078)
S7_TOL = 0.02            # G2: совместимость win с S7
FP32_TOL = 0.01          # G3: сдвиг контраста bf16->fp32
NULL_TOL = -0.02         # G4: shufrows не должен дотягивать до topk_nosink
SWAP_TOL = 0.03          # G5: одна замена из четырёх не двигает φ больше порога
OVERLAP_MERGED = 0.75    # шаг 1: плечи = одна маска
MIN_MODELS = 2           # вердикт требует >= 2 моделей
CONTRAST_ARMS = ["topk_nosink", "topk_all", "topk_mid", "topk_avg2", "rand", "shufrows"]
RNG = np.random.default_rng(20261121)

# ------------------------- r2c: пороги и MDE (TZ §2.3/§5, объявлены до данных) -------------------------
R2C_Z_CRIT = 1.645       # квантиль α = 0.05 одностороннего теста
R2C_DELTA_FLOOR = 0.03   # эффект-флор
R2C_MDE_CAP = 0.10       # кап «не идентифицировано» — только primary perm_w4 (TZ §6.3 шаг 1)
R2C_P_TOL = 0.10         # порог p парного t оси B
Z_080 = 0.8416           # z-квантиль 80 %
P_PERM_FALLBACK = 8      # P из пилота, если в артефакте perm_meta.P нет


def get(d, arm, k):
    return ((d.get("arms") or {}).get(arm) or {}).get(k)


def pairs(docs, arm_a, arm_b, k):
    out = []
    for d in docs.values():
        a, b = get(d, arm_a, k), get(d, arm_b, k)
        if all(isinstance(x, (int, float)) and x == x for x in (a, b)):
            out.append((float(a), float(b)))
    if not out:
        return None
    return np.array([x for x, _ in out]), np.array([y for _, y in out])


def stats(a, b, nboot):
    d = a - b
    n = len(d)
    mean, sd = float(d.mean()), (float(d.std(ddof=1)) if n > 1 else float("nan"))
    t = float(mean / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float("nan")
    boot = np.array([np.median(RNG.choice(d, size=n, replace=True)) for _ in range(nboot)])
    n_pos = int((d > 0).sum())
    p_sign = min(1.0, 2 * sum(comb(n, i) for i in range(min(n_pos, n - n_pos) + 1)) / 2 ** n)
    return {"n": n, "median_delta": float(np.median(d)), "mean": mean, "sd": sd, "t": t,
            "frac_pos": float((d > 0).mean()), "p_sign": float(p_sign),
            "min_detectable_delta": 0.849 * sd if sd == sd else None,
            "boot_desc": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "per_doc": [round(float(x), 4) for x in d],
            "passes_gate": bool(float(np.median(d)) >= THRESH and float((d > 0).mean()) >= SIGN_REQ)}


def _is_num(x):
    """Число для статистики: без NaN/inf/bool (TZ §8 U6: «contrasts_n/med_arm игнорируют
    NaN/inf/bool» — bool в Python проходит isinstance(int), inf == inf; проверено
    внешним ревью 30.11)."""
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and x == x and x not in (float("inf"), float("-inf")))


def contrasts_n(docs, arm, k):
    """Сколько документов дали число для плеча: полнота сетки — часть гейта, не украшение."""
    return sum(1 for d in docs.values() if _is_num(get(d, arm, k)))


def med_arm(docs, arm, k):
    v = [get(d, arm, k) for d in docs.values()]
    v = [float(x) for x in v if _is_num(x)]
    return float(np.median(v)) if v else None


def gates(name, m, s7):
    """Шаг 0. Провал любого гейта -> «вердикта нет» (это про прибор, а не про гипотезу)."""
    g = {}
    docs = m.get("docs") or {}
    bad = [dn for dn, d in docs.items() if d.get("n_sel_ok") is False]
    g["G1_sel_size"] = {"ok": not bad, "bad_docs": bad}
    s7m = (((s7.get("models") or {}).get(name) or {}).get("span")) or {}
    dev = {k: abs(med_arm(docs, "win", k) - s7m[k]) for k in KS
           if med_arm(docs, "win", k) is not None and isinstance(s7m.get(k), (int, float))}
    g["G2_vs_s7"] = {"ok": (all(v <= S7_TOL for v in dev.values()) if dev else None),
                     "dev": {k: round(v, 4) for k, v in dev.items()}, "tol": S7_TOL}
    fp = m.get("fp32") or {}
    shifts = {k: fp.get(f"shift_{k}") for k in ("topk_nosink", "topk_all")}
    g["G3_fp32"] = {"ok": (all(v is not None and abs(v) < FP32_TOL for v in shifts.values())
                           if any(v is not None for v in shifts.values()) else None),
                    "shift": shifts, "tol": FP32_TOL}
    p_null = pairs(docs, "shufrows", "topk_nosink", K_MAIN)
    g["G4_null_content"] = {"ok": (stats(*p_null, 2000)["median_delta"] <= NULL_TOL
                                   if p_null is not None else None),
                            "delta": (stats(*p_null, 2000)["median_delta"] if p_null is not None
                                      else None), "tol": NULL_TOL}
    # G5: парная по докам разность win1swap - win (те же документы, честнее разности медиан)
    d5 = [float(d["win1swap_phi"]) - float(get(d, "win", K_MAIN)) for d in docs.values()
          if isinstance(d.get("win1swap_phi"), (int, float)) and isinstance(get(d, "win", K_MAIN), (int, float))]
    g["G5_composition"] = {"ok": (abs(float(np.median(d5))) <= SWAP_TOL if d5 else None),
                           "delta_paired_median": (float(np.median(d5)) if d5 else None),
                           "n": len(d5), "tol": SWAP_TOL}
    ndoc = m.get("ndoc") or len(docs)
    g["G6_grid_complete"] = {"ok": all(
        (c := (contrasts_n(docs, arm, k))) is not None and c == ndoc
        for arm in ("topk_nosink", "topk_all") for k in ("4",)),
        "n": {arm: contrasts_n(docs, arm, "4") for arm in ("topk_nosink", "topk_all")},
        "ndoc": ndoc}
    hard = [k for k, v in g.items() if v["ok"] is not True]     # None = не измерен = НЕ пройден
    return g, hard


def decide_model(name, m, s7, nboot):
    docs = m.get("docs") or {}
    g, hard = gates(name, m, s7)
    contrasts = {arm: (stats(*p, nboot) if (p := pairs(docs, arm, "win", K_MAIN)) else None)
                 for arm in CONTRAST_ARMS}
    ovl = ((m.get("overlap") or {}).get("topk_nosink") or {}).get(K_MAIN)
    base = {"gates": g, "gates_failed": hard, "contrasts": contrasts,
            "overlap_nosink_win_k4": ovl, "base_phi": (m.get("base") or {}).get("phi"),
            "rand2_phi": m.get("rand2_phi"), "win1swap_phi": m.get("win1swap_phi")}
    ns, al = contrasts.get("topk_nosink"), contrasts.get("topk_all")
    if hard:
        return "вердикта нет (гейт прибора: " + ", ".join(hard) + ")", base
    if not ns or not al:
        return "вердикта нет (нет измерения основного контраста)", base
    ndoc = m.get("ndoc") or len(docs)
    if ns["n"] < ndoc or al["n"] < ndoc:
        return f"не разрешено: неполная сетка ({ns['n']}/{ndoc} и {al['n']}/{ndoc} доков)", base
    if ovl is not None and ovl >= OVERLAP_MERGED:
        return "H_merged: маски near и important почти совпадают", base
    if ns.get("passes_gate") and al.get("passes_gate"):
        return "H_imp: важность работает независимо от близости", base
    if al["passes_gate"] and not ns["passes_gate"] \
            and (al["median_delta"] - ns["median_delta"]) >= 0.02:
        return "H_sink: эффект несёт attention-sink", base
    if ns["median_delta"] <= -THRESH and ns["frac_pos"] <= 0.0:
        return f"H_dist: близость лучше важности (Δ={ns['median_delta']:+.3f})", base
    if abs(ns["median_delta"]) >= THRESH or abs(al["median_delta"]) >= THRESH:
        return "не разрешено (мощность: |медиана|>=порога, но знак не 8/8)", base
    return "эффект не обнаружен (медиана ниже порога)", base


def sanitize(v):
    if isinstance(v, dict):
        return {str(k): sanitize(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [sanitize(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (np.floating, np.integer)):
        return sanitize(v.item())
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def mde_80_perm(n, P, sd):
    """TZ §5.1: (z_0.95 + z_0.80)·sd·√(1+1/P)/√n = 2.4866·sd·√(1+1/P)/√n."""
    return (R2C_Z_CRIT + Z_080) * sd * _sqrt(1 + 1 / P) / _sqrt(n)


def mde_80_t(n, sd):
    """TZ §5.2: (t_{0.95, n−1} + z_0.80)·sd/√n."""
    return (_spstats.t.ppf(0.95, n - 1) + Z_080) * sd / _sqrt(n)


def mde_80_sign(n, sd):
    """TZ §5.3: Φ⁻¹(0.8^{1/n})·sd (дескриптор; в решение не входит)."""
    return _spstats.norm.ppf(0.8 ** (1.0 / n)) * sd


def g7_dose_check(ladder):
    """G7_dose (TZ §6.2): модельный отклик, не приборный гейт. Критерий: Δφ(f) неубывающе
    по f ∈ {0.25, 0.5, 1.0}, Δφ(0.25) ≥ 0.01 и Δφ(0.25) ≤ 0.5·Δφ(1.0). Падение публикуется
    как результат (текст различает проваленный подкритерий — внешнее ревью 30.11 N1:
    немонотонность ≠ «модель не реагирует»), на ось A не влияет."""
    if not isinstance(ladder, dict) or "error" in ladder:
        return {"ok": None, "detail": "нет данных"}
    try:
        d25, d50, d100 = float(ladder["0.25"]), float(ladder["0.50"]), float(ladder["1.00"])
    except (KeyError, TypeError, ValueError) as e:
        return {"ok": None, "detail": f"нет полей доз: {e}"}
    checks = {"monotone_non_decreasing": d25 <= d50 <= d100,
              "delta_025_ge_0.01": d25 >= 0.01,
              "delta_025_le_half_delta_100": d25 <= 0.5 * d100}
    ok = all(checks.values())
    detail = (f"Δφ(0.25)={d25:.4f}, Δφ(0.50)={d50:.4f}, Δφ(1.00)={d100:.4f} "
              f"-> {checks}")
    if not ok:
        fails = [k for k, v in checks.items() if not v]
        if "monotone_non_decreasing" in fails:
            reason = ("немонотонный отклик на дозу (Δφ(1.00) < Δφ(0.50) и/или Δφ(0.25) > Δφ(0.50)) — "
                      "модель реагирует, но доза-лестница не неубывающа")
        elif "delta_025_ge_0.01" in fails:
            reason = "Δφ(0.25) ниже эффекта-флора 0.01"
        else:
            reason = "Δφ(0.25) > 0.5·Δφ(1.00) — отклик не насыщается с дозой"
        detail += f" — {reason} (публикуется как результат, TZ §6.2; на ось A не влияет)"
    return {"ok": bool(ok), "detail": detail, "values": {"0.25": d25, "0.50": d50, "1.00": d100}}


def r2c_gates(name, m, s7):
    """Гейты r2c (TZ §6.2): только приборные. G4a_chain = (a) identity≡eager + (b) multiset_dev
    + (c) восстановление Δ_true. G5a — алиас, в gates не входит; G7_dose — модельный отклик."""
    g = {}
    # G1: нет доков с ошибкой структуры (n_sel_ok)
    docs = m.get("docs") or {}
    bad = [dn for dn, d in docs.items() if d.get("n_sel_ok") is False]
    g["G1_sel_size"] = {"ok": not bad, "bad_docs": bad}
    s7m = (((s7.get("models") or {}).get(name) or {}).get("span")) or {}
    dev = {k: abs(med_arm(docs, "win", k) - s7m[k]) for k in KS
           if med_arm(docs, "win", k) is not None and isinstance(s7m.get(k), (int, float))}
    g["G2_vs_s7"] = {"ok": (all(v <= S7_TOL for v in dev.values()) if dev else None),
                     "dev": {k: round(v, 4) for k, v in dev.items()}, "tol": S7_TOL}
    fp = m.get("fp32") or {}
    shifts = {k: fp.get(f"shift_{k}") for k in ("topk_nosink", "topk_all")}
    g["G3_fp32"] = {"ok": (all(v is not None and abs(v) < FP32_TOL for v in shifts.values())
                           if any(v is not None for v in shifts.values()) else None),
                    "shift": shifts, "tol": FP32_TOL}
    pm = ((m.get("r2c") or {}).get("perm_meta")) or {}
    live = ((m.get("r2c") or {}).get("live")) or {}
    ident = live.get("identity_max_dev")
    idrel = live.get("identity_max_dev_rel")
    msdev = live.get("multiset_dev")
    synth = pm.get("synth_recovery") or {}
    # bf16-детект по нормализованной строке dtype: стадия пишет str(model_dtype(model))
    # = "torch.bfloat16" (НЕ "bf16" — подстроки нет, ревью r2c.3 MAJOR-2, 30.11)
    _dt = str(m.get("dtype", "")).lower()
    is_bf16 = ("bfloat" in _dt) or ("bf16" in _dt)
    # TZ §6.2(a): fp32 — max|ΔH| = 0 (абсолютно); bf16 — ОТНОСИТЕЛЬНОЕ ≤ 1e-3
    # (внешнее ревью 30.11 N3: абсолютный порог был строже объявления в ~10² раз).
    # identity_max_dev_rel — из артефакта (live_id_eager_rel по докум); для старых
    # артефактов без поля — fallback на абсолютное с пометкой.
    if is_bf16 and idrel is not None:
        ok_a = ident is not None and idrel <= 1e-3
        a_info = {"identity_max_dev": ident, "identity_max_dev_rel": idrel,
                  "identity_tol": 1e-3, "tol_kind": "relative (TZ §6.2(a))"}
    elif is_bf16:
        ok_a = ident is not None and ident <= 1e-3
        a_info = {"identity_max_dev": ident, "identity_max_dev_rel": None,
                  "identity_tol": 1e-3, "tol_kind": "absolute_fallback (нет rel-поля в артефакте)"}
    else:
        ok_a = ident is not None and ident <= 0.0
        a_info = {"identity_max_dev": ident, "identity_max_dev_rel": idrel,
                  "identity_tol": 0.0, "tol_kind": "absolute"}
    ok_b = msdev is not None and msdev <= 1e-6
    ok_c = (synth.get("max_abs_err") is not None and synth.get("max_abs_err") <= synth.get("tol", 0.05))
    g["G4a_chain"] = {"ok": bool(ok_a and ok_b and ok_c), **a_info,
                      "multiset_dev": msdev, "multiset_tol": 1e-6,
                      "synth_max_abs_err": synth.get("max_abs_err"), "synth_tol": synth.get("tol")}
    ndoc = m.get("ndoc") or len(docs)
    n_r2c = ((m.get("r2c") or {}).get("n_docs_r2c"))
    ok6 = (n_r2c is not None and n_r2c > 0 and
           all((c := contrasts_n(docs, arm, k)) is not None and c == ndoc
               for arm in ("topk_nosink", "topk_all") for k in ("4",)))
    g["G6_grid_complete"] = {"ok": bool(ok6),
                             "n": {arm: contrasts_n(docs, arm, "4") for arm in ("topk_nosink", "topk_all")},
                             "n_docs_r2c": n_r2c, "ndoc": ndoc}
    hard = [k for k, v in g.items() if (v.get("ok") is not True)]
    return g, hard


def r2c_decide_model(name, m, s7, art):
    """Дерево r2c по модели (TZ §6.3). Возвращает (verdict, base).

    Разрешение считается из ДАННЫХ ФИНАЛЬНОГО ПРОГОНА (самодостаточно):
    sd_perm = r2c.axis_a[perm_w4].sd_perm (пул всех перм-φ),
    sd_shape = r2c.axis_b[P34_minus_P25].sd (per-doc контрасты),
    n_model = r2c.n_docs_r2c (факт). Пилотский mde_inputs — pre-run прогноз:
    публикуется рядом и сверяется, но в вердикт не вступает."""
    r2c = m.get("r2c") or {}
    g, hard = r2c_gates(name, m, s7)
    base = {"gates": g, "gates_failed": hard}
    if hard:
        return "вердикта нет (гейт: " + ", ".join(hard) + ")", base
    # ---- шаг 1: разрешение (из данных прогона)
    axis_a = r2c.get("axis_a") or {}
    axis_b = r2c.get("axis_b") or {}
    w4 = axis_a.get("perm_w4") or {}
    w4k = axis_a.get("perm_w4k") or {}
    b34 = axis_b.get("P34_minus_P25") or {}
    sd_perm = w4.get("sd_perm")
    sd_shape = b34.get("sd")
    n_model = r2c.get("n_docs_r2c")
    P = ((r2c.get("perm_meta") or {}).get("P")) or P_PERM_FALLBACK
    z_norm = w4.get("Z_norm")
    delta = w4.get("d_med")
    mde_perm = mde_80_perm(n_model, P, sd_perm) if (sd_perm and n_model) else None
    mde_t = mde_80_t(n_model, sd_shape) if (sd_shape and n_model) else None
    mde_sign = mde_80_sign(n_model, sd_perm) if (sd_perm and n_model) else None
    # pre-run прогноз из пилота (провенанс/сверка, не в вердикт)
    mi = art.get("mde_inputs") or {}
    pn = (mi.get("n") or {}).get(name)
    psd = (mi.get("sd_perm") or {}).get(name)
    psh = (mi.get("sd_shape") or {}).get(name)
    pilot_mde_perm = mde_80_perm(pn, mi.get("P", P), psd) if (psd and pn) else None
    pilot_mde_t = mde_80_t(pn, psh) if (psh and pn) else None
    base["resolution"] = {"sd_perm": sd_perm, "sd_shape": sd_shape, "n_model": n_model, "P": P,
                          "mde_80_perm": mde_perm, "mde_80_t": mde_t, "mde_80_sign": mde_sign,
                          "Z": w4.get("Z"), "Z_norm": z_norm, "delta": delta,
                          "pilot_mde_80_perm": pilot_mde_perm, "pilot_mde_80_t": pilot_mde_t,
                          "mde_inputs": {"sd_perm": (mi.get("sd_perm") or {}).get(name),
                                         "sd_shape": (mi.get("sd_shape") or {}).get(name),
                                         "n": (mi.get("n") or {}).get(name),
                                         "P": mi.get("P")}}
    # ось A: исходы
    axis_a_out = None
    if mde_perm is not None and mde_perm > R2C_MDE_CAP:
        axis_a_out = f"не идентифицировано: MDE={mde_perm:.4f} (> кап {R2C_MDE_CAP})"
    elif z_norm is not None and delta is not None:
        if z_norm >= R2C_Z_CRIT and delta >= R2C_DELTA_FLOOR:
            axis_a_out = "H_alloc (фактическое спаривание выделено против перестановочного нуля)"
        elif z_norm < R2C_Z_CRIT and mde_perm <= R2C_DELTA_FLOOR:
            axis_a_out = "H_alloc_null (спаривание не меняет φ — проверено с разрешением ≤0.03)"
        else:
            axis_a_out = f"не идентифицировано (MDE={mde_perm:.4f})"
    else:
        axis_a_out = "не идентифицировано (нет Z/Δ)"
    # второй исход: perm_w4k
    z_norm_k = w4k.get("Z_norm")
    delta_k = w4k.get("d_med")
    if z_norm_k is not None and delta_k is not None:
        if z_norm_k >= R2C_Z_CRIT and delta_k >= R2C_DELTA_FLOOR:
            axis_a_out_k = "H_alloc"
        elif z_norm_k < R2C_Z_CRIT and mde_perm is not None and mde_perm <= R2C_DELTA_FLOOR:
            axis_a_out_k = "H_alloc_null"
        else:
            axis_a_out_k = "не идентифицировано"
    else:
        axis_a_out_k = "не идентифицировано"
    base["axis_a_outcome"] = axis_a_out
    base["axis_a_outcome_w4k"] = axis_a_out_k
    base["axis_a_w4_w4k_gap"] = (abs(delta - delta_k)
                                 if (delta is not None and delta_k is not None) else None)
    # ---- шаг 3: ось B
    b34 = axis_b.get("P34_minus_P25") or {}
    d_shape = b34.get("d_med")
    p_t = b34.get("p_t")
    n_b = b34.get("n")
    if d_shape is not None and mde_t is not None:
        if abs(d_shape) >= max(R2C_DELTA_FLOOR, mde_t) and p_t is not None and p_t <= R2C_P_TOL:
            axis_b_out = "T35_shape (форма профиля без offset-1)"
        elif (abs(d_shape) < max(R2C_DELTA_FLOOR, mde_t)) and mde_t <= R2C_DELTA_FLOOR:
            axis_b_out = "T35_shape_null (форма не меняет φ — разрешено ≤0.03)"
        else:
            axis_b_out = f"не идентифицировано (MDE={mde_t:.4f})"
    else:
        axis_b_out = "не идентифицировано (нет Δ_shape)"
    base["axis_b_outcome"] = axis_b_out
    # ---- G7_dose (TZ §6.2: публикуется, в gates не входит)
    base["g7_dose"] = g7_dose_check(((r2c.get("perm_meta") or {}).get("live_ladder")))
    # ---- вердикт модели = пара исходов
    verdict = f"осьA={axis_a_out} | осьB={axis_b_out}"
    base["axis_b"] = b34
    return verdict, base


def main():
    if not os.path.exists(A.json):
        sys.exit(f"нет артефакта {A.json}")
    raw = open(A.json, "rb").read()
    d = json.loads(raw)
    s7 = json.load(open(A.s7)) if os.path.exists(A.s7) else {}
    out = {"source": A.json, "artifact_sha256": hashlib.sha256(raw).hexdigest(),
           "stage_sha256_16": d.get("stage_sha256_16"), "truncated": d.get("truncated"),
           "machine": MACHINE, "machine_subrevision": SUBREV,
           "s11_version": d.get("s11_version"),
           "rule": {"k_main": K_MAIN, "threshold_delta": THRESH, "sign_req": SIGN_REQ,
                    "min_models": MIN_MODELS, "s7_tol": S7_TOL, "fp32_tol": FP32_TOL,
                    "null_tol": NULL_TOL, "swap_tol": SWAP_TOL, "overlap_merged": OVERLAP_MERGED,
                    "unit": "парная разность по 8 документам внутри модели; вердикт требует "
                            "прохождения во всех моделях (>=2)",
                    "t_and_bootstrap": "описательные, не гейт"}, "models": {}}
    if SUBREV == "r2c":
        out["rule"].update({"z_crit": R2C_Z_CRIT, "delta_floor": R2C_DELTA_FLOOR,
                            "mde_cap_primary": R2C_MDE_CAP, "p_tol_axis_b": R2C_P_TOL,
                            "z_080": Z_080, "mde_formulas": {
                                "mde_80_perm": "(z0.95+z0.80)*sd*sqrt(1+1/P)/sqrt(n)",
                                "mde_80_t": "(t0.95,n-1+z0.80)*sd/sqrt(n)",
                                "mde_80_sign": "norm.ppf(0.8**(1/n))*sd"}})
    print(f"артефакт {A.json}\nsha256={out['artifact_sha256'][:16]} "
          f"stage_sha16={d.get('stage_sha256_16')} truncated={d.get('truncated')} "
          f"errors={len(d.get('errors') or {})} machine={MACHINE}/{SUBREV}\n")

    if SUBREV in ("r1", "r1b"):
        _main_r1(d, s7, out)
    else:
        _main_r2c(d, s7, out)

    os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
    with open(A.out, "w") as f:
        json.dump(sanitize(out), f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"\nARTIFACT {A.out}")


def _main_r1(d, s7, out):
    for name, m in (d.get("models") or {}).items():
        m = dict(m)
        m["ndoc"] = d.get("ndoc")
        verdict, base = decide_model(name, m, s7, A.boot)
        if SUBREV == "r1b":
            verdict = _r1b_reword(name, m, verdict, base)
        out["models"][name] = {"verdict": verdict, **base, "arms_med": m.get("arms_med"),
                               "dist_sel": m.get("dist_sel"), "n_sel": m.get("n_sel"),
                               "overlap": m.get("overlap"), "junk_share": m.get("junk_share"),
                               "mid_layer": m.get("mid_layer"), "attn_impl": m.get("attn_impl"),
                               "dtype": m.get("dtype"), "duration_s": m.get("duration_s"),
                               "desc": m.get("desc"), "fp32": m.get("fp32")}
        docs = m.get("docs") or {}
        print(f"### {name}  (mid={m.get('mid_layer')}, {m.get('dtype')}, "
              f"base φ={base['base_phi']}, {m.get('duration_s')}s)")
        print("   плечо        " + "".join(f"{('k=' + k):>8s}" for k in KS)
              + "   | Δ(k4) к win: медиана знак8/8 t(опис) p_sign")
        for arm in ["win", "rand", "shufrows", "topk_all", "topk_nosink", "topk_mid", "topk_avg2"]:
            vals = [med_arm(docs, arm, k) for k in KS]
            c = base["contrasts"].get(arm) or {}
            txt = (f"{c.get('median_delta', float('nan')):+.3f} "
                   f"{c.get('frac_pos', 0):.0%} t={c.get('t', float('nan')):+.2f} "
                   f"p={c.get('p_sign', float('nan')):.3f}" if c else "— (референс)")
            print(f"   {arm:12s} " + "".join("     -- " if v is None else f"{v:8.3f}" for v in vals)
                  + f"   | {txt}")
        k1 = med_arm(docs, "topk_all", "1")
        a4, r4 = med_arm(docs, "topk_all", K_MAIN), med_arm(docs, "rand", K_MAIN)
        h_count = (None not in (k1, a4, r4) and abs(a4 - r4) < 0.02 and min(a4, r4) > k1 + 0.05)
        out["models"][name]["H_count"] = {"flag": bool(h_count), "phi_topk_all_k1": k1,
                                          "phi_topk_all_k4": a4, "phi_rand_k4": r4,
                                          "note": "описательное: прибор не различает важность и "
                                                  "случайный выбор; НЕ основание менять T31"}
        print(f"   extras@k4: rand2={base['rand2_phi']} win1swap={base['win1swap_phi']} "
              f"overlap(nosink,win)={base['overlap_nosink_win_k4']} H_count={h_count}")
        print(f"   junk@k4: " + str({a: (m.get("junk_share") or {}).get(a, {}).get("4")
                                     for a in ("win", "topk_all", "rand")}))
        print("   гейты: " + " ".join(f"{k}={v['ok']}" for k, v in base["gates"].items())
              + f"   (провал: {base['gates_failed'] or '—'})")
        print(f"   ВЕРДИКТ: {verdict}\n")
    _verdict_total_r1(out, d)
    if any(m.get("fp32") for m in (d.get("models") or {}).values()):
        print("\nконтроль bf16-vs-fp32 (gpt2, 4 дока, k=4):")
        for name, m in (d.get("models") or {}).items():
            fp = m.get("fp32") or {}
            if fp.get("shift_topk_nosink") is not None or fp.get("shift_topk_all") is not None:
                print(f"  {name}: nosink bf16={fp.get('delta16_topk_nosink')} "
                      f"fp32={fp.get('delta32_topk_nosink')} shift={fp.get('shift_topk_nosink')}; "
                      f"all bf16={fp.get('delta16_topk_all')} "
                      f"fp32={fp.get('delta32_topk_all')} shift={fp.get('shift_topk_all')}")


def _r1b_reword(name, m, verdict, base):
    """r1b: требование разрешения к нулевым исходам (MDE_80_sign из данных артефакта)."""
    if verdict.startswith("H_merged"):
        ns = (base.get("contrasts") or {}).get("topk_nosink") or {}
        sd = ns.get("sd")
        n = ns.get("n", 8)
        md = mde_80_sign(n, sd) if sd else None
        ad = abs(ns.get("median_delta") or 0.0)
        if md is not None:
            return f"не идентифицировано: |Δ|={ad:.4f} при MDE_80_sign={md:.4f}"
        return verdict
    if verdict.startswith("не разрешено") or verdict.startswith("эффект не обнаружен"):
        ns = (base.get("contrasts") or {}).get("topk_nosink") or {}
        sd = ns.get("sd")
        n = ns.get("n", 8)
        if sd:
            return f"{verdict} (MDE_80_sign={mde_80_sign(n, sd):.4f})"
    return verdict


def _verdict_total_r1(out, d):
    vs = {n: v["verdict"] for n, v in out["models"].items()}
    ok_models = [n for n, v in vs.items() if not v.startswith("вердикта нет")]
    gate_failed = [n for n, v in vs.items() if v.startswith("вердикта нет")]
    out["partial_models"] = bool(d.get("truncated")) or len(vs) < 3
    if SUBREV == "r1b":
        # r1b: без слов «не подтверждена» (формулировка §12)
        if len(ok_models) < MIN_MODELS:
            out["verdict_total"] = (f"вердикта нет: моделей с пройденными гейтами {len(ok_models)} "
                                    f"< {MIN_MODELS}"
                                    + (f" (гейт не пройден: {', '.join(gate_failed)})" if gate_failed else ""))
        elif all(v.startswith("H_imp") for v in vs.values()):
            out["verdict_total"] = "H_imp (важность работает независимо от близости)"
        elif all(v.startswith("H_dist") for v in vs.values()):
            out["verdict_total"] = "H_dist (близость лучше важности)"
        else:
            out["verdict_total"] = ("T36/H_imp в r1 не проверялась — статус «не подтверждена» снимается: "
                                    + "; ".join(f"{n}: {v}" for n, v in vs.items()))
    else:
        if len(ok_models) < MIN_MODELS:
            out["verdict_total"] = (f"вердикта нет: моделей с пройденными гейтами {len(ok_models)} "
                                    f"< {MIN_MODELS}" + (f" (гейт не пройден: {', '.join(gate_failed)})"
                                                         if gate_failed else ""))
        elif all(v.startswith("H_imp") for v in vs.values()):
            out["verdict_total"] = "H_imp (важность работает независимо от близости)"
        elif all(v.startswith("H_dist") for v in vs.values()):
            out["verdict_total"] = "H_dist (близость лучше важности)"
        elif all(v.startswith("H_merged") for v in vs.values()):
            out["verdict_total"] = "H_merged (near и important неразделимы на этих моделях)"
        elif gate_failed:
            out["verdict_total"] = ("частичный прогон: гейт не пройден на " + ", ".join(gate_failed)
                                    + "; H_imp не подтверждена, статусы T31 не меняются")
        else:
            out["verdict_total"] = ("несогласие моделей — H_imp не подтверждена: "
                                    + "; ".join(f"{n}: {v}" for n, v in vs.items()))
    print(f"ИТОГ ПО СТАДИИ: {out['verdict_total']}")


def _main_r2c(d, s7, out):
    for name, m in (d.get("models") or {}).items():
        m = dict(m)
        m["ndoc"] = d.get("ndoc")
        verdict, base = r2c_decide_model(name, m, s7, d)
        r2c = m.get("r2c") or {}
        out["models"][name] = {"verdict": verdict, **base,
                               "axis_a": r2c.get("axis_a"), "axis_b": r2c.get("axis_b"),
                               "deg_frac": r2c.get("deg_frac"), "floor_frac": r2c.get("floor_frac"),
                               "dist_stats": r2c.get("dist_stats"),
                               "w_gap_med": r2c.get("w_gap_med"), "w_gap_p10": r2c.get("w_gap_p10"),
                               "perm_meta": r2c.get("perm_meta"), "live": r2c.get("live"),
                               "n_docs_r2c": r2c.get("n_docs_r2c"),
                               "secondary": _secondary_r2c(m),
                               "mid_layer": m.get("mid_layer"), "dtype": m.get("dtype"),
                               "duration_s": m.get("duration_s"), "fp32": m.get("fp32")}
        res = base.get("resolution") or {}
        print(f"### {name}  (mid={m.get('mid_layer')}, {m.get('dtype')}, {m.get('duration_s')}s)")
        print(f"   разрешение: sd_perm={res.get('sd_perm')} sd_shape={res.get('sd_shape')} "
              f"n_model={res.get('n_model')} P={res.get('P')}")
        print(f"              mde_80_perm={_f(res.get('mde_80_perm'))} "
              f"mde_80_t={_f(res.get('mde_80_t'))} mde_80_sign={_f(res.get('mde_80_sign'))}")
        print(f"              Z={_f(res.get('Z'))} Z_norm={_f(res.get('Z_norm'))} "
              f"Δ={_f(res.get('delta'))}")
        print("   гейты: " + " ".join(f"{k}={v.get('ok')}" for k, v in (base.get("gates") or {}).items())
              + f"   (провал: {base.get('gates_failed') or '—'})")
        print(f"   осьA (perm_w4): {base.get('axis_a_outcome')}")
        print(f"   осьA (perm_w4k, 2-й исход): {base.get('axis_a_outcome_w4k')} "
              f"(gap w4/w4k = {_f(base.get('axis_a_w4_w4k_gap'))})")
        print(f"   осьB (P34−P25): {base.get('axis_b_outcome')} "
              f"(Δ={_f(((r2c.get('axis_b') or {}).get('P34_minus_P25') or {}).get('d_med'))}, "
              f"p={_f(((r2c.get('axis_b') or {}).get('P34_minus_P25') or {}).get('p_t'))})")
        g7 = base.get("g7_dose") or {}
        print(f"   G7_dose: ok={g7.get('ok')}  {g7.get('detail')}")
        print(f"   ВЕРДИКТ: {verdict}\n")
    _verdict_total_r2c(out, d)


def _f(v):
    return "—" if v is None else f"{v:.4f}"


def _secondary_r2c(m):
    """Шаг 4 (TZ §6.3): публикуется, вердикта не даёт — r1-плечи, Δswap+CI, dose_eff,
    effect_per_swapped, junk_share/дистанции как ковариаты."""
    docs = m.get("docs") or {}
    out = {}
    arms_med = m.get("arms_med") or {}
    out["r1_arms_med_k4"] = {a: (arms_med.get(a) or {}).get("4") for a in
                             ("win", "topk_nosink", "topk_all", "topk_mid", "topk_avg2", "rand", "shufrows")}
    # Δswap + бутстрап-CI: парная по докам (win1swap − win)
    dswap = [float(v["win1swap_phi"]) - float(v["arms"]["win"]["4"])
             for v in docs.values()
             if isinstance(v.get("win1swap_phi"), (int, float))
             and isinstance(((v.get("arms") or {}).get("win") or {}).get("4"), (int, float))]
    if dswap:
        bs = np.array([float(np.median(RNG.choice(dswap, size=len(dswap), replace=True)))
                       for _ in range(4000)])
        out["delta_swap"] = {"mean": float(np.mean(dswap)),
                             "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             "n": len(dswap)}
    # r1-контрасты к win (медиана по докам) — вторичные
    for arm in ("topk_nosink", "topk_all", "shufrows", "rand"):
        dd = [float(v["arms"][arm]["4"]) - float(v["arms"]["win"]["4"])
              for v in docs.values()
              if isinstance(((v.get("arms") or {}).get(arm) or {}).get("4"), (int, float))
              and isinstance(((v.get("arms") or {}).get("win") or {}).get("4"), (int, float))]
        out[f"d_{arm}_minus_win_k4"] = float(np.median(dd)) if dd else None
    ovl = ((m.get("overlap") or {}).get("topk_nosink") or {}).get("4")
    d_sec = out.get("d_topk_nosink_minus_win_k4")
    if ovl is not None:
        dose_eff = (1.0 - float(ovl)) * float(K_MAIN)
        out["dose_eff"] = dose_eff
        out["effect_per_swapped"] = (d_sec / dose_eff) if (d_sec is not None and dose_eff > 0) else None
    out["junk_share_k4"] = {a: ((m.get("junk_share") or {}).get(a) or {}).get("4")
                            for a in ("win", "topk_all", "topk_nosink", "rand")}
    out["dist_sel_k4"] = {a: ((m.get("dist_sel") or {}).get(a) or {}).get("4")
                          for a in ("win", "topk_all", "topk_nosink", "rand", "shufrows")}
    return out


def _verdict_total_r2c(out, d):
    vs = {n: v["verdict"] for n, v in out["models"].items()}
    # исход = пара (осьA, осьB) — сравнимые ключи
    keys = {}
    for n, v in out["models"].items():
        keys[n] = (v.get("axis_a_outcome"), v.get("axis_b_outcome"))
    # «разрешённый исход» — любой исход дерева (H_alloc / H_alloc_null / не идентифицировано);
    # провал гейта — НЕ исход (TZ §6.3 шаг 5: «3/3 одинаковых исхода»).
    allowed = {n: k for n, k in keys.items()
               if k[0] is not None and not k[0].startswith("вердикта нет")}
    if d.get("truncated"):
        out["verdict_total"] = "частичный прогон (усечение по бюджету)"
        print(f"ИТОГ ПО СТАДИИ: {out['verdict_total']}")
        return
    if len(allowed) < MIN_MODELS:
        out["verdict_total"] = "вердикта нет: меньше 2 моделей с разрешённым исходом"
        print(f"ИТОГ ПО СТАДИИ: {out['verdict_total']}")
        return
    detail = "; ".join((f"{n}: {k[0]} | {k[1]}" if n in allowed else f"{n}: {vs[n]}")
                       for n, k in keys.items())
    # универсальный — ТОЛЬКО если у ВСЕХ 3 моделей исход и он одинаковый (TZ: «3/3»);
    # 2/3 (даже одинаковые) → «модельно-зависимо» (найдено внешним ревью, 30.11)
    if len(allowed) == 3 and len(set(allowed.values())) == 1:
        a, b = next(iter(allowed.values()))
        out["verdict_total"] = f"универсальный исход (3/3): {a} | {b}"
    else:
        out["verdict_total"] = "модельно-зависимо: " + detail
    print(f"ИТОГ ПО СТАДИИ: {out['verdict_total']}")


if __name__ == "__main__":
    main()
