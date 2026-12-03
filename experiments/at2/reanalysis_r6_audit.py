"""r6-реанализ по въедливому аудиту r6 (disk-only, 0 forward-эвалуаций).

Генератор results/AT2e_t4_main_r6_pulled/reanalysis_r6_audit.json (MAJOR-1 diff-ревью:
one-off-скрипт из /tmp закоммичен; формулы — МАШИНЫ r6.3, не ad-hoc).

§2: A = gap*gain_t' (перенос v* vs НЕОПТИМИЗИРОВАННЫЙ B0max при t')
§4: D_hi/D_lo-дискриминатор κ: r_D = D_hi/max(D_lo, floor_global) — РОВНО как в
    kappa_gate_r63 (AT2e.py), floor_q = gates.G_floor.floor_global (машинный floor,
    НЕ per-cell used — per-cell measured — diagnostic-only); r_D_raw (без гарда) —
    отдельная колонка, метка raw (диагностика, не правило)
§7: rel_gn(i) профиль; ratio_ref-якорь; ρ без флагнутых k
verdicts_new: exec фактического cell_verdict (AT2e.py) с new-κ.

Прогон: .venv/bin/python experiments/at2/reanalysis_r6_audit.py
"""
import json
import statistics

import numpy as np

ART = "results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json"
TAU = 1e-2
K1 = [1, 2]        # AT2e.py: K1 = (1, 2), K2 = (4, 8)
WINDOW = {1, 2, 4, 8}
R_D_SYS = 6.75     # AT2e.py: R_D_SYS (TZ r6.3 (а))
KAPPA_ABS = 0.5    # AT2e.py: KAPPA_ABS

art = json.load(open(ART))
cells = [c for c in art["cells"] if c.get("amplitude_grid", "primary") == "primary"]
assert len(cells) == 16, f"primary-клеток {len(cells)} != 16"
# Машинный floor: gates.G_floor.floor_global (verify_vstar получает floor_global —
# AT2e.py L1647). assert-якорь провенанса: значение из лога r6 (floor pre-pass).
FLOOR_GLOBAL = art["gates"]["G_floor"]["floor_global"]
assert abs(FLOOR_GLOBAL - 1.3328599113450012e-11) < 1e-18, FLOOR_GLOBAL
# все per_cell-значения гейта = global (машина — единый floor на все клетки)
assert all(abs(v - FLOOR_GLOBAL) < 1e-18 for v in art["gates"]["G_floor"]["per_cell"].values())

out = {"cells": [], "floor_global": FLOOR_GLOBAL,
       "rule": "r6.3 (а): решательный ⟺ s_hi>0.5 И r_D=D_hi/max(D_lo,floor_global)>=6.75; "
               "r_D_raw = D_hi/D_lo (без гарда) — диагностика, не правило"}
for c in cells:
    cid = c["cell_id"]
    ver = c["verify"]
    pa = ver["per_amp"]
    lo, hi = pa["a_lo"], pa["a_hi"]
    rec = {"cell_id": cid, "doc": c["doc"], "L": c["L"], "t": c["t"],
           "verdict": c["verdict"], "gap": c["stage1d"]["gap"]}

    # ---- §2: A = gap * gain_t' ----
    ap_ = c["stage1d"]
    lam_vstar_tprime = ap_["ascent_tprime"]["lambda_vstar_tprime"]
    lam_vstar_at_tp = ap_["lambda_vstar_at_tprime"]
    a_p = ap_["a_prime"]
    b0_lams = []
    for pb in ap_["probe_b0_tprime"]:
        q0 = pb["0"]
        lam = 2.0 * np.mean([pb[str(k)] for k in K1]) / (q0 + a_p * a_p * TAU * c["eps0"])
        b0_lams.append(float(lam))
    b0max_lam = float(max(b0_lams))
    gain_tprime = lam_vstar_tprime / b0max_lam
    A = ap_["gap"] * gain_tprime
    # сверка: lam_vstar_at_tp == gap * lam_vstar_tprime (0-ф.-э. инвариант артефакта)
    assert abs(lam_vstar_at_tp - ap_["gap"] * lam_vstar_tprime) < 1e-9 * lam_vstar_tprime, cid
    rec.update({"b0max_lam_tprime": b0max_lam, "gain_tprime": gain_tprime,
                "A": A, "A_pass_0p3": A <= 0.3,
                "lam_vstar_at_tprime": lam_vstar_at_tp})

    # ---- §4: κ-разложение per k (формулы МАШИНЫ) ----
    per_k = []
    for k in range(1, 9):
        qs_lo, qs_hi = lo["q"][str(k)], hi["q"][str(k)]
        kl, kh = lo["kappa"][str(k)], hi["kappa"][str(k)]
        D_lo = abs(2.0 * kl - qs_lo)
        D_hi = abs(2.0 * kh - qs_hi)
        s_lo = D_lo / max(qs_lo, FLOOR_GLOBAL)
        s_hi = D_hi / max(qs_hi, FLOOR_GLOBAL)
        r_D = D_hi / max(D_lo, FLOOR_GLOBAL)       # МАШИНА (kappa_gate_r63)
        r_D_raw = D_hi / D_lo if D_lo > 0 else float("inf")  # диагностика, не правило
        new_block = bool(s_hi > KAPPA_ABS and r_D >= R_D_SYS and k in WINDOW)
        old_block = bool(ver["kappa_flags"].get(str(k), False) and k in WINDOW)
        per_k.append({
            "k": k,
            "q_lo": qs_lo, "q_hi": qs_hi,
            "q_lo_over_floor": qs_lo / FLOOR_GLOBAL, "q_hi_over_floor": qs_hi / FLOOR_GLOBAL,
            "D_lo": D_lo, "D_hi": D_hi,
            "r_D": r_D, "r_D_raw": r_D_raw,
            "s_lo": s_lo, "s_hi": s_hi,
            "in_window": k in WINDOW,
            "new_block": new_block, "old_block": old_block,
        })
    rec["per_k"] = per_k
    rec["kappa_blocked_old"] = ver["kappa_blocked"]
    rec["kappa_blocked_new"] = any(pk["new_block"] for pk in per_k)
    rec["new_block_k"] = [pk["k"] for pk in per_k if pk["new_block"]]
    rec["old_block_k"] = [int(k) for k in ver["kappa_flags"] if ver["kappa_flags"][k] and int(k) in WINDOW]

    # ---- linear / mode (из артефакта; new-κ пересчёт ниже) ----
    lin = ver["linear"]
    rec["L1"] = lin.get("L1", lin.get("L1_num"))
    rec["L2"] = lin.get("L2", lin.get("L2_num"))
    rec["fail_cause"] = lin.get("fail_cause")
    rec["mode"] = ver["mode"]

    # аналитическая граница (ПРАВИЛЬНОЕ сравнение, TZ r6.3 (а)): D_hi/floor vs A'_k
    a_prime = ver["s_floor"]["analytic_per_k"]
    s_floor_pk = ver["s_floor"]["per_k"]
    bound_rows = []
    for pk in per_k:
        kk = pk["k"]
        sQ = pk["s_hi"] * (pk["q_hi"] / FLOOR_GLOBAL)  # = D_hi/floor при q_hi>floor
        bound_rows.append({"k": kk, "sQ_hi": sQ, "A_prime": a_prime[kk],
                           "s_floor": s_floor_pk[kk],
                           "within_correct_bound": sQ <= a_prime[kk]})
    rec["bound_rows"] = bound_rows
    rec["analytic_violated_old"] = ver["analytic_bound_violated_k"]
    rec["analytic_violated_new"] = [b["k"] for b in bound_rows if not b["within_correct_bound"]]

    # ---- §7d: rel_gn(i) профиль ----
    traj = c["ascent"]["traj"]
    rec["rel_gn_profile"] = [t.get("rel_gn") for t in traj]
    rgs = [t["rel_gn"] for t in traj if t.get("rel_gn") is not None]
    rec["rel_gn_first"] = rgs[0] if rgs else None
    rec["rel_gn_last"] = rgs[-1] if rgs else None
    rec["delta_v_profile"] = [t.get("delta_v_norm") for t in traj]
    rec["n_traj"] = len(traj)
    rec["early_stop_iter"] = c["ascent"].get("early_stop_iter")
    rec["ascent_converged"] = c["ascent"].get("ascent_converged")
    rec["lambda_K1_profile"] = [round(t["lambda_K1"], 5) for t in traj]

    # ---- §7e: ratio_ref якорь ----
    ps = c["pos_spec"]
    rec["ratio_vstar"] = ps.get("ratio_vstar")
    rec["ratio_v0"] = ps.get("ratio_v0")
    rec["ratio_ref_p10"] = ps.get("ratio_ref_p10")
    rec["ratio_ref_min"] = min(ps["ratio_ref"]) if ps.get("ratio_ref") else None
    rec["screen_ok"] = ps.get("screen_ok")

    # ---- §7c: ρ ----
    rec["rho_full"] = ver.get("rho")
    out["cells"].append(rec)

# ---- verdicts_new: exec фактического дерева (AT2e.cell_verdict) с new-κ ----
import sys  # noqa: E402
sys.path.insert(0, "experiments/at2")
import copy  # noqa: E402
import AT2e  # noqa: E402

blocked_new = {r["cell_id"] for r in out["cells"] if r["kappa_blocked_new"]}
cells_p = [c for c in art["cells"] if c.get("amplitude_grid", "primary") == "primary"]
for rec, c in zip(out["cells"], cells_p):
    c2 = copy.deepcopy(c)
    lin = c2["verify"]["linear"]
    if lin.get("fail_cause") == "kappa_decisive_window" or (c["cell_id"] in blocked_new):
        # new-κ: linear.ok = L1≤0.10 ∧ 1.9≤L2≤2.1 ∧ ¬blocked_new (normal-ветка;
        # null-ветка (below_floor) — r3-правило без изменений)
        if lin.get("L1") is not None:
            lin["ok"] = bool(lin["L1"] <= 0.10 and 1.9 <= lin["L2"] <= 2.1
                             and c["cell_id"] not in blocked_new)
        else:
            lin["ok"] = bool(lin["L1_num"] <= 0.10 and 1.9 <= lin["L2_num"] <= 2.1)
    rec["verdict_new"] = AT2e.cell_verdict(c2)

# ---- агрегаты ----
A_vals = [r["A"] for r in out["cells"]]
out["A"] = {"values": A_vals, "median": statistics.median(A_vals),
            "min": min(A_vals), "max": max(A_vals),
            "A_le_0p3": [r["cell_id"] for r in out["cells"] if r["A"] <= 0.3]}
out["kappa_new_blocked"] = [r["cell_id"] for r in out["cells"] if r["kappa_blocked_new"]]
out["kappa_old_blocked"] = [r["cell_id"] for r in out["cells"] if r["kappa_blocked_old"]]
out["k7_s_hi_gt_0p5"] = [r["cell_id"] for r in out["cells"]
                         if r["per_k"][6]["s_hi"] > 0.5]
# A-наборы: старый (r6.2 вердикты, 10 FOUND/SHO) и новый (verdicts_new, 13)
old_fsho = [r for r in out["cells"] if r["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY")]
new_fsho = [r for r in out["cells"] if r["verdict_new"] in ("FOUND", "SHORT_HORIZON_ONLY")]
out["A"]["old_r62_found_sho_median"] = statistics.median([r["A"] for r in old_fsho])
out["A"]["new_r63_found_sho_median"] = statistics.median([r["A"] for r in new_fsho])
out["A"]["counterfactual_B0max_no_ascent_pass"] = [r["cell_id"] for r in new_fsho if r["A"] <= 0.3]
# FOUND vs ρ (новые вердикты)
found_new = [r for r in out["cells"] if r["verdict_new"] == "FOUND"]
out["found_rho_max"] = max(r["rho_full"] for r in found_new)
out["nonfound_rho_gt_9"] = [{"cell_id": r["cell_id"], "verdict": r["verdict_new"], "rho": r["rho_full"]}
                            for r in out["cells"]
                            if r["verdict_new"] != "FOUND" and (r["rho_full"] or 0) > 9]
# NT: fail-причины
nt = [r for r in out["cells"] if r["verdict_new"] == "NOT_TESTABLE"]
out["nt_detail"] = [{"cell_id": r["cell_id"], "L": r["L"], "t": r["t"],
                     "mode": r["mode"], "L1": r["L1"], "L2": r["L2"],
                     "fail_cause": r["fail_cause"],
                     "kappa_old_blocked": r["kappa_blocked_old"],
                     "kappa_new_blocked": r["kappa_blocked_new"],
                     "old_block_k": r["old_block_k"], "new_block_k": r["new_block_k"]}
                    for r in nt]
out["verdicts_new"] = {
    "counts": {v: sum(1 for r in out["cells"] if r["verdict_new"] == v)
               for v in sorted({r["verdict_new"] for r in out["cells"]})},
    "per_cell": {str(r["cell_id"]): r["verdict_new"] for r in out["cells"]},
    "global_r6_tree": AT2e.global_verdict_r6([copy.deepcopy(c) for c in cells_p]),
    "stage1b": "ARCHITECTURE (null-данные из r6-стоура: null 4/4 FOUND vs trained 3/4 "
               "(c12→SHO, c14 NT); rate 1.0 >= 0.75). Примечание: r6-прогон имел "
               "Gaussian-null (N(0,1) RMSNorm-гейны — сломанная сеть, въедливый аудит B1); "
               "permutation-null (content-matched) введён в r6.3 и исполнен в самом "
               "r6.3-прогоне (лог: 'null: permutation 320 параметр-тензоров'); под ним — "
               "null 4/4 FOUND, verdict ARCHITECTURE (атрефакт r6.3, stage1b)",
    "note": "verdict_new = disk-only пересчёт через exec AT2e.cell_verdict (машина r6.3) "
            "с new-κ (floor_global); verdict (старое поле) — сохранённый r6.2; recovery-клетки "
            "делят cell_id с primary — пересчёт primary-only",
}

with open("results/AT2e_t4_main_r6_pulled/reanalysis_r6_audit.json", "w") as f:
    json.dump(out, f, indent=1, allow_nan=False)
print("REANALYSIS_DONE")
print(json.dumps(out["verdicts_new"], indent=1, allow_nan=False))
# якоря провенанса (проверено diff-ревьюем 24.11)
for cid, kk, expect in [(1, 8, 1.1822), (14, 4, 18.6222)]:
    r_D = next(p["r_D"] for r in out["cells"] if r["cell_id"] == cid
               for p in r["per_k"] if p["k"] == kk)
    assert abs(r_D - expect) < 1e-3, (cid, kk, r_D)
print("ANCHORS OK (c1 k8 r_D=1.1822, c14 k4 r_D=18.6222)")
