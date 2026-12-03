"""AT2e r6.5/r6.6 — НЕЗАВИСИМАЯ САМО-ПРОВЕРКА ночной работы (disk-only, 0 forward).

Контекст: коммиты f7cbc3d (r6.5 COMPLETE) и 27ffa11 (r6.6 fixes+reporting) сделаны
другой сессией/моделью. Этот скрипт перепроверяет все ОПУБЛИКОВАННЫЕ числа r6.5/r6.6
из артефактов на диске и добавляет один НОВЫЙ disk-only расчёт (fair-A_Q), которого
в r6.5/r6.6 нет.

Блоки проверок:
  C1 целостность: artifact sha256 == manifest.artifact_sha, log md5 == manifest.log_sha,
     machine-теги r6.5/r6.5, status ok, нет NaN, обязательные блоки на месте.
  C2 опубликованные клеймы (пересчёт из артефакта, НЕ доверие числам коммита):
     A_Q = 100*#{A_sham<A_real}/3 по каждой из 20 записей; A_Q=0 везде;
     cos_gate_r65 == p90 ВСЕХ cos_sham (n == 60); qfut 14/14; pos_robustness 0/20;
     вердикты 10F+4SHO+2NT; флипы r6.4->r6.5 == 5 (точный список).
  C3 воспроизводимость сводки: перегенерация at2e_artifact_summary (чистая функция)
     и сравнение с закоммиченной сводкой — 0 mismatch.
  C4 числа TZ-фиксов r6.6 (MINOR-2/3): c3/c11 A_real, gain_tprime, global max A_sham.
  C5 НОВОЕ (self-review): fair-A_Q — matched-effort сравнение БЕЗ асимметрии усилия:
     A_start(j) = lambda(B0_start_j; t') / lambda(B0max; t') (из cand_lam_tprime,
     ДО подъёма) vs A_real; AQ_fair = 100*#{A_start < A_real}/3.
     Смысл: в опубликованном A_Q Sham делает N_ASCENT шагов подъёма при t', а v*
     только переносится (0 шагов) => A_sham >= A_start и A_Q=0 структурно ожидаем.
     fair-A_Q убирает асимметрию и показывает, переживает ли вывод «v* не special».

Маркер: AT2E_R65_SELFCHECK_DONE. Артефакт: results/_audit_checks/at2e_r65_selfcheck.json
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "at2"))
from artifact_io import dump_json_atomic  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ART = os.path.join(ROOT, "results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json")
LOG = os.path.join(ROOT, "results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.log")
MAN = os.path.join(ROOT, "results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.manifest.json")
SUM = os.path.join(ROOT, "results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5_summary.json")
ART64 = os.path.join(ROOT, "results/kaggle_out/at2e-t4-main/results/AT2e/at2e_s1_r6_4.json")
OUT = os.path.join(ROOT, "results/_audit_checks/at2e_r65_selfcheck.json")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def pctl(vals, p):
    v = sorted(vals)
    if not v:
        return None
    k = (len(v) - 1) * p
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (k - f) * (v[c] - v[f])


def all_records(a):
    out = [(f"c{c['cell_id']}", c) for c in a["cells"]]
    out += [(f"null c{c['cell_id']}", c) for c in (a.get("stage1b", {}) or {}).get("cells", []) or []]
    return out


def main():
    gates = {}
    a = json.load(open(ART))
    man = json.load(open(MAN))

    # ---------------- C1: целостность ----------------
    art_sha = sha256(ART)
    log_md5 = md5(LOG)
    c1 = {
        "artifact_sha256": art_sha,
        "manifest_artifact_sha": man.get("artifact_sha"),
        "artifact_sha_match": art_sha == man.get("artifact_sha"),
        "log_md5": log_md5,
        "manifest_log_sha": man.get("log_sha"),
        "log_md5_match": log_md5 == man.get("log_sha"),
        "machine": a["header"].get("machine"),
        "machine_subrevision": a["header"].get("machine_subrevision"),
        "status": a["header"].get("status"),
        "script_sha_manifest": man.get("script_sha"),
        "script_sha_artifact": a["header"].get("script_sha"),
        "script_sha_match": man.get("script_sha") == a["header"].get("script_sha"),
        "n_cells_primary": len(a["cells"]),
        "n_cells_null": len(a["stage1b"]["cells"]),
        "required_blocks": {k: (k in a) for k in
                            ("header", "gates", "cells", "verdicts", "stage1b",
                             "r6_5", "invariants", "det_main")},
        "audit_nonfinite": a.get("audit_nonfinite"),
    }
    with open(ART) as f:
        raw = f.read()
    # Структурная проверка NaN/Infinity (подстрочный grep ловит base64-векторы — проверено).
    def _reject(s):
        raise ValueError(f"non-finite constant in JSON: {s}")
    try:
        json.loads(raw, parse_constant=_reject)
        c1["nonfinite_constants"] = []
    except ValueError as e:
        c1["nonfinite_constants"] = [str(e)]
    c1["nan_inf_count"] = len(c1["nonfinite_constants"])
    c1["ok"] = bool(c1["artifact_sha_match"] and c1["log_md5_match"]
                    and c1["script_sha_match"] and c1["status"] == "ok"
                    and c1["machine"] == "r6.5" and c1["machine_subrevision"] == "r6.5"
                    and all(c1["required_blocks"].values())
                    and c1["nan_inf_count"] == 0
                    and c1["n_cells_primary"] == 16 and c1["n_cells_null"] == 4)
    gates["c1_integrity"] = c1["ok"]

    # ---------------- C2: опубликованные клеймы ----------------
    recs = all_records(a)
    aq_recomp, aq_mism, cos_sham, max_sham_by_rec = {}, [], [], {}
    for tag, c in recs:
        sf = c["stage1d"]["sham_fpr"]
        ash = [x["A_sham"] for x in sf["ascents"] if x["A_sham"] is not None]
        cos_sham += [x["cos_sham"] for x in sf["ascents"] if x["cos_sham"] is not None]
        max_sham_by_rec[tag] = max(ash) if ash else None
        # A_Q = 100*#{A_sham < A_real}/3 (строгое неравенство, M3)
        aq = 100.0 * sum(1 for v in ash if v < sf["A_real"]) / len(ash)
        aq_recomp[tag] = aq
        if abs(aq - (sf["A_Q"] if sf["A_Q"] is not None else -1)) > 1e-9:
            aq_mism.append({"tag": tag, "recomputed": aq, "artifact": sf["A_Q"]})

    cos_gate_recomp = pctl(cos_sham, 0.9)
    cos_gate_art = a["r6_5"]["cos_gate_r65"]
    # per-cell cos_шум: cos_Q = 100*#{cos_sham < cos_real}/3
    cosq_mism = []
    for tag, c in recs:
        sf = c["stage1d"]["sham_fpr"]
        cs = [x["cos_sham"] for x in sf["ascents"] if x["cos_sham"] is not None]
        cq = 100.0 * sum(1 for v in cs if v < sf["cos_real"]) / len(cs)
        if abs(cq - sf["cos_Q"]) > 1e-9:
            cosq_mism.append({"tag": tag, "recomputed": cq, "artifact": sf["cos_Q"]})

    # qfut: per primary FOUND/SHO
    qf_ok, qf_n, qf_bad = 0, 0, []
    for c in a["cells"]:
        if c["verdict"] not in ("FOUND", "SHORT_HORIZON_ONLY"):
            continue
        q = c.get("b2", {}).get("qfut_pct")
        if q is None:
            qf_bad.append({"cell": c["cell_id"], "qfut_pct": None})
            continue
        qf_n += 1
        if q >= 50:
            qf_ok += 1
    # pos_robustness: |v*(t)·v*(t')| >= 0.95, пересчёт из v-векторов
    pr_pass, pr_n, _pr_bad = 0, 0, []
    for tag, c in recs:
        asc, s1d = c.get("ascent"), c.get("stage1d")
        if asc is None or s1d is None or asc.get("v") is None or s1d.get("vstar_tprime") is None:
            continue
        v1 = np.asarray(asc["v"], dtype=np.float64)
        v2 = np.asarray(s1d["vstar_tprime"], dtype=np.float64)
        if v1.size == 0 or v2.size == 0:
            continue
        cos = abs(float(np.dot(v1, v2)))
        pr_n += 1
        if cos >= 0.95:
            pr_pass += 1
    # сверка pos_robustness со сводкой (авторитет — пересчёт выше)
    vd = a["verdicts"]["verdict_detail"]
    # вердикты r6.4 -> флипы
    v65 = a["verdicts"]["per_cell"]
    flips = []
    if os.path.exists(ART64):
        v64 = json.load(open(ART64))["verdicts"]["per_cell"]
        flips = [{"cell": k, "r6_4": v64.get(k), "r6_5": v65.get(k)}
                 for k in v65 if v64.get(k) != v65.get(k)]
    c2 = {
        "n_records": len(recs),
        "aq_recomputed_all_zero": all(abs(v) < 1e-12 for v in aq_recomp.values()),
        "aq_recompute_mismatches": aq_mism,
        "aq_values": aq_recomp,
        "cos_sham_n_measured": len(cos_sham),
        "cos_sham_n_artifact": a["r6_5"]["cos_sham_n"],
        "cos_gate_p90_recomputed": cos_gate_recomp,
        "cos_gate_artifact": cos_gate_art,
        "cos_gate_match": abs(cos_gate_recomp - cos_gate_art) <= 1e-12,
        "cos_Q_recompute_mismatches": cosq_mism,
        "qfut_n_pass_recomputed": qf_ok,
        "qfut_n_primary_recomputed": qf_n,
        "qfut_n_pass_artifact": a["r6_5"]["qfut"]["n_qfut_pass"],
        "qfut_n_primary_artifact": a["r6_5"]["qfut"]["n_primary_found_sho"],
        "qfut_all_pct_100": all(c["b2"]["qfut_pct"] == 100 for c in a["cells"]
                                if c["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY")),
        "qfut_missing_cells": qf_bad,
        "pos_robustness_pass_recomputed": pr_pass,
        "pos_robustness_n_recomputed": pr_n,
        "verdict_counts": {k: vd[k] for k in ("n_found", "n_sho", "n_not_testable")},
        "verdicts_global": a["verdicts"]["global"],
        "verdicts_final": a["verdicts"]["final"],
        "stage1b_verdict": a["stage1b"]["verdict"],
        "flips_r6_4_to_r6_5": flips,
        "n_flips": len(flips),
    }
    c2["ok"] = bool(c2["aq_recomputed_all_zero"] and not aq_mism
                    and len(cos_sham) == 60 and c2["cos_gate_match"]
                    and not cosq_mism and qf_ok == 14 and qf_n == 14
                    and pr_pass == 0 and pr_n == 20
                    and c2["verdict_counts"] == {"n_found": 10, "n_sho": 4, "n_not_testable": 2}
                    and c2["verdicts_global"] == "SCRATCHPAD_CANDIDATE"
                    and c2["verdicts_final"] == "ARCHITECTURE"
                    and len(flips) == 5)
    gates["c2_published_claims"] = c2["ok"]

    # ---------------- C3: воспроизводимость сводки ----------------
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "at2e_summary", os.path.join(ROOT, "experiments/at2/at2e_artifact_summary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rel = os.path.relpath(ART, ROOT)
    reg = {"artifact": rel, "run_summary": mod.run_summary(json.loads(json.dumps(a))),
           "linear_gate_decomp": mod.linear_gate_decomp(json.loads(json.dumps(a))),
           "ascent_table": mod.ascent_table(json.loads(json.dumps(a)))}
    reg_canon = json.dumps(reg, ensure_ascii=False, sort_keys=True, allow_nan=False)
    disk = json.load(open(SUM))
    disk_canon = json.dumps(disk, ensure_ascii=False, sort_keys=True, allow_nan=False)
    c3 = {"summary_regenerated_equal": reg_canon == disk_canon,
          "summary_bytes_on_disk": os.path.getsize(SUM),
          "summary_sha256": sha256(SUM)}
    c3["ok"] = bool(c3["summary_regenerated_equal"])
    gates["c3_summary_reproducible"] = c3["ok"]

    # ---------------- C4: числа TZ-фиксов r6.6 ----------------
    by_id = {c["cell_id"]: c for c in a["cells"]}
    def s1d(cid):
        return by_id[cid]["stage1d"]
    c4 = {
        "c3_A_real": s1d(3)["sham_fpr"]["A_real"],
        "c11_A_real": s1d(11)["sham_fpr"]["A_real"],
        "c3_gain_tprime": s1d(3)["gain_tprime"],
        "c11_gain_tprime": s1d(11)["gain_tprime"],
        "c3_real_tprime_no_steps": s1d(3)["sham_fpr"]["real_tprime_no_steps"],
        "c11_real_tprime_no_steps": s1d(11)["sham_fpr"]["real_tprime_no_steps"],
        "c3_traj_len": len(s1d(3)["ascent_tprime"]["traj"]),
        "c11_traj_len": len(s1d(11)["ascent_tprime"]["traj"]),
        "max_A_sham_all20": max(v for v in max_sham_by_rec.values() if v is not None),
        "max_A_sham_primary16": max(
            v for t, v in max_sham_by_rec.items() if not t.startswith("null") and v is not None),
        "A_real_is_A_transfer_all": all(
            abs((c["stage1d"]["sham_fpr"]["A_real"] or -1)
                - (c["stage1d"]["A_transfer"] or -2)) <= 1e-12
            for _, c in recs),
    }
    c4["ok"] = bool(abs(c4["c3_A_real"] - 0.0727) < 5e-4
                    and abs(c4["c11_A_real"] - 0.0028) < 5e-5
                    and abs(c4["c3_gain_tprime"] - 171.5) < 0.1
                    and abs(c4["c11_gain_tprime"] - 346.1) < 0.1
                    and abs(c4["max_A_sham_all20"] - 137.97) < 0.01
                    and c4["c3_real_tprime_no_steps"] and c4["c11_real_tprime_no_steps"]
                    and c4["c3_traj_len"] == 0 and c4["c11_traj_len"] == 0
                    and c4["A_real_is_A_transfer_all"])
    gates["c4_tz_fix_numbers"] = c4["ok"]

    # ---------------- C5: НОВОЕ — fair-A_Q (matched effort, без подъёма) ----------------
    fair = {}
    bmax_bad, pencil_bad = [], []
    for tag, c in recs:
        s = c["stage1d"]
        sf = s["sham_fpr"]
        lam = s["ascent_tprime"]["cand_lam_tprime"]      # 33: 32 B0(t') + pencil
        bmax = s["b0max_lam_tprime"]
        # ламбда B0(t') в cand_lam (формула ascent) обязана совпасть с b0max_lam_tprime
        # (формула stage_1d lam_k1_p) — иначе fair-сравнение на разных шкалах.
        if abs(max(lam[:32]) - bmax) > 1e-12:
            bmax_bad.append({"tag": tag, "max_cand_lam": max(lam[:32]), "b0max": bmax})
        if lam[32] > bmax + 1e-9:
            pencil_bad.append({"tag": tag, "pencil": lam[32], "b0max": bmax})
        starts = [x["start_idx"] for x in sf["ascents"]]
        a_start = [lam[j] / bmax for j in starts]
        a_sham = [x["A_sham"] for x in sf["ascents"]]
        aq_fair = 100.0 * sum(1 for v in a_start if v < sf["A_real"]) / len(a_start)
        fair[tag] = {
            "A_real": sf["A_real"],
            "A_start_fair": a_start,
            "A_sham_ascended": a_sham,
            "AQ_fair": aq_fair,
            "AQ_published": sf["A_Q"],
            "ascent_gain_max_over_start": (max(a_sham) / max(a_start)) if max(a_start) > 0 else None,
            "start_is_b0max": bool(abs(a_start[0] - 1.0) <= 1e-12),
        }
    aq_fair_vals = [v["AQ_fair"] for v in fair.values()]
    aq_pub_vals = [v["AQ_published"] for v in fair.values()]
    a_start_all = [x for v in fair.values() for x in v["A_start_fair"]]
    # Контекст подъёма: бюджет шагов (N_ASCENT из скрипта r6.5) и фактическая длина traj
    # (power_limit/ранний стоп ⇒ traj короче бюджета); важно для честной формулировки
    # «асимметрии усилия» — она по БЮДЖЕТУ (0 у переноса vs до N_ASCENT у Sham).
    import re as _re
    _src = open(os.path.join(ROOT, "experiments/kaggle_at2e/at2e_t4_main.py")).read()
    # N_ASCENT = <smoke> if SMOKE else <main> — берём MAIN-значение (прогон не smoke)
    _m = _re.search(r"^N_ASCENT\s*=\s*(\d+)\s*if\s+SMOKE\s+else\s+(\d+)", _src, _re.M)
    N_ASCENT_CFG = int(_m.group(2)) if _m else None
    traj_hist = {}
    for c in a["cells"]:
        n = len(c["stage1d"]["ascent_tprime"]["traj"])
        traj_hist[n] = traj_hist.get(n, 0) + 1
    # Честная статистика (M3-порог 75 в fair-пуле НЕДОСТИЖИМ: A_start[0] = 1.0 всегда
    # (старт №1 = B0max), а A_real <= 1 по определению знаменателя ⇒ fair-AQ <= 66.7).
    n_below = [sum(1 for x in v["A_start_fair"] if x < v["A_real"]) for v in fair.values()]
    # fair-AQ = 0 ⇔ #{A_start < A_real} = 0 ⇔ A_real — (слабо) минимум пула.
    n_cells_real_is_min = sum(1 for k in n_below if k == 0)
    from math import comb
    p_h0 = 0.25  # обменность {A_real, A_start1..3}: P(A_real — минимум) = 1/4
    n_tot = len(n_below)
    p_ge = float(sum(comb(n_tot, k) * p_h0 ** k * (1 - p_h0) ** (n_tot - k)
                     for k in range(n_cells_real_is_min, n_tot + 1)))
    c5 = {
        "rule": ("A_start(j) = lambda(B0_start_j;t')/lambda(B0max;t') — перенос БЕЗ подъёма "
                 "(matched effort с v*); AQ_fair = 100*#{A_start < A_real}/3. "
                 "Опубликованный A_Q сравнивает A_real с ПОСЛЕ-подъёмными A_sham "
                 "(N_ASCENT шагов при t') — структурная асимметрия усилия."),
        "fair_AQ_distribution": {"n": len(aq_fair_vals), "min": min(aq_fair_vals),
                                 "median": pctl(aq_fair_vals, 0.5), "max": max(aq_fair_vals),
                                 "mean": float(sum(aq_fair_vals) / len(aq_fair_vals))},
        "fair_AQ_zero_cells": sum(1 for v in aq_fair_vals if v == 0),
        "fair_AQ_ceiling": 200.0 / 3.0,
        "fair_AQ_ceiling_note": ("A_start[0] = 1.0 (старт №1 = B0max) и A_real ≤ 1 ⇒ "
                                 "fair-AQ ≤ 66.7 в ЛЮБОЙ клетке; M3-порог 75 к fair-пулу "
                                 "неприменим (он калиброван под ПОСЛЕ-подъёмный пул)"),
        "n_cells_A_real_is_pool_min": n_cells_real_is_min,
        "n_cells": n_tot,
        "frac_A_real_is_pool_min": float(n_cells_real_is_min / n_tot),
        "H0_expected_frac_real_min": p_h0,
        "binom_p_ge_observed": p_ge,
        "fair_AQ_ge75_cells": sum(1 for v in aq_fair_vals if v >= 75),
        "published_AQ_zero_cells": sum(1 for v in aq_pub_vals if v == 0),
        "A_sham_min": min(x for v in fair.values() for x in v["A_sham_ascended"]),
        "A_sham_max": max(x for v in fair.values() for x in v["A_sham_ascended"]),
        "A_real_median": pctl([v["A_real"] for v in fair.values()], 0.5),
        "A_real_median_primary16": pctl([c["stage1d"]["sham_fpr"]["A_real"] for c in a["cells"]], 0.5),
        "n_ascent_iters_cfg": N_ASCENT_CFG,
        "traj_len_hist": traj_hist,
        "A_start_min": min(a_start_all),
        "A_start_median": pctl(a_start_all, 0.5),
        "A_real_max": max(v["A_real"] for v in fair.values()),
        "hypothesis_H0_binom_p_no_strict_max": float((1 - 0.25) ** len(fair)),
        "interpretation": ("Если fair-AQ тоже 0 в большинстве клеток — вывод «v* не special» "
                           "переживает снятие асимметрии; если fair-AQ заметно больше 0 — "
                           "опубликованный A_Q=0 объясняется подъёмом Sham, и вывод требует "
                           "переформулировки (тест неспецифичен по конструкции)."),
        "per_record": fair,
        "scale_consistency": {"cand_lam_vs_b0max_mismatches": bmax_bad,
                               "ok": not bmax_bad},
        "pencil_above_b0max_cells": pencil_bad,
    }
    gates["c5_fair_aq_report"] = bool(not bmax_bad)  # fair-AQ — report-only; гейт только на шкалу

    # ---------------- C6: gQR ре-якорение per (doc,L) (клейм r6.5 (а)) ----------------
    import base64
    by_pl = {}
    for c in a["cells"]:
        by_pl.setdefault((c["doc"], c["L"]), []).append(c)
    pairs, seed_bad = [], []
    doc_order = []
    for c in a["cells"]:
        if c["doc"] not in doc_order:
            doc_order.append(c["doc"])
    Ls = sorted({c["L"] for c in a["cells"]})
    for (doc, L), cs in sorted(by_pl.items()):
        if len(cs) != 2:
            seed_bad.append({"doc": doc, "L": L, "reason": f"n_cells={len(cs)}"})
            continue
        b1 = base64.b64decode(cs[0]["b0"]["vecs_b64"])
        b2 = base64.b64decode(cs[1]["b0"]["vecs_b64"])
        seeds = {cs[0]["b0"]["gqr_seed"], cs[1]["b0"]["gqr_seed"]}
        expect_seed = doc_order.index(doc) * 2 + Ls.index(L)
        if len(seeds) != 1 or seeds != {expect_seed}:
            seed_bad.append({"doc": doc, "L": L, "seeds": sorted(seeds),
                             "expected": expect_seed})
        pairs.append({"doc": doc, "L": L,
                      "t_a": cs[0]["t"], "t_b": cs[1]["t"],
                      "bytes": len(b1),
                      "byte_identical": bool(b1 == b2),
                      "sha256_a": cs[0]["b0"]["sha256"],
                      "sha256_b": cs[1]["b0"]["sha256"],
                      "stored_sha_equal": cs[0]["b0"]["sha256"] == cs[1]["b0"]["sha256"],
                      "gqr_seed": sorted(seeds)[0]})
    c6 = {"claim": "B0(t32) == B0(t96) побайтово для каждой (doc,L)-пары; seed=doc_idx*2+L_idx",
          "n_pairs": len(pairs),
          "n_byte_identical": sum(1 for p in pairs if p["byte_identical"]),
          "all_stored_sha_equal": all(p["stored_sha_equal"] for p in pairs),
          "bytes_per_pair": sorted({p["bytes"] for p in pairs}),
          "doc_order": doc_order, "layers": Ls,
          "seed_mismatches": seed_bad,
          "per_pair": pairs}
    c6["ok"] = bool(len(pairs) == 8 and c6["n_byte_identical"] == 8
                    and c6["all_stored_sha_equal"] and not seed_bad)
    gates["c6_gqr_reanchor_docL"] = c6["ok"]

    # ---------------- C7: смок r6.5 (S14_r65) ----------------
    SMOKE = os.path.join(ROOT, "results/AT2e/at2e_smoke_r6_5.json")
    sm = json.load(open(SMOKE))
    s14 = {k: v for k, v in (sm.get("smoke") or {}).items() if "S14" in k}
    c7 = {"smoke_path": os.path.relpath(SMOKE, ROOT),
          "smoke_sha256": sha256(SMOKE),
          "status": sm["header"].get("status"),
          "machine": sm["header"].get("machine"),
          "s14_checks": {k: bool(v.get("ok")) for k, v in s14.items()},
          "s14_values": {k: v.get("value") for k, v in s14.items()}}
    c7["ok"] = bool(len(s14) == 4 and all(v.get("ok") for v in s14.values())
                    and c7["status"] == "smoke" and c7["machine"] == "r6.5")
    gates["c7_smoke_s14"] = c7["ok"]

    payload = {
        "check": "at2e_r65_overnight_selfcheck",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "kind": "audit",
        "status": "ok" if all(gates.values()) else "FAIL",
        "marker": "AT2E_R65_SELFCHECK_DONE",
        "sources": {"artifact": os.path.relpath(ART, ROOT),
                    "log": os.path.relpath(LOG, ROOT),
                    "manifest": os.path.relpath(MAN, ROOT),
                    "summary": os.path.relpath(SUM, ROOT),
                    "r6_4_artifact": os.path.relpath(ART64, ROOT) if os.path.exists(ART64) else None,
                    "generator": "experiments/at2/at2e_artifact_summary.py"},
        "gates": {k: bool(v) for k, v in gates.items()},
        "c1_integrity": c1,
        "c2_published_claims": c2,
        "c3_summary_reproducible": c3,
        "c4_tz_fix_numbers": c4,
        "c5_fair_aq": c5,
        "c6_gqr_reanchor": c6,
        "c7_smoke_s14": c7,
    }
    dump_json_atomic(payload, OUT)
    print(json.dumps({k: payload[k] for k in ("status", "gates")}, ensure_ascii=False))
    print(f"fair-AQ distribution: {c5['fair_AQ_distribution']}")
    print(f"fair-AQ zero: {c5['fair_AQ_zero_cells']}/{len(fair)}; "
          f"A_real = минимум fair-пула: {c5['n_cells_A_real_is_pool_min']}/{n_tot} "
          f"(H0 ждёт 25%, binom p = {c5['binom_p_ge_observed']:.3g}); "
          f"A_start min {c5['A_start_min']:.3f} median {c5['A_start_median']:.3f}; "
          f"A_real max {c5['A_real_max']:.4f}")
    print(f"p(no strict-max under H0, n={len(fair)}) = {c5['hypothesis_H0_binom_p_no_strict_max']:.4f}")
    print(f"B0(t)==B0(t') byte-identical: {c6['n_byte_identical']}/{c6['n_pairs']} pairs "
          f"({c6['bytes_per_pair']} bytes each, seeds ok={not c6['seed_mismatches']})")
    print(f"ARTEFAKT: {OUT}")
    print("AT2E_R65_SELFCHECK_DONE")
    return 0 if payload["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
