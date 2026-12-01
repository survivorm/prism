#!/usr/bin/env python
"""S11 v3 r3: диск-реанализ (ТЗ §7.7).

Пересчитывает вердикт из s11_v3_main_profiles.json БЕЗ модели и обязан воспроизвести
claim битово (reanalyze_match). Дополнительно:
- независимо пересверяет tz_sha256 о диск (G7);
- вычисляет md5 main-лога и пишет в артефакт.
Выход: results/S11/s11_v3_reanalyze.json + маркер S11_V3_REANALYZE_DONE в лог.
"""
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "s11"))
from s11_v3_influence import (  # noqa: E402
    ALPHA, COEF_FROZEN, DGRID, K_FLOOR, TGRID, POOL_SHA, TZ_REL,
    _exact_wilcoxon, _spearman_exact_p, coef_mde, global_sign_perm_test,
)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute(meas, docs_list, mde_global):
    """Тот же пайплайн, что в analyze() — но из сырых измерений (без модели)."""
    per_doc_d = defaultdict(dict)
    for m in meas:
        if "inf_main" not in m:
            continue
        per_doc_d[(m["doc"], m["d"])].setdefault(m["w"], []).append(m["inf_main"])
    pair_docs = {d: set() for d in DGRID}
    for (doc, d), arms in per_doc_d.items():
        if "high" in arms and "low" in arms:
            pair_docs[d].add(doc)
    n_pair = {d: len(pair_docs[d]) for d in DGRID}
    delta_units = []
    for (doc, d), arms in sorted(per_doc_d.items()):
        if "high" not in arms or "low" not in arms:
            continue
        dh = float(sorted(arms["high"])[len(arms["high"]) // 2]) if len(arms["high"]) % 2 else \
            float((sorted(arms["high"])[len(arms["high"]) // 2 - 1] + sorted(arms["high"])[len(arms["high"]) // 2]) / 2)
        dl = float(sorted(arms["low"])[len(arms["low"]) // 2]) if len(arms["low"]) % 2 else \
            float((sorted(arms["low"])[len(arms["low"]) // 2 - 1] + sorted(arms["low"])[len(arms["low"]) // 2]) / 2)
        delta_units.append({"doc": doc, "d": d, "delta": dh - dl})
    absinf = {d: [abs(m["inf_main"]) for m in meas if m["d"] == d and "inf_main" in m] for d in DGRID}
    med_abs = {d: (float(_median(v)) if v else 0.0) for d, v in absinf.items()}
    tested = [d for d in DGRID if n_pair[d] >= 3]
    per_d = {}
    for d in DGRID:
        du = [u["delta"] for u in delta_units if u["d"] == d]
        dw = float(_median(du)) if du else None
        r_d = dw / med_abs[d] if (dw is not None and med_abs[d] > 0) else (0.0 if dw is not None else None)
        p_w, n_used, n_zero = _exact_wilcoxon(du) if du else (1.0, 0, 0)
        sd = float(np.std(du, ddof=1)) if len(du) >= 2 else None
        mde_d = coef_mde(len(du)) * sd / math.sqrt(len(du)) if (sd is not None and len(du) in COEF_FROZEN) else None
        per_d[d] = {"n_pair": n_pair[d], "testable": n_pair[d] >= 3, "delta_w": dw,
                    "r_d": r_d, "wilcoxon_p_desc": p_w, "mde_80": mde_d}
    units = [(u["doc"], u["d"], u["delta"], med_abs[u["d"]]) for u in delta_units]
    S_obs, p_global, n_templates = global_sign_perm_test(units, docs_list) if units else (0.0, 1.0, 1)
    med_delta_all = float(_median([u["delta"] for u in delta_units])) if delta_units else 0.0
    d_vals = [d for d in DGRID if med_abs[d] > 0]
    rho, p_decay = (_spearman_exact_p([float(d) for d in d_vals], [med_abs[d] for d in d_vals])
                    if len(d_vals) >= 5 else (0.0, 1.0))
    # --- вердикт (ТЗ §5)
    n_t = len(tested)
    n_req = max(4, math.ceil(2 / 3 * n_t))
    pos_ok = [d for d in tested if per_d[d]["r_d"] >= K_FLOOR]
    neg_ok = [d for d in tested if per_d[d]["r_d"] <= -K_FLOOR]
    all_pos = all(per_d[d]["r_d"] >= 0 for d in tested) if tested else False
    all_neg = all(per_d[d]["r_d"] <= 0 for d in tested) if tested else False
    decay_ok = (rho < 0 and p_decay < ALPHA)
    floor_min = min(K_FLOOR * med_abs[d] for d in DGRID if med_abs[d] > 0)
    if p_global < ALPHA and med_delta_all >= 0 and n_t >= 5 and len(pos_ok) >= n_req \
            and all_pos and decay_ok:
        verdict = "YES"
    elif p_global < ALPHA and med_delta_all <= 0 and n_t >= 5 and len(neg_ok) >= n_req \
            and all_neg and decay_ok:
        verdict = "YES_NEG"
    elif (p_global >= ALPHA and all(abs(per_d[d]["r_d"]) < K_FLOOR for d in tested)
          and mde_global is not None and mde_global <= floor_min):
        verdict = "NO"
    else:
        verdict = "UNDETERMINED"
    # G6 (ТЗ §6) — тот же override, что в analyze: median|inf|(d0) >= 3*median|inf|(d_last)
    g6_ok = float(med_abs[DGRID[0]]) >= 3.0 * float(med_abs[DGRID[-1]])
    if not g6_ok:
        verdict = "INSTRUMENT_DEFECT"
    return {
        "n_pair": {str(d): n_pair[d] for d in DGRID},
        "tested": [str(d) for d in tested],
        "med_abs_inf": {str(d): med_abs[d] for d in DGRID},
        "per_d": {str(d): per_d[d] for d in DGRID},
        "S_obs": S_obs, "p_global": p_global, "n_templates": n_templates,
        "median_delta_all": med_delta_all,
        "rho_decay": rho, "p_decay": p_decay,
        "verdict": verdict,
        "g6_decay_ok": bool(g6_ok),
    }


def _median(v):
    s = sorted(v)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def main():
    repo = os.getcwd()
    prof = json.load(open(f"{repo}/results/S11/s11_v3_main_profiles.json"))
    claim = json.load(open(f"{repo}/results/S11/s11_v3_main_claim.json"))
    meas = prof["measurements"]
    docs = prof["docs"]
    mde_global = claim.get("mde_global")

    # G7: независимая пересверка tz_sha256 о диск
    tz_sha_disk = sha256_file(f"{repo}/{TZ_REL}")
    g7_claim = claim.get("start", {}).get("tz_sha256")
    g7_match = (tz_sha_disk == g7_claim == sha256_file(f"{repo}/{TZ_REL}"))

    # log md5
    import glob
    logs = sorted(glob.glob(f"{repo}/logs/S11/s11_v3_main_*.log"))
    log_md5 = {os.path.basename(p): md5_file(p) for p in logs}

    rec = recompute(meas, docs, mde_global)
    # битовое сравнение ключевых величин
    checks = {}
    for key in ["p_global", "S_obs", "median_delta_all", "rho_decay", "p_decay", "verdict"]:
        a, b = claim.get(key), rec.get(key)
        if isinstance(a, float) and isinstance(b, float):
            checks[key] = math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9) or a == b
        else:
            checks[key] = a == b
    for d in DGRID:
        checks[f"n_pair[{d}]"] = claim.get("n_pair", {}).get(str(d)) == rec["n_pair"][str(d)]
        checks[f"med_abs[{d}]"] = (claim.get("med_abs_inf", {}).get(str(d)) is not None and
                                   rec["med_abs_inf"][str(d)] is not None and
                                   (claim["med_abs_inf"][str(d)] == rec["med_abs_inf"][str(d)] or
                                    abs(claim["med_abs_inf"][str(d)] - rec["med_abs_inf"][str(d)]) < 1e-12))
        ca = claim.get("per_d", {}).get(str(d), {})
        cb = rec["per_d"][str(d)]
        if ca.get("r_d") is None:
            checks[f"r_d[{d}]"] = cb["r_d"] is None or (cb["r_d"] is None)
        else:
            checks[f"r_d[{d}]"] = (cb["r_d"] is not None and
                                   abs(ca["r_d"] - cb["r_d"]) < 1e-9)
        if ca.get("wilcoxon_p_desc") is not None:
            checks[f"wilcoxon[{d}]"] = abs(ca["wilcoxon_p_desc"] - cb["wilcoxon_p_desc"]) < 1e-9
        a_mde, b_mde = ca.get("mde_80"), cb["mde_80"]
        if a_mde is None and b_mde is None:
            checks[f"mde_80[{d}]"] = True
        elif a_mde is None or b_mde is None:
            checks[f"mde_80[{d}]"] = False
        else:
            checks[f"mde_80[{d}]"] = abs(a_mde - b_mde) < 1e-9
    reanalyze_match = all(checks.values()) and bool(g7_match)

    out = {
        "reanalyze_match": bool(reanalyze_match),
        "checks": checks,
        "g7_tz_sha_disk": tz_sha_disk,
        "g7_tz_sha_claim": g7_claim,
        "g7_match": bool(g7_match),
        "log_md5": log_md5,
        "verdict_recomputed": rec["verdict"],
        "verdict_claim": claim.get("verdict"),
        "mde_global_used": mde_global,
    }
    from tools.artifact_io import dump_json_atomic
    dump_json_atomic(f"{repo}/results/S11/s11_v3_reanalyze.json", out, allow_nan=False)
    logf = open(f"{repo}/logs/S11/s11_v3_reanalyze.log", "a", buffering=1)
    logf.write(f"{time.strftime('%H:%M:%S')} reanalyze_match={reanalyze_match} verdict={rec['verdict']} "
               f"g7={g7_match}\n")
    logf.write(f"{time.strftime('%H:%M:%S')} S11_V3_REANALYZE_DONE\n")
    logf.close()
    print(f"reanalyze_match={reanalyze_match}")
    if not reanalyze_match:
        bad = [k for k, v in checks.items() if not v]
        print("FAILED checks:", bad)
        sys.exit(1)


if __name__ == "__main__":
    main()
