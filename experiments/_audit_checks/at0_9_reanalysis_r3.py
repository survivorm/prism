#!/usr/bin/env python3
"""AT0_9 r3 — disk-only реанализ вердиктов блока A/B после находки «P128 инвариантен по слою».

Причина ревизии (найдено при само-аудите артефакта r2): `P128` (и `P128_RAW`) в кэшах E-27b
побайтово ОДИНАКОВЫ на всех слоях (проверено сравнением L6/L18/L23) — это фиксированный
набор top-128 токенов сэмпла и эталонные вероятности, а НЕ послойная величина. Поэтому
скаляры `s_ent`, `s_pmax` в блоке A давали ρ = 1.000 по построению и раздували медиану
(в паре 22→23 медиана 0.655 вместо честных 0.268). В r3 они исключены из вердикта.

Тяжёлая часть (скаляры по слоям, VAR-1) НЕ перепускается: файл `at0_9_lag_attractor.json`
(машина r2) остаётся источником чисел; r3 читает его и пишет свой вердикт.

Запуск: ./run_one.sh at0_9_r3 ".venv/bin/python -u experiments/_audit_checks/at0_9_reanalysis_r3.py"
"""
import os
import sys
import json
import hashlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

SRC = os.path.join(ROOT, "results/_audit_checks/at0_9_lag_attractor.json")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_9_lag_attractor_r3.json")
JC = {"6": "/data/stage/jc_a/exp27b_jcache_L6.pt", "18": "/data/stage/jc_a/exp27b_jcache_L18.pt",
      "23": "/data/stage/jc_b/exp27b_jcache_L23.pt"}
LAYER_DEP = ["s_pr", "s_top1", "s_hn"]        # s_ent/s_pmax — инвариантны по слою (см. шапку)


def p128_evidence():
    """Побайтовая проверка инвариантности P128 по слоям (3 слоя × 5 ключей)."""
    da = {L: torch.load(p, map_location="cpu", mmap=True, weights_only=False) for L, p in JC.items()}
    keys = sorted(da["6"]["P128"])[:5]
    same_norm = all(np.array_equal(np.asarray(da["6"]["P128"][k], np.float32),
                                   np.asarray(da[L]["P128"][k], np.float32))
                    for k in keys for L in ("18", "23"))
    have = {L: ("P128_RAW" in da[L]) for L in JC}
    raw_ok = [L for L in JC if have[L]]
    same_raw = None
    if len(raw_ok) >= 2 and "6" in raw_ok:
        same_raw = all(np.array_equal(np.asarray(da["6"]["P128_RAW"][k], np.float64),
                                      np.asarray(da[L]["P128_RAW"][k], np.float64))
                       for k in keys for L in raw_ok if L != "6")
    h_diff = all(not np.array_equal(np.asarray(da["6"]["H"][k], np.float32),
                                    np.asarray(da[L]["H"][k], np.float32))
                 for k in keys for L in ("18", "23"))
    return {"layers_checked": list(JC), "keys_checked": [list(k) for k in keys],
            "P128_identical": bool(same_norm), "P128_RAW_present": have,
            "P128_RAW_identical_where_present": same_raw,
            "H_differs_across_layers": bool(h_diff)}


def verdict_A(A):
    out = {}
    for pair, row in A.items():
        rhos = [row[n]["rho"] for n in LAYER_DEP[:2] if row[n]["rho"] is not None]
        n_above = sum(1 for n in LAYER_DEP[:2]
                      if row[n]["rho"] is not None and row[n]["null_p99"] is not None
                      and abs(row[n]["rho"]) > row[n]["null_p99"])
        med = float(np.median(rhos)) if rhos else None
        if med is None:
            v = "UNDEF"
        elif med >= 0.5 and n_above >= 2:
            v = "PERSIST"
        elif med < 0.2:
            v = "LAYER_LOCAL"
        else:
            v = "WEAK"
        out[pair] = {"lag": row["lag"], "cross_file": row["cross_file"], "median_rho": med,
                     "n_scalars_above_null": n_above, "of": 2, "verdict": v,
                     "per_scalar": {n: {"rho": row[n]["rho"], "null_p99": row[n]["null_p99"],
                                        "used": n in LAYER_DEP[:2]} for n in row
                                    if isinstance(row[n], dict) and "rho" in row[n]}}
    return out


def verdict_B(B):
    out = {}
    for L, res in B.items():
        row = {}
        for kk in ("1", "2", "4", "8"):
            above = sum(1 for n in LAYER_DEP
                        if res[n][kk]["acf"] is not None and res[n][kk]["null_p99"] is not None
                        and res[n][kk]["acf"] > res[n][kk]["null_p99"])
            row[kk] = {"n_scalars_above_null": above, "of": len(LAYER_DEP),
                       "verdict": "FRAME_PERSIST" if above >= 2 else "NO_PERSIST"}
        out[L] = row
    return out


def main():
    d = json.load(open(SRC))
    ev = p128_evidence()
    print("# P128 инвариантен по слоям:", ev["P128_identical"], "| P128_RAW:",
          ev["P128_RAW_identical_where_present"], "| есть в:", ev["P128_RAW_present"],
          "| H различается:", ev["H_differs_across_layers"], flush=True)
    assert ev["P128_identical"] and ev["H_differs_across_layers"], ev
    assert ev["P128_RAW_identical_where_present"] in (True, None), ev

    vA = verdict_A(d["A_layer_lag"])
    vB = verdict_B(d["B_frame_lag"])
    print("=== A r3 (s_ent/s_pmax исключены как инвариантные по слою) ===", flush=True)
    for pair, r in vA.items():
        print(f"{pair} (lag {r['lag']}, cross_file={r['cross_file']}): median_rho="
              f"{r['median_rho']:.3f} above={r['n_scalars_above_null']}/2 -> {r['verdict']}", flush=True)
    print("=== B r3 (3 скаляра) ===", flush=True)
    for L, row in vB.items():
        print(f"L{L}: " + " ".join(f"k={k}:{v['n_scalars_above_null']}/3 {v['verdict']}" for k, v in row.items()),
              flush=True)

    payload = {"experiment": "AT0_9", "machine": "AT0_9-lag-attractor", "machine_subrevision": "r3",
               "source_artifact": {"path": SRC, "sha256": hashlib.sha256(open(SRC, "rb").read()).hexdigest(),
                                   "machine": d.get("machine"), "machine_subrevision": d.get("machine_subrevision")},
               "reason": "P128/P128_RAW инвариантны по слою (фиксированный top-128 набор сэмпла), "
                         "поэтому s_ent/s_pmax давали rho=1.000 по построению и раздували медиану блока A",
               "p128_layer_invariance": ev, "layer_dependent_scalars": LAYER_DEP,
               "A_verdict_r3": vA, "B_verdict_r3": vB,
               "C_verdict_inherited": d["C_verdict"], "C_attractor_inherited": d["C_attractor"],
               "caveats": d.get("caveats", []) + [
                   "r2-версия вердиктов A/B оставлена в at0_9_lag_attractor.json — обе публикуются",
                   "s_ent/s_pmax исключены из вердиктов r3 (инвариантны по слоям: "
                   "ρ=1.000 по построению, 4096/4096); по оси позиций сохраняют смысл "
                   "(их считают только r2-вердикты блока B, в r3 — 3 скаляра)"]}
    dump_json_atomic(payload, OUT)
    print(f"# r3: {OUT}", flush=True)
    print("AT0_9_R3_DONE", flush=True)


if __name__ == "__main__":
    main()
