#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S11 r2c — merge CPU + T4 пилотов в results/local_probe/s11_pilot_r2c.json (TZ §4.2/§5.4).

Р2c.3 (30.11): воспроизводит дословно merge из сессии 30.11 (артефакт d2b588a859...,
механизм dim 2), теперь — для dim-3 пилотов. Фиксированные правила:
  sd_max[arm] = max(sd по платформам) на (модель, носитель) + primary-контраст P34-P25;
  n_model = мин n ∈ [8, 40] с mde_perm(n, P=8, sd_max.perm_w4) <= 0.03 И
            mde_t(n, sd_max.P34_minus_P25) <= 0.03 (иначе 40);
  mde_perm(n, P, sd) = 2.4866*sd*sqrt(1+1/P)/sqrt(n);
  mde_t(n, sd) = (t.ppf(0.95, n-1) + 0.8416)*sd/sqrt(n)
(те же формулы, что в tools/phi_s11_analysis.py — MDE из данных ПРОГОНА; пилотные
значения — только прогноз, не часть вердикта).
Вызов: .venv/bin/python experiments/_audit_checks/s11_pilot_merge.py
Маркер: S11_PILOT_MERGE_OK
"""
import hashlib
import json
import math
import os
import sys

import scipy.stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
CPU = "results/local_probe/s11_pilot_r2c_cpu.json"
T4 = "results/local_probe/s11_pilot_r2c_t4.json"
OUT = "results/local_probe/s11_pilot_r2c.json"


def mde_perm(n, P, sd):
    return 2.4866 * sd * math.sqrt(1 + 1 / P) / math.sqrt(n)


def mde_t(n, sd):
    return (st.t.ppf(0.95, n - 1) + 0.8416) * sd / math.sqrt(n)


def _san(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_san(v) for v in o]
    return o


def main():
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.dirname(HERE))
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from tools.artifact_io import dump_json_atomic

    cpu = json.load(open(CPU))
    t4 = json.load(open(T4))
    assert cpu["done_marker"] == "S11_PILOT_R2C_CPU_DONE", f"cpu marker: {cpu.get('done_marker')}"
    assert t4["done_marker"] == "S11_PILOT_R2C_CUDA_DONE", f"t4 marker: {t4.get('done_marker')}"
    assert cpu["platform"] == "cpu:fp32" and t4["platform"] == "cuda:bf16"
    assert cpu["P"] == t4["P"] == 8 and cpu["seed_base"] == t4["seed_base"] == 17

    merged = {
        "platforms": ["cpu:fp32", "cuda:bf16"],
        "P": cpu["P"], "seed_base": cpu["seed_base"], "kmax": cpu["kmax"], "maxlen": cpu["maxlen"],
        "rowmin_arm": cpu["rowmin_arm"],
        "source_artifacts": {
            "cpu:fp32": {"path": CPU,
                         "sha256": hashlib.sha256(open(CPU, "rb").read()).hexdigest(),
                         "stage_sha256_16": cpu["stage_sha256_16"], "duration_s": cpu["duration_s"]},
            "cuda:bf16": {"path": T4,
                          "sha256": hashlib.sha256(open(T4, "rb").read()).hexdigest(),
                          "stage_sha256_16": t4["stage_sha256_16"], "duration_s": t4["duration_s"]},
        },
        "per_model": {},
    }
    for m in ("gpt2", "opt", "smol"):
        cm, tm = cpu["per_model"][m], t4["per_model"][m]
        rec = {"platform": {"cpu:fp32": cm, "cuda:bf16": tm}}
        sd_max = {}
        for arm in ("perm_w4", "perm_w4k"):
            sd_max[arm] = max(cm["axis_a"][arm]["sd_perm"], tm["axis_a"][arm]["sd_perm"])
        sd_max["P34_minus_P25"] = max(cm["axis_b"]["P34_minus_P25"]["sd"],
                                      tm["axis_b"]["P34_minus_P25"]["sd"])
        rec["sd_max"] = sd_max
        cand = [n for n in range(8, 41)
                if mde_perm(n, 8, sd_max["perm_w4"]) <= 0.03 and mde_t(n, sd_max["P34_minus_P25"]) <= 0.03]
        rec["n_model"] = min(cand) if cand else 40
        rec["mde_80_perm_40"] = mde_perm(40, 8, sd_max["perm_w4"])
        rec["mde_80_t_40"] = mde_t(40, sd_max["P34_minus_P25"])
        merged["per_model"][m] = rec
    merged["n_model"] = {m: merged["per_model"][m]["n_model"] for m in merged["per_model"]}
    merged["done_marker"] = "S11_PILOT_R2C_MERGED_DONE"
    dump_json_atomic(_san(merged), OUT)
    print("merged: n_model =", merged["n_model"])
    for m in merged["per_model"]:
        r = merged["per_model"][m]
        print(f"{m:5s} sd_max: perm_w4={r['sd_max']['perm_w4']:.4f} "
              f"perm_w4k={r['sd_max']['perm_w4k']:.4f} P34P25={r['sd_max']['P34_minus_P25']:.4f}  "
              f"mde_perm(40)={r['mde_80_perm_40']:.4f} mde_t(40)={r['mde_80_t_40']:.4f} "
              f"-> n_model={r['n_model']}")
    print("S11_PILOT_MERGE_OK")


if __name__ == "__main__":
    main()
