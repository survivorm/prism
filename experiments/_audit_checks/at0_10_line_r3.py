#!/usr/bin/env python3
"""AT0_10 line-машина r3 — disk-only реанализ: локальный пик (T_loc) вместо max-по-окну.

Пре-рег: docs/dynamic/TZ_AT0_10_phase.md, журнал r3 (a priori, до реанализа).
Кривые ρ(k) — из r1-артефакта (at0_10_line.json); нули — те же B=200 перестановок,
такая же статистика. Вердикт r2 (line-машина r1) сохраняется, обе ревизии публикуются.

Запуск:
  setsid nohup ./run_one.sh at0_10_line_r3 ".venv/bin/python -u experiments/_audit_checks/at0_10_line_r3.py" < /dev/null &
"""
import os
import sys
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # для import at0_10_line
from tools.artifact_io import dump_json_atomic  # noqa: E402
from at0_10_line import load_docs, pooled_acf, B_NULL, WIN  # noqa: E402

R1 = os.path.join(ROOT, "results/_audit_checks/at0_10_line.json")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_10_line_r3.json")
STRENGTH_MIN = 0.01      # a priori: амплитуда самой VAR-13-линии (0.7^13 ≈ 0.01)


def t_loc(rho):
    """T_loc = max_{k∈[8,20]} [ρ(k) − max(ρ(k−2), ρ(k+2))]; ρ — массив по k=1..64."""
    best, p_best = -np.inf, None
    for k in range(WIN[0], WIN[1] + 1):
        i = k - 1                     # rho[i] = ρ(k), i = k-1
        ex = float(rho[i] - max(rho[i - 2], rho[i + 2]))
        if ex > best:                 # первый индекс при равенстве (строго >)
            best, p_best = ex, k
    return float(best), p_best


def main():
    d = json.load(open(R1))
    layers = sorted(d["per_layer"])
    print(f"# AT0_10 line r3: T_loc на кривых из {os.path.basename(R1)}, B={B_NULL}", flush=True)
    out = {}
    for L in layers:
        r1 = d["per_layer"][L]
        rho = np.array(r1["rho_curve"], dtype=np.float64)
        assert len(rho) == 64, (L, len(rho))
        T_obs, p_obs = t_loc(rho)
        # нули: перестановки позиций, только k∈[6,22] (для T_loc нужно ρ(k±2))
        docs, _ = load_docs(int(L))
        rng = np.random.default_rng(100 + int(L))
        T_null = []
        for _ in range(B_NULL):
            perm = [rng.permutation(X.shape[0]) for _, _, X in docs]
            rho_n = pooled_acf([(a, b, X[p]) for (a, b, X), p in zip(docs, perm)], 22, k_lo=6)
            # rho_n[i] = ρ(i) (i=6..22); t_loc ожидает arr[i] = ρ(i+1) → arr = rho_n[1:]
            T_null.append(t_loc(rho_n[1:])[0])
        T_null = np.asarray(T_null, dtype=np.float64)
        p99 = float(np.percentile(T_null, 99))
        v = "PERIOD_LINE" if (T_obs > p99 and T_obs >= STRENGTH_MIN) else "NO_LINE"
        out[str(L)] = {"T_loc_obs": T_obs, "p_obs": p_obs,
                       "null_Tloc_p50": float(np.median(T_null)), "null_Tloc_p99": p99,
                       "rho1": r1["rho1"], "verdict": v,
                       "curve_source": "results/_audit_checks/at0_10_line.json (r1)"}
    # контроли — первыми
    print("=== КОНТРОЛИ (нулевые T_loc) ===", flush=True)
    for L, r in out.items():
        print(f"L{L}: p50={r['null_Tloc_p50']:.4f} p99={r['null_Tloc_p99']:.4f}", flush=True)
    print("=== РЕЗУЛЬТАТ ===", flush=True)
    for L, r in out.items():
        print(f"L{L}: T_loc={r['T_loc_obs']:.4f} @k={r['p_obs']} rho1={r['rho1']:.3f} -> {r['verdict']}", flush=True)

    payload = {"experiment": "AT0_10", "machine": "AT0_10-line", "machine_subrevision": "r3",
               "prereg": "docs/dynamic/TZ_AT0_10_phase.md", "prereg_journal": "r3",
               "strength_min": STRENGTH_MIN, "b_null": B_NULL, "window": list(WIN),
               "rule": "PERIOD_LINE: T_loc_obs > null p99 И T_loc_obs >= 0.01; иначе NO_LINE",
               "inherited_r2_verdicts": {L: d["per_layer"][L]["verdict"] for L in layers},
               "per_layer": out,
               "caveats": [
                   "r2-вердикт (line-машина r1, PERIOD_LINE на L18) сохранён как был — машина r1 не валидирована "
                   "(T=max по окну у спада сидит на краю окна, line_ratio=inf при базе <= 0)",
                   "T_loc <= 0 у монотонного спада — NO_LINE по построению",
                   "порог 0.01 = амплитуда демпфированной VAR-13-линии (0.7^13); ниже — не «линия»"],
               "marker": "AT0_10_LINE_R3_DONE"}
    dump_json_atomic(payload, OUT)
    print(f"# артефакт: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_10_LINE_R3_DONE", flush=True)


if __name__ == "__main__":
    main()
