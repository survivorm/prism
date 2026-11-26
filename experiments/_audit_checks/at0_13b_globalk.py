#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AT0_13b — EXPLORATORY: глобальная связность пути, не только lag-1 (disk-only).

Граница AT0_13 r1/r2: «lag-1 — локальная мера (соседние шаги), не глобальная связность
траектории». Здесь эта граница закрывается дёшево, без новых форвардов: два стора уже на
диске (собственный путь — AT0_12 r3, человеческий — AT0_13 r2).

ВАЖНО: это НЕ пре-регистрированный тест. Ни один вердикт здесь не публикуется как решение;
числа — exploratory, множественность (6 слоёв × 8 мер = 48) контролируется только
Bonferroni-порогом для пометки «заслуживает пре-регистрации». Вердикты r1/r2 не меняются.

Меры (все — на одних позициях 128..254, одни слои, один код для обоих путей):
  * lag_k, k = 2..8: mean_t cos(Δ_{t+k}, Δ_t) — «память» направления дальше одного шага;
  * straightness(w), w ∈ {8, 16, 32}: ‖h_{t+w} − h_t‖ / Σ_{i<t+w} ‖Δh_i‖ — насколько путь
    прямой на окне (1.0 = прямая, →1/w для броуновского);
  * D = own − hum по каждому доку; точный знаковый тест MITM (n = 32).

Маркер: AT0_13B_DONE. Артефакт: results/_audit_checks/at0_13b_globalk.json.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "experiments/_audit_checks"))
from artifact_io import dump_json_atomic  # noqa: E402
from at0_13_own_path_r2 import sign_test_exact_mitm, sha256_file  # noqa: E402

STORE_G = "results/_audit_checks/store/at0_12_gen_r3/gen_hs.npz"
A12_R3 = "results/_audit_checks/at0_12_generation_r3.json"
A13_R2 = "results/_audit_checks/at0_13_own_path_r2.json"
OUT = "results/_audit_checks/at0_13b_globalk.json"
PREREG_NOTE = "docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md §3 (граница lag-1); exploratory"
LAGS = [2, 3, 4, 5, 6, 8]
WINDOWS = [8, 16, 32]
ALPHA_BONF = 0.05 / 48.0
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def lagk(H, k):
    """mean_t cos(Δ_{t+k}, Δ_t) — та же нормировка, что в lag1 (k = 1)."""
    H = np.asarray(H, dtype=np.float64)
    d = np.diff(H, axis=0)                      # [T-1, D]
    a, b = d[k:], d[:-k]                        # пары (Δ_{t+k}, Δ_t)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    m = (na > 1e-9) & (nb > 1e-9)
    if int(m.sum()) < 4:
        return None, int(m.sum())
    cos = np.sum(a[m] * b[m], axis=1) / (na[m] * nb[m])
    return float(np.mean(cos)), int(m.sum())


def straightness(H, w):
    """mean_t ‖h_{t+w} − h_t‖ / Σ_{i=0..w-1}‖h_{t+i+1} − h_{t+i}‖ (1.0 = прямая)."""
    H = np.asarray(H, dtype=np.float64)
    T = H.shape[0]
    if T <= w + 2:
        return None, 0
    d = np.diff(H, axis=0)                       # [T-1, D]
    seg = np.linalg.norm(d, axis=1)              # [T-1] длины шагов
    ends = np.linalg.norm(H[w:] - H[:-w], axis=1)   # [T-w] хорды
    sums = np.convolve(seg, np.ones(w), mode="valid")[:len(ends)]  # Σ по окну w
    m = (sums > 1e-9) & np.isfinite(ends)
    if int(m.sum()) < 4:
        return None, int(m.sum())
    return float(np.mean(ends[m] / sums[m])), int(m.sum())


def main():
    a12 = json.load(open(A12_R3, encoding="utf-8"))
    a13 = json.load(open(A13_R2, encoding="utf-8"))
    zg = np.load(STORE_G)
    hs_g = zg["hs_g"]
    tags = [str(x) for x in zg["docs"]]
    layers = [int(x) for x in zg["layers"]]
    hum_path = (a13.get("human_store") or {}).get("path")
    if not hum_path or not os.path.exists(hum_path):
        raise SystemExit(f"нет стора человеческого пути: {hum_path}")
    zh = np.load(hum_path)
    hs_h = zh["hs_h"]
    assert [str(x) for x in zh["docs"]] == tags, "доки сторов не совпадают"
    nd = len(tags)
    log(f"сторы: own={list(hs_g.shape)} hum={list(hs_h.shape)} docs={nd}")

    gates = {}
    gates["c1_store_g"] = (sha256_file(STORE_G) == (a12.get("store") or {}).get("sha256"))
    gates["c2_store_h"] = (sha256_file(hum_path) == (a13.get("human_store") or {}).get("sha256"))
    gates["c3_shapes"] = bool(hs_g.shape == hs_h.shape and hs_g.shape[0] == nd)
    gates["c4_finite"] = bool(np.isfinite(hs_g).all() and np.isfinite(hs_h).all())
    log(f"гейты: {gates}")

    measures = {}
    for L in layers:
        li = layers.index(L)
        cell = {}
        for name, fn in ([("lag1", lambda H: lagk(H, 1))]
                         + [(f"lag{k}", (lambda k: lambda H: lagk(H, k))(k)) for k in LAGS]
                         + [(f"straight{w}", (lambda w: lambda H: straightness(H, w))(w))
                            for w in WINDOWS]):
            D, n_inc = [], []
            for d in range(nd):
                vo, no = fn(hs_g[d, :, li, :])
                vh, nh = fn(hs_h[d, :, li, :])
                if vo is None or vh is None:
                    continue
                D.append(vo - vh)
                n_inc.append(min(no, nh))
            if len(D) < 6:
                cell[name] = {"n_docs": len(D), "note": "мало доков"}
                continue
            t = sign_test_exact_mitm(D)
            margin = max(t["null_mean_p99_abs"], 0.05)
            cell[name] = {"n_docs": len(D), "D_mean": t["obs"], "p_exact": t["exact_two_sided_p"],
                          "margin": margin, "z": (t["obs"] / t["sd_theory_signflip"]
                                                  if t["sd_theory_signflip"] > 0 else None),
                          "beyond_margin": bool(abs(t["obs"]) >= margin),
                          "bonferroni_48": bool(t["exact_two_sided_p"] < ALPHA_BONF),
                          "per_doc_D": [round(x, 5) for x in D],
                          "n_D_pos": int(sum(1 for x in D if x > 0))}
            log(f"L{L} {name}: D={t['obs']:+.4f} p={t['exact_two_sided_p']:.4g} "
                f"margin={margin:.4f} n_pos={cell[name]['n_D_pos']}/{len(D)}")
        measures[str(L)] = cell

    # сводка: что выходит за margin и за Bonferroni
    flagged = [(L, m, v) for L, c in measures.items() for m, v in c.items()
               if v.get("beyond_margin")]
    bonf = [(L, m, v) for L, m, v in flagged if v.get("bonferroni_48")]
    payload = {
        "experiment": "at0_13b_globalk", "machine": "at0_13b", "machine_subrevision": "r1",
        "marker": "AT0_13B_DONE", "status": "ok" if all(gates.values()) else "abort",
        "exploratory": True,
        "note": ("EXPLORATORY: не пре-регистрировано; вердиктов нет. 6 слоёв × 8 мер = 48 "
                 "тестов ⇒ Bonferroni-порог 0.05/48 = 1.04e-3 только для пометки "
                 "«заслуживает пре-регистрации»."),
        "prereg_note": PREREG_NOTE,
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "gates": gates,
        "sources": {"own_store": STORE_G, "own_sha256": sha256_file(STORE_G),
                    "hum_store": hum_path, "hum_sha256": sha256_file(hum_path),
                    "a12_r3": A12_R3, "a13_r2": A13_R2},
        "measures": measures, "lags": LAGS, "windows": WINDOWS,
        "alpha_bonferroni_48": ALPHA_BONF,
        "summary": {"n_flagged_beyond_margin": len(flagged),
                    "flagged": [f"L{L}/{m}" for L, m, _ in flagged],
                    "n_flagged_bonferroni": len(bonf),
                    "bonferroni": [f"L{L}/{m} p={v['p_exact']:.3g}" for L, m, v in bonf]},
        "boundaries": [
            "exploratory: множественность не контролируется внутри 48 тестов, кроме пометки",
            "меры — функции тех же 32 доков: доки зависимы (домен), p-значения описательные",
            "straightness(w) сравнивает пути разной длины/кривизны по построению",
            "abort только при расхождении сторов (гейты C1/C2)",
        ],
        "duration_s": round(time.time() - T0, 1),
    }
    dump_json_atomic(payload, OUT, indent=1)
    log(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)")
    log(f"flagged beyond margin: {payload['summary']['flagged']}")
    log(f"bonferroni: {payload['summary']['bonferroni']}")
    log("AT0_13B_DONE")
    return 0 if all(gates.values()) else 2


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        rc = 3
    log(f"RUN_RC={rc}")
    raise SystemExit(rc)
