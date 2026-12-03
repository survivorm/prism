#!/usr/bin/env python3
"""AT0_10 r2 — line-тест пул-ACF: есть ли линия в ~13 шагов во вторых моментах поля.

Пре-рег: docs/dynamic/TZ_AT0_10_phase.md, журнал r2 (правило PERIOD_LINE/NO_LINE —
a priori, до прогона). Disk-only: ноль форвардов, кэши E-27b jc_a L6/L12/L18.

Решает вопрос, открытый r1: 13-шаговый период AT0_9 (пул-фит 32-D VAR) — линия во
вторых моментах или артефакт фитa. r1 (per-doc 8-D VAR) не подтвердил per-doc когерентность
(контроль L18 сработал) и не опроверг пул-линию (E-40.3: FFT-пик на пороге).

Запуск (только так):
  setsid nohup ./run_one.sh at0_10_line ".venv/bin/python -u experiments/_audit_checks/at0_10_line.py" < /dev/null &

Само-аудит (AGENTS.md):
1. одна статистика на обеих сторонах: pooled_acf() для real и для перемешанных рядов —
   одна и та же функция; T считается по одному определению (max по окну [8,20]);
2. guard'ы: doc < 2 позиций — skip; den == 0 — abort (не деление на 0);
3. каскад: все метрики float; None не используется в ветках вердикта;
4. артефакт — dump_json_atomic(payload, OUT);
5. контроли (нулевые p99) печатаются ПЕРВЫМИ;
6. сиды: default_rng(100 + L) на слой.
"""
import os
import sys
import time
import hashlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

OUT = os.path.join(ROOT, "results/_audit_checks/at0_10_line.json")
JC = {6: "/data/stage/jc_a/exp27b_jcache_L6.pt",
      12: "/data/stage/jc_a/exp27b_jcache_L12.pt",
      18: "/data/stage/jc_a/exp27b_jcache_L18.pt"}
SEED = 100
KMAX = 64                 # диапазон ACF
WIN = (8, 20)             # a priori окно периода (AT0_9: 13.4 / 13.9)
KMIN_CURVE = 2            # нижняя граница кривой для median-базы line_ratio
B_NULL = 200
MIN_POS = 16


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_docs(L):
    """[(dom, docidx, Xc [P,1024])] — per-doc центрированные H."""
    t0 = time.time()
    d = torch.load(JC[L], map_location="cpu", mmap=True, weights_only=False)
    assert int(d["D"]) == 1024, (L, d.get("D"))
    assert L in [int(x) for x in d["layers"]], (L, d.get("layers"))
    keys = sorted(d["H"].keys())
    by_doc = {}
    for k in keys:
        by_doc.setdefault((k[0], k[1]), []).append(k)
    out, n_skip = [], 0
    for (dom, docidx), kk in by_doc.items():
        kk = sorted(kk, key=lambda t: t[2])
        if len(kk) < MIN_POS:
            n_skip += 1
            continue
        H = torch.stack([d["H"][k] for k in kk]).numpy().astype(np.float32)
        out.append((dom, docidx, H - H.mean(axis=0, keepdims=True)))
    meta = {"file": JC[L], "sha256": sha256(JC[L]), "bytes": os.path.getsize(JC[L]),
            "n_keys": len(keys), "n_docs": len(by_doc), "n_docs_used": len(out),
            "n_docs_skipped_short": n_skip, "params_raw": bool(d.get("params_raw")),
            "secs": round(time.time() - t0, 1)}
    return out, meta


def pooled_acf(docs, kmax, k_lo=1):
    """ρ(k) = Σ_d Σ_t x_d[t]·x_d[t+k] / Σ_d Σ_t x_d[t]², k = k_lo..kmax.
    Одна функция для real и для null — статистика на обеих сторонах одна."""
    num = np.zeros(kmax + 1, dtype=np.float64)
    den = 0.0
    for _, _, X in docs:
        den += float((X * X).sum())
        for k in range(k_lo, kmax + 1):
            num[k] += float((X[:-k] * X[k:]).sum())
    assert den > 0.0, "нулевая дисперсия поля"
    return num / den


def window_T(rho):
    seg = rho[WIN[0]:WIN[1] + 1]
    p = int(np.argmax(seg)) + WIN[0]      # первый индекс при равенстве
    return float(seg.max()), p


def main():
    layers = [int(x) for x in os.environ.get("AT10L_LAYERS", "").split(",") if x] or sorted(JC)
    print(f"# AT0_10 r2 line-test layers={layers} seed={SEED} B={B_NULL}", flush=True)
    out, metas = {}, {}
    for L in layers:
        t0 = time.time()
        docs, meta = load_docs(L)
        rho = pooled_acf(docs, KMAX)
        T_obs, p_obs = window_T(rho)
        med_base = float(np.median(rho[KMIN_CURVE:KMAX + 1]))
        line_ratio = float(T_obs / med_base) if med_base > 0 else float("inf")
        # нуль: перемешивание позиций внутри дока — та же pooled_acf, только T по окну
        rng = np.random.default_rng(SEED + L)
        T_null = []
        for _ in range(B_NULL):
            perm = [rng.permutation(X.shape[0]) for _, _, X in docs]
            # T по определению — max по окну [8,20]; другие k для null не нужны (статистика та же)
            rho_n = pooled_acf([(d, i, X[p]) for (d, i, X), p in zip(docs, perm)], KMAX, k_lo=WIN[0])
            T_null.append(window_T(rho_n)[0])
        T_null = np.asarray(T_null, dtype=np.float64)
        p99 = float(np.percentile(T_null, 99))
        v = "PERIOD_LINE" if (T_obs > p99 and line_ratio >= 2.0) else "NO_LINE"
        out[str(L)] = {"rho_curve": [float(x) for x in rho[1:]],
                       "rho1": float(rho[1]), "T_obs": T_obs, "p_obs": p_obs,
                       "line_ratio": line_ratio if np.isfinite(line_ratio) else None,
                       "null_T_p50": float(np.median(T_null)), "null_T_p99": p99,
                       "verdict": v, "secs": round(time.time() - t0, 1)}
        metas[str(L)] = meta
        print(f"# L{L}: {meta['n_docs_used']} docs, {meta['secs']}s (load)", flush=True)
    if not out:
        print("AT0_10_LINE_FAILED: нет данных", flush=True)
        sys.exit(1)

    # контроли — первыми
    print("=== КОНТРОЛИ (нулевые T) ===", flush=True)
    for L, r in out.items():
        print(f"L{L}: null_T p50={r['null_T_p50']:.4f} p99={r['null_T_p99']:.4f}", flush=True)
    print("=== РЕЗУЛЬТАТ ===", flush=True)
    for L, r in out.items():
        print(f"L{L}: T_obs={r['T_obs']:.4f} @k={r['p_obs']} "
              f"line_ratio={'inf' if r['line_ratio'] is None else f"{r['line_ratio']:.3f}"} "
              f"rho1={r['rho1']:.3f} -> {r['verdict']}", flush=True)

    payload = {"experiment": "AT0_10", "machine": "AT0_10-line", "machine_subrevision": "r1",
               "prereg": "docs/dynamic/TZ_AT0_10_phase.md", "prereg_journal": "r2",
               "seed": SEED, "kmax": KMAX, "window": list(WIN), "kmin_curve": KMIN_CURVE,
               "b_null": B_NULL, "model": "Qwen/Qwen3.5-0.8B",
               "rule": "PERIOD_LINE: T_obs > null p99 И line_ratio >= 2; иначе NO_LINE",
               "caches": metas, "per_layer": out,
               "caveats": [
                   "пул-ACF — вторые моменты поля (позиционная ось), не скаляры спектра и не векторные cos (C_F)",
                   "линия = локальный пик над базой; гладкий mean-reverting спад (линии нет) даёт line_ratio < 2",
                   "E-40.3: FFT-пик C_F(Δ) на пороге (p=0.41-0.98) — r2 не отменяет, а уточняет (конкретное окно 8-20 + line_ratio)",
                   "все слои — из jc_a (один файл, кросс-файловости нет)"],
               "marker": "AT0_10_LINE_DONE"}
    dump_json_atomic(payload, OUT)
    print(f"# артефакт: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_10_LINE_DONE", flush=True)


if __name__ == "__main__":
    main()
