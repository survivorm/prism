#!/usr/bin/env python3
"""AT0_11c store — per-doc per-head ряды внимания (forward, закрытие §11.3 аудита).

Пре-рег: docs/dynamic/TZ_AT0_11c_STORE.md (ревью: PROMPT_AT0_11c_STORE_REVIEW_TZ.md).
Причина: r2-артефакт и аудиторский реанализ сохранили только пуловые агрегаты —
per-doc ряды внимания НЕ сохранены, любой повтор = forward (433–454 с). Правило 10
AGENTS.md: стор — единственный источник данных. Стор per-head матриц 6 FA-блоков по
32 докам делает будущий ре-анализ наблюдаемых AT0_11c disk-only (без forward).

Сторит:  results/_audit_checks/store/at0_11c_store/attentions.npz
  - attentions: f32 [6, 32, 8, 128, 128] = [n_layers, nd, n_heads, S, S]
  - docs: 32 ключей (domain, slot) в порядке индексации
  - layers: [3,7,11,15,19,23]; heads: 8; S: 128
Манифест: results/_audit_checks/at0_11c_store_manifest.json (marker AT0_11C_STORE_DONE).

Гейты:
  C0: энтропия-код (векторизованная H_fix) == построчная опубликованная (max|diff| <= 1e-12,
      первые 2 дока) — та же проверка, что реанализ.
  C1: len(out.attentions) == 6.
  C2: структура стора: shape [6,32,8,128,128], конечность, |rowsum-1| <= 1e-5,
      причинность |a[p, j>p]| <= 1e-7 (np.triu k=1).
  C3: провенанс r2: из сохранённых per-head матриц (f32->f64 для энтропии, тот же путь
      что реанализ) пере-вывести per-doc A_Cstart и C_Hfix (6 слоёв) + per-doc B_rho
      (F23), сравнить с at0_11c_attention.json (2c51427418995ffa) max|diff| <= 1e-4.

Запуск (только так):
  setsid nohup ./run_one.sh at0_11c_store \
      ".venv/bin/python -u experiments/_audit_checks/at0_11c_store_forward.py" < /dev/null &

Само-аудит (AGENTS.md, до запуска):
  1. forward идентичен реанализу (eager, f32, тот же pool, FA_IDX, order docs) — C3
     доказывает fidelity (пере-вывод r2 <= 1e-4);
  2. сторит RAW per-head (не head-mean): H_full/H_fix считаются per-head, энтропия
     head-mean != среднее энтропий — нужен per-head (TZ §1);
  3. C2 rowsum/causality — векторизовано через np.triu(k=1) и sum(axis=-1);
  4. json.dump — только python-скаляры (store_bytes int, sha str, no numpy/NaN);
  5. вердиктов нет (это стор, B=null); ABORT при нарушении гейтов (status 2).
"""
import atexit
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from prism.core.nulls_and_stats import spearman  # noqa: E402
from tools.artifact_io import dump_json_atomic  # noqa: E402

S = 128
FA_ALL = (3, 7, 11, 15, 19, 23)
N_HEADS = 8
MAXDOCS = int(os.environ.get("AT11C_STORE_MAXDOCS", "32"))
OUT_SUFFIX = os.environ.get("AT11C_STORE_OUT_SUFFIX", "")
STORE_DIR = os.path.join(ROOT, "results/_audit_checks/store/at0_11c_store")
STORE = os.path.join(STORE_DIR, "attentions%s.npz" % OUT_SUFFIX)
MANIFEST = os.path.join(ROOT, "results/_audit_checks/at0_11c_store_manifest%s.json" % OUT_SUFFIX)
TZ = os.path.join(ROOT, "docs/dynamic/TZ_AT0_11c_STORE.md")
PREV = os.path.join(ROOT, "results/_audit_checks/at0_11c_attention.json")
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
END_W, START_A, START_C = (120, 128), (1, 8), (8, 16)
PREV_SHA = "2c51427418995ffa"   # prefix 16
SMOKE = os.environ.get("AT11C_STORE_SMOKE", "0") == "1"

SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
T0 = time.time()
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%S")
STATUS = {"status": "crash"}


# ── trackio (AGENTS: обязателен для локальных CPU-прогонов; TRACKIO_DIR — из env) ─
RUN = None
try:
    import trackio
    RUN = trackio.init(project="prism", name="at0_11c_store_r1", group="REVISION",
                       config={"started_at": STARTED_AT, "device": "cpu",
                               "model": "Qwen/Qwen3.5-0.8B", "log": "/tmp/at0_11c_store.log",
                               "revision": "store", "script_sha": SELF_SHA})
except Exception as e:  # noqa: BLE001 — trackio не должен убивать прогон
    print(f"trackio init FAILED: {type(e).__name__}: {e} — продолжаю без trackio", flush=True)


def stage(name):
    if RUN is not None:
        try:
            RUN.log({"stage": name, "stage_s": round(time.time() - T0, 1)}, step=time.time() - T0)
        except Exception:  # noqa: BLE001
            pass


def _tk_atexit():
    if RUN is None:
        return
    try:
        RUN.log({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "status": STATUS["status"], "duration_s": round(time.time() - T0, 1)},
                step=time.time() - T0)
        RUN.finish()
    except Exception:  # noqa: BLE001
        pass


atexit.register(_tk_atexit)


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def sp(x, y):
    r = spearman(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if r is None or not np.isfinite(r):
        raise RuntimeError("ABORT: нефинитный spearman — ряд испорчен")
    return float(r)


def entropy_curves(ah):
    """Векторизованные H(p) по КАЖДОЙ голове (копия из audit_at0_11c_observables.py).
    ah: [n_heads, S, S] причинные. Возвращает (H_full, H_fix) длиной S."""
    idx = np.arange(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ah > 0, -ah * np.log(np.where(ah > 0, ah, 1.0)), 0.0)
        h_full = np.cumsum(t, axis=2)[:, idx, idx].mean(axis=0)
        a8 = ah[:, :, :8]
        c8 = np.cumsum(a8, axis=2)
        d = c8[:, idx, np.minimum(idx, 7)]
        r8 = np.where(d[:, :, None] > 0, a8 / np.where(d > 0, d, 1.0)[:, :, None], 0.0)
        t8 = np.where(r8 > 0, -r8 * np.log(np.where(r8 > 0, r8, 1.0)), 0.0)
        h_fix = np.cumsum(t8, axis=2)[:, idx, np.minimum(idx, 7)].mean(axis=0)
    return h_full, h_fix


def h_fix_reference(ah):
    """Построчная реализация опубликованного AT0_11c (exec-эквивалент фрагмента)."""
    out = np.zeros(S)
    for p in range(S):
        k = min(p + 1, 8)
        row = ah[:, p, :k]
        row = row / row.sum(axis=1, keepdims=True)
        rr = row.copy()
        rr[row == 0] = 1.0
        out[p] = float((-(rr * np.log(rr)).sum(axis=1)).mean())
    return out


def main():
    stage("load_pool")
    pool = json.load(open(POOL))
    docs = [(d, s, list(pool["input_ids"][d][s])[:S])
            for d in sorted(pool["input_ids"]) for s in range(len(pool["input_ids"][d]))][:MAXDOCS]
    nd = len(docs)
    smoke = (nd < 32) or (SMOKE == "1")
    print(f"docs={nd} layers={FA_ALL} heads={N_HEADS} S={S} script_sha={SELF_SHA[:16]} "
          f"smoke={smoke}", flush=True)

    stage("model_load")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained("/data/Qwen/Qwen3.5-0.8B", dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()
    FA_IDX = {L: FA_ALL.index(L) for L in FA_ALL}

    stage("forward")
    ATT = np.zeros((len(FA_ALL), nd, N_HEADS, S, S), dtype=np.float32)
    n_att = 0
    c0_diff = 0.0
    for di, (_dom, _si, ids) in enumerate(docs):
        with torch.no_grad():
            out = m(input_ids=torch.tensor([ids]), output_attentions=True)
        n_att = len(out.attentions)
        if n_att != len(FA_ALL):
            raise RuntimeError(f"ABORT C1: len(attentions)={n_att} != {len(FA_ALL)}")
        for li, L in enumerate(FA_ALL):
            # f32 raw (выносим в стор без каста; reanализ кастил в f64 только для расчёта)
            ah = out.attentions[FA_IDX[L]][0].numpy().astype(np.float32)   # [H,S,S]
            if ah.shape != (N_HEADS, S, S):
                raise RuntimeError(f"ABORT C2: shape {ah.shape} != {(N_HEADS,S,S)}")
            ATT[li, di] = ah
            if di < 2:                                   # C0 на первых двух доках
                a64 = ah.astype(np.float64)
                c0_diff = max(c0_diff, float(np.max(np.abs(h_fix_reference(a64)
                                                          - entropy_curves(a64)[1]))))
        if (di + 1) % 8 == 0:
            print(f"# docs {di + 1}/{nd} ({time.time() - T0:.0f}s)", flush=True)
    print(f"C0 entropy vectorized vs published loop: max|diff| = {c0_diff:.2e} "
          f"(gate 1e-12)", flush=True)

    # ---------- C2 (структура стора) ----------
    rowsum = ATT.sum(axis=-1)                             # [6,nd,8,S]
    c2 = {
        "shape": list(ATT.shape), "expected_shape": [len(FA_ALL), nd, N_HEADS, S, S],
        "shape_ok": (list(ATT.shape) == [len(FA_ALL), nd, N_HEADS, S, S]),
        "dtype": str(ATT.dtype),
        "finite": bool(np.isfinite(ATT).all()),
        "rowsum_maxdiff": float(np.abs(rowsum - 1.0).max()),
        "causality_maxdiff": float(np.abs(np.triu(ATT, k=1)).max()),   # a[p, j>p]
    }
    c2_ok = (c2["shape_ok"] and c2["finite"]
             and c2["rowsum_maxdiff"] <= 1e-5 and c2["causality_maxdiff"] <= 1e-7)
    print(f"=== C2 (structure): shape={c2['shape']} finite={c2['finite']} "
          f"rowsum={c2['rowsum_maxdiff']:.2e} causality={c2['causality_maxdiff']:.2e} "
          f"-> {'OK' if c2_ok else 'FAIL'}", flush=True)

    # ---------- C3 (провенанс r2) ----------
    c3 = {"gate": 1e-4, "ok": None, "max_abs_diff": None, "per_item": {}}
    if (not smoke) and os.path.exists(PREV):
        pub = json.load(open(PREV))
        p = np.arange(S, dtype=np.float64)
        diffs = {}
        for li, L in enumerate(FA_ALL):
            nm = f"F{L}"
            for di in range(nd):
                ah = ATT[li, di].astype(np.float64)
                a = ah.mean(axis=0)                       # head-mean [S,S]
                A_start = a[:, 0]
                cstart = float(A_start[END_W[0]:END_W[1]].mean()
                               - A_start[START_A[0]:START_A[1]].mean())
                diffs[f"{nm}_A[{di}]"] = abs(cstart - pub["block_A_anchoring"][nm]["per_doc"][di])
                _, hx = entropy_curves(ah)
                chfix = float(hx[END_W[0]:END_W[1]].mean() - hx[START_C[0]:START_C[1]].mean())
                diffs[f"{nm}_C[{di}]"] = abs(chfix - pub["block_C_entropy"][nm]["per_doc"][di])
            pv = np.zeros((nd, S))
            for di in range(nd):
                a = ATT[li, di].astype(np.float64).mean(axis=0)
                pv[di, 1:] = a[np.arange(1, S), np.arange(0, S - 1)]
            if L == 23:
                for di in range(nd):
                    rho = sp(pv[di], p)
                    diffs[f"F23_B[{di}]"] = abs(rho - pub["block_B_locality"]["per_doc_rho"][di])
        mx = max(diffs.values())
        # компактный per_item: только max-элементы по блокам
        c3 = {"gate": 1e-4, "max_abs_diff": mx, "n_compared": len(diffs),
              "prev_sha256": sha16(PREV), "prev_sha_ok": (sha16(PREV) == PREV_SHA),
              "ok": bool(mx <= 1e-4),
              "per_item": {
                  "A_max": max(v for k, v in diffs.items() if "_A[" in k),
                  "C_max": max(v for k, v in diffs.items() if "_C[" in k),
                  "B_max": max(v for k, v in diffs.items() if "_B[" in k),
              }}
        print(f"=== C3 (provenance r2): max|diff| = {mx:.2e} (gate 1e-4) -> "
              f"{'OK' if c3['ok'] else 'FAIL'} (n={len(diffs)})", flush=True)

    gates = {
        "c0_entropy_vec": (c0_diff <= 1e-12) if (nd >= 2) else None,
        "c1_n_att": (n_att == len(FA_ALL)),
        "c2_structure": bool(c2_ok),
        "c3_provenance": (bool(c3["ok"]) if (not smoke and c3["ok"] is not None) else None),
    }
    gates_ok = all(v for v in gates.values() if v is not None)
    print("=== GATES: %s" % gates, flush=True)

    # ---------- smoke / abort ----------
    if smoke:
        # стор пишется, но статус SMOKE (гейты C0/C3 report-only)
        os.makedirs(STORE_DIR, exist_ok=True)
        np.savez(STORE, attentions=ATT,
                 docs=np.array(["%s:%d" % (d, s) for d, s, _ in docs]),
                 layers=np.array(FA_ALL), heads=N_HEADS, S=S)
        manifest = {
            "experiment": "AT0_11c", "machine": "AT0_11c", "kind": "store", "status": "SMOKE",
            "nd": nd, "B": None, "fa_layers": list(FA_ALL), "heads": N_HEADS, "S": S,
            "store": {"path": os.path.relpath(STORE, ROOT), "store_sha256": sha16(STORE),
                      "store_bytes": os.path.getsize(STORE), "dtype": str(ATT.dtype),
                      "shape": list(ATT.shape)},
            "controls": {"c0": c0_diff, "c1": n_att, "c2": c2, "c3": c3, "gates": gates},
            "prereg": {"path": os.path.relpath(TZ, ROOT), "sha256": sha16(TZ)},
            "note": "SMOKE (per-doc стор, report-only гейты)",
            "duration_s": round(time.time() - T0, 1), "script_sha256": SELF_SHA,
            "marker": "SMOKE_AT0_11C_STORE_DONE"}
        dump_json_atomic(manifest, MANIFEST)
        print(f"STORE: {STORE} ({os.path.getsize(STORE)} B)", flush=True)
        print(f"MANIFEST: {MANIFEST}", flush=True)
        print("SMOKE_AT0_11C_STORE_DONE", flush=True)
        return

    if not gates_ok:
        manifest = {
            "experiment": "AT0_11c", "machine": "AT0_11c", "kind": "store", "status": "ABORT",
            "nd": nd, "B": None, "fa_layers": list(FA_ALL), "heads": N_HEADS, "S": S,
            "controls": {"c0": c0_diff, "c1": n_att, "c2": c2, "c3": c3, "gates": gates},
            "prereg": {"path": os.path.relpath(TZ, ROOT), "sha256": sha16(TZ)},
            "duration_s": round(time.time() - T0, 1), "script_sha256": SELF_SHA, "marker": None}
        dump_json_atomic(manifest, MANIFEST)
        print(f"MANIFEST: {MANIFEST} (status=ABORT, стора нет)" , flush=True)
        sys.exit(2)

    # ---------- запись стора ----------
    stage("store_write")
    os.makedirs(STORE_DIR, exist_ok=True)
    docs_str = np.array(["%s:%d" % (d, s) for d, s, _ in docs])   # unicode, без pickle (как сторы r3)
    np.savez(STORE, attentions=ATT, docs=docs_str, layers=np.array(FA_ALL),
             heads=N_HEADS, S=S)
    store_sha = sha16(STORE)
    store_bytes = os.path.getsize(STORE)
    print(f"STORE: {STORE} ({store_bytes} B, sha {store_sha})", flush=True)

    stage("manifest")
    trk = {"ok": RUN is not None, "error": None if RUN is not None else "trackio unavailable"}
    if RUN is None:
        try:
            import trackio  # noqa: F401
            trk = {"ok": True, "error": None}
        except Exception as e:  # noqa: BLE001
            trk = {"ok": False, "error": repr(e)}
    manifest = {
        "experiment": "AT0_11c", "machine": "AT0_11c", "kind": "store", "status": "ok",
        "nd": nd, "B": None, "fa_layers": list(FA_ALL), "heads": N_HEADS, "S": S,
        "store": {"path": os.path.relpath(STORE, ROOT), "store_sha256": store_sha,
                  "store_bytes": int(store_bytes), "dtype": "float32",
                  "shape": [len(FA_ALL), nd, N_HEADS, S, S]},
        "controls": {"c0_entropy_vec_maxdiff": c0_diff, "c1_n_att": n_att,
                     "c2_structure": c2, "c3_provenance": c3, "gates": gates},
        "provenance": {
            "prev_r2": {"path": os.path.relpath(PREV, ROOT), "sha256": sha16(PREV)},
            "reanalysis": {"path": os.path.relpath(
                os.path.join(ROOT, "results/_audit_checks/at0_11c_audit_reanalysis.json"), ROOT),
                           "sha256": "dc68d56854b0521d"},
            "script": {"path": os.path.relpath(__file__, ROOT), "sha256": SELF_SHA[:16]},
        },
        "prereg": {"path": os.path.relpath(TZ, ROOT), "sha256": sha16(TZ),
                   "role": "ТЗ пер-doc стора AT0_11c (закрытие §11.3)"},
        "note": "per-doc per-head внимание 6 FA-блоков, 32 дока; disk-only для будущих "
                "ре-анализов наблюдаемых AT0_11c (закрытие открытого вопроса §11.3 аудита). "
                "Стор — единственный источник данных; npz gitignored, провенанс в манифесте.",
        "trackio": trk,
        "started_at": STARTED_AT, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_s": round(time.time() - T0, 1),
        "script_sha256": SELF_SHA,
        "marker": "AT0_11C_STORE_DONE"}
    dump_json_atomic(manifest, MANIFEST)
    STATUS["status"] = "ok"
    stage("done")
    print(f"MANIFEST: {MANIFEST} ({os.path.getsize(MANIFEST)} B)", flush=True)
    print("AT0_11C_STORE_DONE", flush=True)


if __name__ == "__main__":
    main()
