#!/usr/bin/env python3
"""AT0_11b — «Семантическая траектория»: tuned-lens (линейный проб) с диска.

Пре-рег: docs/dynamic/TZ_AT0_11b_tuned_lens.md (r1, ревью REVISE -> P1/P2 внесены).
Данные: кэши E-27b (jc_a L6/L12/L18, jc_b L19/L22/L23) + data/pool_exp27b_20261006.json
+ ТОЛЬКО таблица эмбеддингов E (safetensors, 1.0 ГБ f32) — полная модель НЕ грузится.

Readout (ревью TZ P1): z_probe = (T h) @ E^T = h @ (T^T E^T) = h @ W, W = T.T @ E.T.

Запуск (только так):
  setsid nohup ./run_one.sh at0_11b "python3 experiments/trackio_run.py at0_11b_tuned_lens \
      --rev r1 --seed 11 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_11b_tuned_lens.py" < /dev/null &

Само-аудит (AGENTS.md):
1. W_l = T_l.T @ E.T — тождество (T h) @ E^T == h @ W проверено численно (5.7e-14);
2. guard'ы: lstsq rank < 1024 → ABORT; n_docs < 32 → SMOKE (вердиктов нет);
3. каскад: все метрики float;
4. артефакт — dump_json_atomic; контроли первыми (C1 |CEp23-CEr23|<0.05, C2 R2_23>0.99,
   C3 пул/пайплайн);
5. сиды: 3 (контроль пайплайна), B=200 не используются (нет MC-нулей).
"""
import os
import sys
import json
import time
import hashlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

JC = {6: "/data/stage/jc_a/exp27b_jcache_L6.pt",
      12: "/data/stage/jc_a/exp27b_jcache_L12.pt",
      18: "/data/stage/jc_a/exp27b_jcache_L18.pt",
      19: "/data/stage/jc_b/exp27b_jcache_L19.pt",
      22: "/data/stage/jc_b/exp27b_jcache_L22.pt",
      23: "/data/stage/jc_b/exp27b_jcache_L23.pt"}
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
EMBED_PATH = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
EMBED_KEY = "model.language_model.embed_tokens.weight"
OUT = os.path.join(ROOT, "results/_audit_checks/at0_11b_tuned_lens.json")
LAYERS = [6, 12, 18, 19, 22, 23]
S = 128
MAXDOCS = int(os.environ.get("AT11B_MAXDOCS", "32"))
SMOKE_LAYERS = os.environ.get("AT11B_LAYERS", "")
if SMOKE_LAYERS:
    LAYERS = [int(x) for x in SMOKE_LAYERS.split(",")]
HOLDOUT = {"wiki:0", "math:0", "code:0", "chat:0"}


def load_e():
    from safetensors import safe_open
    with safe_open(EMBED_PATH, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float()


def h_series(ck, dom, si):
    """H-серия [128,1024], p=0..127: key t = 127-p."""
    return np.stack([np.asarray(ck["H"][(dom, si, 127 - p)], dtype=np.float32)
                    for p in range(S)], axis=0)


def main():
    t0 = time.time()
    pool = json.load(open(POOL))
    docs = []
    for dom in sorted(pool["input_ids"]):
        for si, ids in enumerate(pool["input_ids"][dom]):
            docs.append((dom, si, np.asarray(ids, dtype=np.int64)))
    docs = docs[:MAXDOCS]
    nd = len(docs)
    smoke = (nd < 32) or (len(LAYERS) < 6)
    print(f"# AT0_11b r1: {nd} docs, layers {LAYERS}" + (" [SMOKE]" if smoke else ""), flush=True)

    E = load_e()
    V, D = E.shape
    ET = E.T.contiguous()                       # [D, V] (torch, для контроля пайплайна)
    ET_np = E.T.numpy().astype(np.float32)      # [D, V] (numpy, для z-операций)
    print(f"# E: {tuple(E.shape)}, E^T {tuple(ET.shape)}", flush=True)

    cks = {}
    for L in LAYERS:
        cks[L] = torch.load(JC[L], map_location="cpu", weights_only=False, mmap=True)

    # ---------- C3: пул + пайплайн (как в AT0_11) ----------
    ck23 = cks[23]
    u128 = torch.tensor([int(t) for t in ck23["U128"]])
    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = hashlib.sha256(blob).hexdigest()[:12]
    pool_ok = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    rng_ck = np.random.default_rng(3)
    keys23 = list(ck23["P128_RAW"].keys())
    ck_sample = [keys23[i] for i in rng_ck.choice(len(keys23), 100, replace=False)]
    diffs = []
    for k in ck_sample:
        h = torch.from_numpy(np.asarray(ck23["H"][k], dtype=np.float32))
        p_u = torch.softmax(h @ E.T, dim=-1)[u128]
        raw = torch.from_numpy(np.asarray(ck23["P128_RAW"][k], dtype=np.float32))
        diffs.append(float((p_u - raw).abs().max()))
    pipe_max = max(diffs)
    print(f"=== C3a (pool): {pool_ok} {rebuilt}", flush=True)
    print(f"=== C3b (pipeline): max|...| = {pipe_max:.2e} (gate <= 1e-5: "
          f"{'OK' if pipe_max <= 1e-5 else 'ABORT'})", flush=True)

    # ---------- пул-матрицы X_l (без центрирования, через ноль) ----------
    X = {}
    for L in LAYERS:
        # h_series: [S, D] -> stack: [nd, S, D] -> [D, nd, S]
        X[L] = np.stack([h_series(cks[L], d, s) for d, s, _ in docs], axis=0).transpose(2, 0, 1)
    print(f"# X_L23: {tuple(X[23].shape)}", flush=True)

    # ---------- fit T_l = lstsq X_l -> X_23 ----------
    T, R2 = {}, {}
    X23_2d = X[23].reshape(D, -1)
    ss_tot = float(((X23_2d - X23_2d.mean(axis=1, keepdims=True)) ** 2).sum())
    for L in LAYERS:
        A = X[L].reshape(D, -1)
        # решаем X23 = T @ A  =>  A.T @ T.T = X23.T
        TT, *_ = np.linalg.lstsq(A.T, X23_2d.T, rcond=None)
        Tl = TT.T
        rank = int(np.linalg.matrix_rank(A))
        max_rank = min(D, nd * S)
        if rank < max_rank:
            print(f"ABORT: L{L} rank {rank} < max {max_rank} (nd*S={nd * S})", flush=True)
            sys.exit(2)
        T[L] = Tl
        resid = X23_2d - Tl @ A
        R2[L] = float(1.0 - (resid ** 2).sum() / ss_tot)
        print(f"# T_L{L}: rank={rank}, R2={R2[L]:.5f}", flush=True)

    # ---------- C1/C2 ----------
    c1 = float(np.abs((T[23] - np.eye(D)).max()))
    print(f"=== C2 (T_23 ≈ I): max|T_23 - I| = {c1:.2e} (gate R2_23 > 0.99: "
          f"{'OK' if R2[23] > 0.99 else 'ABORT'})", flush=True)

    # ---------- CE probe / raw, послойно-подоково ----------
    CEp, CEr = {L: [] for L in LAYERS}, {L: [] for L in LAYERS}
    crossdoc_ce, crossdoc_r2 = {L: [] for L in LAYERS}, {}
    for L in LAYERS:
        W = (T[L].T @ ET_np).astype(np.float32)     # [D, V]
        for doc_idx, (dom, si, ids) in enumerate(docs):
            y_np = ids[1:S + 1]
            H = h_series(cks[L], dom, si)         # [S, D]
            z_probe = H @ W                       # [S, V]
            lse_p = np.logaddexp.reduce(z_probe, axis=1)
            m_p = np.exp(z_probe[np.arange(S), y_np] - lse_p)
            z_raw = H @ ET_np                      # [S, V]
            lse_r = np.logaddexp.reduce(z_raw, axis=1)
            m_r = np.exp(z_raw[np.arange(S), y_np] - lse_r)
            CEp[L].extend(-np.log(np.clip(m_p, 1e-30, None)))
            CEr[L].extend(-np.log(np.clip(m_r, 1e-30, None)))
        print(f"# L{L}: done ({time.time() - t0:.0f}s)", flush=True)

    # ---------- D-блок: cross-doc — T fit на 28, тест на 4 holdout ----------
    fit_keys = [i for i, (d, s, _) in enumerate(docs) if f"{d}:{s}" not in HOLDOUT]
    test_keys = [i for i, (d, s, _) in enumerate(docs) if f"{d}:{s}" in HOLDOUT]
    if len(test_keys) == 4:
        for L in LAYERS:
            A = X[L][:, fit_keys, :].reshape(D, -1)          # [D, 28*128]
            TT, *_ = np.linalg.lstsq(A.T, X[23][:, fit_keys, :].reshape(D, -1).T, rcond=None)
            Tl = TT.T
            Wc = (Tl.T @ ET_np).astype(np.float32)
            ces = []
            for i in test_keys:
                dom, si, ids = docs[i]
                y_np = ids[1:S + 1]
                H = h_series(cks[L], dom, si)
                zc = H @ Wc
                lsec = np.logaddexp.reduce(zc, axis=1)
                mc = np.exp(zc[np.arange(S), y_np] - lsec)
                ces.append(float(-np.log(np.clip(mc, 1e-30, None)).mean()))
            crossdoc_ce[L] = ces
            # R2 out-of-doc: на знаменателе тест-доков (X_23 тест-доков, их среднее)
            X23_test = X[23][:, test_keys, :].reshape(D, -1)
            ss_test = float(((X23_test - X23_test.mean(axis=1, keepdims=True)) ** 2).sum())
            resid = X23_test - Tl @ (X[L][:, test_keys, :].reshape(D, -1))
            crossdoc_r2[L] = float(1.0 - (resid ** 2).sum() / ss_test)
        print(f"# D-блок: cross-doc fit 28 / тест 4 завершён ({time.time() - t0:.0f}s)", flush=True)

    CEp_mean = {L: float(np.mean(CEp[L])) for L in LAYERS}
    CEr_mean = {L: float(np.mean(CEr[L])) for L in LAYERS}

    # C1: |CEp_23 - CEr_23| < 0.05
    c1_ce = float(abs(CEp_mean[23] - CEr_mean[23]))
    print(f"=== C1 (CEp_23 - CEr_23): |{c1_ce:.4f}| < 0.05: {'OK' if c1_ce < 0.05 else 'ABORT'}", flush=True)

    controls = {"C1_cep23_cer23_abs": c1_ce, "C1_gate": 0.05,
                "C2_T23_maxdev": c1, "C2_R2_23": R2[23], "C2_gate": 0.99,
                "C3_pool_fp": rebuilt, "C3_pool_ok": pool_ok,
                "C3_pipeline_maxdiff": pipe_max, "C3_pipeline_gate": 1e-5}
    gates_ok = (c1_ce < 0.05 and R2[23] > 0.99 and pool_ok and pipe_max <= 1e-5)
    if not gates_ok or smoke:
        payload = {"experiment": "AT0_11b", "machine": "AT0_11b", "machine_subrevision": "r1",
                   "prereg": "docs/dynamic/TZ_AT0_11b_tuned_lens.md",
                   "status": "ABORT" if not gates_ok else "SMOKE",
                   "controls": controls, "R2": R2, "n_docs": nd, "layers": LAYERS,
                   "CEp_mean": CEp_mean, "CEr_mean": CEr_mean,
                   "duration_s": float(time.time() - t0)}
        dump_json_atomic(payload, OUT)
        print(f"ARTEFAKT: {OUT} (status={payload['status']})", flush=True)
        if not gates_ok:
            print("ABORT: контрольный гейт не пройден", flush=True)
            sys.exit(2)
        print("AT0_11B_SMOKE_DONE", flush=True)
        return

    # ---------- вердикты ----------
    Lseq = [6, 12, 18, 19, 22, 23]
    diffs_seq = [CEp_mean[Lseq[i]] - CEp_mean[Lseq[i + 1]] for i in range(5)]
    vA = "PROBE_MONOTONE" if all(d > 0 for d in diffs_seq) else \
        ("PROBE_DEPTH" if (CEp_mean[6] - CEp_mean[23]) > 0.5 else "NO_PROBE_DEPTH")
    gap = {L: float(CEr_mean[L] - CEp_mean[L]) for L in LAYERS}
    vB = "PROBE_BETTER" if gap[12] > 0.2 else "RAW_ENOUGH"

    print("=== РЕЗУЛЬТАТ ===", flush=True)
    for L in Lseq:
        cd = float(np.mean(crossdoc_ce[L])) if crossdoc_ce.get(L) else None
        print(f"L{L}: CEp={CEp_mean[L]:.4f} CEr={CEr_mean[L]:.4f} gap={gap[L]:.4f} "
              f"R2={R2[L]:.4f} crossdoc={None if cd is None else round(cd, 4)}",
              flush=True)
    print(f"разности CEp (6->12->18->19->22->23): {[round(d, 4) for d in diffs_seq]}", flush=True)
    print(f"A: {vA} | B: {vB}", flush=True)

    payload = {
        "experiment": "AT0_11b", "machine": "AT0_11b", "machine_subrevision": "r2",
        "prereg": "docs/dynamic/TZ_AT0_11b_tuned_lens.md",
        "status": "ok", "n_docs": nd, "layers": LAYERS,
        "seeds": {"pipeline_control": 3},
        "pool_fp": rebuilt, "controls": controls,
        "readout": "z_probe = (T h) @ E^T = h @ (T^T E^T); W_l = T_l.T @ E.T (ревью TZ P1)",
        "fit": "lstsq no-centering (линейная карта через ноль), in-sample",
        "R2": R2,
        "CEp_mean": CEp_mean, "CEr_mean": CEr_mean, "gap": gap,
        "diffs_seq": diffs_seq,
        "block_A": {"verdict": vA,
                    "rule": "PROBE_MONOTONE: все 5 разностей CEp(l) > CEp(l+1); "
                            "PROBE_DEPTH: иначе, если CEp_6 - CEp_23 > 0.5; иначе NO_PROBE_DEPTH"},
        "block_B": {"verdict": vB,
                    "rule": "PROBE_BETTER: gap_12 > 0.2 nats; иначе RAW_ENOUGH",
                    "gap_12": gap[12]},
        "block_D_crossdoc": {"holdout": sorted(HOLDOUT),
                             "fit": "28 docs (all \u2212 holdout), out-of-doc test",
                             "CEp_mean_per_layer": {L: (float(np.mean(v)) if v else None)
                                                     for L, v in crossdoc_ce.items()},
                             "R2_out_of_doc": crossdoc_r2,
                             "note": "fit T_l на 28, тест на 4 (out-of-doc); только отчёт"},
        "duration_s": float(time.time() - t0),
        "caveats": [
            "in-sample fit: T_l «знает» доки (D-блок — проверка, только отчёт)",
            "линейный readout только; prefill, не generation"],
        "marker": "AT0_11B_DONE"}
    dump_json_atomic(payload, OUT)
    print(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_11B_DONE", flush=True)


if __name__ == "__main__":
    main()
