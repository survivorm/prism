#!/usr/bin/env python3
"""AT0_11b r3 — out-of-doc gap₁₂ (disk-only, стор не перепускается).

Пре-рег: docs/dynamic/TZ_AT0_11b_R3_OUTOFDOC.md (ревью: PROMPT_AT0_11b_R3_REVIEW_TZ.md).
Основа: аудит AT0_10_11_METHOD_AUDIT.md §5 (D4: in-sample фит) + §11 (gap₁₂ out-of-doc).
Данные: ТОЛЬКО диск — jc_a/jc_b кэши (h_l) + data/pool_exp27b_20261006.json +
таблица эмбеддингов E (safetensors, 1.0 ГБ f32). Ноль forward, полная модель НЕ грузится.

Что пересчитывается (решающие правила НЕ меняются, меняется числовая база
in-sample -> out-of-doc):
  * raw CEp  (toждественный readout H @ E^T, без фитa) — disk-only;
  * tuned CEp in-sample (T_l = lstsq X_l->X_23 на 32)  — репродукция r2;
  * tuned CEp out-of-doc (T_l fit на 28, тест на 4 holdout) — репродукция r2 + основа gap;
  * gap_insample(l), gap_o2d(l)  (основной: gap_12_o2d = gap_o2d(12)).

Запуск (только так):
  setsid nohup ./run_one.sh at0_11b_r3 \
      ".venv/bin/python -u experiments/_audit_checks/at0_11b_r3_outofdoc.py" < /dev/null &

Само-аудит (AGENTS.md, до запуска):
  1. одинаковая статистика: in-sample и out-of-doc CEp считаются одной и той же функцией
     cep(H, W, y), только W различаются (E vs T^T E^T) и набор доков;
  2. holdout = тот же {wiki:0, math:0, code:0, chat:0}, что в r2; fit = 32 (in-sample) /
     28 (out-of-doc), тест = 4 (holdout);
  3. raw CEp не зависит от фитa (toждественный readout) — disk-only, проверено против
     h_series/r2;
  4. контроли C1-C4 читаются ПЕРВЫМИ; нарушение -> ABORT (status 2, вердиктов нет);
  5. артефакт dump_json_atomic (allow_nan=False), все метрики float();
  6. ф32-цепочка как в r2 (провенанс tol 1e-4);
  7. smoke: AT11B_MAXDOCS=2 AT11B_OUT_SUFFIX=_smoke -> status SMOKE, гейты C3 report-only,
     вердиктов нет, out-of-doc не считается (fit_keys=0).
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
OUT_SUFFIX = os.environ.get("AT11B_R3_OUT_SUFFIX", "")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_11b_tuned_lens_r3%s.json" % OUT_SUFFIX)
STORE_DIR = os.path.join(ROOT, "results/_audit_checks/store/at0_11b_r3")
PREV = os.path.join(ROOT, "results/_audit_checks/at0_11b_tuned_lens.json")
TZ = os.path.join(ROOT, "docs/dynamic/TZ_AT0_11b_R3_OUTOFDOC.md")
PREREG_ORIG = os.path.join(ROOT, "docs/dynamic/TZ_AT0_11b_tuned_lens.md")
LAYERS = [6, 12, 18, 19, 22, 23]
S = 128
MAXDOCS = int(os.environ.get("AT11B_MAXDOCS", "32"))
HOLDOUT = {"wiki:0", "math:0", "code:0", "chat:0"}
PROV_TOL = 1e-4

# Ожидаемые r2 значения (из results/_audit_checks/at0_11b_tuned_lens.json, sha 7694ab24)
R2 = {
    "CEp_mean":    {6: 3.4182467460632324, 12: 3.336162567138672, 18: 2.8706016540527344,
                    19: 2.9012203216552734, 22: 2.726947069168091, 23: 2.5499439239501953},
    "CEr_mean":    {6: 12.387199401855469, 12: 12.39293098449707, 18: 12.084434509277344,
                    19: 12.052358627319336, 22: 11.548639297485352, 23: 2.5499439239501953},
    "gap":         {6: 8.968952655792236, 12: 9.056768417358398, 18: 9.21383285522461,
                    19: 9.151138305664062, 22: 8.82169222831726, 23: 0.0},
    "R2":          {6: 0.7221214771270752, 12: 0.7414860129356384, 18: 0.8602961301803589,
                    19: 0.8880492448806763, 22: 0.9646530747413635, 23: 1.0},
    "R2_o2d":      {6: 0.008066773414611816, 12: 0.0907023549079895, 18: 0.4668835401535034,
                    19: 0.5771403312683105, 22: 0.8687149882316589, 23: 1.0},
    "CEp_o2d":     {6: 5.502434730529785, 12: 5.135515809059143, 18: 3.6700620651245117,
                    19: 3.427604854106903, 22: 2.7577401101589203, 23: 2.3935373723506927},
}


def load_e():
    from safetensors import safe_open
    with safe_open(EMBED_PATH, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float()


def h_series(ck, dom, si):
    """H-серия [128,1024], p=0..127: key t = 127-p (то же, что в r2)."""
    return np.stack([np.asarray(ck["H"][(dom, si, 127 - p)], dtype=np.float32)
                     for p in range(S)], axis=0)


def cep(H, W, y):
    """CE = -log softmax(H @ W)[y] по 128 позициям -> (128,) f32. Одна функция для raw/tuned."""
    z = np.asarray(H, dtype=np.float32) @ np.asarray(W, dtype=np.float32)
    lse = np.logaddexp.reduce(z, axis=1)
    m = np.exp(z[np.arange(S), y] - lse)
    return -np.log(np.clip(m, 1e-30, None))


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def main():
    t0 = time.time()
    smoke = (MAXDOCS < 32)
    pool = json.load(open(POOL))
    docs = []
    for dom in sorted(pool["input_ids"]):
        for si, ids in enumerate(pool["input_ids"][dom]):
            docs.append((dom, si, np.asarray(ids, dtype=np.int64)))
    docs = docs[:MAXDOCS]
    nd = len(docs)
    print("# AT0_11b r3: %d docs, layers %s%s" % (nd, LAYERS, " [SMOKE]" if smoke else ""),
          flush=True)

    E = load_e()
    V, D = E.shape
    ET_np = E.T.numpy().astype(np.float32)          # [D, V] raw readout
    print("# E: %s, E^T %s" % (tuple(E.shape), tuple(ET_np.shape)), flush=True)

    cks = {}
    for L in LAYERS:
        cks[L] = torch.load(JC[L], map_location="cpu", weights_only=False, mmap=True)

    # ---------- C1: пул ----------
    ck23 = cks[23]
    u128 = torch.tensor([int(t) for t in ck23["U128"]])
    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = hashlib.sha256(blob).hexdigest()[:12]
    pool_ok = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    print("=== C1 (pool): %s %s" % (pool_ok, rebuilt), flush=True)

    # ---------- C2: пайплайн (100 ключей, seed 3, как в r2) ----------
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
    print("=== C2 (pipeline): max|...| = %.2e (gate <= 1e-5: %s)"
          % (pipe_max, "OK" if pipe_max <= 1e-5 else "ABORT"), flush=True)

    # ---------- пул-матрицы X_l [D, nd, S] ----------
    X = {}
    for L in LAYERS:
        X[L] = np.stack([h_series(cks[L], d, s) for d, s, _ in docs], axis=0).transpose(2, 0, 1)
    print("# X_L23: %s" % (tuple(X[23].shape),), flush=True)

    # ---------- fit: in-sample (32) + out-of-doc (28) ----------
    fit_keys = [i for i, (d, s, _) in enumerate(docs) if "%s:%d" % (d, s) not in HOLDOUT]
    test_keys = [i for i, (d, s, _) in enumerate(docs) if "%s:%d" % (d, s) in HOLDOUT]
    do_o2d = (not smoke) and (len(test_keys) == 4) and (len(fit_keys) >= 28)

    def fit_T(idx):
        """lstsq X_l -> X_23 по подмножеству idx -> {L: T_l} + {L: rank}."""
        T = {}
        rank = {}
        for L in LAYERS:
            A = X[L][:, idx, :].reshape(D, -1)
            TT, *_ = np.linalg.lstsq(A.T, X[23][:, idx, :].reshape(D, -1).T, rcond=None)
            T[L] = TT.T
            rank[L] = int(np.linalg.matrix_rank(A))
        return T, rank

    T_in, rank_in = fit_T(list(range(nd)))
    if do_o2d:
        T_o2d, rank_o2d = fit_T(fit_keys)
    else:
        T_o2d, rank_o2d = {}, {}
    print("# fit: in-sample %d docs (rank23=%d) + out-of-doc %s"
          % (nd, rank_in[23], ("%d docs" % len(fit_keys)) if do_o2d else "skipped"),
          flush=True)

    # ---------- C4 rank guard (полный ранг 1024) ----------
    rank_ok = all(rank_in[L] == D for L in LAYERS) and (
        (not do_o2d) or all(rank_o2d[L] == D for L in LAYERS))
    print("=== C4a (rank==%d in-sample%s): %s" % (D, "+o2d" if do_o2d else "", rank_ok),
          flush=True)

    # ---------- CE: raw / in-sample / out-of-doc, per-doc ----------
    # per-doc: CEr[L][i], CEp_in[L][i]; o2d: CEp_o2d_doc[L][test_keys[i]]
    CEr = {L: [] for L in LAYERS}
    CEp_in = {L: [] for L in LAYERS}
    CEp_o2d_doc = {L: [] for L in LAYERS}   # aligned with test_keys
    o2d_t = time.time()
    for L in LAYERS:
        W_in = (T_in[L].T @ ET_np).astype(np.float32)      # [D, V]
        W_o2d = (T_o2d[L].T @ ET_np).astype(np.float32) if do_o2d else None
        for i, (dom, si, ids) in enumerate(docs):
            y_np = ids[1:S + 1]
            H = h_series(cks[L], dom, si)                  # [S, D]
            CEr[L].append(float(cep(H, ET_np, y_np).mean()))
            CEp_in[L].append(float(cep(H, W_in, y_np).mean()))
            if do_o2d and i in test_keys:
                CEp_o2d_doc[L].append(float(cep(H, W_o2d, y_np).mean()))
        del W_in, W_o2d
        print("# L%d: CE done (%.0fs)" % (L, time.time() - o2d_t), flush=True)

    CEr_mean = {L: float(np.mean(CEr[L])) for L in LAYERS}
    CEp_in_mean = {L: float(np.mean(CEp_in[L])) for L in LAYERS}
    gap_in = {L: float(CEr_mean[L] - CEp_in_mean[L]) for L in LAYERS}

    # in-sample R2 (репродукция r2)
    X23_2d = X[23].reshape(D, -1)
    ss_tot = float(((X23_2d - X23_2d.mean(axis=1, keepdims=True)) ** 2).sum())
    R2_in = {}
    for L in LAYERS:
        resid = X23_2d - T_in[L] @ X[L].reshape(D, -1)
        R2_in[L] = float(1.0 - (resid ** 2).sum() / ss_tot)

    # out-of-doc: mean по 4 holdout + R2 out-of-doc
    CEp_o2d_mean = {}
    gap_o2d = {}
    R2_o2d = {}
    raw_o2d_mean = {}
    if do_o2d:
        # raw CEp на 4 holdout (без фитa)
        for L in LAYERS:
            raw_vals = [CEr[L][test_keys[j]] for j in range(len(test_keys))]
            raw_o2d_mean[L] = float(np.mean(raw_vals))
            CEp_o2d_mean[L] = float(np.mean(CEp_o2d_doc[L]))
            gap_o2d[L] = float(raw_o2d_mean[L] - CEp_o2d_mean[L])
        # R2 out-of-doc (знаменатель — тест-доки)
        X23_test = X[23][:, test_keys, :].reshape(D, -1)
        ss_test = float(((X23_test - X23_test.mean(axis=1, keepdims=True)) ** 2).sum())
        for L in LAYERS:
            resid = X23_test - T_o2d[L] @ X[L][:, test_keys, :].reshape(D, -1)
            R2_o2d[L] = float(1.0 - (resid ** 2).sum() / ss_test)
    print("# out-of-doc: %s" % ("gap12=%.4f" % gap_o2d[12] if do_o2d else "skipped"),
          flush=True)

    # ---------- C3: провенанс r2 (tol 1e-4) ----------
    prov = {}
    for L in LAYERS:
        prov["CEp_in_%d" % L] = abs(CEp_in_mean[L] - R2["CEp_mean"][L])
        prov["CEr_in_%d" % L] = abs(CEr_mean[L] - R2["CEr_mean"][L])
        prov["gap_in_%d" % L] = abs(gap_in[L] - R2["gap"][L])
        prov["R2_in_%d" % L] = abs(R2_in[L] - R2["R2"][L])
        if do_o2d:
            prov["CEp_o2d_%d" % L] = abs(CEp_o2d_mean[L] - R2["CEp_o2d"][L])
            prov["R2_o2d_%d" % L] = abs(R2_o2d[L] - R2["R2_o2d"][L])
    prov_max = max(prov.values())
    c3_ok = prov_max <= PROV_TOL
    print("=== C3 (provenance r2): max|diff| = %.3e (tol %.0e: %s)"
          % (prov_max, PROV_TOL, "OK" if c3_ok else "ABORT"), flush=True)

    # ---------- C4: структура ----------
    struct_ok = (nd == (32 if not smoke else MAXDOCS)
                 and all(not np.isnan(v) for L in LAYERS for v in (CEr_mean[L], CEp_in_mean[L], gap_in[L], R2_in[L]))
                 and (not do_o2d or all(not np.isnan(gap_o2d[L]) for L in LAYERS)))
    if not smoke and not (nd == 32 and len(test_keys) == 4):
        struct_ok = False
    print("=== C4 (structure): %s" % struct_ok, flush=True)

    gates = {
        "c1_pool": bool(pool_ok),
        "c2_pipeline": bool(pipe_max <= 1e-5),
        "c3_provenance": (bool(c3_ok) if do_o2d else None),   # smoke: report-only
        "c4_structure": bool(struct_ok and rank_ok),
    }
    gates_ok = all(v for v in gates.values() if v is not None)
    print("=== GATES: %s" % gates, flush=True)

    if smoke:
        payload = {"experiment": "AT0_11b", "machine": "AT0_11b", "machine_subrevision": "r3",
                   "prereg": os.path.relpath(TZ, ROOT), "status": "SMOKE",
                   "n_docs": nd, "layers": LAYERS, "S": S,
                   "controls": {"c1_pool": pool_ok, "c2_pipeline_maxdiff": pipe_max,
                                "c3_provenance_max": prov_max, "c4_structure": struct_ok,
                                "rank_in": rank_in, "gates": gates},
                   "CEp_insample": CEp_in_mean, "CEr_insample": CEr_mean, "gap_insample": gap_in,
                   "duration_s": round(time.time() - t0, 1),
                   "marker": "SMOKE_AT0_11B_R3_DONE"}
        dump_json_atomic(payload, OUT)
        print("ARTEFAKT: %s (status=SMOKE)" % OUT, flush=True)
        print("SMOKE_AT0_11B_R3_DONE", flush=True)
        return

    if not gates_ok:
        payload = {"experiment": "AT0_11b", "machine": "AT0_11b", "machine_subrevision": "r3",
                   "prereg": os.path.relpath(TZ, ROOT), "status": "ABORT",
                   "n_docs": nd, "layers": LAYERS, "S": S,
                   "controls": {"c1_pool": pool_ok, "c2_pipeline_maxdiff": pipe_max,
                                "c3_provenance_max": prov_max, "c3_provenance": prov,
                                "c4_structure": struct_ok, "rank_in": rank_in,
                                "rank_o2d": rank_o2d, "gates": gates},
                   "CEp_insample": CEp_in_mean, "CEr_insample": CEr_mean, "gap_insample": gap_in,
                   "CEp_o2d": CEp_o2d_mean, "gap_o2d": gap_o2d, "R2_insample": R2_in,
                   "R2_out_of_doc": R2_o2d,
                   "duration_s": round(time.time() - t0, 1),
                   "marker": None}
        dump_json_atomic(payload, OUT)
        print("ARTEFAKT: %s (status=ABORT, вердиктов нет)" % OUT, flush=True)
        sys.exit(2)

    # ---------- вердикты (правила не меняются; база = out-of-doc) ----------
    Lseq = [6, 12, 18, 19, 22, 23]
    diffs_o2d = [CEp_o2d_mean[Lseq[i]] - CEp_o2d_mean[Lseq[i + 1]] for i in range(5)]
    vA = "PROBE_MONOTONE" if all(d > 0 for d in diffs_o2d) else \
        ("PROBE_DEPTH" if (CEp_o2d_mean[6] - CEp_o2d_mean[23]) > 0.5 else "NO_PROBE_DEPTH")
    vB = "PROBE_BETTER" if gap_o2d[12] > 0.2 else "RAW_ENOUGH"

    print("=== РЕЗУЛЬТАТ (out-of-doc) ===", flush=True)
    for L in Lseq:
        print("L%d: raw_o2d=%.4f tuned_o2d=%.4f gap_o2d=%.4f"
              % (L, raw_o2d_mean[L], CEp_o2d_mean[L], gap_o2d[L]), flush=True)
    print("diffs_o2d: %s" % [round(d, 4) for d in diffs_o2d], flush=True)
    print("A: %s | B: %s (gap12_o2d=%.4f)" % (vA, vB, gap_o2d[12]), flush=True)

    # ---------- стор (disk-only повтор без forward) ----------
    os.makedirs(STORE_DIR, exist_ok=True)
    store_path = os.path.join(STORE_DIR, "series%s.npz" % OUT_SUFFIX)
    np.savez_compressed(
        store_path,
        raw_cep=np.asarray([CEr[L] for L in LAYERS], dtype=np.float32),       # [6, nd]
        cep_insample=np.asarray([CEp_in[L] for L in LAYERS], dtype=np.float32),
        cep_o2d_holdout=np.asarray([CEp_o2d_doc[L] for L in LAYERS], dtype=np.float32),
        raw_o2d_holdout=np.asarray([[CEr[L][test_keys[j]] for j in range(len(test_keys))]
                                    for L in LAYERS], dtype=np.float32),
        docs=np.asarray(["%s:%d" % (d, s) for d, s, _ in docs]),
        holdout=np.asarray(["%s:%d" % (docs[i][0], docs[i][1]) for i in test_keys]),
        layers=np.asarray(LAYERS))
    store_sha = sha16(store_path)
    print("=== STORE: %s (%s)" % (store_path, store_sha), flush=True)

    # ---------- артефакт ----------
    src = {}
    for L in LAYERS:
        src["jc_L%d" % L] = {"path": JC[L], "sha256": sha16(JC[L]),
                             "size_mb": round(os.path.getsize(JC[L]) / 1e6, 1)}
    src["embed"] = {"path": EMBED_PATH, "sha256": sha16(EMBED_PATH),
                    "size_mb": round(os.path.getsize(EMBED_PATH) / 1e6, 1)}
    src["pool"] = {"path": os.path.relpath(POOL, ROOT), "sha256": sha16(POOL)}
    src["prev_r2"] = {"path": os.path.relpath(PREV, ROOT), "sha256": sha16(PREV)}
    src["script"] = {"path": os.path.relpath(__file__, ROOT), "sha256": sha16(__file__)}

    payload = {
        "experiment": "AT0_11b", "machine": "AT0_11b", "machine_subrevision": "r3",
        "prereg": {"path": os.path.relpath(TZ, ROOT), "sha256": sha16(TZ),
                   "role": "ТЗ ревизии r3 (out-of-doc gap12)"},
        "prereg_original": {"path": os.path.relpath(PREREG_ORIG, ROOT),
                            "sha256": sha16(PREREG_ORIG)},
        "status": "ok", "n_docs": nd, "S": S, "layers": LAYERS,
        "seed": 3, "pool_fp": rebuilt,
        "controls": {"c1_pool": pool_ok, "c2_pipeline_maxdiff": pipe_max,
                     "c2_pipeline_gate": 1e-5,
                     "c3_provenance": prov, "c3_provenance_max": prov_max,
                     "c3_provenance_tol": PROV_TOL,
                     "c4_structure": struct_ok, "rank_in": rank_in,
                     "rank_o2d": rank_o2d, "gates": gates},
        "readout": "raw: z = h @ E^T (toждественный, без фитa); tuned: z = h @ (T^T E^T)",
        "fit": "in-sample T_l=lstsq(X_l->X_23) на 32; out-of-doc T_l fit на 28 (all - holdout)",
        "holdout": sorted("%s:%d" % (docs[i][0], docs[i][1]) for i in test_keys),
        "CEp_insample": CEp_in_mean, "CEr_insample": CEr_mean, "gap_insample": gap_in,
        "R2_insample": R2_in, "R2_out_of_doc": R2_o2d,
        "raw_o2d": raw_o2d_mean, "CEp_o2d": CEp_o2d_mean, "gap_o2d": gap_o2d,
        "diffs_o2d": diffs_o2d,
        "block_A": {"verdict_prev": "PROBE_DEPTH", "verdict": vA,
                    "rule": "PROBE_MONOTONE: все 5 разностей CEp_o2d(l) > CEp_o2d(l+1); "
                            "PROBE_DEPTH: иначе, если CEp_o2d(6)-CEp_o2d(23) > 0.5; "
                            "иначе NO_PROBE_DEPTH (база = out-of-doc)",
                    "CEp_o2d_curve": CEp_o2d_mean, "diffs_o2d": diffs_o2d},
        "block_B": {"verdict_prev": "PROBE_BETTER", "gap_12_prev": R2["gap"][12],
                    "verdict": vB, "gap_12_o2d": gap_o2d[12],
                    "rule": "PROBE_BETTER: gap_o2d(12) > 0.2 nats; иначе RAW_ENOUGH "
                            "(база = out-of-doc; raw без фитa vs tuned fit-28)"},
        "published_prev": {"machine_subrevision": "r2",
                           "artifact": os.path.relpath(PREV, ROOT),
                           "sha256": sha16(PREV),
                           "verdicts": {"A": "PROBE_DEPTH", "B": "PROBE_BETTER"}},
        "verdicts_delta": {"A": ["PROBE_DEPTH", vA], "B": ["PROBE_BETTER", vB]},
        "sources": src,
        "store": os.path.relpath(store_path, ROOT), "store_sha256": store_sha,
        "trackio": TRK,
        "duration_s": round(time.time() - t0, 1),
        "script_sha256": sha16(__file__),
        "caveats": ["out-of-doc: T_l fit на 28, тест на 4 holdout (тот же holdout что в r2);",
                    "raw lens = toждественный readout (без фитa); линейный readout только; "
                    "prefill, не generation"],
        "marker": "AT0_11B_R3_DONE"}
    dump_json_atomic(payload, OUT)
    print("ARTEFAKT: %s (%d B)" % (OUT, os.path.getsize(OUT)), flush=True)
    print("AT0_11B_R3_DONE", flush=True)


# trackio (сломан: ImportError httpx) — try/except, не убивает прогон
TRK = {"ok": False, "error": "not run"}
try:  # noqa: SIM105
    import trackio  # noqa: F401
    TRK = {"ok": True, "error": None}
except Exception as _e:  # noqa: BLE001
    TRK = {"ok": False, "error": repr(_e)}


if __name__ == "__main__":
    main()
