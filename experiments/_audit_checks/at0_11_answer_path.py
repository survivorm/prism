#!/usr/bin/env python3
"""AT0_11 — «Путь к итогу»: logit-lens с диска, ноль форвардов.

Пре-рег: docs/dynamic/TZ_AT0_11_answer_path.md (r1, ревью PASS + 3 P2 внесены).
Данные: кэши E-27b (jc_a L6/L12/L18, jc_b L19/L22/L23) + data/pool_exp27b_20261006.json
+ ТОЛЬКО таблица эмбеддингов E (safetensors, ~102 МБ) — полная модель НЕ грузится.

Запуск (только так):
  setsid nohup ./run_one.sh at0_11 "python3 experiments/trackio_run.py at0_11_answer_path \
      --rev r1 --seed 11 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_11_answer_path.py" < /dev/null &

Само-аудит (AGENTS.md):
1. одна статистика на обеих сторонах: нули используют ТУ ЖЕ Z-матрицу (P_l),
   только перестановку меток y / перестановку позиций;
2. guard'ы: доки 256 токенов (y(p) существует для p=0..127); den==0 в ACF → abort;
3. каскад: все метрики float; None (spearman) → 0.0;
4. артефакт — dump_json_atomic(payload, OUT);
5. контроли печатаются ПЕРВЫМИ, нарушение → ABORT без вердиктов;
6. сиды: 11 (нуль A), 1100+doc_idx (перестановки B/C/D), 3 (контроль 1);
7. Spearman/перестановочный p — из prism/nulls_and_stats (правило 16.11).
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
from prism.core.nulls_and_stats import spearman  # noqa: E402

JC = {6: "/data/stage/jc_a/exp27b_jcache_L6.pt",
      12: "/data/stage/jc_a/exp27b_jcache_L12.pt",
      18: "/data/stage/jc_a/exp27b_jcache_L18.pt",
      19: "/data/stage/jc_b/exp27b_jcache_L19.pt",
      22: "/data/stage/jc_b/exp27b_jcache_L22.pt",
      23: "/data/stage/jc_b/exp27b_jcache_L23.pt"}
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
EMBED_PATH = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
EMBED_KEY = "model.language_model.embed_tokens.weight"
OUT = os.path.join(ROOT, "results/_audit_checks/at0_11_answer_path.json")
LAYERS = [6, 12, 18, 19, 22, 23]
S = 128
B = 200
MAXDOCS = int(os.environ.get("AT11_MAXDOCS", "32"))
SMOKE_LAYERS = os.environ.get("AT11_LAYERS", "")
if SMOKE_LAYERS:
    LAYERS = [int(x) for x in SMOKE_LAYERS.split(",")]


def load_e():
    from safetensors import safe_open
    with safe_open(EMBED_PATH, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float()


def h_series(ck, dom, si):
    """H-серия [128,1024] в позиционном порядке p=0..127: key t = 127-p."""
    return np.stack([np.asarray(ck["H"][(dom, si, 127 - p)], dtype=np.float32)
                    for p in range(S)], axis=0)


def pooled_acf(series, kmax, kmin=1):
    """series: dict key -> [S]; ACF(k) = Σd Σp x·x_k / Σd Σp x² (конвенция AT0_10)."""
    xs = list(series.values())
    den = float(sum(float((x ** 2).sum()) for x in xs))
    if den <= 0.0:
        raise ZeroDivisionError("pooled_acf: den==0")
    out = {}
    for k in range(kmin, kmax + 1):
        num = float(sum(float((x[:S - k] * x[k:]).sum()) for x in xs))
        out[k] = num / den
    return out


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
    print(f"# AT0_11 r1: {nd} docs, layers {LAYERS}, B={B}" + (" [SMOKE]" if smoke else ""), flush=True)

    E = load_e()
    V, D = E.shape
    print(f"# E: {tuple(E.shape)} (V={V}, D={D}, {E.numel() * 4 / 1e6:.0f} MB)", flush=True)

    cks = {}
    for L in LAYERS:
        cks[L] = torch.load(JC[L], map_location="cpu", weights_only=False, mmap=True)

    # ---------- КОНТРОЛЬ 2: пул ----------
    ck23 = cks[23]
    u128 = torch.tensor([int(t) for t in ck23["U128"]])
    u128_np = u128.numpy()
    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = hashlib.sha256(blob).hexdigest()[:12]
    pool_ok = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    print(f"=== CONTROL 2 (pool): pool_fp 4/4 = {pool_ok} {rebuilt}", flush=True)

    # ---------- КОНТРОЛЬ 1: пайплайн (100 ключей L23) ----------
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
    print(f"=== CONTROL 1 (pipeline): max|softmax(H_L23@E^T)[U128] - P128_RAW| = "
          f"{pipe_max:.2e} (gate <= 1e-5: {'OK' if pipe_max <= 1e-5 else 'ABORT'})", flush=True)

    # ---------- основной проход ----------
    A_m, A_marg, A_top1 = {L: [] for L in LAYERS}, {L: [] for L in LAYERS}, {L: [] for L in LAYERS}
    A_null = {L: [] for L in LAYERS}
    B_rho, B_C, B_rho_null, B_C_null = [], [], [], []
    D_rho, D_null = [], []
    mass_pool = {L: {} for L in LAYERS}          # L -> dom:si -> [S] mass128
    mass23_shuf = []                              # [nd][B][S] — переставленные mass (для C-нулей)
    rank_series_L23 = {}                          # dom:si -> [S] entropic rank по p
    ranks_p127 = {L: [] for L in LAYERS}
    ce_all = []
    ssq_row127 = []                                  # (P(127)_d)^2.mean() по докам — для std null A
    m23_by_doc = []                                  # m_23(p) — вероятность истинного токена (пре-рег B/D)
    rngA = np.random.default_rng(11)

    for doc_idx, (dom, si, ids) in enumerate(docs):
        y_np = ids[1:S + 1]                       # y(p) = ids[p+1]
        _y_t = torch.from_numpy(y_np)
        p_vec = np.arange(S, dtype=np.float64)
        dkey = f"{dom}:{si}"
        m_23 = None
        for L in LAYERS:
            H = h_series(cks[L], dom, si)         # [128, 1024]
            Z = (torch.from_numpy(H) @ E.T).numpy()  # [128, V] f32
            lse = np.logaddexp.reduce(Z, axis=1)  # [128]
            z_y = Z[np.arange(S), y_np]              # [128]: logit(y(p)) на позиции p
            m = np.exp(z_y - lse)
            Zm = Z.copy()
            Zm[np.arange(S), y_np] = -np.inf
            marg = z_y - Zm.max(axis=1)
            top1 = (Z.argmax(axis=1) == y_np).astype(float)
            mass = np.exp(Z[:, u128_np] - lse[:, None]).sum(axis=1)
            mass_pool[L][dkey] = mass
            if L == 23:
                ce = -np.log(np.clip(m, 1e-30, None))
                ce_all.append(ce)
                m_23 = m
                P127 = np.exp(Z[127, :] - lse[127])
                ssq_row127.append(float((P127 ** 2).sum()) / V)
            A_m[L].append(float(m[-1]))
            A_marg[L].append(float(marg[-1]))
            A_top1[L].append(float(top1[-1]))
            # нуль A: 200 случайных y' != y из того же P(127)
            tok = rngA.integers(0, V, size=B)
            tok = np.where(tok == y_np[-1], (tok + 1) % V, tok)
            A_null[L].extend(np.exp(Z[127, tok] - lse[127]))
        # блок F: RANKS (t = 127-p; p=127 -> t=0)
        for L in LAYERS:
            r = cks[L]["RANKS"][(dom, si, 0)]
            ranks_p127[L].append(float(r[0]))
        rank_series_L23[dkey] = np.array(
            [float(cks[23]["RANKS"][(dom, si, 127 - p)][0]) for p in range(S)])
        # d23: отклонение от базы дока (L23)
        H23 = h_series(cks[23], dom, si)
        d23 = np.linalg.norm(H23 - H23.mean(axis=0, keepdims=True), axis=1)
        # --- перестановки: одна последовательность pi на док (B/C/D) ---
        rng_d = np.random.default_rng(1100 + doc_idx)
        mass23 = mass_pool[23][dkey]
        shuf_b = np.empty((B, S), dtype=np.float32)
        for b in range(B):
            pi = rng_d.permutation(S)
            shuf_b[b] = mass23[pi]
            if m_23 is not None:
                m_lab = m_23[pi]                  # P(p)[y(pi(p))] — та же Z, метки переставлены (пре-рег)
                rho_p = spearman(m_lab, p_vec)
                B_rho_null.append(0.0 if rho_p is None else rho_p)
                B_C_null.append(float(m_lab[120:128].mean() - m_lab[0:8].mean()))
                D_null.append(abs(spearman(m_23, d23[pi]) or 0.0))
        mass23_shuf.append(shuf_b)
        # наблюдаемые B/D — по m_23 (пре-рег), НЕ по mass128 (р1-дефект исправлен в r2)
        if m_23 is not None:
            B_rho.append(0.0 if spearman(m_23, p_vec) is None else float(spearman(m_23, p_vec)))
            B_C.append(float(m_23[120:128].mean() - m_23[0:8].mean()))
            D_rho.append(0.0 if spearman(m_23, d23) is None else float(spearman(m_23, d23)))
        m23_by_doc.append(None if m_23 is None else [float(x) for x in m_23])
        print(f"# doc {doc_idx} {dkey} done ({time.time() - t0:.0f}s)", flush=True)

    # ---------- C: пул-ACF mass128 (obs и null) ----------
    C_acf_obs = {}
    for L in LAYERS:
        C_acf_obs[L] = pooled_acf(mass_pool[L], 8)
    C_null = []
    for b in range(B):
        series_b = {i: mass23_shuf[i][b] for i in range(nd)}
        C_null.append(max(pooled_acf(series_b, 8).values()))
    C_null = np.asarray(C_null, dtype=np.float64)
    C_obs_max = max(C_acf_obs[23].values())

    # ---------- контроли 3-5 ----------
    invV = 1.0 / V
    ctrl3 = float(np.mean(A_null[23]))
    var_null = float(np.mean(ssq_row127)) - invV ** 2
    std_mean = float(np.sqrt(max(var_null, 0.0) / B))
    ctrl3_ok = abs(ctrl3 - invV) <= 4.0 * std_mean
    ctrl4 = float(np.median(np.concatenate(ce_all))) if ce_all else float("nan")
    ctrl5 = float(np.median(B_C_null))
    print(f"=== CONTROL 3 (null A mean L23): {ctrl3:.2e} vs 1/V={invV:.2e} "
          f"(gate |mean-1/V|<=4*std, std={std_mean:.2e}: {'OK' if ctrl3_ok else 'ABORT'})", flush=True)
    print(f"=== CONTROL 4 (median CE L23): {ctrl4:.3f} (gate [0.3, 20]: "
          f"{'OK' if 0.3 <= ctrl4 <= 20 else 'ABORT'})", flush=True)
    print(f"=== CONTROL 5 (median C_null): {ctrl5:.4f} (gate [-0.05, 0.05]: "
          f"{'OK' if -0.05 <= ctrl5 <= 0.05 else 'ABORT'})", flush=True)

    controls = {"pipeline_maxdiff": pipe_max, "pipeline_gate": 1e-5,
                "pool_fp": rebuilt, "pool_fp_match": pool_ok,
                "nullA_mean_L23": ctrl3, "nullA_invV": invV, "nullA_std_mean": std_mean,
                "nullA_gate": "|mean - 1/V| <= 4*std_mean",
                "ce_median_L23": ctrl4, "ce_gate": [0.3, 20.0],
                "Cnull_median": ctrl5, "Cnull_gate": [-0.05, 0.05]}
    gates_ok = (pipe_max <= 1e-5 and pool_ok and ctrl3_ok
                and 0.3 <= ctrl4 <= 20 and -0.05 <= ctrl5 <= 0.05)
    if not gates_ok or smoke:
        payload = {"experiment": "AT0_11", "machine": "AT0_11", "machine_subrevision": "r1",
                   "prereg": "docs/dynamic/TZ_AT0_11_answer_path.md",
                   "status": "ABORT" if not gates_ok else "SMOKE",
                   "controls": controls, "n_docs": nd, "layers": LAYERS,
                   "duration_s": float(time.time() - t0)}
        dump_json_atomic(payload, OUT)
        print(f"ARTEFAKT: {OUT} (status={payload['status']}, вердиктов нет)", flush=True)
        if not gates_ok:
            print("ABORT: контрольный гейт не пройден — вердиктов нет", flush=True)
            sys.exit(2)
        print("AT0_11_SMOKE_DONE", flush=True)
        return

    # ---------- вердикты ----------
    # A
    A_out = {}
    for L in LAYERS:
        null_arr = np.asarray(A_null[L], dtype=np.float64)
        A_out[L] = {"m_mean": float(np.mean(A_m[L])), "m_null_p99": float(np.percentile(null_arr, 99)),
                    "marg_mean": float(np.mean(A_marg[L])),
                    "top1_frac": float(np.mean(A_top1[L])),
                    "null_mean": float(np.mean(null_arr)), "n_docs": nd}
    vA = ("DEPTH_GRADIENT"
          if (A_out[23]["m_mean"] > A_out[23]["m_null_p99"]
              and A_out[23]["m_mean"] - A_out[6]["m_mean"] > 0) else "NO_DEPTH_GRADIENT")
    # B
    rho_pooled = float(np.mean(B_rho))
    C_pooled = float(np.mean(B_C))
    C_null_arr = np.asarray(B_C_null, dtype=np.float64)
    rho_null_arr = np.asarray(B_rho_null, dtype=np.float64)
    p_rho = float(np.mean(np.abs(rho_null_arr) >= abs(rho_pooled)))  # TZ §3: доля |ρ_null| >= |ρ_obs| (двусторонний)
    vB = ("APPROACH_END" if (C_pooled > float(np.percentile(C_null_arr, 99))
                             and rho_pooled > 0 and p_rho < 0.05)
          else "RECEDING_END" if (C_pooled < float(np.percentile(C_null_arr, 1))
                                  and rho_pooled < 0) else "STATIONARY_END")
    per_domain = {}
    for dom in sorted(pool["input_ids"]):
        idxs = [i for i, (d, s, _) in enumerate(docs) if d == dom]
        per_domain[dom] = {"rho": float(np.mean([B_rho[i] for i in idxs])),
                           "C": float(np.mean([B_C[i] for i in idxs])),
                           "m_end": float(np.mean([A_m[23][i] for i in idxs]))}
    # D
    rho_D_pooled = float(np.mean(D_rho))
    D_null_arr = np.asarray(D_null, dtype=np.float64)
    sign_ok = int(sum(1 for r in D_rho if (r > 0 and rho_D_pooled > 0) or (r < 0 and rho_D_pooled < 0)))
    vD = ("DISTANCE_CORRELATED"
          if (abs(rho_D_pooled) > float(np.percentile(D_null_arr, 99)) and sign_ok >= 24)
          else "NO_LINK")
    # C
    vC = ("BASIS_DYNAMIC" if C_obs_max > float(np.percentile(C_null, 99))
          else "BASIS_STATIONARY")
    # E
    ce_concat = np.concatenate(ce_all)
    win_bounds = [(0, 16), (16, 64), (64, 112), (112, 128)]
    # ce_all[i] — вектор CE [S] дока i
    E_out = {"windows": {}, "per_domain": {}, "median": float(np.median(ce_concat)),
             "p90": float(np.percentile(ce_concat, 90)), "mean": float(np.mean(ce_concat))}
    for (a, b) in win_bounds:
        E_out["windows"][f"{a}-{b}"] = float(np.mean([ce_all[i][a:b].mean() for i in range(nd)]))
    for dom in sorted(pool["input_ids"]):
        idxs = [i for i, (d, s, _) in enumerate(docs) if d == dom]
        E_out["per_domain"][dom] = {f"{a}-{b}": float(np.mean([ce_all[i][a:b].mean() for i in idxs]))
                                    for (a, b) in win_bounds}
    # F
    F_out = {"ranks_p127_per_layer": {L: float(np.mean(ranks_p127[L])) for L in LAYERS},
             "acf_entropic_L23": {str(k): float(v) for k, v in pooled_acf(rank_series_L23, 8).items()}}

    verdicts = {"A_depth": vA, "B_positional": vB, "C_basis": vC, "D_distance": vD}
    print("=== РЕЗУЛЬТАТ ===", flush=True)
    for L in LAYERS:
        print(f"L{L}: m(127)={A_out[L]['m_mean']:.5f} null_p99={A_out[L]['m_null_p99']:.5f} "
              f"top1={A_out[L]['top1_frac']:.2f} marg={A_out[L]['marg_mean']:.3f}", flush=True)
    print(f"B: rho={rho_pooled:.3f} (p={p_rho:.4f}) C={C_pooled:.5f} "
          f"(null_p99={np.percentile(C_null_arr, 99):.5f}) -> {vB}", flush=True)
    print(f"C: max ACF23={C_obs_max:.4f} (null_p99={np.percentile(C_null, 99):.4f}) -> {vC}", flush=True)
    print(f"D: rho={rho_D_pooled:.3f} (null_p99={np.percentile(D_null_arr, 99):.3f}) "
          f"sign {sign_ok}/32 -> {vD}", flush=True)
    print(f"A: {vA} | E: median CE={E_out['median']:.3f}", flush=True)

    payload = {
        "experiment": "AT0_11", "machine": "AT0_11", "machine_subrevision": "r2",
        "prereg": "docs/dynamic/TZ_AT0_11_answer_path.md",
        "status": "ok", "n_docs": nd, "layers": LAYERS, "B": B,
        "seeds": {"nullA": 11, "permutations": "1100+doc_idx", "pipeline_control": 3},
        "pool_fp": rebuilt, "controls": controls,
        "block_A": {"per_layer": A_out, "verdict": vA,
                    "rule": "DEPTH_GRADIENT: mean(m_L23) > p99(null L23) И mean(m_L23)-mean(m_L6) > 0"},
        "block_B": {"rho_pooled": rho_pooled, "rho_pvalue_permut": p_rho, "C_pooled": C_pooled,
                    "C_null_p99": float(np.percentile(C_null_arr, 99)),
                    "C_null_p1": float(np.percentile(C_null_arr, 1)),
                    "per_doc_rho": [float(x) for x in B_rho], "per_doc_C": [float(x) for x in B_C],
                    "per_domain": per_domain, "verdict": vB,
                    "observable": "m_23(p) — вероятность истинного токена (пре-рег; r1 ошибочно mass128)",
                    "rule": "APPROACH_END: C > p99(C_null) И rho > 0 И permut p < 0.05"},
        "block_C": {"acf_L23_obs": {str(k): float(v) for k, v in C_acf_obs[23].items()},
                    "acf_obs_per_layer": {str(L): {str(k): float(v) for k, v in c.items()}
                                          for L, c in C_acf_obs.items()},
                    "max_acf_obs": float(C_obs_max), "null_p99": float(np.percentile(C_null, 99)),
                    "verdict": vC, "rule": "BASIS_DYNAMIC: max ACF_23(1..8) > p99(null)"},
        "block_D": {"rho_pooled": rho_D_pooled, "per_doc": [float(x) for x in D_rho],
                    "null_p99_abs": float(np.percentile(D_null_arr, 99)),
                    "sign_match": sign_ok, "verdict": vD,
                    "observable": "m_23(p) vs d_23(p) (пре-рег; r1 ошибочно mass128)",
                    "rule": "DISTANCE_CORRELATED: |rho| > p99(|null|) И sign в >= 24/32 доках",
                    "confound": "D не разделяет «отклонение -> уверенность» и общий причинник"},
        "block_E": E_out,
        "block_F": F_out,
        "m23_by_doc": m23_by_doc,
        "verdicts": verdicts,
        "duration_s": float(time.time() - t0),
        "caveats": [
            "r1-исполнение (маш. r1): наблюдаемые B/D ошибочно по mass128 (нули — по m_23) — "
            "вердикты B/D r1 недействительны; r2 — по пре-рег m_23 (правила не менялись)",
            "prefill (чтение), не generation: «траектория решения» в generation — отдельно",
            "истинный токен = continuation текста (не QA), кроме math-домена",
            "P128-инвариантность по слоям — по дизайну (readout L23); mass128_l — новый наблюдаемый"],
        "marker": "AT0_11_DONE"}
    dump_json_atomic(payload, OUT)
    print(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_11_DONE", flush=True)


if __name__ == "__main__":
    main()
