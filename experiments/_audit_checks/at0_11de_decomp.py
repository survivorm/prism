#!/usr/bin/env python3
"""AT0_11de — «Конфиденция на собственном базисе + декомпозиция ссылки D».

Блок D (AT0_11d): t128_L(p) = sum top-128 softmax(H_L(p)@E.T) — концентрация
  уверенности модели на СВОЁМ базисе (не фиксированный U128 частот корпуса):
  d1 depth-кривая (отчёт), d2 pooled ACF(1..8) L23 vs перестановочный нуль,
  d3 per-doc Spearman rho(t128_L23, p) vs нуль.
Блок E (AT0_11e): декомпозиция ссылки D (AT0_11 r2: NO_LINK, rho 0.069):
  x1(p) = ||d_vec(p)||, x2(p) = cos(d_vec(p), u_dom) (u_dom — доминантный
  сингулярный вектор всех отклонений от лунки; диск-только), y(p) = m_23(p);
  per-doc Spearman-частные корреляции r1 = rho(y,x1|x2), r2 = rho(y,x2|x1).
Disk-only: кэши E-27b (jc_a/jc_b) + таблица E из safetensors; ноль форвардов.

Пре-рег: docs/dynamic/TZ_AT0_11de_decomp.md (r1).
Конвенции: AT0_11 (h_series, y(p)=ids[p+1], pooled_acf, null-поток
1100+doc_idx, контроли C1/C2) + AT0_11c (один поток нулей на док на все блоки).

Запуск (только так):
  setsid nohup ./run_one.sh at0_11de "python3 experiments/trackio_run.py at0_11de_decomp_r1 \
      --rev r1 --seed 11 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_11de_decomp.py" < /dev/null &

Смоук: AT11DE_MAXDOCS=2 AT11DE_LAYERS=19,22 (блок D — 2 слоя; блок E и C3
всегда по L23 — эталон AT0_11).

Само-аудит (AGENTS.md):
1. одна статистика на обеих сторонах: d2 — pooled_acf(t128) vs pooled_acf(t128[pi]);
   d3 — spearman(t128, p) vs spearman(t128[pi], p); E — partial(y, x1|x2) vs
   partial(y[pi], x1|x2) (x1/x2 фиксированы);
2. guard'ы: доки 256 токенов; den==0 в ACF -> abort; вырожденная частная
   (|rho_x1x2|>0.95) -> 0.0 + count;
3. каскад: все метрики float; None (spearman) -> 0.0;
4. артефакт — dump_json_atomic(payload, OUT);
5. контроли C1-C2 печатаются ПЕРВЫМИ (до цикла), C3-C6 после цикла;
   нарушение -> ABORT без вердиктов;
6. сиды: 1100+doc_idx (нули D+E, общий поток на док), 3 (контроль C1);
7. u_dom — SVD, детерминированно; знак u_dom инвариантен для всех вердиктов
   (вердикты по |mean r| и |x2|).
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
AT011 = os.path.join(ROOT, "results/_audit_checks/at0_11_answer_path.json")
EMBED_PATH = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
EMBED_KEY = "model.language_model.embed_tokens.weight"
OUT = os.path.join(ROOT, "results/_audit_checks/at0_11de_decomp.json")
LAYERS = [6, 12, 18, 19, 22, 23]  # слои блока D (env AT11DE_LAYERS)
S = 128
B = 200
MAXDOCS = int(os.environ.get("AT11DE_MAXDOCS", "32"))
SMOKE_LAYERS = os.environ.get("AT11DE_LAYERS", "")
if SMOKE_LAYERS:
    LAYERS = [int(x) for x in SMOKE_LAYERS.split(",")]
L23 = 23  # блок E, d2/d3, C3 и C6 — всегда L23 (readout/эталон AT0_11)
d_layers = sorted(set(LAYERS) | {L23})  # t128 считается и по ним


def load_e():
    from safetensors import safe_open
    with safe_open(EMBED_PATH, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float()


def h_series(ck, dom, si):
    """H-серия [128,1024] в позиционном порядке p=0..127: key t = 127-p (AT0_11)."""
    return np.stack([np.asarray(ck["H"][(dom, si, 127 - p)], dtype=np.float32)
                    for p in range(S)], axis=0)


def pooled_acf(series, kmax, kmin=1):
    """series: dict key -> [S]; ACF(k) = S_d S_p x*x_k / S_d S_p x^2 (конв. AT0_10)."""
    xs = list(series.values())
    den = float(sum(float((x ** 2).sum()) for x in xs))
    if den <= 0.0:
        raise ZeroDivisionError("pooled_acf: den==0")
    out = {}
    for k in range(kmin, kmax + 1):
        num = float(sum(float((x[:S - k] * x[k:]).sum()) for x in xs))
        out[k] = num / den
    return out


def meanranks(v):
    """Mean-ranks (алгоритм prism/nulls_and_stats.spearman, без scipy)."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    o = np.argsort(v, kind="stable")
    r = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and v[o[j + 1]] == v[o[i]]:
            j += 1
        r[o[i:j + 1]] = np.mean(np.arange(i, j + 1)) + 1.0
        i = j + 1
    return r


def pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def partial_spearman(y, x1, x2, deg_thresh=0.95):
    """Spearman-частные: (r1=rho(y,x1|x2), r2=rho(y,x2|x1), degenerate).
    Ранги (mean-ranks) -> Пирсону-частные (TZ §3). Вырожденность:
    |rho_p(x1,x2)| > 0.95 -> (0.0, 0.0, True)."""
    ry, rx1, rx2 = meanranks(y), meanranks(x1), meanranks(x2)
    r_yx1, r_yx2, r_x1x2 = pearson(ry, rx1), pearson(ry, rx2), pearson(rx1, rx2)
    if abs(r_x1x2) > deg_thresh:
        return 0.0, 0.0, True
    den1 = np.sqrt(max((1.0 - r_yx2 ** 2) * (1.0 - r_x1x2 ** 2), 0.0))
    den2 = np.sqrt(max((1.0 - r_yx1 ** 2) * (1.0 - r_x1x2 ** 2), 0.0))
    r1 = 0.0 if den1 < 1e-12 else (r_yx1 - r_yx2 * r_x1x2) / den1
    r2 = 0.0 if den2 < 1e-12 else (r_yx2 - r_yx1 * r_x1x2) / den2
    return float(r1), float(r2), False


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
    print(f"# AT0_11de r1: {nd} docs, D-layers {LAYERS}, E on L{L23}, B={B}"
          + (" [SMOKE]" if smoke else ""), flush=True)

    E = load_e()
    V, D = E.shape
    print(f"# E: {tuple(E.shape)} (V={V}, D={D}, {E.numel() * 4 / 1e6:.0f} MB)", flush=True)

    cks = {}
    for L in set(LAYERS) | {L23}:
        cks[L] = torch.load(JC[L], map_location="cpu", weights_only=False, mmap=True)

    # ---------- КОНТРОЛЬ 2: пул (первым, до основного прохода) ----------
    ck23 = cks[L23]
    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = hashlib.sha256(blob).hexdigest()[:12]
    pool_ok = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    print(f"=== CONTROL 2 (pool): pool_fp 4/4 = {pool_ok} {rebuilt}", flush=True)

    # ---------- КОНТРОЛЬ 1: пайплайн (100 ключей L23) ----------
    u128 = torch.tensor([int(t) for t in ck23["U128"]])
    _u128_np = u128.numpy()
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
    p_vec = np.arange(S, dtype=np.float64)
    t128_pool = {L: {} for L in d_layers}        # L -> dom:si -> [S]
    shuf_t128 = []                              # [nd][B][S] — переставленные t128_L23 (нуль d2/d3)
    y23_by_doc = []                            # [nd][S] — m_23 (цель E + C3)
    x1_by_doc = []                             # [nd][S] — ||d_vec|| (идентично d23 AT0_11)
    dvec_by_doc = []                           # [nd][S][1024] — отклонения (для u_dom)
    rho_x1y_obs = []                           # per-doc spearman(x1, y) — C3 provenance

    for doc_idx, (dom, si, ids) in enumerate(docs):
        if len(ids) != 2 * S:
            raise ValueError(f"doc {dom}:{si}: len(ids)={len(ids)} != {2*S}")
        y_np = ids[1:S + 1]                     # y(p) = ids[p+1]
        dkey = f"{dom}:{si}"
        rng_d = np.random.default_rng(1100 + doc_idx)

        # t128: по всем запрошенным слоям Д-блока + всегда L23 (d2/d3/C6 —
        # a-priori readout-слой, TZ §2/§4; ref для d2/d3 не зависит от LAYERS)
        # f64 на всю цепь: lse в f32 округляется ~3e-5 на крупных логитах —
        # сумма top-128 (математически <= 1.0) уходит > 1.0 + 1e-6 (C4)
        dkey = f"{dom}:{si}"
        for L in d_layers:
            H = h_series(cks[L], dom, si)       # [128, 1024]
            Z64 = (torch.from_numpy(H) @ E.T).double().numpy()  # [128, V] f64
            lse = np.logaddexp.reduce(Z64, axis=1)              # f64
            # top-128 по логитам = top-128 по softmax (монотонно):
            # np.partition(Z, V-128) -> последние 128 столбцов = 128 МАКСИМАЛЬНЫХ
            # (argpartition с kth=0 дал бы МИНИМАЛЬНЫЕ — r1-дефект, исправлен)
            Pt = np.partition(Z64, V - 128, axis=1)[:, V - 128:]
            t128 = np.exp(Pt - lse[:, None]).sum(axis=1)
            t128_pool[L][dkey] = t128

        # L23: y = m_23, x1 = ||d_vec|| (блок E + C3)
        H23 = h_series(cks[L23], dom, si)
        Z23 = (torch.from_numpy(H23) @ E.T).numpy()
        lse23 = np.logaddexp.reduce(Z23, axis=1)
        y = np.exp(Z23[np.arange(S), y_np] - lse23)
        dvec = H23 - H23.mean(axis=0, keepdims=True)
        x1 = np.linalg.norm(dvec, axis=1)
        y23_by_doc.append(y)
        x1_by_doc.append(x1)
        dvec_by_doc.append(dvec)
        rho_x1y_obs.append(0.0 if spearman(x1, y) is None else float(spearman(x1, y)))

        # нули блока D: draws 0..199 — перестановки ряда t128_L23 (a-priori слой)
        t128_ref = t128_pool[L23][dkey]
        shuf = np.empty((B, S), dtype=np.float32)
        for b in range(B):
            pi = rng_d.permutation(S)
            shuf[b] = t128_ref[pi]
        shuf_t128.append(shuf)
        print(f"# doc {doc_idx} {dkey} done ({time.time() - t0:.0f}s)", flush=True)

    # ---------- u_dom (блок E): SVD популяционной матрицы отклонений ----------
    M = np.concatenate(dvec_by_doc, axis=0)     # [nd*128, 1024]
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    u_dom = Vt[0].astype(np.float64)            # единичный (SVD)
    x2_by_doc = []
    for i, dvec in enumerate(dvec_by_doc):
        x1v = x1_by_doc[i]
        x2 = np.where(x1v > 1e-8, (dvec @ u_dom) / np.where(x1v > 1e-8, x1v, 1.0), 0.0)
        x2_by_doc.append(x2)
    x2_mean_abs = float(np.mean([abs(v) for x in x2_by_doc for v in x]))

    # ---------- E: частные корреляции (obs + null) ----------
    r1_obs, r2_obs, r1_null, r2_null = [], [], [], []
    n_degenerate = 0
    for i in range(nd):
        r1, r2, deg = partial_spearman(y23_by_doc[i], x1_by_doc[i], x2_by_doc[i])
        r1_obs.append(r1)
        r2_obs.append(r2)
        n_degenerate += int(deg)
        rng_e = np.random.default_rng(1100 + i)
        for _ in range(B):
            rng_e.permutation(S)                # промотать draws 0..199 (нули блока D)
        for _ in range(B):
            pi = rng_e.permutation(S)           # draws 200..399
            r1n, r2n, _ = partial_spearman(y23_by_doc[i][pi], x1_by_doc[i], x2_by_doc[i])
            r1_null.append(r1n)
            r2_null.append(r2n)

    # ---------- d2/d3: ACF и rho (obs + null) — на L23 (a-priori readout-слой) ----------
    ref = L23
    C_acf_obs = {L: pooled_acf(t128_pool[L], 8) for L in d_layers}
    acf_ref = C_acf_obs[ref]
    acf_null = []
    for b in range(B):
        series_b = {i: shuf_t128[i][b] for i in range(nd)}
        acf_null.append(max(pooled_acf(series_b, 8).values()))
    acf_null = np.asarray(acf_null, dtype=np.float64)
    acf_obs_max = float(max(acf_ref.values()))

    rho_obs_doc = []
    rho_null = []
    for i in range(nd):
        rho_obs_doc.append(0.0 if spearman(t128_pool[ref][f"{docs[i][0]}:{docs[i][1]}"],
                                           p_vec) is None
                          else float(spearman(t128_pool[ref][f"{docs[i][0]}:{docs[i][1]}"], p_vec)))
        for b in range(B):
            rho_null.append(0.0 if spearman(shuf_t128[i][b], p_vec) is None
                            else float(spearman(shuf_t128[i][b], p_vec)))
    rho_null = np.asarray(rho_null, dtype=np.float64)
    rho_pooled = float(np.mean(rho_obs_doc))
    p_rho = float(np.mean(np.abs(rho_null) >= abs(rho_pooled)))

    # ---------- d1: depth-кривая (по запрошенным LAYERS; L23 в них при полном прогоне) ----------
    d1_curve = {L: float(np.mean([t128_pool[L][f"{docs[i][0]}:{docs[i][1]}"]
                                  for i in range(nd)])) for L in LAYERS}

    # ---------- контроли 3-6 ----------
    at011 = json.load(open(AT011))
    m23_at011 = at011["m23_by_doc"][:nd]
    per_doc_at011 = at011["block_D"]["per_doc"][:nd]
    c3_prov = []
    for i in range(nd):
        r = spearman(y23_by_doc[i], np.asarray(m23_at011[i], dtype=float))
        c3_prov.append(1.0 if r is None else float(r))
    c3_prov_mean = float(np.mean(c3_prov))
    c3_diff = float(max(abs(a - b) for a, b in zip(rho_x1y_obs, per_doc_at011)))
    print(f"=== CONTROL 3 (provenance AT0_11): mean spearman(m23, AT0_11) = "
          f"{c3_prov_mean:.6f} (gate >= 0.999: {'OK' if c3_prov_mean >= 0.999 else 'ABORT'}); "
          f"max |rho(x1,y) - AT0_11 per_doc| = {c3_diff:.2e} (gate <= 1e-6: "
          f"{'OK' if c3_diff <= 1e-6 else 'ABORT'})", flush=True)

    t128_min = min(float(t.min()) for L in d_layers for t in t128_pool[L].values())
    t128_max = max(float(t.max()) for L in d_layers for t in t128_pool[L].values())
    unif = 128.0 / V
    c4_ok = (t128_min >= unif - 1e-9) and (t128_max <= 1.0 + 1e-6)
    print(f"=== CONTROL 4 (t128 bounds): min={t128_min:.3e} (>= 128/V={unif:.3e}), "
          f"max={t128_max:.3e} (<= 1.0): {'OK' if c4_ok else 'ABORT'}", flush=True)

    u_norm = float(np.linalg.norm(u_dom))
    # C5: гейт mean|x2| — только полный прогон (смоук: 2 дока, гейт неинформативен)
    c5_ok = (abs(u_norm - 1.0) <= 1e-6)
    if not smoke:
        c5_ok = c5_ok and (0.1 <= x2_mean_abs <= 1.0)
    print(f"=== CONTROL 5 (u_dom sanity): ||u_dom||={u_norm:.9f}, mean|x2|="
          f"{x2_mean_abs:.4f} (gate [0.1, 1.0]{' (полный прогон)' if not smoke else ' (смоук: без гейта)'}): "
          f"{'OK' if c5_ok else 'ABORT'}", flush=True)

    c6_val = float(np.mean([t128_pool[L23][f"{docs[i][0]}:{docs[i][1]}"]
                            for i in range(nd)]))   # concentration — на L23 (a-priori)
    c6_ok = c6_val > 0.05
    print(f"=== CONTROL 6 (concentration L23): mean t128_L23 = {c6_val:.5f} "
          f"(gate > 0.05: {'OK' if c6_ok else 'ABORT'})", flush=True)

    controls = {"pipeline_maxdiff": pipe_max, "pipeline_gate": 1e-5,
                "pool_fp": rebuilt, "pool_fp_match": pool_ok,
                "provenance_mean_spearman": c3_prov_mean, "provenance_gate": 0.999,
                "provenance_max_diff_rho": c3_diff, "provenance_gate_diff": 1e-6,
                "t128_min": t128_min, "t128_max": t128_max, "uniform_128V": unif,
                "u_dom_norm": u_norm, "u_dom_mean_abs_cos": x2_mean_abs,
                "t128_L23_mean": c6_val, "ref_layer": int(ref), "concentration_gate": 0.05}
    gates_ok = (pipe_max <= 1e-5 and pool_ok and c3_prov_mean >= 0.999
                and c3_diff <= 1e-6 and c4_ok and c5_ok and c6_ok)
    if not gates_ok or smoke:
        payload = {"experiment": "AT0_11de", "machine": "AT0_11de", "machine_subrevision": "r1",
                   "prereg": "docs/dynamic/TZ_AT0_11de_decomp.md",
                   "status": "ABORT" if not gates_ok else "SMOKE",
                   "controls": controls, "n_docs": nd, "D_layers": LAYERS,
                   "E_layer": L23, "B": B,
                   "duration_s": float(time.time() - t0)}
        dump_json_atomic(payload, OUT)
        print(f"ARTEFAKT: {OUT} (status={payload['status']}, вердиктов нет)", flush=True)
        if not gates_ok:
            print("ABORT: контрольный гейт не пройден — вердиктов нет", flush=True)
            sys.exit(2)
        print("AT0_11DE_SMOKE_DONE", flush=True)
        return

    # ---------- вердикты ----------
    v_d2 = ("TOP128_DYNAMIC" if acf_obs_max > float(np.percentile(acf_null, 99))
            else "TOP128_STATIONARY")
    v_d3 = ("TREND" if (abs(rho_pooled) > float(np.percentile(np.abs(rho_null), 99))
                        and p_rho < 0.05) else "NO_TREND")
    r1_pooled = float(np.mean(r1_obs))
    r2_pooled = float(np.mean(r2_obs))
    r1_null_arr = np.asarray(r1_null, dtype=np.float64)
    r2_null_arr = np.asarray(r2_null, dtype=np.float64)
    norm_link = abs(r1_pooled) > float(np.percentile(np.abs(r1_null_arr), 99))
    dir_link = abs(r2_pooled) > float(np.percentile(np.abs(r2_null_arr), 99))
    if n_degenerate > nd // 2:
        vE = "DEGENERATE"
    elif norm_link and dir_link:
        vE = "BOTH"
    elif norm_link:
        vE = "NORM_ONLY"
    elif dir_link:
        vE = "DIRECTION_ONLY"
    else:
        vE = "NEITHER"

    verdicts = {"d_top128_acf": v_d2, "d_top128_trend": v_d3, "e_decomp": vE}
    print("=== РЕЗУЛЬТАТ ===", flush=True)
    print("d1 curve: " + " ".join(f"L{L}={d1_curve[L]:.5f}" for L in LAYERS)
          + f" (uniform 128/V={unif:.2e})", flush=True)
    print(f"d2: max ACF23={acf_obs_max:.4f} (null_p99={np.percentile(acf_null, 99):.4f}) -> {v_d2}", flush=True)
    print(f"d3: rho_pooled={rho_pooled:.4f} (p={p_rho:.4f}, null_p99="
          f"{np.percentile(np.abs(rho_null), 99):.4f}) -> {v_d3}", flush=True)
    print(f"E: r1(norm|dir)={r1_pooled:.4f} (null_p99={np.percentile(np.abs(r1_null_arr), 99):.4f}), "
          f"r2(dir|norm)={r2_pooled:.4f} (null_p99={np.percentile(np.abs(r2_null_arr), 99):.4f}), "
          f"degenerate {n_degenerate}/{nd} -> {vE}", flush=True)

    payload = {
        "experiment": "AT0_11de", "machine": "AT0_11de", "machine_subrevision": "r1",
        "prereg": "docs/dynamic/TZ_AT0_11de_decomp.md",
        "status": "ok", "n_docs": nd, "D_layers": LAYERS, "E_layer": L23, "B": B,
        "seeds": {"permutations": "1100+doc_idx (D: draws 0..199, E: draws 200..399)",
                  "pipeline_control": 3},
        "pool_fp": rebuilt, "controls": controls,
        "block_d": {
            "ref_layer": int(ref),
            "d1_depth_curve": {str(L): v for L, v in d1_curve.items()},
            "uniform_128_over_V": unif,
            "d2_acf_ref_obs": {str(k): float(v) for k, v in acf_ref.items()},
            "d2_acf_obs_per_layer": {str(L): {str(k): float(v) for k, v in c.items()}
                                     for L, c in C_acf_obs.items()},
            "d2_max_acf_obs": acf_obs_max,
            "d2_null_p99": float(np.percentile(acf_null, 99)),
            "verdict_d2": v_d2,
            "d3_rho_pooled_ref": rho_pooled, "d3_p_twosided": p_rho,
            "d3_null_p99_abs": float(np.percentile(np.abs(rho_null), 99)),
            "d3_per_doc_rho": [float(x) for x in rho_obs_doc],
            "verdict_d3": v_d3,
            "rules": {"d2": "TOP128_DYNAMIC: max ACF_ref(1..8) > p99(perm null) (полный прогон: ref=L23)",
                      "d3": "TREND: |rho| > p99(|null|) И two-sided p < 0.05"},
            "observable": "t128_L(p) = sum top-128 softmax(H_L(p)@E.T) — концентрация "
                          "на СВОЁМ базисе (не фиксированный U128 частот корпуса)"},
        "block_e": {
            "r1_norm_given_dir_pooled": r1_pooled,
            "r2_dir_given_norm_pooled": r2_pooled,
            "r1_null_p99_abs": float(np.percentile(np.abs(r1_null_arr), 99)),
            "r2_null_p99_abs": float(np.percentile(np.abs(r2_null_arr), 99)),
            "r1_per_doc": [float(x) for x in r1_obs],
            "r2_per_doc": [float(x) for x in r2_obs],
            "n_degenerate": int(n_degenerate),
            "u_dom_mean_abs_cos": x2_mean_abs,
            "verdict": vE,
            "rule": "NORM_LINK: |mean r1| > p99(|null r1|); DIRECTION_LINK: |mean r2| > "
                    "p99(|null r2|); > 16 degenerate из 32 -> DEGENERATE",
            "observable": "x1=||d_vec||, x2=cos(d_vec, u_dom), y=m_23; Spearman-частные "
                          "(ранги -> Пирсону-частные); u_dom — доминант. с.в. матрицы "
                          "отклонений (детерминированный SVD; знак u_dom инвариантен "
                          "для |mean r| и |x2|)"},
        "verdicts": verdicts,
        "duration_s": float(time.time() - t0),
        "caveats": [
            "prefill (чтение первых 128 токенов), не generation",
            "полный прогон: ref-слой D-блока = L23 (последний в LAYERS); смоук — последний из LAYERS",
            "u_dom вычислено на тех же данных (описательное подпространство, не внешняя "
            "референсная система); знак u_dom — инвариантен для вердиктов",
            "лунка = среднее дока по позициям (конвенция AT0_9/AT0_11), не внешняя точка",
            "n=128/doc для частных корреляций — ограниченный power: NEITHER = «нет ссылки "
            "выше нуля на этой наблюдаемой», не «ссылки нет в принципе»",
            "AT0_11 r2: NO_LINK (rho 0.069) — E декомпозирует слабую/отсутствующую ссылку",
            "t128 — концентрация softmax, не уверенность в истинном токене (сравнение с "
            "m_23 — через d3/C3, не напрямую)"],
        "marker": "AT0_11DE_DONE"}
    dump_json_atomic(payload, OUT)
    print(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_11DE_DONE", flush=True)


if __name__ == "__main__":
    main()
