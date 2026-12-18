#!/usr/bin/env python3
"""AT0_11c — «Куда модель смотрит»: attention по позициям префилла.

Пре-рег: docs/dynamic/TZ_AT0_11c_attention.md (r2; исходная r1 — в журнале TZ).
Данные: data/pool_exp27b_20261006.json (32 дока, первые 128 токенов) +
модель /data/Qwen/Qwen3.5-0.8B (f32, eager) — forward с output_attentions.
Гибрид: attention есть только в 6 full-attention блоках (0-индексы 3/7/11/15/19/23);
out.attentions возвращает ровно 6 матриц по порядку FA-блоков.

Запуск (только так):
  setsid nohup ./run_one.sh at0_11c "python3 experiments/trackio_run.py at0_11c_attention \
      --rev r2 --seed 11 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_11c_attention.py" < /dev/null &

Само-аудит (AGENTS.md):
1. одна статистика на обеих сторонах: нули A/B/C — перестановки позиций ТУ ЖЕ
   head-средних рядов A_start / A_prev / H_att (ОДИН поток 200 перестановок per doc,
   те же для A/B/C — конвенция AT0_11);
2. контроли (5) печатаются ПЕРВЫМИ после сбора, нарушение → ABORT без вердиктов;
3. каскад: spearman None → 0.0; все метрики float;
4. артефакт — dump_json_atomic;
5. сиды: 1100+doc_idx (перестановки), 3 (контроль 1), B=200, окна [120,127]/[0,7].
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

FA_BLOCKS = (3, 7, 11, 15, 19, 23)      # 0-индексы full-attention блоков
FA_NAMES = ("F3", "F7", "F11", "F15", "F19", "F23")
MODEL = "/data/Qwen/Qwen3.5-0.8B"
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
JC = {19: "/data/stage/jc_b/exp27b_jcache_L19.pt",
      23: "/data/stage/jc_b/exp27b_jcache_L23.pt"}
OUT = os.path.join(ROOT, "results/_audit_checks/at0_11c_attention.json")
S = 128
B = 200
END_W = (120, 128)    # p 120..127 (TZ §1)
START_A_W = (1, 8)    # блок A: p 1..7 (p=0 исключён — A_start(0)=1 структурно, FIX 1)
START_C_W = (8, 16)   # блок C: p 8..15 (фиксированная поддержка 8 ключей, FIX 2)
MAXDOCS = int(os.environ.get("AT11C_MAXDOCS", "32"))
SMOKE_FALAYERS = os.environ.get("AT11C_FALAYERS", "")
FA_IDX = ([int(x) for x in SMOKE_FALAYERS.split(",")] if SMOKE_FALAYERS
          else list(range(len(FA_BLOCKS))))


def main():
    t_start = time.time()
    pool = json.load(open(POOL))
    docs = []
    for dom in sorted(pool["input_ids"]):
        for si, ids in enumerate(pool["input_ids"][dom]):
            docs.append((dom, si, list(ids)[:S]))
    nd = min(MAXDOCS, len(docs))
    smoke = (nd < 32) or (len(FA_IDX) < len(FA_BLOCKS))
    names = [FA_NAMES[i] for i in FA_IDX]
    print(f"# AT0_11c r2: {nd} docs, FA layers {names} (of {list(FA_NAMES)}), B={B}"
          + (" [SMOKE]" if smoke else ""), flush=True)

    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()
    n_heads = m.config.num_attention_heads

    # ---------- сбор: forward по докам ----------
    att = {}      # dkey -> [n_fa, 8, S, S] f32 numpy (в порядке FA_IDX)
    hs = {}       # dkey -> {19: [S,D], 23: [S,D]}
    rowsum_bad = 0.0
    causal_bad = 0.0
    n_att_seen = set()
    mask = np.triu(np.ones((S, S), dtype=bool), k=1)

    for doc_idx, (dom, si, ids) in enumerate(docs[:nd]):
        t0 = time.time()
        dkey = f"{dom}:{si}"
        inp = torch.tensor([ids])
        with torch.no_grad():
            out = m(input_ids=inp, output_attentions=True, output_hidden_states=True)
        a = out.attentions
        n_att_seen.add(len(a))
        if len(a) != len(FA_BLOCKS):
            raise RuntimeError(f"ABORT C4: doc {dkey}: len(attentions)={len(a)} != 6")
        arrs = [a[i].numpy() for i in FA_IDX]  # [8,S,S]
        arrs = [x[0] for x in arrs]
        # контроли 3 (на лету): rowsum и causality
        rs = np.abs(arrs[0].sum(-1) - 1.0).max()
        causal = arrs[0][:, mask].max()
        for x in arrs:
            rs = max(rs, float(np.abs(x.sum(-1) - 1.0).max()))
            causal = max(causal, float(x[:, mask].max()))
        rowsum_bad = max(rowsum_bad, rs)
        causal_bad = max(causal_bad, float(causal))
        att[dkey] = np.stack(arrs, axis=0)
        hs[dkey] = {19: out.hidden_states[19 + 1][0].numpy(),
                    23: out.hidden_states[23 + 1][0].numpy()}
        print(f"# doc {doc_idx} {dkey} done ({time.time() - t0:.0f}s)", flush=True)

    # ---------- наблюдаемые: head-средние A_prev / A_start / H_att ----------
    # A[dkey][l] = (A_prev[S], A_start[S], H_att[S])
    OBS = {}
    for dkey, arrs in att.items():
        per_layer = []
        for li in range(len(arrs)):
            a = arrs[li]                      # [8, S, S]
            A_prev = np.zeros(S)
            A_prev[1:] = a[:, np.arange(1, S), np.arange(0, S - 1)].mean(axis=0)
            A_start = a[:, :, 0].mean(axis=0)
            H = np.zeros(S)
            for p in range(S):
                k = min(p + 1, 8)          # фиксированная поддержка: ключи 0..7 (FIX 2)
                row = a[:, p, :k]          # [n_heads, k]
                row = row / row.sum(axis=1, keepdims=True)   # ренорм
                rr = row.copy()
                rr[row == 0] = 1.0
                H[p] = float((-(rr * np.log(rr)).sum(axis=1)).mean())
            per_layer.append((A_prev, A_start, H))
        OBS[dkey] = per_layer

    nL = len(FA_IDX)
    f23_l = nL - 1   # позиция последнего FA-слоя списка (полный прогон: F23 = блок 23)
    f3_l = 0         # позиция первого FA-слоя списка (полный прогон: F3 = блок 3)

    # ---------- КОНТРОЛИ (печатаются ПЕРВЫМИ; нарушение → ABORT) ----------
    ok = True
    # C4: структура
    c4 = (n_att_seen == {len(FA_BLOCKS)})
    print(f"=== CONTROL 4 (structure): len(attentions)==6 for all docs = {c4} "
          f"(seen: {sorted(n_att_seen)})", flush=True)
    ok &= c4
    # C2: пул
    ck23 = torch.load(JC[23], map_location="cpu", weights_only=False, mmap=True)
    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = hashlib.sha256(blob).hexdigest()[:12]
    pool_ok = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    print(f"=== CONTROL 2 (pool): pool_fp 4/4 = {pool_ok} {rebuilt}", flush=True)
    ok &= pool_ok
    # C1: пайплайн (20 пар (doc, L∈{19,23}), seed 3, все 128 позиций)
    rng1 = np.random.default_rng(3)
    dkeys = [f"{dom}:{si}" for dom, si, _ in docs[:nd]]
    pairs_pool = [(di, L) for di in range(nd) for L in (19, 23)]
    sel = [pairs_pool[i] for i in rng1.choice(len(pairs_pool), min(20, len(pairs_pool)),
                                               replace=False)]
    c1_min = 1.0
    for di, L in sel:
        dkey = dkeys[di]
        ckc = torch.load(JC[L], map_location="cpu", weights_only=False, mmap=True)
        cosmin = 1.0
        for p in range(S):
            h_fwd = hs[dkey][L][p]
            h_ck = np.asarray(ckc["H"][(dkey.split(':')[0], int(dkey.split(':')[1]),
                                       127 - p)], dtype=np.float32)
            c = float(np.dot(h_fwd, h_ck) / (np.linalg.norm(h_fwd) * np.linalg.norm(h_ck)))
            cosmin = min(cosmin, c)
        c1_min = min(c1_min, cosmin)
    c1 = c1_min >= 0.999
    print(f"=== CONTROL 1 (pipeline): min cos over 20 (doc,L) x 128 pos = {c1_min:.8f} "
          f"(gate >= 0.999: {'OK' if c1 else 'ABORT'})", flush=True)
    ok &= c1
    # C3: строки attention
    c3 = (rowsum_bad <= 1e-5) and (causal_bad <= 1e-7)
    print(f"=== CONTROL 3 (rows): max|rowsum-1| = {rowsum_bad:.2e} (<=1e-5), "
          f"max causal leak = {causal_bad:.2e} (<=1e-7) -> {'OK' if c3 else 'ABORT'}",
          flush=True)
    ok &= c3
    # C5: энтропия (фиксированная поддержка: max = ln 8)
    h_f23 = np.concatenate([OBS[k][f23_l][2] for k in OBS])
    h_all = np.concatenate([OBS[k][li][2] for k in OBS for li in range(len(FA_IDX))])
    c5 = (h_all.min() >= 0.0) and (h_all.max() <= np.log(8) + 1e-9) and (h_f23.mean() > 0.2)
    print(f"=== CONTROL 5 (entropy): min = {h_all.min():.4f}, max = {h_all.max():.4f} "
          f"(<= ln(8)={np.log(8):.3f}, фиксированная поддержка), mean H(F23) = "
          f"{h_f23.mean():.4f} (> 0.2) -> {'OK' if c5 else 'ABORT'}", flush=True)
    ok &= c5

    if not ok:
        dump_json_atomic({"machine": "AT0_11c", "machine_subrevision": "r2",
                          "status": "ABORT", "controls": {
                              "C1_pipeline_min_cos": float(c1_min),
                              "C2_pool_ok": bool(pool_ok),
                              "C3_rowsum_max": float(rowsum_bad),
                              "C3_causal_max": float(causal_bad),
                              "C4_structure_ok": bool(c4),
                              "C5_entropy_ok": bool(c5)},
                          "caveat": "контроль нарушен — вердикты не считаются"}, OUT)
        print("AT0_11C_ABORT", flush=True)
        return 2

    # ---------- нули: ОДИН поток 200 перестановок per doc, общие для A/B/C ----------
    # A: C_start^π; C: C_H^π (per FA-слой); B: ρ^π (F23 + F3 отчёт)

    def spearman0(x, y):
        r = spearman(x, y)
        return 0.0 if r is None else float(r)
    null_A = {i: [] for i in range(nL)}     # per FA_IDX-индекс
    null_C = {i: [] for i in range(nL)}
    null_B_f23 = []
    null_B_f3 = []
    obs_A = {i: [] for i in range(nL)}      # per doc C_start
    obs_C = {i: [] for i in range(nL)}
    obs_B_f23, obs_B_f3 = [], []

    for doc_idx, (dom, si, ids) in enumerate(docs[:nd]):
        dkey = f"{dom}:{si}"
        rng = np.random.default_rng(1100 + doc_idx)
        pvec = np.arange(S, dtype=float)
        for i in range(nL):
            a_prev, a_start, H = OBS[dkey][i]
            obs_A[i].append(float(a_start[END_W[0]:END_W[1]].mean()
                                  - a_start[START_A_W[0]:START_A_W[1]].mean()))
            obs_C[i].append(float(H[END_W[0]:END_W[1]].mean()
                                  - H[START_C_W[0]:START_C_W[1]].mean()))
            for b in range(B):
                pi = rng.permutation(S)
                null_A[i].append(float(a_start[pi][END_W[0]:END_W[1]].mean()
                                       - a_start[pi][START_A_W[0]:START_A_W[1]].mean()))
                null_C[i].append(float(H[pi][END_W[0]:END_W[1]].mean()
                                       - H[pi][START_C_W[0]:START_C_W[1]].mean()))
        # B: F23 (вердикт) + F3 (отчёт) — одна перестановка на b, общий поток
        a_prev_23, a_prev_3 = OBS[dkey][f23_l][0], OBS[dkey][f3_l][0]
        obs_B_f23.append(spearman0(a_prev_23, pvec))
        obs_B_f3.append(spearman0(a_prev_3, pvec))
        for b in range(B):
            pi = rng.permutation(S)
            null_B_f23.append(spearman0(a_prev_23[pi], pvec))
            null_B_f3.append(spearman0(a_prev_3[pi], pvec))
        if (doc_idx + 1) % 8 == 0:
            print(f"# nulls done: doc {doc_idx + 1}/{nd} "
                  f"({time.time() - t_start:.0f}s)", flush=True)

    # ---------- агрегации и вердикты ----------
    res = {"machine": "AT0_11c", "machine_subrevision": "r2", "status": "ok",
           "nd": nd, "B": B, "windows": {"END": list(END_W), "START_A": list(START_A_W),
                                         "START_C": list(START_C_W)},
           "fa_layers": names, "n_heads": n_heads,
           "controls": {"C1_pipeline_min_cos": float(c1_min), "C2_pool_ok": True,
                        "C3_rowsum_max": float(rowsum_bad), "C3_causal_max": float(causal_bad),
                        "C4_structure_ok": True, "C5_entropy_min": float(h_all.min()),
                        "C5_entropy_max": float(h_all.max()),
                        "C5_mean_H_F23": float(h_f23.mean())}}
    verdicts = {}
    block_A = {}
    for i, nm in enumerate(names):
        pooled = float(np.mean(obs_A[i]))
        p99 = float(np.percentile(null_A[i], 99))
        block_A[nm] = {"C_start_pooled": round(pooled, 6),
                       "null_p99": round(p99, 6),
                       "per_doc": [round(x, 6) for x in obs_A[i]]}
    vA = "ANCHOR_END" if obs_A[f23_l] and float(np.mean(obs_A[f23_l])) > float(np.percentile(null_A[f23_l], 99)) \
        else "NO_ANCHOR_END"
    # (пул-наблюдаемое = среднее по докам; сравнение с p99 null-пула — TZ §3 A)
    verdicts["A_anchoring"] = vA
    block_B = {}
    rho_f23 = float(np.mean(obs_B_f23))
    p_rho = float(np.mean(np.abs(np.array(null_B_f23)) >= abs(rho_f23)))
    p99_B = float(np.percentile(np.abs(np.array(null_B_f23)), 99))
    vB = "LOCALITY_TREND" if (abs(rho_f23) > p99_B and p_rho < 0.05) else "STATIONARY_LOCALITY"
    block_B = {"rho_pooled_F23": round(rho_f23, 6), "null_p99_abs": round(p99_B, 6),
               "p_twosided": round(p_rho, 6),
               "per_doc_rho": [round(x, 6) for x in obs_B_f23],
               "rho_pooled_F3_report": round(float(np.mean(obs_B_f3)), 6) if obs_B_f3 else None}
    verdicts["B_locality"] = vB
    block_C = {}
    for i, nm in enumerate(names):
        pooled = float(np.mean(obs_C[i]))
        p99 = float(np.percentile(null_C[i], 99))
        block_C[nm] = {"C_H_pooled": round(pooled, 6), "null_p99": round(p99, 6),
                       "per_doc": [round(x, 6) for x in obs_C[i]]}
    vC = "ENTROPY_END" if abs(float(np.mean(obs_C[f23_l]))) > float(np.percentile(null_C[f23_l], 99)) \
        else "STATIONARY_ENTROPY"
    verdicts["C_entropy"] = vC
    # D: по доменам (отчёт только)
    block_D = {}
    for dom in sorted(pool["input_ids"]):
        dd = [k for k in OBS if k.startswith(dom + ":")]
        if not dd:
            continue
        c_start_d = [float(OBS[k][f23_l][1][END_W[0]:END_W[1]].mean()
                            - OBS[k][f23_l][1][START_A_W[0]:START_A_W[1]].mean()) for k in dd]
        rho_d = [spearman0(OBS[k][f23_l][0], np.arange(S, dtype=float)) for k in dd]
        block_D[dom] = {"C_start_F23": round(float(np.mean(c_start_d)), 6),
                        "rho_F23": round(float(np.mean(rho_d)), 6),
                        "n_docs": len(dd)}
    res["block_A_anchoring"] = block_A
    res["block_B_locality"] = block_B
    res["block_C_entropy"] = block_C
    res["block_D_by_domain_report_only"] = block_D
    res["verdicts"] = verdicts
    res["duration_s"] = round(time.time() - t_start, 1)
    res["caveats"] = [
        "6 FA-слоёв (гибрид: 18 linear-слоёв без attention); градиент — по 6 точкам",
        "prefill (первые 128 токенов), не генерация",
        "D — отчёт только (без вердикта)",
        "A/B/C вердикты — на F23 (последний блок = место readout, AT0_11 A)",
        "B (LOCALITY_TREND): знак rho(A_prev, p) согласуется с тривиальной"
        " дилюцией ~1/(p+1) (рост причинного контекста); нуль проверяет наличие"
        " позиционного тренда, но не отделяет дилюцию от семантического ухода"
        " от предыдущего токена; ускорения локальности к концу префилла не"
        " видно (self-review, ревью п.8)"]
    res["marker"] = "AT0_11C_DONE" if not smoke else "AT0_11C_SMOKE_DONE"
    if smoke:
        res["status"] = "SMOKE"
        res["verdicts"] = {}
    dump_json_atomic(res, OUT)
    if smoke:
        print("ARTEFAKT (SMOKE): " + OUT, flush=True)
        print("AT0_11C_SMOKE_DONE", flush=True)
    else:
        print(f"A: {vA} | B: {vB} (rho={rho_f23:.4f}, p={p_rho:.4f}) | C: {vC}",
              flush=True)
        print("ARTEFAKT: " + OUT, flush=True)
        print("AT0_11C_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
