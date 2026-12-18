#!/usr/bin/env python3
"""AUDIT пересчёт калибровки нулей AT0_11 (B/C/D) и AT0_11de (E).

Вопрос аудита: скрипты строят нуль как ПУЛ per-doc значений (32*200),
а статистику сравнивают с ПУЛОВЫМ СРЕДНИМ по докам (32 значения).
Масштабы разные: sd(среднего) = sd(per-doc)/sqrt(32) -> гейт в ~5.7 раз строже.

Что делает: воспроизводит per-doc наблюдённые значения (валидация против
артефакта), строит ТОТ ЖЕ перестановочный нуль (те же сиды), и вычисляет
p-value как для per-doc пула (как в скрипте = воспроизведение published p),
так и для правильной статистики (распределение среднего по 32 докам).

Только чтение с диска, без forward-прогонов. Печатает таблицу.
"""
import json
import sys
import os
import numpy as np

ROOT = "/home/survivor/work/prism"
sys.path.insert(0, ROOT)
import time  # noqa: E402
from prism.core.nulls_and_stats import spearman  # noqa: E402
from tools.artifact_io import dump_json_atomic  # noqa: E402

S, B = 128, 200
JC23 = "/data/stage/jc_b/exp27b_jcache_L23.pt"
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
AT011 = os.path.join(ROOT, "results/_audit_checks/at0_11_answer_path_r2a.json")
AT011DE = os.path.join(ROOT, "results/_audit_checks/at0_11de_decomp.json")
OUT_JSON = os.path.join(ROOT, "results/_audit_checks/at0_11_nullscale.json")


def meanranks(v):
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
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def partial_spearman(y, x1, x2, deg=0.95):
    ry, r1, r2 = meanranks(y), meanranks(x1), meanranks(x2)
    r_yx1, r_yx2, r_12 = pearson(ry, r1), pearson(ry, r2), pearson(r1, r2)
    if abs(r_12) > deg:
        return 0.0, 0.0, True
    d1 = np.sqrt(max((1 - r_yx2 ** 2) * (1 - r_12 ** 2), 0.0))
    d2 = np.sqrt(max((1 - r_yx1 ** 2) * (1 - r_12 ** 2), 0.0))
    return (0.0 if d1 < 1e-12 else (r_yx1 - r_yx2 * r_12) / d1,
            0.0 if d2 < 1e-12 else (r_yx2 - r_yx1 * r_12) / d2, False)


pool = json.load(open(POOL))
docs = []
for dom in sorted(pool["input_ids"]):
    for si, ids in enumerate(pool["input_ids"][dom]):
        docs.append((dom, si, np.asarray(ids, dtype=np.int64)))
nd = len(docs)
a11 = json.load(open(AT011))
m23 = np.asarray(a11["m23_by_doc"], dtype=float)          # [nd, S]
p_vec = np.arange(S, dtype=np.float64)

import torch  # noqa: E402
ck = torch.load(JC23, map_location="cpu", weights_only=False, mmap=True)


def h_series(dom, si):
    return np.stack([np.asarray(ck["H"][(dom, si, 127 - p)], dtype=np.float32)
                     for p in range(S)], axis=0)


H23 = [h_series(d, s) for d, s, _ in docs]
dev = [h - h.mean(axis=0, keepdims=True) for h in H23]
d23 = [np.linalg.norm(x, axis=1) for x in dev]
x1 = [d23[i].copy() for i in range(nd)]
M = np.stack(dev, axis=0).reshape(nd * S, -1)
Vt = np.linalg.svd(M, full_matrices=False)[2]
u_dom = Vt[0].astype(np.float64)
x2 = [np.abs(dev[i] @ u_dom) / np.maximum(np.linalg.norm(dev[i], axis=1), 1e-30)
      for i in range(nd)]
x2 = [dev[i] @ u_dom / np.maximum(np.linalg.norm(dev[i], axis=1), 1e-30) for i in range(nd)]

print(f"# nd={nd}  ||u_dom||={np.linalg.norm(u_dom):.9f}  mean|x2|={np.mean(np.abs(np.concatenate(x2))):.4f}")

# ---------- ОБС (валидация против артефактов) ----------
obs_rho = [float(spearman(m23[i], p_vec)) for i in range(nd)]
obs_C = [float(m23[i][120:128].mean() - m23[i][0:8].mean()) for i in range(nd)]
obs_D = [float(spearman(m23[i], d23[i])) for i in range(nd)]
obs_r1, obs_r2 = [], []
for i in range(nd):
    r1, r2, _ = partial_spearman(m23[i], x1[i], x2[i])
    obs_r1.append(r1)
    obs_r2.append(r2)

b11 = a11["block_B"]
d11 = a11["block_D"]
def maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))
print(f"# ВАЛИДАЦИЯ AT0_11 B: max|ρ_obs - артефакт|      = {maxdiff(obs_rho, b11['per_doc_rho']):.2e}")
print(f"# ВАЛИДАЦИЯ AT0_11 B: max|C_obs - артефакт|      = {maxdiff(obs_C, b11['per_doc_C']):.2e}")
print(f"# ВАЛИДАЦИЯ AT0_11 D: max|ρ_obs - артефакт|      = {maxdiff(obs_D, d11['per_doc']):.2e}")
e11 = json.load(open(AT011DE))["block_e"]
print(f"# ВАЛИДАЦИЯ AT0_11de E: max|r1_obs - артефакт|   = {maxdiff(obs_r1, e11['r1_per_doc']):.2e}")
print(f"# ВАЛИДАЦИЯ AT0_11de E: max|r2_obs - артефакт|   = {maxdiff(obs_r2, e11['r2_per_doc']):.2e}")

# ---------- НУЛЬ (те же сиды/схема, что в скриптах) ----------
nul_rho = np.empty((B, nd))
nul_C = np.empty((B, nd))
nul_D = np.empty((B, nd))
nul_Ds = np.empty((B, nd))   # D: ПОДПИСАННЫЙ нуль (как в AT0_11 B), abs — только при p-value
nul_r1 = np.empty((B, nd))
nul_r2 = np.empty((B, nd))
for i in range(nd):
    rng = np.random.default_rng(1100 + i)
    for b in range(B):
        pi = rng.permutation(S)
        nul_rho[b, i] = spearman(m23[i][pi], p_vec) or 0.0
        nul_C[b, i] = float(m23[i][pi][120:128].mean() - m23[i][pi][0:8].mean())
        nul_D[b, i] = abs(spearman(m23[i], d23[i][pi]) or 0.0)
        nul_Ds[b, i] = spearman(m23[i], d23[i][pi]) or 0.0
        r1, r2, _ = partial_spearman(m23[i][pi], x1[i], x2[i])
        nul_r1[b, i] = r1
        nul_r2[b, i] = r2

RES = {}


def report(name, obs, nul, two_sided=True):
    """obs: скаляр (пуловое среднее); nul: [B, nd] per-doc нули."""
    per_doc_flat = nul.ravel()
    mean_null = nul.mean(axis=1)                     # правильная нулевая распределённость среднего
    tgt = abs(obs) if two_sided else obs
    p_wrong = float(np.mean((np.abs(per_doc_flat) if two_sided else per_doc_flat) >= tgt))
    p_correct = float(np.mean((np.abs(mean_null) if two_sided else mean_null) >= tgt))
    sd_pd = float(per_doc_flat.std(ddof=1))
    sd_mean = float(mean_null.std(ddof=1))
    print(f"{name:26s} obs={obs:+.4f} | null(per-doc) sd={sd_pd:.4f} p99(|.|)={np.percentile(np.abs(per_doc_flat),99):+.4f}"
          f" | null(mean of {nd}) sd={sd_mean:.4f} p99(|.|)={np.percentile(np.abs(mean_null),99):+.4f}"
          f" | p_wrong={p_wrong:.4f} p_CORRECT={p_correct:.4f} z={obs/sd_mean:+.1f}")
    RES[name] = {"obs": round(obs, 6), "null_perdoc_sd": round(sd_pd, 6),
                 "null_perdoc_p99_abs": round(float(np.percentile(np.abs(per_doc_flat), 99)), 6),
                 "null_mean_sd": round(sd_mean, 6),
                 "null_mean_p99_abs": round(float(np.percentile(np.abs(mean_null), 99)), 6),
                 "p_as_published": round(p_wrong, 6), "p_correct": round(p_correct, 6),
                 "z": round(obs / sd_mean, 2)}

print("\n=== AT0_11 (r2a) — пересчёт калибровки ===")
report("B rho(m23,p) pooled", float(np.mean(obs_rho)), nul_rho)
report("B C[end-start] pooled", float(np.mean(obs_C)), nul_C)
report("D rho(m23,d23) pooled [abs-null как в артефакте]", float(np.mean(obs_D)), nul_D)
report("D rho(m23,d23) pooled [signed-null]", float(np.mean(obs_D)), nul_Ds)
print("\n=== AT0_11de (r1) — пересчёт калибровки блока E ===")
report("E r1 (norm|dir)", float(np.mean(obs_r1)), nul_r1)
report("E r2 (dir|norm)", float(np.mean(obs_r2)), nul_r2)

print("\n# published (артефакты): B p_permut=%.4f C_null_p99=%.4f | D p99=%.4f | E r1 p99=%.4f r2 p99=%.4f"
      % (b11["rho_pvalue_permut"], b11["C_null_p99"], d11["null_p99_abs"],
         e11["r1_null_p99_abs"], e11["r2_null_p99_abs"]))
print("# знаки: B %d/32 >0, D %d/32 >0, E r2 %d/32 >0, E r1 %d/32 >0"
      % (sum(1 for r in obs_rho if r > 0), sum(1 for r in obs_D if r > 0),
         sum(1 for r in obs_r2 if r > 0), sum(1 for r in obs_r1 if r > 0)))
RES["_meta"] = {"marker": "AT0_11_NULLSCALE_DONE", "nd": nd, "B": B,
                "validation_maxdiff": {"B_rho": maxdiff(obs_rho, b11["per_doc_rho"]),
                                       "B_C": maxdiff(obs_C, b11["per_doc_C"]),
                                       "D_rho": maxdiff(obs_D, d11["per_doc"]),
                                       "E_r1": maxdiff(obs_r1, e11["r1_per_doc"]),
                                       "E_r2": maxdiff(obs_r2, e11["r2_per_doc"])},
                "signs_pos": {"B": sum(1 for r in obs_rho if r > 0),
                              "D": sum(1 for r in obs_D if r > 0),
                              "E_r2": sum(1 for r in obs_r2 if r > 0),
                              "E_r1": sum(1 for r in obs_r1 if r > 0)},
                "published": {"B_p_permut": b11["rho_pvalue_permut"], "C_null_p99": b11["C_null_p99"],
                              "D_null_p99_abs": d11["null_p99_abs"],
                              "E_r1_p99": e11["r1_null_p99_abs"], "E_r2_p99": e11["r2_null_p99_abs"]},
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
dump_json_atomic(RES, OUT_JSON)
print(f"ARTEFAKT: {OUT_JSON}")
print("AT0_11_NULLSCALE_DONE")
print("AUDIT_RECALC_DONE")
