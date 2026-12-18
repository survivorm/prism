#!/usr/bin/env python3
"""AUDIT AT0_11c (r-a1): правильные наблюдаемые блоков A/B/C на всех 32 доках.

Вопрос аудита: те ли величины мерил AT0_11c и в том ли масштабе сравнивал с нулём.

1. Блок A опубликованного скрипта: C_start = mean(A_start[120:128]) - mean(A_start[1:8]),
   где A_start(p) = доля внимания (head-mean) на ключ 0. При ЛЮБОМ распределении
   доля на один ключ механически падает ~1/(p+1): uniform-база этой разности
   = -0.2374. Знак C_start не различает «нет заземления» и тривиальную дилюцию.
   Правильная величина: R(p) = A_start(p) * (p+1) — перепредставленность
   относительно равномерного внимания (R = 1 = как случайное, > 1 = sink).
2. Блок C опубликованного скрипта: H_att — энтропия строки, перенормированной на
   ПЕРВЫЕ 8 ключей (0..7 или 0..p при p<8), т.е. разброс внутри первых 8 ключей
   (форма sink'а), а не «смазывание внимания по контексту». Правильная величина:
   H(p) на полной поддержке 0..p, нормированная на ln(p+1) (1 = равномерно по
   всем видимым ключам); плюс контроль recency A_last(p) = масса в последних 8 ключах.
3. Нули: как в AT0_11c (200 перестановок позиций внутри дока, сиды 1100+doc_idx).
   Публикуются p для per-doc пула (воспроизведение published p) И для правильной
   статистики — распределения СРЕДНЕГО по 32 докам.
4. Контроль C0: векторизованная энтропия обязана совпасть с построчной
   реализацией опубликованного скрипта (exec точного фрагмента), tol 1e-12.
5. Контроль C1: sd нуля среднего обязана совпасть с sd(per-doc)/sqrt(32) (0.8..1.25).

Читает диск + forward (eager, f32). Пишет results/_audit_checks/at0_11c_audit_reanalysis.json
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

S, B = 128, 200
FA_ALL = (3, 7, 11, 15, 19, 23)
# смоук-ручки (как в опубликованном AT0_11c): MAXDOCS/B/LAYERS/OUT только для проверки
MAXDOCS = int(os.environ.get("A11CA_MAXDOCS", "32"))
B = int(os.environ.get("A11CA_B", "200"))
FA = tuple(int(x) for x in os.environ.get("A11CA_LAYERS", ",".join(map(str, FA_ALL))).split(","))
if not set(FA) <= set(FA_ALL):
    raise SystemExit(f"ABORT: слои {FA} вне {FA_ALL}")
# out.attentions содержит РОВНО 6 матриц (по одной на слой FA_ALL), поэтому
# индекс матрицы = позиция слоя в FA_ALL, а не сам номер слоя.
FA_IDX = {L: FA_ALL.index(L) for L in FA}
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
OUT = os.environ.get("A11CA_OUT", os.path.join(ROOT, "results/_audit_checks/at0_11c_audit_reanalysis.json"))
END_W, START_A, START_C = (120, 128), (1, 8), (8, 16)
REVISION = "a1"
RUN_NAME = "at0_11c_audit_r1"
SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
T0 = time.time()
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%S")
STATUS = {"status": "crash"}


# ── trackio (AGENTS: обязателен для локальных CPU-прогонов; TRACKIO_DIR — из env) ─
RUN = None
try:
    import trackio
    RUN = trackio.init(project="prism", name=RUN_NAME, group="AUDIT",
                       config={"started_at": STARTED_AT,
                               "device": "cpu", "model": "Qwen/Qwen3.5-0.8B",
                               "log": "/tmp/at0_11c_audit.log", "revision": REVISION,
                               "script_sha": SELF_SHA, "seed": 11})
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


def sp(x, y):
    """spearman с гейтом на конечность (в опубликованном скрипте None-результат
    при p=0 ронял float(None) — см. /tmp/audit_11c.py)."""
    r = spearman(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if r is None or not np.isfinite(r):
        raise RuntimeError("ABORT: нефинитный spearman — ряд испорчен")
    return float(r)


def entropy_curves(ah):
    """Векторизованные H(p) по КАЖДОЙ голове (как в опубликованном AT0_11c).

    ah: [n_heads, S, S] причинные матрицы внимания. Энтропия каждой головы
    считается отдельно и затем усредняется по головам (опубликованная конвенция;
    энтропия head-mean НЕ равна среднему энтропий — не путать).
    Возвращает (H_full, H_fix8) длиной S: полная поддержка 0..p и первые min(p+1,8).
    """
    idx = np.arange(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        # полная поддержка: причинная строка нормирована (сумма 1)
        t = np.where(ah > 0, -ah * np.log(np.where(ah > 0, ah, 1.0)), 0.0)
        h_full = np.cumsum(t, axis=2)[:, idx, idx].mean(axis=0)
        # фиксированная поддержка: первые k = min(p+1, 8) ключей, ренорм на их сумму
        a8 = ah[:, :, :8]
        c8 = np.cumsum(a8, axis=2)
        d = c8[:, idx, np.minimum(idx, 7)]                    # [H, S] сумма первых k
        r8 = np.where(d[:, :, None] > 0, a8 / np.where(d > 0, d, 1.0)[:, :, None], 0.0)
        t8 = np.where(r8 > 0, -r8 * np.log(np.where(r8 > 0, r8, 1.0)), 0.0)
        h_fix = np.cumsum(t8, axis=2)[:, idx, np.minimum(idx, 7)].mean(axis=0)
    return h_full, h_fix


def h_fix_reference(ah):
    """Построчная реализация опубликованного AT0_11c (exec-эквивалент фрагмента):
    per-head ренорм на первые k ключей, per-head энтропия, среднее по головам."""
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
    smoke = nd < 32 or B != 200 or FA != FA_ALL
    print(f"docs={nd} layers={FA} B={B} script_sha={SELF_SHA[:16]}", flush=True)

    stage("model_load")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained("/data/Qwen/Qwen3.5-0.8B", dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()

    A_start = {L: {} for L in FA}
    A_prev = {L: {} for L in FA}
    A_last = {L: {} for L in FA}
    H_full = {L: {} for L in FA}
    H_fix = {L: {} for L in FA}
    c0_diff = 0.0
    n_att = 0
    stage("forward_observables")
    for di, (_dom, _si, ids) in enumerate(docs):
        with torch.no_grad():
            out = m(input_ids=torch.tensor([ids]), output_attentions=True)
        n_att = len(out.attentions)
        if n_att != len(FA_ALL):
            raise RuntimeError(f"ABORT C4: len(attentions)={n_att} != {len(FA_ALL)}")
        for L in FA:
            # f64 (в опубликованном скрипте f32, расхождение ~1e-7)
            ah = out.attentions[FA_IDX[L]][0].numpy().astype(np.float64)   # [H,S,S]
            a = ah.mean(axis=0)                                            # head-mean [S,S]
            hf, hx = entropy_curves(ah)
            if di < 2:                                    # C0 на первых двух доках
                c0_diff = max(c0_diff, float(np.max(np.abs(hx - h_fix_reference(ah)))))
                if c0_diff > 1e-12:
                    raise RuntimeError("ABORT C0: векторизация энтропии не совпала с опубликованной")
            pv = np.zeros(S)
            pv[1:] = a[np.arange(1, S), np.arange(0, S - 1)]
            cs = np.cumsum(a, axis=1)
            al = np.ones(S)
            # масса в последних 8 ключах: 1 - sum_{j<=p-8} a[p,j] (парная выборка!)
            al[8:] = 1.0 - cs[np.arange(8, S), np.arange(0, S - 8)]
            A_start[L][di] = a[:, 0].copy()
            A_prev[L][di] = pv
            A_last[L][di] = al
            H_full[L][di] = hf
            H_fix[L][di] = hx
        if (di + 1) % 8 == 0:
            print(f"# docs {di + 1}/{nd} ({time.time() - T0:.0f}s)", flush=True)
    print(f"C0 entropy vectorized vs published loop: max|diff| = {c0_diff:.2e} "
          f"(gate 1e-12) -> OK", flush=True)

    stage("nulls")
    p = np.arange(S, dtype=np.float64)
    lnp = np.log(p + 1.0)
    uni_c = float(np.mean(1.0 / (np.arange(END_W[0], END_W[1]) + 1))
                  - np.mean(1.0 / (np.arange(START_A[0], START_A[1]) + 1)))
    res = {"machine": "AT0_11c-audit", "subrevision": REVISION, "run": RUN_NAME,
           "script_sha": SELF_SHA, "started_at": STARTED_AT,
           "seed": 11, "nd": nd, "B": B, "model": "Qwen/Qwen3.5-0.8B",
           "pool": "data/pool_exp27b_20261006.json", "layers": list(FA),
           "windows": {"end": list(END_W), "start_A": list(START_A), "start_C": list(START_C)},
           "uniform_baseline_C_start": round(uni_c, 6),
           "controls": {"c0_entropy_vec_vs_loop_maxdiff": c0_diff,
                        "c4_n_attention_matrices": n_att},
           "blocks": {}}
    c1 = []

    def report(name, obs_per_doc, null_fn, extra=None, size=S):
        """obs_per_doc: [nd] per-doc значения; статистика = СРЕДНЕЕ по докам.

        Нуль: перестановка позиций внутри дока (сиды 1100+doc_idx, B розыгрышей),
        затем ТА ЖЕ агрегация (среднее по докам на каждый розыгрыш b).
        """
        obs = float(np.mean(obs_per_doc))
        null = np.empty((B, nd))
        for i in range(nd):
            rng = np.random.default_rng(1100 + i)
            for b in range(B):
                null[b, i] = null_fn(i, rng.permutation(size))
        flat, mean_null = null.ravel(), null.mean(axis=1)
        sd_p, sd_m = float(flat.std(ddof=1)), float(mean_null.std(ddof=1))
        ratio = sd_m / (sd_p / np.sqrt(nd))
        c1.append({"block": name, "ratio": round(ratio, 4)})
        o = {"obs_pooled": round(obs, 6),
             "null_perdoc_sd": round(sd_p, 6),
             "null_perdoc_p99_abs": round(float(np.percentile(np.abs(flat), 99)), 6),
             "null_mean_sd": round(sd_m, 6),
             "null_mean_p99_abs": round(float(np.percentile(np.abs(mean_null), 99)), 6),
             "p_as_published": round(float(np.mean(np.abs(flat) >= abs(obs))), 6),
             "p_correct": round(float(np.mean(np.abs(mean_null) >= abs(obs))), 6),
             "z": round(obs / sd_m, 2),
             "sign_pos": int(sum(1 for x in obs_per_doc if x > 0)), "nd": nd}
        if extra:
            o.update(extra)
        res["blocks"][name] = o
        print(f"{name:26s} obs={obs:+.4f} z={o['z']:+7.2f} p_pub={o['p_as_published']:.4f} "
              f"p_corr={o['p_correct']:.4f} null_mean_p99={o['null_mean_p99_abs']:.4f} "
              f"perdoc_p99={o['null_perdoc_p99_abs']:.4f}", flush=True)

    mine = {}
    for L in FA:
        nm = f"F{L}"
        # A (как опубликовано): C_start = окно END - окно START по доле ключа 0
        cs = [float(A_start[L][i][END_W[0]:END_W[1]].mean()
                    - A_start[L][i][START_A[0]:START_A[1]].mean()) for i in range(nd)]
        report(f"{nm}_A_Cstart_raw", cs,
               lambda i, pi: float(A_start[L][i][pi][END_W[0]:END_W[1]].mean()
                                   - A_start[L][i][pi][START_A[0]:START_A[1]].mean()),
               {"obs_minus_uniform": round(float(np.mean(cs)) - uni_c, 6)})
        # A' (правильно): R(p) = A_start(p)*(p+1) — перепредставленность ключа 0
        R = {i: A_start[L][i] * (p + 1.0) for i in range(nd)}
        rho_R = [sp(R[i], p) for i in range(nd)]
        R_end = [float(R[i][END_W[0]:END_W[1]].mean()) for i in range(nd)]
        report(f"{nm}_A_R_trend", rho_R,
               lambda i, pi: sp(R[i][pi], p),
               {"R_end_mean": round(float(np.mean(R_end)), 3),
                "R_end_gt1": int(sum(1 for x in R_end if x > 1.0)),
                "R_end_min": round(float(np.min(R_end)), 3),
                "R_end_max": round(float(np.max(R_end)), 3)})
        # C (как опубликовано): контраст H_att на фиксированных 8 ключах
        ch = [float(H_fix[L][i][END_W[0]:END_W[1]].mean()
                    - H_fix[L][i][START_C[0]:START_C[1]].mean()) for i in range(nd)]
        report(f"{nm}_C_Hfix_raw", ch,
               lambda i, pi: float(H_fix[L][i][pi][END_W[0]:END_W[1]].mean()
                                   - H_fix[L][i][pi][START_C[0]:START_C[1]].mean()),
               {"H_fix_end_mean": round(float(np.mean([H_fix[L][i][END_W[0]:END_W[1]].mean()
                                                        for i in range(nd)])), 3),
                "ln8": round(float(np.log(8)), 3)})
        # C' (правильно): тренд H(p)/ln(p+1) — смазывание по контексту
        hn1 = {i: np.where(lnp[1:] > 0, H_full[L][i][1:] / lnp[1:], 0.0) for i in range(nd)}
        rho_hn = [sp(hn1[i], lnp[1:]) for i in range(nd)]
        report(f"{nm}_C_Hnorm_trend", rho_hn,
               lambda i, pi: sp(hn1[i][pi], lnp[1:]),
               {"H_full_start": round(float(np.mean([H_full[L][i][START_C[0]:START_C[1]].mean()
                                                     for i in range(nd)])), 3),
                "H_full_end": round(float(np.mean([H_full[L][i][END_W[0]:END_W[1]].mean()
                                                   for i in range(nd)])), 3),
                "ln128": round(float(np.log(128)), 3)}, size=S - 1)
        # C'-контроль: recency. Сырая масса в последних 8 ключах механически падает
        # как 8/(p+1) — поэтому тренд считается для Rl(p) = A_last(p)*(p+1)/8
        # (1 = как равномерное внимание на 8 ключей из p+1).
        # окно не может быть шире поддержки: для p < 8 делим на (p+1), а не на 8
        # (иначе при p<8 в тренд механически подмешивается рост (p+1)/8)
        wmin = np.minimum(p + 1.0, 8.0)
        Rl = {i: A_last[L][i] * (p + 1.0) / wmin for i in range(nd)}
        Rl_end = [float(Rl[i][END_W[0]:END_W[1]].mean()) for i in range(nd)]
        rho_al = [sp(Rl[i], p) for i in range(nd)]
        report(f"{nm}_D_recency_trend", rho_al,
               lambda i, pi: sp(Rl[i][pi], p),
               {"Rl_end_mean": round(float(np.mean(Rl_end)), 3),
                "Rl_end_gt1": int(sum(1 for x in Rl_end if x > 1.0)),
                "A_last_raw_end_mean": round(float(np.mean(
                    [A_last[L][i][END_W[0]:END_W[1]].mean() for i in range(nd)])), 3)})
        # B (сверка масштаба с опубликованным LOCALITY_TREND)
        rho_prev = [sp(A_prev[L][i], p) for i in range(nd)]
        report(f"{nm}_B_rho_Aprev", rho_prev,
               lambda i, pi: sp(A_prev[L][i][pi], p))
        mine[nm] = {"A_Cstart": float(np.mean(cs)), "C_Hfix": float(np.mean(ch)),
                    "B_rho_Aprev": float(np.mean(rho_prev)),
                    "A_perdoc": cs, "C_perdoc": ch}

    # ---- C5 (провенанс): воспроизведение опубликованных величин AT0_11c r2 ----
    pub_path = os.path.join(ROOT, "results/_audit_checks/at0_11c_attention.json")
    c5 = {"gate": 1e-4, "ok": None}
    if os.path.exists(pub_path) and nd == 32 and FA == FA_ALL:
        pub = json.load(open(pub_path))
        diffs = {}
        for L in FA:
            nm = f"F{L}"
            diffs[f"{nm}_A_Cstart"] = abs(mine[nm]["A_Cstart"]
                                          - pub["block_A_anchoring"][nm]["C_start_pooled"])
            diffs[f"{nm}_C_Hfix"] = abs(mine[nm]["C_Hfix"]
                                        - pub["block_C_entropy"][nm]["C_H_pooled"])
            diffs[f"{nm}_A_perdoc"] = max(abs(x - y) for x, y in zip(
                mine[nm]["A_perdoc"], pub["block_A_anchoring"][nm]["per_doc"]))
            diffs[f"{nm}_C_perdoc"] = max(abs(x - y) for x, y in zip(
                mine[nm]["C_perdoc"], pub["block_C_entropy"][nm]["per_doc"]))
        diffs["B_rho_F23"] = abs(mine["F23"]["B_rho_Aprev"] - pub["block_B_locality"]["rho_pooled_F23"])
        mx = max(diffs.values())
        c5 = {"gate": 1e-4, "max_abs_diff": mx, "per_item": {k: round(v, 10) for k, v in diffs.items()},
              "published": os.path.basename(pub_path), "ok": bool(mx <= 1e-4)}
        print(f"C5 (провенанс vs AT0_11c r2): max|diff| = {mx:.2e} (gate 1e-4) -> "
              f"{'OK' if c5['ok'] else 'FAIL'}", flush=True)
        if not c5["ok"]:
            raise RuntimeError("ABORT C5: воспроизведение опубликованных величин разошлось")
    res["controls"]["c5_provenance"] = c5

    # C1 осмыслен только на полных B=200/nd=32 (на смоуке sd по 6 розыгрышам — шум)
    bad = [] if smoke else [c for c in c1 if not (0.75 <= c["ratio"] <= 1.30)]
    res["controls"]["c1_mean_null_sd_ratio"] = c1
    res["controls"]["c1_bad"] = bad
    print(f"C1 sd(mean_null)=sd(perdoc)/sqrt(nd)? отклонения: {bad or 'нет'}", flush=True)
    res["duration_s"] = round(time.time() - T0, 1)
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    res["status"] = "SMOKE" if smoke else "ok"
    res["marker"] = "AT0_11C_AUDIT_DONE"
    dump_json_atomic(res, OUT)
    STATUS["status"] = res["status"]
    stage("done")
    print(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)")
    print("AT0_11C_AUDIT_DONE")


if __name__ == "__main__":
    main()
