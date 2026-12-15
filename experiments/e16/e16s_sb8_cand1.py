#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CAND-1 (SB8): кандидаты метрик из docs/E16_metric_candidates.md — ПРОВЕРКА В ДЕЛЕ.

Машина (документ писал со стороны, поэтому фиксируем наши объекты):
  * Q = 4-bit group-wise квантование (bits=4, group=128) той же Qwen3.5-0.8B
    (манифест стора: "bits": 4, "group": 128);
  * «фильтр» = плотный аффинный предиктор урона u = Bx + b на postnorm-состоянии,
    h_corr = h_Q - u_hat; фит по докам doc%4<2, отбор λ по val (doc%4==2),
    публикация по holdout (doc%4==3) — тот же протокол, что в JUDGE-1;
  * логиты = h @ E_F^T, E_F = веса embedding FP-модели (побитово равны текущим).

Классы метрик из документа, тестируемые здесь (disk-only, без генерации):
  M_RANK    — Top-k Recovery / Rank Inversion: строки, где Q «свернул» выбор FP,
              и доля, где поправка вернула top-1 FP / top-1 gold; ранг выбора FP
              в логитах после поправки;
  M_NUCLEUS — Nucleus Overlap (документ: Jaccard множеств с массой p=0.9). НАШИ ДАННЫЕ
              показывают, что p=0.9-nucleus на модели с лексиконом 248k и энтропией
              0.4–7 nat чаще всего НЕ ВЛЕЗАЕТ в top-200 (mass top-200 = 53–99%) —
              это само по себе ответ «насколько работает». Поэтому измеряем два
              well-defined варианта: Jaccard ядра top-200 (comparable) и Jaccard
              nucleus p=0.5 (всегда ⊂ top-200); долю строк с mass top-200 < 0.99
              публикуем как описательную.
  M_FORK    — развилки: подмножество строк с FP-margin (P1-P2) < ε; урон и
              восстановление ВНУТРИ подмножества и концентрация урона в нём;
  M_SSE     — базовая «точечная» метрика (документ критикует именно её): SSE-урон
              до/после поправки;
  M_BELOWFP — строки, где поправка НИЖЕ FP по NLL (документ: «судья видит
              улучшение ниже FP-уровня»).
Не тестируется здесь (нет генерации): T_div, induction probes, FTLE, closed-loop
CKA/Вассерштейн — это GEN-1. Pushforward по глубине — CAND-3 (live-модель, ECON-2
per-layer матрицы).

Вопрос «работает ли метрика» проверяется двумя способами (оси отказа разные):
  (1) λ-профиль: значения метрики при λ ∈ {Q, 0.001, 0.1, 1, 10} vs gold-NLL
      (λ = сила поправки: λ→0 = сильный фит, λ→∞ = тождество);
  (2) ПО ДОКУМЕНТАМ при λ*: корреляция улучшения метрики (Q -> corrected) с
      улучшением gold-NLL (Pearson r + CI Fisher-z, Spearman ρ, n=512).
      Плюс матрица попарных корреляций между Δ-метриками (11c: не объявлять
      каналы ортогональными без замера общего фактора).

Гейты (известные ответы, ДО основных чисел; падают до чисел, 11d):
  G1 Jaccard синтетика: J(A,A)=1, J(A,∅)=0, J({1,2},{2,3})=1/3, симметрия;
  G2 nucleus синтетика: логиты [3,2,1,0] -> probs [0.6439,0.2369,0.0871,0.0321],
     минимальный набор с массой >=0.9 = {tok0,tok1,tok2} (k=3);
  G3 cross-machine: PPL(FP) моего rich-pass обязан совпасть с JUDGE-1
     (38.2844 из results/E16s/sb8_judge1_r1.json) — тот же стор, тот же объект;
  G4 формула поправки на синтетике: B=0,b=0 -> hc = hq -> NLL идентичен Q (max|Δ|=0);
  G5 ε-монотонность: размеры fork-подмножеств неубывающи в ε;
  G6 λ* cross-machine: выбранный λ == 0.1 и capture(val) == 0.348 (JUDGE-1);
  G7 nucleus-mass guard (описательный): доля строк, где top-200 несёт <99% массы,
     публикуется в артефакт (тяжёлый хвост распределения — свойство объекта, не баг);
     FATAL только если mass200 = 0 где-то (индикатор порчи topk-буфера).

Счётчик «каналов» (P-правило): (a) λ-профиль (б) per-doc корреляции (в)
FP-vs-Q-сравнение без поправки — три измерения; статус ответа будет
проставлен в доке по факту.
Маркер: CAND1_DONE.
"""
import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
PIN = "/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
JUDGE1_ART = "/home/survivor/work/prism/results/E16s/sb8_judge1_r1.json"
LAMS = [1e-3, 1e-1, 1.0, 10.0]
NUC_P = 0.9
NUC_K = 200
EPS_FORK = [0.1, 0.25, 0.5]
PEAK_GB = 3.5      # E_F 1.0G + h_F/h_Q 0.25G + 4 corrected 0.5G + fit double ~0.3G
                   # + top200-буферы 6 прогонов ~0.3G + torch overhead
MIN_AVAIL_GB = 8.0

ap = argparse.ArgumentParser()
ap.add_argument("--docs", type=int, default=512)
ap.add_argument("--out", default="")
A = ap.parse_args()
OUT = Path(A.out or ("/tmp/cand1_SMOKE.json" if A.docs < 100 else "/home/survivor/work/prism/results/E16s/sb8_cand1_r1.json"))
t0 = time.time()
TIO = None


def _log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def peak_rss_gb():
    try:
        return round(int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1048576.0, 2)
    except Exception:
        return -1.0


def avail_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    return 0.0


# ---------------- trackio (отказ не убивает прогон; паттерн sb7) ----------------
def tio_init(config):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", "/home/survivor/work/prism/.trackio")
        TIO = trackio.init(project="prism", name="sb8_cand1_r1", group="E16s", config=config)
        TIO.log({"t": 0.0, "stage": "init"}, step=0)
    except Exception as E:
        _log(f"trackio: недоступен ({E}) — прогон без тайм-меток")
        TIO = None


def tio_stage(name):
    t = round(time.time() - t0, 1)
    if TIO is not None:
        try:
            TIO.log({"stage": name, "stage_s": t}, step=t)
        except Exception as E:
            _log(f"trackio.log: {E}")


def solve_spd(G, rhs):
    L = torch.linalg.cholesky(G)
    return torch.cholesky_solve(rhs, L)


# ---------------- pass: NLL + top-1 + top-200 (логиты, не probabilities) ----------------
def rich_pass(H, E, gold, block=256, vchunk=16384, topk=NUC_K):
    """Один прогон по словарю: NLL gold, argmax, running top-k логитов.
    Память O(block*vchunk + n*topk). Сортировка topk по убыванию значения."""
    n = H.shape[0]
    nll = torch.zeros(n, dtype=torch.float64)
    lse = torch.zeros(n)
    top1_ids = torch.zeros(n, dtype=torch.long)
    topk_vals = torch.full((n, topk), -1e30, dtype=torch.float32)
    topk_ids = torch.zeros((n, topk), dtype=torch.long)
    for i in range(0, n, block):
        h = H[i:i + block].float()
        b = h.shape[0]
        m = torch.full((b,), -1e30, dtype=torch.float32)
        s = torch.zeros(b, dtype=torch.float32)
        best = torch.full((b,), -1e30, dtype=torch.float32)
        arg = torch.zeros(b, dtype=torch.long)
        bv = torch.full((b, topk), -1e30, dtype=torch.float32)
        bi = torch.zeros((b, topk), dtype=torch.long)
        for j in range(0, E.shape[0], vchunk):
            z = h @ E[j:j + vchunk].T                       # (b, chunk)
            mj = z.amax(1)
            nj = torch.maximum(m, mj)
            s = s * torch.exp(m - nj) + torch.exp(z - nj.unsqueeze(1)).sum(1)
            m = nj
            bj = z.argmax(1) + j
            upd = (z.amax(1) > best)
            best = torch.where(upd, z.amax(1), best)
            arg = torch.where(upd, bj, arg)
            czv, czi = torch.topk(z, k=topk, dim=1)
            czi = czi + j
            mv = torch.cat([bv, czv], dim=1)
            mi = torch.cat([bi, czi], dim=1)
            o = torch.topk(mv, k=topk, dim=1)
            bv = o.values
            bi = mi.gather(1, o.indices)
        lse_i = m + torch.log(s)
        lse[i:i + b] = lse_i
        nll[i:i + b] = (lse_i - (h * E[gold[i:i + block]]).sum(1)).double()
        top1_ids[i:i + b] = arg
        topk_vals[i:i + b] = bv
        topk_ids[i:i + b] = bi
    return {"nll": nll, "lse": lse, "top1": top1_ids, "topk_vals": topk_vals, "topk_ids": topk_ids}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def pass_derived(r, gold=None, fp_top1=None):
    """Из pass-результата: ядро top-200, nucleus p=0.5, margin top1-top2, ранг fp_top1.
    p=0.9-nucleus НЕ строится: на наших данных он чаще всего не влезает в top-200
    (см. G7) — публикуем mass200 как описательную и используем core + p=0.5."""
    n = r["nll"].shape[0]
    probs_topk = torch.exp(r["topk_vals"] - r["lse"].unsqueeze(1))   # (n,K) sorted desc
    cum = torch.cumsum(probs_topk, 1)
    mask05 = cum >= 0.5
    any05 = mask05.any(1)
    nuc5_size = torch.where(any05, mask05.float().argmax(1) + 1,
                            torch.full((n,), float(NUC_K))).long()
    mass200 = cum[:, -1]                                             # масса top-200
    margin = (probs_topk[:, 0] - probs_topk[:, 1])                   # P1-P2
    core_ids = [set(int(x) for x in r["topk_ids"][i].tolist()) for i in range(n)]
    nuc5_ids = [set(int(x) for x in r["topk_ids"][i, :nuc5_size[i]].tolist()) for i in range(n)]
    out = {"core_ids": core_ids, "nuc5_ids": nuc5_ids, "nuc5_size": nuc5_size,
           "mass200": mass200, "margin": margin, "top1": r["top1"], "nll": r["nll"]}
    if fp_top1 is not None:
        eq = r["topk_ids"] == fp_top1.unsqueeze(1)
        found = eq.any(1)
        out["rank_fp"] = torch.where(found, eq.float().argmax(1) + 1,
                                     torch.full((n,), 201.0)).long()
    return out


def main():
    # ---------------- память (13): гейт ДО загрузки ----------------
    av = avail_gb()
    _log(f"MEM | avail={av:.1f}G gate={MIN_AVAIL_GB:.1f}G peak_est={PEAK_GB}G")
    if av < MIN_AVAIL_GB:
        raise SystemExit(f"FATAL: avail {av:.1f}G < {MIN_AVAIL_GB}G (PEAK≈{PEAK_GB}G)")

    man = json.load(open(JUDGE1_ART))
    judge1_ppl_fp = man["ppl_fp"]
    judge1_top1_fp = man["top1"]["fp"]
    judge1_lam_star = man["correction"]["lam"]
    judge1_cap_val = man["correction"]["capture_val_docs"]

    st_man = json.load(open(STORE.replace(".pt", "_manifest.json")))
    ROWMIN = int(st_man["rowmin"])
    torch.set_num_threads(8)
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    hf, hq, EF = st["h_F"].float(), st["h_Q"].float(), st["E_F"].float()
    Td = [int(v) for v in st["T_d"]]
    n_pos = hf.shape[0]
    assert n_pos == sum(max(0, T - ROWMIN) for T in Td), "конвенция ROWMIN не сходится"

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("/data/Qwen/Qwen3.5-0.8B")
    pin = json.load(open(PIN))
    texts = pin["texts"]
    nd_req = min(A.docs, len(Td), len(texts))
    off, o = [], 0
    for t in Td[:nd_req]:
        if o >= n_pos:
            break
        off.append((o, o + max(0, t - ROWMIN)))
        o += max(0, t - ROWMIN)
    nd = len(off)
    full_ids = [tk(texts[i], add_special_tokens=False)["input_ids"] for i in range(nd)]
    rows, gold, doc_id = [], [], []
    for i, (a, b) in enumerate(off):
        for p in range(a, b):
            tok = (p - a) + ROWMIN
            if tok + 1 >= len(full_ids[i]):
                continue
            rows.append(p)
            gold.append(full_ids[i][tok + 1])
            doc_id.append(i)
    rows = torch.tensor(rows, dtype=torch.long)
    gold = torch.tensor(gold, dtype=torch.long)
    doc_id = torch.tensor(doc_id, dtype=torch.long)
    n = len(rows)
    _log(f"строк с целью: {n}, документов: {nd}")

    res = {"run": OUT.stem, "started_at": datetime.now(timezone.utc).isoformat(),
           "machine": "sb8_cand1", "revision": "r1",
           "question": ("классы метрик docs/E16_metric_candidates.md в деле на "
                        "4-bit group-wise Q + плотной аффинной поправке postnorm"),
           "store": STORE, "store_sha256": st_man.get("store_sha256"),
           "pin_sha256": st_man.get("pin_sha256"),
           "n_rows_with_target": int(n), "n_docs": nd, "rowmin": ROWMIN,
           "lam_grid": LAMS, "nucleus_p": NUC_P, "nucleus_topk": NUC_K,
           "eps_fork": EPS_FORK}
    script_path = Path(__file__).resolve()
    res["script"] = str(script_path)
    res["script_sha"] = hashlib.sha256(script_path.read_bytes()).hexdigest()[:16]
    try:
        res["git_commit"] = os.popen("git -C /home/survivor/work/prism rev-parse HEAD").read().strip()[:12]
    except Exception:
        res["git_commit"] = "unknown"

    # ---------------- G1: Jaccard синтетика (известные ответы) ----------------
    g1 = {
        "self": jaccard({1, 2, 3}, {1, 2, 3}),
        "empty": jaccard({1, 2}, set()),
        "overlap": jaccard({1, 2}, {2, 3}),
        "symmetry": jaccard({1, 2}, {2, 3}) == jaccard({2, 3}, {1, 2}),
        "both_empty": jaccard(set(), set()),
    }
    assert abs(g1["self"] - 1.0) < 1e-12 and g1["empty"] == 0.0
    assert abs(g1["overlap"] - 1.0 / 3.0) < 1e-12 and g1["symmetry"] and g1["both_empty"] == 1.0
    _log(f"G1 Jaccard-синтетика: {g1}")

    # ---------------- G2: nucleus синтетика ----------------
    logits_syn = torch.tensor([3.0, 2.0, 1.0, 0.0])
    lse_syn = float(torch.logsumexp(logits_syn, 0))
    probs_syn = torch.exp(logits_syn - lse_syn)
    cum_syn = torch.cumsum(probs_syn, 0)
    k_syn = int(torch.searchsorted(cum_syn, torch.tensor(NUC_P))) + 1
    g2 = {"probs": [round(float(v), 4) for v in probs_syn], "nucleus_k": k_syn,
          "expected_k": 3}
    # e^3/e-sum = 0.6439..., кумулятив: 0.6439, 0.8808, 0.9679 => k=3
    assert abs(float(probs_syn[0]) - 0.6439) < 1e-3, "softmax-синтетика не сходится"
    assert k_syn == 3, f"nucleus-k синтетика: {k_syn} != 3"
    _log(f"G2 nucleus-синтетика: probs={g2['probs']} k={k_syn} (ожидаем 3)")

    # ---------------- G4: формула поправки на синтетике (B=0,b=0 -> hq) ----------------
    torch.manual_seed(0)
    hq_syn = torch.randn(16, 32)
    E_syn = torch.randn(50, 32)
    B0 = torch.zeros(32, 32)
    b0 = torch.zeros(32)
    hc_syn = (hq_syn - (hq_syn @ B0 + b0))
    g4_max_dev = float((hc_syn - hq_syn).abs().max())
    assert g4_max_dev == 0.0
    _log(f"G4 формула (B=0,b=0): max|hc-hq|={g4_max_dev} (ожидаем 0)")

    _log("stadium passes")
    tio_stage("passes_start")

    # ---------------- FP pass ----------------
    _log("PASS FP...")
    R_F = rich_pass(hf[rows], EF, gold)
    D_F = pass_derived(R_F, gold)
    ppl_fp = math.exp(float(R_F["nll"].mean()))
    top1_fp = float((R_F["top1"] == gold).double().mean())
    # JUDGE-1 считал top-1(FP)=0.3525 по ПЕРВЫМ 4000 целевых строк (judge1.py L167) —
    # гейт обязан сравнивать тот же объект (11e): по тем же первым 4000 строкам
    _n4k = min(4000, len(gold))
    top1_fp_4000 = float((R_F["top1"][:_n4k] == gold[:_n4k]).double().mean())
    _log(f"FP: PPL={ppl_fp:.4f} top-1={top1_fp:.4f} (all rows) / {top1_fp_4000:.4f} (first 4000)")

    # G3: cross-machine с JUDGE-1 (только полный прогон: на smoke данные другие и
    # расхождение ожидаемо — гейт обязан сравнивать тот же объект, 11e)
    g3 = {"ppl_fp_cand1": round(ppl_fp, 4), "ppl_fp_judge1": judge1_ppl_fp,
          "ppl_dev": round(abs(ppl_fp - judge1_ppl_fp), 4),
          "top1_fp_cand1_first4000": round(top1_fp_4000, 4),
          "top1_fp_cand1_allrows": round(top1_fp, 4),
          "top1_fp_judge1": judge1_top1_fp,
          "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert abs(ppl_fp - judge1_ppl_fp) < 0.005, f"G3 PPL(FP) не сходится с JUDGE-1: {ppl_fp} vs {judge1_ppl_fp}"
        assert abs(top1_fp_4000 - judge1_top1_fp) < 0.001, \
            f"G3 top-1(FP) first-4000 не сходится: {top1_fp_4000} vs {judge1_top1_fp}"
    _log(f"G3 cross-machine: PPL {g3['ppl_fp_cand1']} vs {g3['ppl_fp_judge1']} (dev {g3['ppl_dev']}), "
         f"top-1(first4000) {g3['top1_fp_cand1_first4000']} vs {g3['top1_fp_judge1']}")

    # G7: описательный — тяжёлый хвост (mass top-200 < 99%) = свойство объекта,
    # не баг; FATAL только mass200 == 0 (порча topk-буфера)
    low_mass = float((D_F["mass200"] < 0.99).double().mean())
    res["nucleus_mass_guard"] = {
        "share_rows_fp_top200_mass_lt_0.99": round(low_mass, 4),
        "min_mass200": round(float(D_F["mass200"].min()), 4),
        "note": ("p=0.9-nucleus не влезает в top-200 на большей части строк — "
                 "метрика документа ill-defined на этой модели; измеряем core top-200 "
                 "и nucleus p=0.5"),
        "fatal_condition": "mass200 == 0 (порча буфера)"}
    assert float(D_F["mass200"].min()) > 0.0, "G7: mass200 == 0 — topk-буфер порван"
    _log(f"G7 описательный: доля строк с массой top-200 < 99% = {low_mass:.4f} (тяжёлый хвост, не FATAL)")

    # ---------------- Q pass ----------------
    _log("PASS Q...")
    R_Q = rich_pass(hq[rows], EF, gold)
    D_Q = pass_derived(R_Q, gold, fp_top1=R_F["top1"])
    ppl_q = math.exp(float(R_Q["nll"].mean()))
    top1_q = float((R_Q["top1"] == gold).double().mean())
    _log(f"Q: PPL={ppl_q:.4f} top-1={top1_q:.4f}")

    # ---------------- фит поправок (все λ), протокол JUDGE-1 ----------------
    fit_d = [i for i in range(nd) if i % 4 < 2]
    val_d = [i for i in range(nd) if i % 4 == 2]
    sel_fit = torch.isin(doc_id, torch.tensor(fit_d))
    sel_val = torch.isin(doc_id, torch.tensor(val_d))
    xf, uf = hq[rows][sel_fit].double(), (hq[rows] - hf[rows])[sel_fit].double()
    xv, uv = hq[rows][sel_val].double(), (hq[rows] - hf[rows])[sel_val].double()
    D = xf.shape[1]
    tio_stage("fit_start")
    fits = {}
    best = None
    for lam in LAMS:
        G = torch.zeros(D + 1, D + 1, dtype=torch.float64)
        G[0, 0] = float(xf.shape[0]); G[0, 1:] = xf.sum(0); G[1:, 0] = xf.sum(0)
        G[1:, 1:] = xf.T @ xf
        rhs = torch.cat([uf.sum(0).unsqueeze(0), xf.T @ uf], 0)
        sc = float(G.diagonal()[1:].mean())
        G = G + lam * sc * torch.eye(D + 1, dtype=torch.float64)
        w = solve_spd(G, rhs)
        B, b = w[1:].contiguous(), w[0]
        cap = 1.0 - float(((uv - (xv @ B + b)) ** 2).sum()) / float((uv * uv).sum())
        fits[lam] = (B, b, cap)
        if best is None or cap > best[0]:
            best = (cap, lam, B, b)
        del G, w
    cap_val, lam_star, B_star, b_star = best
    _log(f"λ*={lam_star} capture(val)={cap_val:.4f}")
    # G6: cross-machine с JUDGE-1 (только полный прогон — на smoke фит вырожден:
    # n_fit < D+1, отбор λ не идентификабен)
    if A.docs >= 100:
        assert lam_star == judge1_lam_star, f"G6 λ*: {lam_star} vs JUDGE-1 {judge1_lam_star}"
        assert abs(cap_val - judge1_cap_val) < 0.001, f"G6 capture: {cap_val} vs {judge1_cap_val}"
    res["fit_cross_machine"] = {"lam_star": lam_star, "capture_val": round(cap_val, 4),
                                "enforced": A.docs >= 100,
                                "judge1": {"lam_star": judge1_lam_star,
                                           "capture_val": judge1_cap_val},
                                "capture_val_all_lam": {str(k): round(v[2], 4) for k, v in fits.items()}}
    _log(f"G6 cross-machine λ*: {lam_star} (JUDGE-1: {judge1_lam_star}); "
         f"capture {cap_val:.4f} vs {judge1_cap_val}")
    tio_stage("fit_done")

    # ---------------- поправки: состояния и pass'ы для каждого λ ----------------
    xh_q = hq[rows]
    states = {}
    states["Q"] = xh_q
    for lam in LAMS:
        B, b, _ = fits[lam]
        hc = (xh_q.double() - (xh_q.double() @ B + b)).float()
        states[f"corr_{lam}"] = hc

    def docwise(v):
        s = torch.zeros(nd, dtype=torch.float64).index_add_(0, doc_id, v.double())
        c = torch.zeros(nd, dtype=torch.float64).index_add_(0, doc_id,
                                                            torch.ones(n, dtype=torch.float64))
        return s / c.clamp_min(1.0)

    sse_q_row = ((hq[rows] - hf[rows]) ** 2).sum(1).double()
    nll_q_doc = docwise(R_Q["nll"])
    nll_fp_doc = docwise(R_F["nll"])

    # Jaccard ядра top-200 и nucleus p=0.5 (строки)
    jac_core_q_row = torch.tensor([jaccard(D_Q["core_ids"][i], D_F["core_ids"][i]) for i in range(n)],
                                  dtype=torch.float64)
    valid05 = (D_F["mass200"] >= 0.5) & (D_Q["mass200"] >= 0.5)
    jac_p05_q_row = torch.tensor(
        [jaccard(D_Q["nuc5_ids"][i], D_F["nuc5_ids"][i]) if bool(valid05[i]) else float("nan")
         for i in range(n)], dtype=torch.float64)
    res["nucleus_p05_valid_rows"] = int(valid05.sum())

    profile = {}
    # --- Q (нулевая поправка) ---
    flipped = (R_Q["top1"] != R_F["top1"])
    n_flipped = int(flipped.sum())
    profile["Q"] = {
        "ppl": round(ppl_q, 4),
        "top1": round(top1_q, 4),
        "nll_vs_fp_mean_nat": round(float((nll_q_doc - nll_fp_doc).mean()), 5),
        "rows_below_fp": round(float(((R_Q["nll"] < R_F["nll"])).double().mean()), 5),
        "flipped_rows_share": round(n_flipped / n, 5),
        "jaccard_core_top200_mean": round(float(jac_core_q_row.mean()), 5),
        "jaccard_core_top200_median": round(float(np.median(jac_core_q_row.numpy())), 5),
        "jaccard_nucleus_p05_mean": round(float(jac_p05_q_row[valid05].mean()), 5) if int(valid05.sum()) else None,
        "mass200_lt_099_share": round(float((D_Q["mass200"] < 0.99).double().mean()), 4),
        "sse_damage_mean_row": round(float(sse_q_row.mean()), 3),
    }
    _log(f"профиль Q: PPL={profile['Q']['ppl']} flipped={n_flipped} ({100*n_flipped/n:.1f}%) "
         f"jac_core={profile['Q']['jaccard_core_top200_mean']} jac_p05={profile['Q']['jaccard_nucleus_p05_mean']}")

    for lam in LAMS:
        key = f"corr_{lam}"
        hc = states[key]
        _log(f"PASS {key}...")
        R_C = rich_pass(hc, EF, gold)
        D_C = pass_derived(R_C, gold, fp_top1=R_F["top1"])
        ppl_c = math.exp(float(R_C["nll"].mean()))
        top1_c = float((R_C["top1"] == gold).double().mean())
        nll_c_doc = docwise(R_C["nll"])
        sse_c_row = ((hc - hf[rows]) ** 2).sum(1).double()
        jac_core_c_row = torch.tensor(
            [jaccard(D_C["core_ids"][i], D_F["core_ids"][i]) for i in range(n)],
            dtype=torch.float64)
        valid05_c = (D_F["mass200"] >= 0.5) & (D_C["mass200"] >= 0.5)
        jac_p05_c_row = torch.tensor(
            [jaccard(D_C["nuc5_ids"][i], D_F["nuc5_ids"][i]) if bool(valid05_c[i]) else float("nan")
             for i in range(n)], dtype=torch.float64)
        # M_RANK на flipped-строках
        fl = flipped
        rec_fp = float((R_C["top1"][fl] == R_F["top1"][fl]).double().mean()) if n_flipped else None
        rec_gold = float((R_C["top1"][fl] == gold[fl]).double().mean()) if n_flipped else None
        rank_fp_flipped = float(D_C["rank_fp"][fl].double().mean()) if n_flipped else None
        prof = {
            "ppl": round(ppl_c, 4),
            "top1": round(top1_c, 4),
            "nll_vs_fp_mean_nat": round(float((nll_c_doc - nll_fp_doc).mean()), 5),
            "recovered_share_of_nll_damage": round(
                1.0 - float((nll_c_doc - nll_fp_doc).mean()) / float((nll_q_doc - nll_fp_doc).mean()), 4),
            "rows_below_fp": round(float(((R_C["nll"] < R_F["nll"])).double().mean()), 5),
            "flipped_recovered_top1_fp": round(rec_fp, 5) if rec_fp is not None else None,
            "flipped_recovered_top1_gold": round(rec_gold, 5) if rec_gold is not None else None,
            "flipped_mean_rank_fp_choice": round(rank_fp_flipped, 2) if rank_fp_flipped is not None else None,
            "jaccard_core_top200_mean": round(float(jac_core_c_row.mean()), 5),
            "jaccard_core_top200_median": round(float(np.median(jac_core_c_row.numpy())), 5),
            "jaccard_nucleus_p05_mean": round(float(jac_p05_c_row[valid05_c].mean()), 5) if int(valid05_c.sum()) else None,
            "sse_recovery_share_holdout_rows": None,  # заполним ниже
            "sse_damage_mean_row": round(float(sse_c_row.mean()), 3),
            "_arrays": {"nll_doc": nll_c_doc, "sse_row": sse_c_row, "jac_core_row": jac_core_c_row,
                        "rank_fp_row": D_C["rank_fp"], "nll_row": R_C["nll"],
                        "top1_row": R_C["top1"]},
        }
        hold = torch.isin(doc_id, torch.tensor([i for i in range(nd) if i % 4 == 3]))
        if float(sse_q_row[hold].sum()) > 0:
            prof["sse_recovery_share_holdout_rows"] = round(
                1.0 - float((sse_c_row[hold]).sum()) / float(sse_q_row[hold].sum()), 4)
        profile[key] = prof
        _log(f"профиль {key}: PPL={prof['ppl']} top1={prof['top1']} "
             f"NLL-урон восстановлено {prof['recovered_share_of_nll_damage']} "
             f"flipped_rec_fp={prof['flipped_recovered_top1_fp']} "
             f"flipped_rec_gold={prof['flipped_recovered_top1_gold']} "
             f"jac_core={prof['jaccard_core_top200_mean']}")
        del R_C, D_C

    # ---------------- M_FORK: развилки по FP-margin ----------------
    margins_fp = D_F["margin"]
    fork_block = {}
    d_q_row = R_Q["nll"] - R_F["nll"]          # урон строки (nat)
    # поправка λ* уже прогнана в λ-цикле — переиспользуем её nll_row (без нового pass)
    d_c_row = profile[f"corr_{lam_star}"]["_arrays"]["nll_row"] - R_F["nll"]
    for eps in EPS_FORK:
        mask = (margins_fp < eps)
        ns = int(mask.sum())
        blk = {"n_rows": ns, "share_rows": round(ns / n, 5),
               "damage_inside_nat": round(float(d_q_row[mask].mean()), 5) if ns else None,
               "damage_outside_nat": round(float(d_q_row[~mask].mean()), 5) if int((~mask).sum()) else None,
               "damage_concentration_inside": round(
                   float(d_q_row[mask].sum()) / float(d_q_row.sum()), 4) if float(d_q_row.sum()) > 0 else None}
        blk["recovery_inside"] = round(
            1.0 - float(d_c_row[mask].mean()) / float(d_q_row[mask].mean()), 4) if ns and float(d_q_row[mask].mean()) > 0 else None
        blk["recovery_outside"] = round(
            1.0 - float(d_c_row[~mask].mean()) / float(d_q_row[~mask].mean()), 4) if int((~mask).sum()) else None
        fork_block[f"eps_{eps}"] = blk
    # G5: монотонность
    sizes = [fork_block[f"eps_{e}"]["n_rows"] for e in EPS_FORK]
    assert all(sizes[i] <= sizes[i + 1] for i in range(len(sizes) - 1)), f"G5: {sizes}"
    _log(f"G5 fork-монотонность: {dict(zip([str(e) for e in EPS_FORK], sizes))}")
    res["fork_analysis"] = fork_block
    _log(f"fork eps=0.25: {json.dumps(fork_block['eps_0.25'], ensure_ascii=False)}")

    # ---------------- M_BELOWFP при λ* (из уже посчитанных массивов, без нового pass) ----------------
    prof_star_for_below = profile[f"corr_{lam_star}"]["_arrays"]
    nll_c_row = prof_star_for_below["nll_row"]
    top1_c_row = prof_star_for_below["top1_row"]
    below_fp = float(((nll_c_row < R_F["nll"])).double().mean())
    beats_fp_on_gold = float(((nll_c_row < R_F["nll"]) &
                              (top1_c_row == gold) & (R_F["top1"] != gold)).double().mean())
    res["below_fp_at_lam_star"] = {"share_rows_nll_below_fp": round(below_fp, 5),
                                   "share_rows_beat_fp_on_gold": round(beats_fp_on_gold, 6)}
    _log(f"M_BELOWFP λ*={lam_star}: NLL ниже FP на {100*below_fp:.2f}% строк; "
         f"улучшили gold top-1, где FP ошибся: {100*beats_fp_on_gold:.3f}%")

    # ---------------- ПО ДОКУМЕНТАМ при λ*: «жива ли метрика» ----------------
    from scipy import stats as sstats
    prof_star = profile[f"corr_{lam_star}"]["_arrays"]
    d_nll_doc = nll_q_doc - prof_star["nll_doc"]                       # улучшение (nat/док)
    d_sse_doc = docwise(sse_q_row) - docwise(prof_star["sse_row"])
    d_jac_doc = docwise(jac_core_q_row) - docwise(prof_star["jac_core_row"])
    rank_q_row = D_Q["rank_fp"].double()
    rank_c_row = prof_star["rank_fp_row"].double()
    d_rank_doc = docwise(rank_q_row) - docwise(rank_c_row)             # + = выбор FP выше по рангу

    def corr_pair(x, y):
        r, p = sstats.pearsonr(x, y)
        zr = math.atanh(r)
        ci_lo = math.tanh(zr - 1.96 / math.sqrt(len(x) - 3))
        ci_hi = math.tanh(zr + 1.96 / math.sqrt(len(x) - 3))
        rho, p_s = sstats.spearmanr(x, y)
        return {"pearson_r": round(r, 4), "pearson_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "pearson_p": float(f"{p:.3g}"), "spearman_rho": round(rho, 4),
                "spearman_p": float(f"{p_s:.3g}"), "n_docs": len(x)}

    per_doc = {
        "delta_nll_vs_delta_sse": corr_pair(d_sse_doc.numpy(), d_nll_doc.numpy()),
        "delta_nll_vs_delta_jaccard": corr_pair(d_jac_doc.numpy(), d_nll_doc.numpy()),
        "delta_nll_vs_delta_rank": corr_pair(d_rank_doc.numpy(), d_nll_doc.numpy()),
    }
    # матрица попарных корреляций (11c: общий фактор vs независимые каналы)
    names = ["d_sse", "d_jac", "d_rank", "d_nll"]
    vecs = [d_sse_doc.numpy(), d_jac_doc.numpy(), d_rank_doc.numpy(), d_nll_doc.numpy()]
    mat = np.corrcoef(vecs).round(4)
    res["per_doc_correlation_at_lam_star"] = {"lam_star": lam_star, **per_doc,
                                              "pairwise_matrix": {f"{names[i]}x{names[j]}": float(mat[i][j])
                                                                  for i in range(4) for j in range(4)}}
    _log(f"per-doc λ*={lam_star}: " + json.dumps({k: v['pearson_r'] for k, v in per_doc.items()},
                                                 ensure_ascii=False))

    # ---------------- чистим артефакт от вспомогательных массивов ----------------
    for key, prof in profile.items():
        prof.pop("_arrays", None)
    res["lambda_profile"] = profile
    res["gates"] = {"G1_jaccard": g1, "G2_nucleus": g2, "G3_cross_machine": g3,
                    "G4_formula_zero": {"max_dev": g4_max_dev},
                    "G5_fork_monotone": dict(zip([str(e) for e in EPS_FORK], sizes)),
                    "G6_lambda_star": res["fit_cross_machine"],
                    "G7_nucleus_mass": res["nucleus_mass_guard"]}
    res["gates_failed"] = []   # любой assert выше упал бы до этой строки

    # ---------------- финиш ----------------
    res["fp_state"] = {"ppl": round(ppl_fp, 4), "top1": round(top1_fp, 4),
                       "nll_mean_nat": round(float(R_F["nll"].mean()), 5)}
    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["wall_s"] = round(time.time() - t0, 1)
    res["peak_rss_gb"] = peak_rss_gb()
    res["status"] = "ok"
    res["device"] = "cpu"

    import sys as _sys
    _sys.path.insert(0, "/home/survivor/work/prism")
    from tools.artifact_io import dump_json_atomic
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(res, OUT)
    _log(f"WROTE {OUT} peak_rss_gb={res['peak_rss_gb']}")
    if TIO is not None:
        try:
            TIO.log({"status": "ok", "finished_at": res["finished_at"]}, step=res["wall_s"])
            TIO.finish()
        except Exception as E:
            _log(f"trackio.finish: {E}")


if __name__ == "__main__":
    try:
        tio_init({"started_at": datetime.now(timezone.utc).isoformat(), "device": "cpu",
                  "model": "Qwen3.5-0.8B (4-bit group-wise 128)", "revision": "r1",
                  "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                  "seed": "deterministic", "docs": A.docs})
        main()
    except SystemExit:
        raise
    except Exception as E:
        _log(f"CRASH: {E!r}")
        try:
            if TIO is not None:
                TIO.log({"status": "crash", "error": repr(E)}, step=round(time.time() - t0, 1))
                TIO.finish()
        except Exception:
            pass
        raise
    print("CAND1_DONE")
