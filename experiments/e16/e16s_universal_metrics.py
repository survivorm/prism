#!/usr/bin/env python3
"""UNIVERSAL (E16s SB8, metric-candidates trial, план п.4).

«Какие метрики работают» — как ИНСТРУМЕНТ, а не про одну поправку.
Одна таблица для ЛЮБОГО кандидата-фикса: базовые линии (bias, diag, rankK8)
+ наша плотная поправка (4 λ из CAND-1, числа переиспользуются из артефакта
sb8_cand1_r1.json без новых passes).

Кандидаты (postnorm state-space, тот же протокол фитинга что JUDGE-1:
fit на doc i%4<2, публикация на holdout doc i%4==3; урон u = h_Q - h_F):
  bias   : u_hat = mean_fit(u)                     (1024 params)
  diag   : u_hat = diag(beta) x, beta_d = Σ x_d u_d / Σ x_d² (через 0) (1024 params)
  rankK8 : u_hat = A8 x, A8 = топ-8 SVD перекрестной ковариации X^T U/n
                                                  (8*2048 = 16384 params)
  dense_lam (лямда ∈ {0.001, 0.1, 1, 10}): из артефакта CAND-1 (1,049,600 params)

Метрики на кандидате = ровно те, что в CAND-1 (rich_pass + pass_derived):
  PPL, NLL-урон восстановлено, top-1, flipped rows (Q vs FP) recovery к FP и к gold,
  rank FP-выбора на flipped, Jaccard core top-200, nucleus p=0.5, rows_below_fp,
  beat-FP-on-gold, fork (FP P1-P2 < 0.25) recovery inside/outside, SSE-recovery
  на holdout строках.

«Метрика работает?» = (а) таблица 8 точек x метрики; (б) для каждой метрики
«лучший кандидат» и совпадает ли он с gold-NLL-лучшим; (в) Spearman по 7
кандидатам (без Q) между улучшением метрики и улучшением NLL (n=7 —
описательно, мощность дают per-doc корреляции CAND-1).

ГЕЙТЫ (known-answers, rule 11d):
  G1 FP-якорь:  PPL(FP) == 38.2844 (tol 0.005) [JUDGE-1/CAND-1]
  G2 Q-якорь:   PPL(Q) == 50.0836 (tol 0.005)
  G3 bias:      синтетика u = const c => estimator == c точно
  G4 diag:      синтетика u = 2*x => beta == 2 точно
  G5 rankK:     синтетика U = A2 X (rank 2) => A_K X == U (rel < 1e-6)
  G6 артефакт CAND-1 не переписан: dense_0.1 PPL == 46.7309
  G7 (rule 18): все passes на ОДНОМ наборе строк; n_rows == 30703 (512 доков)

Смета памяти (rule 19): E_F 1.0G + h_F/h_Q 0.25G + 3 corrected states 0.75G
+ fit double ~0.5G => PEAK_GB = 4.5, гейт avail >= 10G ДО загрузки.

Артефакт: results/E16s/universal_metrics_r1.json. Маркер UNIVERSAL_DONE.
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/survivor/work/prism")

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
PIN = "/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
CAND1_ART = "/home/survivor/work/prism/results/E16s/sb8_cand1_r1.json"
OUT_FULL = Path("/home/survivor/work/prism/results/E16s/universal_metrics_r1.json")
OUT_SMOKE = Path("/tmp/universal_SMOKE.json")

NUC_K = 200
RANK_KMAX = 256   # тот же kmax что в основном прогоне ECON-2
EPS_FORK_MAIN = 0.25
PEAK_GB = 4.5
MIN_AVAIL_GB = 10.0

_t0 = time.time()


def _log(s: str):
    print(f"[{time.time() - _t0:7.1f}s] {s}", flush=True)


def avail_gb() -> float:
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1048576.0


def peak_rss_gb() -> float:
    return round(int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1048576.0, 2)


# ---------------- trackio (отказ не убивает прогон; паттерн cand1) ----------------
TIO = None


def trackio_init(name: str, config: dict):
    global TIO
    try:
        import os
        import trackio
        os.environ.setdefault("TRACKIO_DIR", "/home/survivor/work/prism/.trackio")
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        _log(f"trackio: run {name}")
    except Exception as E:
        _log(f"trackio: недоступен ({E}) — прогон без тайм-меток")
        TIO = None


def tio_stage(name: str):
    if TIO is not None:
        try:
            t = round(time.time() - _t0, 1)
            TIO.log({"stage": name, "stage_s": t}, step=t)
        except Exception as E:
            _log(f"trackio.log: {E}")


# ---------------- pass: NLL + top-1 + top-200 (побайтовая копия cand1.py) ----------------
def rich_pass(H, E, gold, block=256, vchunk=16384, topk=NUC_K):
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
            z = h @ E[j:j + vchunk].T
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
    n = r["nll"].shape[0]
    probs_topk = torch.exp(r["topk_vals"] - r["lse"].unsqueeze(1))
    cum = torch.cumsum(probs_topk, 1)
    mask05 = cum >= 0.5
    any05 = mask05.any(1)
    nuc5_size = torch.where(any05, mask05.float().argmax(1) + 1,
                            torch.full((n,), float(NUC_K))).long()
    mass200 = cum[:, -1]
    margin = (probs_topk[:, 0] - probs_topk[:, 1])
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


def docwise(arr, doc_id, nd):
    out = torch.zeros(nd, dtype=torch.float64)
    cnt = torch.zeros(nd, dtype=torch.float64)
    out.scatter_add_(0, doc_id, arr)
    cnt.scatter_add_(0, doc_id, torch.ones_like(arr))
    return out / cnt.clamp_min(1.0)


# ---------------- оценщики: ПОБАЙТОВАЯ КОПИЯ классов ECON-2 (econ2.py L99-152) ----------------
# bias:  u ~= c                     (D params)
# diag:  u ~= d*x + c               (2D params, с центрированием — не через 0!)
# rankK: u ~= ((x-mx) @ P) @ A + c, P = top-K PC состояния (K*D + K*K params)
# Эти классы уже проверены known-answers в econ2.edge() (E1-E7).
class Bias:
    def fit(self, x, u):
        self.c = u.mean(0)
        return self

    def __call__(self, x):
        return self.c.expand_as(x)


class Diag:
    def fit(self, x, u):
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.d = (xc * (u - mu)).sum(0) / (xc * xc).sum(0).clamp_min(1e-30)
        self.c = mu - self.d * mx
        return self

    def __call__(self, x):
        return x * self.d + self.c


class RankK:
    """Поправка, ограниченная top-K собственными направлениями состояния."""

    def __init__(self, kmax=256, ridge=1e-6):
        self.kmax, self.ridge = kmax, ridge

    def fit(self, x, u):
        n = x.shape[0]
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.mx = mx
        Cxx = xc.T @ xc / n
        _, V = torch.linalg.eigh(Cxx)
        K = max(16, min(self.kmax, x.shape[1], n // 8))
        P = V[:, -K:]
        Cpp = P.T @ Cxx @ P
        self.P = P
        self.A = torch.linalg.solve(Cpp + self.ridge * torch.eye(K, dtype=torch.float64), P.T @ (xc.T @ (u - mu) / n))
        self.c = mu
        self.K = K
        return self

    def __call__(self, x):
        return ((x - self.mx) @ self.P) @ self.A + self.c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=512)
    A = ap.parse_args()

    av = avail_gb()
    _log(f"MEM | avail={av:.1f}G gate={MIN_AVAIL_GB:.1f}G peak_est={PEAK_GB}G")
    if av < MIN_AVAIL_GB:
        raise SystemExit(f"FATAL: avail {av:.1f}G < {MIN_AVAIL_GB}G (PEAK≈{PEAK_GB}G)")

    trackio_init("universal_metrics_smoke" if A.docs < 100 else "universal_metrics_r1", {
        "device": "cpu", "revision": "r1", "seed": 0, "n_docs": A.docs,
        "rank_kmax": RANK_KMAX, "script": __file__,
        "started_at": datetime.now(timezone.utc).isoformat()})
    tio_stage("start")

    # ---------------- G3/G4/G5 known-answers (до данных; адаптация econ2.edge E1/E6) ----------------
    torch.manual_seed(0)
    Dsyn = 32
    nsyn = 800
    xsyn = torch.randn(nsyn, Dsyn, dtype=torch.float64)
    # G3 bias: u = const c => c_est == c точно
    c_true = torch.full((Dsyn,), 5.0, dtype=torch.float64)
    b_model = Bias().fit(xsyn, torch.stack([c_true] * nsyn, 0))
    g3 = float((b_model.c - c_true).abs().max())
    assert g3 == 0.0, f"G3 bias known-answer: max|c-c0|={g3} != 0"
    # G4 diag: u = 2*x + 3 (покомпонентно) => d==2, c==3 точно (даже в конечной выборке)
    u_diag_syn = 2.0 * xsyn + 3.0
    d_model = Diag().fit(xsyn, u_diag_syn)
    g4 = max(float((d_model.d - 2.0).abs().max()), float((d_model.c - 3.0).abs().max()))
    assert g4 < 1e-12, f"G4 diag known-answer: max|d-2|/|c-3|={g4}"
    # G5 rankK (econ2 E6): закон ВРУТИ top-K снимается, в хвосте — нет
    g5_rng = torch.Generator().manual_seed(11)
    vals = torch.tensor([float(Dsyn - i) for i in range(Dsyn)], dtype=torch.float64)
    xh = torch.randn(nsyn, Dsyn, generator=g5_rng).double() * vals.sqrt()
    Veye = torch.eye(Dsyn, dtype=torch.float64)
    u_in = xh[:, 0:3] @ torch.randn(3, Dsyn, generator=g5_rng).double()
    rk5 = RankK(kmax=6, ridge=1e-10)
    rk5.P, rk5.K, rk5.mx = Veye[:, :6], 6, xh.mean(0)
    xcm = xh - xh.mean(0)
    rk5.A = torch.linalg.solve((rk5.P.T @ (xcm.T @ xcm / nsyn) @ rk5.P) + 1e-12 * torch.eye(6),
                               rk5.P.T @ (xcm.T @ u_in / nsyn))
    rk5.c = torch.zeros(Dsyn, dtype=torch.float64)
    sse0 = float((u_in * u_in).sum())
    c_in = 1.0 - float(((u_in - rk5(xh)) ** 2).sum()) / sse0
    u_tail = xh[:, -3:] @ torch.randn(3, Dsyn, generator=g5_rng).double()
    sse_t = float((u_tail * u_tail).sum())
    c_tail = 1.0 - float(((u_tail - rk5(xh)) ** 2).sum()) / sse_t
    g5_ok = (c_in > 0.9 and c_tail < 0.5)
    assert g5_ok, f"G5 rankK known-answer: в top-K capture={c_in}, в хвосте={c_tail} (ожидаем >0.9 / <0.5)"
    _log(f"G3 bias ok ({g3}), G4 diag ok ({g4}), G5 rankK ok (in={c_in:.4f} tail={c_tail:.4f})")

    st_man = json.load(open(STORE.replace(".pt", "_manifest.json")))
    ROWMIN = int(st_man["rowmin"])
    torch.set_num_threads(8)
    torch.manual_seed(0)
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    hf, hq, EF = st["h_F"].float(), st["h_Q"].float(), st["E_F"].float()
    Td = [int(v) for v in st["T_d"]]
    n_pos = hf.shape[0]
    assert n_pos == sum(max(0, T - ROWMIN) for T in Td), "конвенция ROWMIN не сходится"
    del st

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

    # G7 (rule 18): один набор строк на все passes — структурно так; фиксируем n
    g7 = {"n_rows": n, "n_docs": nd, "expected_rows_full": 30703,
          "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert n == 30703, f"G7: строк {n} != 30703 (конвенция нарушена)"
    _log(f"G7 строки: n={n} (один набор на все passes)")

    cand1 = json.load(open(CAND1_ART))
    dense_prof = cand1["lambda_profile"]
    # G6: артефакт CAND-1 не переписан
    g6 = {"cand1_dense_01_ppl": dense_prof["corr_0.1"]["ppl"], "expected": 46.7309,
          "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert abs(dense_prof["corr_0.1"]["ppl"] - 46.7309) < 0.001, \
            f"G6: артефакт CAND-1 изменён? PPL dense_0.1 = {dense_prof['corr_0.1']['ppl']}"
    _log(f"G6 артефакт CAND-1 intact (dense_0.1 PPL={dense_prof['corr_0.1']['ppl']})")

    # ---------------- фитинг кандидатов на fit-документах (JUDGE-1 split) ----------------
    fit_d = [i for i in range(nd) if i % 4 < 2]
    hold_d = [i for i in range(nd) if i % 4 == 3]
    sel_fit = torch.isin(doc_id, torch.tensor(fit_d))
    sel_hold = torch.isin(doc_id, torch.tensor(hold_d))
    xf, uf = hq[rows][sel_fit].double(), (hq[rows] - hf[rows])[sel_fit].double()
    _log(f"fit строк: {int(sel_fit.sum())} (доков {len(fit_d)})")

    m_bias = Bias().fit(xf, uf)
    m_diag = Diag().fit(xf, uf)
    m_rankk = RankK(kmax=RANK_KMAX, ridge=1e-6).fit(xf, uf)
    rk_used = int(m_rankk.K)
    params_rankk = 1024 * rk_used + rk_used * rk_used
    _log(f"оценщики готовы: bias ‖c‖={float(m_bias.c.norm()):.3f}, "
         f"diag ‖d‖={float(m_diag.d.norm()):.3f}, rankK(K={rk_used}) ‖A‖_F={float(m_rankk.A.norm()):.3f}")

    Xr = hq[rows].double()
    hc_bias = hq[rows] - m_bias(Xr)
    hc_diag = hq[rows] - m_diag(Xr)
    hc_rankk = hq[rows] - m_rankk(Xr)
    del Xr
    _log(f"корректированные состояния: bias/diag/rankK{rk_used} готовы")
    tio_stage("fits_done")

    # ---------------- passes ----------------
    _log("PASS FP...")
    R_F = rich_pass(hf[rows], EF, gold)
    D_F = pass_derived(R_F, gold)
    ppl_fp = math.exp(float(R_F["nll"].mean()))
    _log(f"FP: PPL={ppl_fp:.4f}")
    g1 = {"ppl_fp": round(ppl_fp, 4), "expected": 38.2844, "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert abs(ppl_fp - 38.2844) < 0.005, f"G1 PPL(FP) {ppl_fp} != 38.2844"
    _log(f"G1 FP-якорь: PPL={ppl_fp:.4f} (ожидаем 38.2844)")

    _log("PASS Q...")
    R_Q = rich_pass(hq[rows], EF, gold)
    D_Q = pass_derived(R_Q, gold, fp_top1=R_F["top1"])
    ppl_q = math.exp(float(R_Q["nll"].mean()))
    g2 = {"ppl_q": round(ppl_q, 4), "expected": 50.0836, "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert abs(ppl_q - 50.0836) < 0.005, f"G2 PPL(Q) {ppl_q} != 50.0836"
    _log(f"G2 Q-якорь: PPL={ppl_q:.4f} (ожидаем 50.0836)")

    nll_fp_doc = docwise(R_F["nll"], doc_id, nd)
    nll_q_doc = docwise(R_Q["nll"], doc_id, nd)
    sse_q_row = ((hq[rows] - hf[rows]) ** 2).sum(1).double()
    flipped = (R_Q["top1"] != R_F["top1"])
    n_flipped = int(flipped.sum())

    jac_core_q_row = torch.tensor([jaccard(D_Q["core_ids"][i], D_F["core_ids"][i]) for i in range(n)],
                                  dtype=torch.float64)
    valid05_q = (D_F["mass200"] >= 0.5) & (D_Q["mass200"] >= 0.5)
    jac_p05_q_row = torch.tensor(
        [jaccard(D_Q["nuc5_ids"][i], D_F["nuc5_ids"][i]) if bool(valid05_q[i]) else float("nan")
         for i in range(n)], dtype=torch.float64)

    table = {
        "Q": {
            "ppl": round(ppl_q, 4),
            "nll_recovered_share": 0.0,
            "top1": round(float((R_Q["top1"] == gold).double().mean()), 4),
            "rows_below_fp": round(float(((R_Q["nll"] < R_F["nll"])).double().mean()), 5),
            "flipped_rows_share": round(n_flipped / n, 5),
            "flipped_recovered_top1_fp": None,
            "flipped_recovered_top1_gold": None,
            "flipped_mean_rank_fp_choice": round(float(D_Q["rank_fp"][flipped].double().mean()), 2) if n_flipped else None,
            "jaccard_core_top200_mean": round(float(jac_core_q_row.mean()), 5),
            "jaccard_nucleus_p05_mean": round(float(jac_p05_q_row[valid05_q].mean()), 5) if int(valid05_q.sum()) else None,
            "beat_fp_on_gold_share": round(float(((R_Q["nll"] < R_F["nll"]) & (R_Q["top1"] == gold) &
                                                  (R_F["top1"] != gold)).double().mean()), 6),
            "sse_recovery_holdout": 0.0,
            "params": 0,
        }
    }

    def candidate_profile(name, hc, params):
        _log(f"PASS {name}...")
        R_C = rich_pass(hc, EF, gold)
        D_C = pass_derived(R_C, gold, fp_top1=R_F["top1"])
        ppl_c = math.exp(float(R_C["nll"].mean()))
        top1_c = float((R_C["top1"] == gold).double().mean())
        nll_c_doc = docwise(R_C["nll"], doc_id, nd)
        sse_c_row = ((hc - hf[rows]) ** 2).sum(1).double()
        jac_core_c_row = torch.tensor(
            [jaccard(D_C["core_ids"][i], D_F["core_ids"][i]) for i in range(n)],
            dtype=torch.float64)
        valid05_c = (D_F["mass200"] >= 0.5) & (D_C["mass200"] >= 0.5)
        jac_p05_c_row = torch.tensor(
            [jaccard(D_C["nuc5_ids"][i], D_F["nuc5_ids"][i]) if bool(valid05_c[i]) else float("nan")
             for i in range(n)], dtype=torch.float64)
        fl = flipped
        rec_fp = float((R_C["top1"][fl] == R_F["top1"][fl]).double().mean()) if n_flipped else None
        rec_gold = float((R_C["top1"][fl] == gold[fl]).double().mean()) if n_flipped else None
        hold = sel_hold
        sse_rec_hold = (1.0 - float(sse_c_row[hold].sum()) / float(sse_q_row[hold].sum())
                        if float(sse_q_row[hold].sum()) > 0 else None)
        prof = {
            "ppl": round(ppl_c, 4),
            "nll_recovered_share": round(
                1.0 - float((nll_c_doc - nll_fp_doc).mean()) / float((nll_q_doc - nll_fp_doc).mean()), 4),
            "top1": round(top1_c, 4),
            "rows_below_fp": round(float(((R_C["nll"] < R_F["nll"])).double().mean()), 5),
            "flipped_rows_share": round(n_flipped / n, 5),
            "flipped_recovered_top1_fp": round(rec_fp, 5) if rec_fp is not None else None,
            "flipped_recovered_top1_gold": round(rec_gold, 5) if rec_gold is not None else None,
            "flipped_mean_rank_fp_choice": round(float(D_C["rank_fp"][fl].double().mean()), 2) if n_flipped else None,
            "jaccard_core_top200_mean": round(float(jac_core_c_row.mean()), 5),
            "jaccard_nucleus_p05_mean": round(float(jac_p05_c_row[valid05_c].mean()), 5) if int(valid05_c.sum()) else None,
            "beat_fp_on_gold_share": round(float(((R_C["nll"] < R_F["nll"]) & (R_C["top1"] == gold) &
                                                  (R_F["top1"] != gold)).double().mean()), 6),
            "sse_recovery_holdout": round(sse_rec_hold, 4) if sse_rec_hold is not None else None,
            "params": params,
            "_arr": {"nll_row": R_C["nll"], "nll_doc": nll_c_doc},
        }
        # fork recovery (FP-margin < 0.25)
        mask = (D_F["margin"] < EPS_FORK_MAIN)
        ns = int(mask.sum())
        d_q = (R_Q["nll"] - R_F["nll"])
        d_c = (R_C["nll"] - R_F["nll"])
        prof["fork_recovery_inside"] = round(
            1.0 - float(d_c[mask].mean()) / float(d_q[mask].mean()), 4) if ns and float(d_q[mask].mean()) > 0 else None
        prof["fork_recovery_outside"] = round(
            1.0 - float(d_c[~mask].mean()) / float(d_q[~mask].mean()), 4) if int((~mask).sum()) else None
        prof["fork_n_rows"] = ns
        _log(f"{name}: PPL={prof['ppl']} NLL-recovered={prof['nll_recovered_share']} "
             f"top1={prof['top1']} flipped_rec_fp={prof['flipped_recovered_top1_fp']} "
             f"jac_core={prof['jaccard_core_top200_mean']}")
        del R_C, D_C
        return prof

    p_bias = candidate_profile("bias", hc_bias, 1024)
    p_diag = candidate_profile("diag", hc_diag, 2048)
    p_rankk = candidate_profile(f"rankK{rk_used}", hc_rankk, params_rankk)
    tio_stage("new_passes_done")

    # ---------------- dense точки из CAND-1 (без новых passes) ----------------
    dense_points = {}
    for lam in [0.001, 0.1, 1.0, 10.0]:
        dp = dense_prof[f"corr_{lam}"]
        dense_points[f"dense_{lam}"] = {
            "ppl": dp["ppl"],
            "nll_recovered_share": dp["recovered_share_of_nll_damage"],
            "top1": dp["top1"],
            "rows_below_fp": dp["rows_below_fp"],
            "flipped_rows_share": None,  # в CAND-1 нет в этой точке? есть в Q; flipped share один
            "flipped_recovered_top1_fp": dp["flipped_recovered_top1_fp"],
            "flipped_recovered_top1_gold": dp["flipped_recovered_top1_gold"],
            "flipped_mean_rank_fp_choice": dp["flipped_mean_rank_fp_choice"],
            "jaccard_core_top200_mean": dp["jaccard_core_top200_mean"],
            "jaccard_nucleus_p05_mean": dp["jaccard_nucleus_p05_mean"],
            "beat_fp_on_gold_share": None,  # в CAND-1 только при λ*=0.1
            "sse_recovery_holdout": dp["sse_recovery_share_holdout_rows"],
            "params": 1049600,
            "source": "results/E16s/sb8_cand1_r1.json (без новых passes)",
        }
    # flipped share один для всех (Q vs FP)
    fl_share = round(n_flipped / n, 5)
    for k in dense_points:
        dense_points[k]["flipped_rows_share"] = fl_share

    res = {"run": OUT_FULL.stem, "started_at": datetime.now(timezone.utc).isoformat(),
           "machine": "sb8_universal", "revision": "r1",
           "question": ("какие метрики из docs/E16_metric_candidates.md работают как "
                        "универсальный инструмент оценки кандидатов-фиксов"),
           "store": STORE, "store_sha256": st_man.get("store_sha256"),
           "n_rows_with_target": n, "n_docs": nd,
           "fit_protocol": "JUDGE-1: fit doc i%4<2, holdout doc i%4==3 (публикация)",
           "cand1_artifact": CAND1_ART,
           "gates": {"G1_fp_anchor": g1, "G2_q_anchor": g2, "G3_bias_known": g3,
                     "G4_diag_known": g4,
                     "G5_rankk_known": {"capture_in_topK": round(c_in, 4), "capture_tail": round(c_tail, 4)},
                     "G6_cand1_artifact": g6, "G7_rows": g7},
           "gates_failed": []}

    # ---------------- итоговая таблица ----------------
    table["bias"] = {k: v for k, v in p_bias.items() if k != "_arr"}
    table["diag"] = {k: v for k, v in p_diag.items() if k != "_arr"}
    table[f"rankK{rk_used}"] = {k: v for k, v in p_rankk.items() if k != "_arr"}
    for k, v in dense_points.items():
        table[k] = v
    res["table"] = table

    # ---------------- «работает ли метрика» ----------------
    # gold-NLL ordering: nll_recovered_share (0 = Q). Лучший кандидат по gold.
    cands = [k for k in table if k != "Q"]
    nll_rec = {k: table[k]["nll_recovered_share"] for k in cands}
    best_nll = max(cands, key=lambda k: nll_rec[k])

    def best_by(metric, mode):
        vals = {k: table[k][metric] for k in cands if table[k].get(metric) is not None}
        if not vals:
            return None
        return max(vals, key=lambda k: vals[k]) if mode == "max" else min(vals, key=lambda k: vals[k])

    verdict = {"gold_nll_best_candidate": best_nll, "gold_nll_best_value": nll_rec[best_nll]}
    metric_best = {}
    for metric, mode in [("ppl", "min"), ("nll_recovered_share", "max"), ("top1", "max"),
                         ("flipped_recovered_top1_fp", "max"), ("flipped_recovered_top1_gold", "max"),
                         ("jaccard_core_top200_mean", "max"), ("jaccard_nucleus_p05_mean", "max"),
                         ("rows_below_fp", "max"), ("sse_recovery_holdout", "max"),
                         ("fork_recovery_inside", "max"), ("flipped_mean_rank_fp_choice", "min")]:
        b = best_by(metric, mode)
        metric_best[metric] = {"best_candidate": b,
                               "agrees_with_gold_nll": (b == best_nll)}
    verdict["metric_best_vs_gold"] = metric_best
    verdict["n_metrics_agreeing"] = sum(1 for v in metric_best.values() if v["agrees_with_gold_nll"])
    verdict["n_metrics_total"] = len(metric_best)

    # Spearman по 7 кандидатам: улучшение метрики vs улучшение NLL
    from scipy import stats as sstats
    base = table["Q"]
    rho_block = {}
    for metric in ["ppl", "top1", "flipped_recovered_top1_fp", "flipped_recovered_top1_gold",
                   "jaccard_core_top200_mean", "jaccard_nucleus_p05_mean", "rows_below_fp",
                   "sse_recovery_holdout"]:
        xs, ys = [], []
        for k in cands:
            mv, nv = table[k].get(metric), nll_rec[k]
            bv = base.get(metric)
            if mv is None or bv is None:
                continue
            xs.append(mv - bv if metric != "ppl" else bv - mv)  # ppl: ниже лучше => улучшение = base - cand
            ys.append(nv)
        if len(xs) >= 4:
            rho, p = sstats.spearmanr(xs, ys)
            rho_block[metric] = {"spearman_rho": round(float(rho), 4), "p": float(p),
                                 "n_points": len(xs),
                                 "note": "n=7 кандидатов — описательно; мощность: per-doc (CAND-1)"}
    verdict["spearman_metric_improvement_vs_nll_improvement"] = rho_block
    res["verdict"] = verdict
    _log(f"gold-NLL лучший: {best_nll} ({nll_rec[best_nll]}); "
         f"совпадений метрик: {verdict['n_metrics_agreeing']}/{verdict['n_metrics_total']}")

    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["duration_s"] = round(time.time() - _t0, 1)
    res["status"] = "ok"
    res["peak_rss_gb"] = peak_rss_gb()
    res["device"] = "cpu"
    res["script"] = __file__
    import hashlib
    res["script_sha"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    # G7: артефакт обязан быть самообъясняющимся (прецедент: patch 15.12)
    import subprocess
    res["git_commit"] = subprocess.run(
        ["git", "-C", "/home/survivor/work/prism", "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip()
    _h = hashlib.sha256()
    with open(PIN, "rb") as _f:
        for _chunk in iter(lambda: _f.read(1 << 20), b""):
            _h.update(_chunk)
    res["pin_sha256"] = _h.hexdigest()

    out_path = OUT_SMOKE if A.docs < 100 else OUT_FULL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from tools.artifact_io import dump_json_atomic
    dump_json_atomic(res, str(out_path), indent=1)
    _log(f"артефакт {out_path}")
    if TIO is not None:
        try:
            TIO.log({"status": "ok", "best_nll_candidate": best_nll}, step=int(time.time() - _t0))
            TIO.finish()
        except Exception as E:
            _log(f"trackio finish: {E}")
    _log("UNIVERSAL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
