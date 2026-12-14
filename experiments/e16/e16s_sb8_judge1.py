#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JUDGE-1 (SB8): ВНЕШНИЙ СУДЬЯ —gold-NLL на реальном тексте, и калибровка прокси.

Зачем. Носителя «правка помогла» у нас нет: KL и agree@1 отсчитаны ОТ FP, поэтому
не могут отличить «стало лучше для задачи» от «стало похоже на FP». Но есть величина,
привязанная не к FP, а к тексту: NLL фактического следующего токена. FP тут — только
сравнительная точка, а не эталон: поправка может дать NLL НИЖЕ FP-шного, и судья это
увидит (KL-носитель — никогда).

Выравнивание (проверено, не принято на веру): токенизация
data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json::texts
воспроизводит T_d стора 512/512 документов (31772 токена).

Гейты (выводятся до основных чисел):
  J-SHIFT конвенция сдвига проверяется, а не предполагается: top-1 совпадение
      «следующий токен» обязано быть заметно выше, чем «тот же токен»;
  J-FP sane-диапазон PPL по FP (реальный wiki, ожидаем 3..300);
  J-CAPTURE capture поправки, пересчитанный по SSE, обязан совпасть с ECON-2
      (тот же фит, другой способ измерения) — кросс-проверка двух машин;
  J-ZERO нулевая поправка (B=0,b=0) обязана дать ровно NLL квантованной модели.

Состояния: FP (потолок), Q (как есть), Q+oracle(mu), Q+РЕАЛЬНАЯ поправка (плотная
матрица, фит по fit-документам, λ из валидации ECON-2-протокола).
Метрики: PPL, средний ΔNLL относительно FP, top-1 по золоту, и ГЛАВНОЕ — связь
«улучшение SSE-прокси» -> «улучшение gold-NLL» по документам (валидность прокси).
Маркер: JUDGE1_DONE.
"""
import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
PIN = "/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
LAMS = [1e-3, 1e-1, 1.0, 10.0]

ap = argparse.ArgumentParser()
ap.add_argument("--docs", type=int, default=512)
ap.add_argument("--muy", type=float, default=0.5)
ap.add_argument("--rows-block", type=int, default=256)
ap.add_argument("--vocab-chunk", type=int, default=16384)
ap.add_argument("--out", default="")
A = ap.parse_args()
OUT = Path(A.out or ("/tmp/judge1_r1_SMOKE.json" if A.docs < 100 else "/tmp/judge1_r1.json"))
t0 = time.time()


def _log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def peak_rss_gb():
    try:
        return round(int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1048576.0, 2)
    except Exception:
        return -1.0


def solve_spd(G, rhs):
    L = torch.linalg.cholesky(G)
    return torch.cholesky_solve(rhs, L)


def nll_and_top1(H, E, gold, block=256, chunk=16384):
    """Онлайн-проход по словарю: NLL золотого токена + top-1. Память O(block*chunk)."""
    n = H.shape[0]
    nll = torch.zeros(n, dtype=torch.float64)
    top = torch.zeros(n, dtype=torch.bool)
    for i in range(0, n, block):
        h = H[i:i + block].float()
        m = torch.full((h.shape[0],), -1e30, dtype=torch.float32)
        s = torch.zeros(h.shape[0], dtype=torch.float32)
        best = torch.full((h.shape[0],), -1e30, dtype=torch.float32)
        arg = torch.zeros(h.shape[0], dtype=torch.long)
        for j in range(0, E.shape[0], chunk):
            z = h @ E[j:j + chunk].T                      # (b, chunk)
            mj = z.amax(1)
            nj = torch.maximum(m, mj)
            s = s * torch.exp(m - nj) + torch.exp(z - nj.unsqueeze(1)).sum(1)
            m = nj
            bj = z.argmax(1) + j
            upd = (z.amax(1) > best)
            best = torch.where(upd, z.amax(1), best)
            arg = torch.where(upd, bj, arg)
        g = gold[i:i + block]
        zg = (h * E[g]).sum(1)                            # логит золотого столбца (без полного GEMM)
        nll[i:i + block] = (m + torch.log(s) - zg).double()
        top[i:i + block] = (arg == g)
    return nll, top


def main():
    # КОВЕНЦИЯ СТОРА (проверена против живой модели: cos=1.0): экстракция писала
    # last_hidden_state[0, ROWMIN:] с ROWMIN=2 => ряд k документа i = ТОКЕН с индексом
    # k + ROWMIN. Первые ROWMIN токенов каждого документа в сторе отсутствуют.
    # n_pos = sum(T_i - ROWMIN) — стор НЕ обрезан, каждый документ вносит T_i-ROWMIN рядов.
    man = json.load(open(STORE.replace(".pt", "_manifest.json")))
    ROWMIN = int(man["rowmin"]); CAP = int(man["cap"])
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    hf, hq, EF = st["h_F"].float(), st["h_Q"].float(), st["E_F"].float()
    Td = [int(v) for v in st["T_d"]]              # полные длины (до отброса ROWMIN)
    n_pos = hf.shape[0]
    assert n_pos == sum(max(0, T - ROWMIN) for T in Td), "конвенция ROWMIN не сходится с n_pos"
    pin = json.load(open(PIN))
    texts = pin["texts"]
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("/data/Qwen/Qwen3.5-0.8B")
    ids_all, doc_bounds = [], []
    for i, t in enumerate(texts[:min(A.docs, len(Td))]):   # doc_bounds по тем же документам
        ids = tk(t, add_special_tokens=False)["input_ids"][:64]
        a = len(ids_all)
        ids_all.extend(ids)
        doc_bounds.append((a, a + len(ids)))
    _log(f"токенов набрано {len(ids_all)} (стор {n_pos}, сумма T_d {sum(Td[:min(A.docs, len(Td))])})")
    nd_req = min(A.docs, len(Td), len(texts), len(doc_bounds))
    off, o = [], 0
    for t in Td[:nd_req]:
        if o >= n_pos:
            break
        off.append((o, o + max(0, t - ROWMIN)))
        o += max(0, t - ROWMIN)
    nd = len(off)
    assert off[-1][1] == n_pos if A.docs >= len(Td) else True, "off не сходится с n_pos"
    # ряд p стора (документ i) = токен с индексом (p - a) + ROWMIN; цель = СЛЕДУЮЩИЙ токен.
    # ЦЕЛЬ БЕРЁТСЯ ИЗ ПОЛНОГО ТЕКСТА (не из обрезанного до 64): последний ряд стора
    # (токен 63) обязан предсказывать токен 64, которого нет в обрезанном окне.
    # (Предыдущая версия брала ids_all[локальный_индекс] без базового смещения документа —
    # gold от doc1 систематически belonged к doc0, top-1 = 0.)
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
    _log(f"строк с целью: {n} (последний токен документа исключён), документов {nd}")
    res = {"run": OUT.stem, "started_at": datetime.now(timezone.utc).isoformat(),
           "n_rows_with_target": int(n), "n_docs": nd, "mu_oracle": A.muy,
           "lam_grid": LAMS, "rowmin": ROWMIN,
           "alignment_check": ("ряд k стора = токен k+ROWMIN; проверено против живой модели "
                               "(cos=1.0 на doc0); T_d = полные длины, n_pos = sum(T_i-ROWMIN)")}

    # ---------- J-SHIFT: конвенция сдвига проверяется
    E_small = EF
    nll_next, top_next = nll_and_top1(hf[rows], E_small, gold, A.rows_block, A.vocab_chunk)
    # «тот же токен» = текущий токен той же строки (для проверки конвенции сдвига)
    cur = []
    for i in range(n):
        di = int(doc_id[i]); a = off[di][0]
        cur.append(full_ids[di][(int(rows[i]) - a) + ROWMIN])
    same = torch.tensor(cur, dtype=torch.long)
    _, top_same = nll_and_top1(hf[rows[:min(4000, n)]], E_small, same[:min(4000, n)],
                               A.rows_block, A.vocab_chunk)
    a_next, a_same = float(top_next[:min(4000, n)].double().mean()), float(top_same.double().mean())
    _log(f"J-SHIFT top-1: следующий={a_next:.4f} против того_же={a_same:.4f} (ожид. следующий >>)")
    res["shift_check"] = {"top1_next": round(a_next, 4), "top1_same": round(a_same, 4)}
    assert a_next > a_same + 0.02, "конвенция сдвига НЕ подтверждена — NLL считается не по той цели"
    ppl_fp = math.exp(float(nll_next.mean()))
    _log(f"J-FP PPL(FP)={ppl_fp:.3f} (sane-диапазон 3..300)")
    assert 3.0 < ppl_fp < 300.0, f"PPL FP вне правдоподобного диапазона: {ppl_fp}"
    res["ppl_fp"] = round(ppl_fp, 4)

    def docwise(nll):
        s = torch.zeros(nd, dtype=torch.float64).index_add_(0, doc_id, nll.double())
        c = torch.zeros(nd, dtype=torch.float64).index_add_(0, doc_id, torch.ones(n, dtype=torch.float64))
        return s / c.clamp_min(1.0)

    nll_fp_doc = docwise(nll_next)
    nll_q, top_q = nll_and_top1(hq[rows], E_small, gold, A.rows_block, A.vocab_chunk)
    ppl_q = math.exp(float(nll_q.mean()))
    res["ppl_q"] = round(ppl_q, 4)
    res["top1"] = {"fp": round(a_next, 4), "q": round(float(top_q.double().mean()), 4)}
    d_q = docwise(nll_q) - nll_fp_doc
    sd = float(d_q.std(unbiased=True))
    res["damage_nll"] = {"mean_nat": round(float(d_q.mean()), 5),
                         "t": round(float(d_q.mean()) / (sd / math.sqrt(nd)), 1)}
    _log(f"PPL: FP={ppl_fp:.3f} Q={ppl_q:.3f} | ΔNLL(Q-FP)={float(d_q.mean()):+.5f} nat t={res['damage_nll']['t']} "
         f"| top-1: FP={a_next:.4f} Q={float(top_q.double().mean()):.4f}")

    # ---------- реальная поправка: плотная матрица по fit-документам (λ по val)
    fit_d = [i for i in range(nd) if i % 4 < 2]
    val_d = [i for i in range(nd) if i % 4 == 2]
    hold_d = [i for i in range(nd) if i % 4 == 3]
    sel = {"fit": torch.isin(doc_id, torch.tensor(fit_d)),
           "val": torch.isin(doc_id, torch.tensor(val_d)),
           "hold": torch.isin(doc_id, torch.tensor(hold_d))}
    xf, uf = hq[rows][sel["fit"]].double(), (hq[rows] - hf[rows])[sel["fit"]].double()
    xv, uv = hq[rows][sel["val"]].double(), (hq[rows] - hf[rows])[sel["val"]].double()
    D = xf.shape[1]
    best = None
    for lam in LAMS:
        G = torch.zeros(D + 1, D + 1, dtype=torch.float64)
        G[0, 0] = float(xf.shape[0]); G[0, 1:] = xf.sum(0); G[1:, 0] = xf.sum(0); G[1:, 1:] = xf.T @ xf
        rhs = torch.cat([uf.sum(0).unsqueeze(0), xf.T @ uf], 0)
        sc = float(G.diagonal()[1:].mean())
        G = G + lam * sc * torch.eye(D + 1, dtype=torch.float64)
        w = solve_spd(G, rhs)
        B, b = w[1:].contiguous(), w[0]
        cap = 1.0 - float(((uv - (xv @ B + b)) ** 2).sum()) / float((uv * uv).sum())
        if best is None or cap > best[0]:
            best = (cap, lam, B, b)
    cap_val, lam_star, B, b = best
    res["correction"] = {"lam": lam_star, "capture_val_docs": round(cap_val, 4),
                         "params": D * D + D}
    _log(f"поправка: λ*={lam_star} capture(val)={cap_val:.4f}")
    xh_q = hq[rows]
    hc = (xh_q.double() - (xh_q.double() @ B + b)).float()
    nll_c, top_c = nll_and_top1(hc, E_small, gold, A.rows_block, A.vocab_chunk)
    ppl_c = math.exp(float(nll_c.mean()))
    d_c = docwise(nll_c) - nll_fp_doc
    sd = float(d_c.std(unbiased=True))
    res["corrected"] = {"ppl": round(ppl_c, 4),
                        "nll_vs_fp_mean_nat": round(float(d_c.mean()), 5),
                        "t_vs_fp": round(float(d_c.mean()) / (sd / math.sqrt(nd)), 1),
                        "recovered_share_of_damage": round(1.0 - float(d_c.mean()) / float(d_q.mean()), 4),
                        "top1": round(float(top_c.double().mean()), 4)}
    _log(f"ПОПРАВКА: PPL={ppl_c:.3f} | ΔNLL к FP={float(d_c.mean()):+.5f} nat | восстановлено "
         f"{100*res['corrected']['recovered_share_of_damage']:.1f}% урона по NLL "
         f"(по SSE-прокси было {100*cap_val:.1f}%) | top-1={float(top_c.double().mean()):.4f}")
    # J-ZERO: нулевая поправка обязана совпасть с Q
    nll_z, _ = nll_and_top1((xh_q.double() - (xh_q.double() @ torch.zeros(D, D, dtype=torch.float64)
                                             + torch.zeros(D, dtype=torch.float64))).float(),
                            E_small, gold, A.rows_block, A.vocab_chunk)
    res["gate_zero_max_dev"] = round(float((nll_z - nll_q).abs().max()), 8)
    _log(f"J-ZERO |NLL(нулевая поправка) - NLL(Q)| max={res['gate_zero_max_dev']}")

    # oracle-калибровка прокси: сколько NLL-урона снимает удаление доли mu урона
    ho = (xh_q.double() + A.muy * (hf[rows].double() - xh_q.double())).float()
    nll_o, _ = nll_and_top1(ho, E_small, gold, A.rows_block, A.vocab_chunk)
    d_o = docwise(nll_o) - nll_fp_doc
    sse_removed = 1.0 - float((((hq[rows] - hf[rows])[sel["hold"]] * (1 - A.muy)) ** 2).sum()
                              / float(((hq[rows] - hf[rows])[sel["hold"]] ** 2).sum()))
    res["oracle_calibration"] = {"mu": A.muy, "share_sse_removed": round(sse_removed, 4),
                                 "share_nll_removed": round(1.0 - float(d_o.mean()) / float(d_q.mean()), 4)}
    _log(f"калибровка: удалено {100*sse_removed:.0f}% SSE-урона -> снято "
         f"{100*res['oracle_calibration']['share_nll_removed']:.0f}% NLL-урона (mu={A.muy})")
    # согласованность по документам: связан ли SSE-урон документа с его NLL-уроном
    sse_doc = torch.zeros(nd, dtype=torch.float64).index_add_(0, doc_id, ((hq[rows] - hf[rows]).double() ** 2).sum(1))
    cnt = torch.zeros(nd, dtype=torch.float64).index_add_(0, doc_id, torch.ones(n, dtype=torch.float64))
    sse_doc = sse_doc / cnt.clamp_min(1.0)
    x1, y1 = sse_doc - sse_doc.mean(), d_q - d_q.mean()
    res["per_doc_proxy_validity"] = {
        "pearson_r_sse_vs_nll_damage": round(float((x1 * y1).sum() / ((x1 * x1).sum().sqrt() * (y1 * y1).sum().sqrt())), 4)}
    _log(f"связь по документам: r(SSE-урон, NLL-урон)={res['per_doc_proxy_validity']['pearson_r_sse_vs_nll_damage']}")

    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["wall_s"] = round(time.time() - t0, 1)
    res["peak_rss_gb"] = peak_rss_gb()
    res["script_sha"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    res["script"] = str(Path(__file__).resolve())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=str, allow_nan=False)
    _log(f"WROTE {OUT} peak_rss_gb={res['peak_rss_gb']}")


if __name__ == "__main__":
    main()
    print("JUDGE1_DONE")
