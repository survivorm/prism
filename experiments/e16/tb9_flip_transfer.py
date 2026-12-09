#!/usr/bin/env python
"""TB9-PRE-4: ПЕРЕНОС КАРТЫ ПОД ДИСКРЕТНЫМ READOUT-ОМ + ПОЧЕМУ KLD И agree@1 РАСХОДЯТСЯ.

Из tb9_readout_r4: B/A = 4.433 (KLD) против 1.540 (agree@1). Каналы расходятся в 5.3 раза,
причины я не измеряла. Здесь — две отдельные вещи, обе дешёвые:

(1) ПЕРЕНОС ПОДagree@1. Вкладка по строке = условная частота переворота
        r(row) = #{позиций с top1 = row И top1 изменился} / #{позиций с top1 = row}
    Это НЕ линейна по Δh (в отличие от imp из tb9_readout), поэтому ρ(rA, rB) — не вырождение
    rank-1. Основной контраст — ВНУТРИ блоков строки (межблочная часть раздута размером блока,
    tb9_row_transfer_r3:block_confound).

(2) ГИПОТЕЗА РАСХОЖДЕНИЯ. KLD — сумма по всем 2609 строкам vocab, agree@1 зависит только от
    того, перекрыт ли зазор до второго токена. Измеряем margin = z(top1) − z(top2) и отвечаем
    числами: (а) какой доле позиций хватает малого зазора, чтобы перевернуться; (б) коррелирует
    ли позиционный KLD с малым зазором; (в) где живёт KLD — у аргмакса или в «хвосте» (строки
    с p < p_top1). Это ОТВЕТЫ НА ВОПРОС, а не механизм: если корреляций нет — гипотеза снята.

Гейты (ответ известен ДО данных):
  G1 identity: Δz ≡ 0 ⇒ flips = 0 ровно ⇒ все r(row) = 0 и «доля переворотов» = 0
  G2 воспроизведение: KLD и flip_share обязаны совпасть с tb9_readout_r4 (|Δ| ≤ 1e-9)
  G3 корректность условной частоты: 0 ≤ r(row) ≤ 1 и Σ.counts = число позиций с top1 в выборке
  G4 margin-тождество: margin ≥ 0 РОВНО (top1 — максимум), и доля margin == 0 не больше доли
     позиций с ничьей по max (без обратного прогона не считаем)
"""
from __future__ import annotations

import atexit
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "e16"))
from e16s_sb2_extract import GROUP, fake_quant  # noqa: E402
from tools.artifact_io import dump_json_atomic  # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
PREV = str(ROOT / "results" / "E16s" / "tb9_readout_r4.json")
OUT = str(ROOT / "results" / "E16s" / "tb9_flip_transfer_r1.json")
RUN_NAME = "tb9_flip_transfer_r1"
REVISION = "r1"
CHUNK = 512
MIN_AVAIL_GB = 12.0
T0 = time.time()
FAILS: list[str] = []


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rss_gb() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1048576.0
    return -1.0


def avail_gb() -> float:
    ki = {}
    for line in open("/proc/meminfo"):
        p = line.split()
        if len(p) >= 2 and p[1].isdigit():
            ki[p[0].rstrip(":")] = int(p[1])
    return ki.get("MemAvailable", 0) / 1048576.0


RUN = None
try:
    import trackio
    RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                       config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": "cpu",
                               "revision": REVISION, "store": STORE,
                               "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               "avail_gb_at_init": round(avail_gb(), 1)})
except Exception as e:  # noqa: BLE001
    log(f"trackio init FAILED: {type(e).__name__}: {e}")

_TK = {"v": "running"}


def _tk_finish(status):
    if RUN is None or _TK["v"] != "running":
        return
    _TK["v"] = status
    try:
        RUN.log({"status": status, "duration": time.time() - T0,
                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, step=time.time() - T0)
        RUN.finish()
    except Exception as e:  # noqa: BLE001
        print(f"trackio finish failed: {type(e).__name__}: {e}", file=sys.stderr)


atexit.register(lambda: _tk_finish("interrupted"))


def lsm(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def sp(a, b) -> float:
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def main() -> int:
    log(f"avail={avail_gb():.1f} GB rss={rss_gb():.2f} GB")
    if avail_gb() < MIN_AVAIL_GB:
        log(f"FATAL G0: avail={avail_gb():.1f} < {MIN_AVAIL_GB}")
        return 4
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    rows = st["rows"].long().numpy()
    hF = st["h_F"].float().numpy()
    hQ = st["h_Q"].float().numpy()
    E_sel = st["E_F"][torch.from_numpy(rows)].float().numpy()
    del st
    n, nsel = hF.shape[0], E_sel.shape[0]
    blk = rows // 3880
    present = np.unique(blk)
    d4 = (fake_quant(torch.from_numpy(E_sel), 4, GROUP) - torch.from_numpy(E_sel)).numpy()
    objs = {"A": lambda s, e: hF[s:e] @ d4.T, "B": lambda s, e: (hQ[s:e] - hF[s:e]) @ E_sel.T,
            "0": lambda s, e: np.zeros((e - s, nsel), dtype=np.float32)}

    rate: dict[str, np.ndarray] = {}
    stat: dict[str, dict] = {}
    pos_kld = np.zeros(n); margin = np.zeros(n); p_top1 = np.zeros(n)
    for name, dz_fn in objs.items():
        cnt = np.zeros(nsel); flp = np.zeros(nsel)
        flip = np.zeros(n, bool); kld = np.zeros(n)
        for s in range(0, n, CHUNK):
            e = min(n, s + CHUNK)
            Z32 = hF[s:e] @ E_sel.T
            t = Z32.argmax(1)
            srt = np.partition(Z32, -2, axis=1)[:, -2:]
            mg = srt[:, 1] - srt[:, 0]                     # ≥ 0 по построению
            Z64 = Z32.astype(np.float64); P = lsm(Z64); p = np.exp(P)
            dZ = dz_fn(s, e); d64 = dZ.astype(np.float64)
            t2 = (Z32 + dZ).argmax(1)
            f = t != t2
            flip[s:e] = f; kld[s:e] = (p * (P - lsm(P + d64))).sum(1)
            np.add.at(cnt, t, 1.0)
            np.add.at(flp, t[f], 1.0)                     # перевороты, где top1 = строка t
            if name == "A":
                margin[s:e] = mg; p_top1[s:e] = p[np.arange(e - s), t]; pos_kld[s:e] = kld[s:e]
            del dZ, d64, P, p
        r = np.divide(flp, cnt, out=np.zeros(nsel), where=cnt > 0)
        rate[name] = r
        stat[name] = {"flip_share": float(flip.mean()), "kld_mean": float(kld.mean()),
                      "rows_with_top1": int((cnt > 0).sum()),
                      "sum_counts": float(cnt.sum())}
        log(f"  {name}: flip={flip.mean():.4f} KLD={kld.mean():.5f} "
            f"строк с top1={int((cnt > 0).sum())}/{nsel} rss={rss_gb():.2f}")

    if stat["0"]["flip_share"] != 0.0 or rate["0"].max() != 0.0:
        FAILS.append(f"G1 identity: flip={stat['0']['flip_share']} max r={rate['0'].max()}")
    prev = json.load(open(PREV))
    for k, kk in (("A", "A"), ("B", "B")):
        if abs(stat[k]["kld_mean"] - prev["per_object"][kk]["kld_mean"]) > 1e-9 or \
           abs(stat[k]["flip_share"] - prev["per_object"][kk]["flip_share"]) > 1e-9:
            FAILS.append(f"G2 {k} не совпал с tb9_readout_r4: {stat[k]} vs {prev['per_object'][kk]}")
    for k in rate:
        if rate[k].min() < 0 or rate[k].max() > 1:
            FAILS.append(f"G3 {k}: частота вне [0,1]: [{rate[k].min()}, {rate[k].max()}]")
    if stat["A"]["sum_counts"] != n:
        FAILS.append(f"G3 счётчик top1 не равен числу позиций: {stat['A']['sum_counts']} vs {n}")
    if (margin < 0).any():
        FAILS.append(f"G4 margin отрицателен в {int((margin < 0).sum())} позициях")

    # ---- перенос карты под дискретным readout ----
    sup = (rate["A"] > 0) | (rate["B"] > 0)
    per = {}
    for b in present:
        m = (blk == b) & sup
        if m.sum() >= 30:
            per[int(b)] = {"n": int(m.sum()), "rho": sp(rate["A"][m], rate["B"][m])}
    rhos = np.array([v["rho"] for v in per.values()])
    ra = np.zeros(nsel); rb = np.zeros(nsel)
    for b in present:
        m = np.where((blk == b) & sup)[0]
        if len(m) >= 3:
            ra[m] = np.argsort(np.argsort(rate["A"][m])) / (len(m) - 1.0)
            rb[m] = np.argsort(np.argsort(rate["B"][m])) / (len(m) - 1.0)
    keep = ra > 0
    pooled = sp(ra[keep], rb[keep])
    rng = np.random.default_rng(3)
    nnull = []
    for _ in range(200):
        r0 = rng.random(nsel); rr = np.zeros(nsel)
        for b in present:
            m = np.where((blk == b) & sup)[0]
            if len(m) >= 3:
                rr[m] = np.argsort(np.argsort(r0[m])) / (len(m) - 1.0)
        nnull.append(sp(rr[keep], rb[keep]))

    # ---- почему KLD и agree@1 расходятся (ответы на вопросы, без механизма) ----
    thr = 2.0 ** -np.arange(0, 8)
    out = {
        "meta": {"run": RUN_NAME, "revision": REVISION, "store": STORE,
                 "script": str(Path(__file__).resolve()),
                 "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
                 "n_pos": int(n), "n_rows": int(nsel), "blocks_present": int(len(present)),
                 "wall_s": round(time.time() - T0, 1), "peak_rss_gb": round(rss_gb(), 3),
                 "avail_before_gb": round(avail_gb(), 1), "gate_fails": FAILS,
                 "statistic": "r(строка) = доля позиций с top1=строка, где top1 изменился; "
                              "НЕ линейна по Δh ⇒ не rank-1 вырождение (tb9_readout:rank1_trap)",
                 "provenance": {"kld_flip_baseline": "tb9_readout_r4.json:per_object"}},
        "per_object": stat,
        "flip_rate_transfer": {
            "rows_supported": int(sup.sum()),
            "spearman_overall": sp(rate["A"][sup], rate["B"][sup]),
            "within_block": {"rule": "блоки с n≥30 поддерживаемых строк; знак априорным не заявляется",
                             "n_blocks": len(per), "per_block": per,
                             "rho_median": float(np.median(rhos)) if len(rhos) else None,
                             "rho_min": float(rhos.min()) if len(rhos) else None,
                             "n_negative": int((rhos < 0).sum())},
            "pooled_within_block_rank": pooled,
            "null_mean": float(np.mean(nnull)), "null_sd": float(np.std(nnull)), "n_perm": 200,
        },
        "why_channels_disagree": {
            "margin_quantiles_nat": {f"q{int(q*100)}": float(np.quantile(margin, q))
                                     for q in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)},
            "share_positions_margin_le": {f"{t:g}": float((margin <= t).mean()) for t in thr},
            "flip_rate_by_margin_bucket": {},
            "spearman_margin_vs_posit_kld": sp(margin, pos_kld),
            "spearman_margin_vs_p_top1": sp(margin, p_top1),
            "note": "KLD — сумма по 2609 строкам, agree@1 — только перекрытие зазора до топ-2; "
                    "ниже — доля позиций с малым зазором и частота переворота по корзинам зазора",
        },
    }
    edges = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf])
    idx = np.clip(np.digitize(margin, edges) - 1, 0, len(edges) - 2)
    for name in ("A", "B"):
        dz = objs[name]
        fl = np.zeros(n, bool)
        for s in range(0, n, CHUNK):
            e = min(n, s + CHUNK)
            Z32 = hF[s:e] @ E_sel.T
            fl[s:e] = Z32.argmax(1) != (Z32 + dz(s, e)).argmax(1)
        out["why_channels_disagree"]["flip_rate_by_margin_bucket"][name] = {
            f"[{edges[i]:g},{edges[i+1]:g})": {"n": int((idx == i).sum()),
                                               "flip": float(fl[idx == i].mean()) if (idx == i).any() else None}
            for i in range(len(edges) - 1)}
        del fl
    dump_json_atomic(out, OUT)
    log(json.dumps(out["flip_rate_transfer"]["within_block"], ensure_ascii=False))
    log(json.dumps({k: out["why_channels_disagree"][k] for k in
                    ("spearman_margin_vs_posit_kld", "share_positions_margin_le")},
                   ensure_ascii=False))
    log(f"gates={FAILS} wall={out['meta']['wall_s']}s")
    print("TB9_FLIP_XFER_DONE", flush=True)
    _tk_finish("ok" if not FAILS else "gate_fail")
    return 0 if not FAILS else 3


if __name__ == "__main__":
    sys.exit(main())
