#!/usr/bin/env python
"""TB9-PRE-3: ОТСЮДА СКАЗАНО ДРУГИМ READOUT-ОМ (agree@1 / Δlogit топ-1) + ловушка rank-1.

Мотивация. tb9_object_validity_r3 и tb9_row_transfer_r3 считают всё по KLD (и по Фишеру из
того же log_softmax) — это ОДИН readout-канал (Р-правило, ось A). По замечанию «не надо
утверждать» величина урона обязана быть проверена вторым readout, не зависящим от суммы по
всему vocab: доля переворотов топ-1 (agree@1) и приращение логойта топ-1.

Грязный замер 09.12 15:3x (инлайн, без артефакта) дал трёхстороннее расхождение, которое и
есть находка: KLD B/A = 4.44, agree@1 B/A = 1.54, Σimp(топ-1) B/A = 8.22. Здесь это
воспроизводится трассируемо, плюс проверяется подозрение, что «перенос» по imp — вырождение.

Гейты (ответ известен ДО данных):
  G1 identity: Δz ≡ 0 ⇒ flips = 0 РОВНО и Σ imp = 0
  G2 KLD-воспроизведение: KLD(A@4) == tb9_object_validity_r3 (|Δ| ≤ 1e-6) — та же аппаратура
  G3 воспроизводимость чанков: agree@1 512 vs 1024 — фактический зазор пишется в
     dtype_fragility.chunk512_vs_1024 (r3: flip_absdiff = 0.0 ровно, kld_absdiff ≤ 6.5e-10).
     Допуски 1e-5/1e-9 оставлены как сетка, но ОБЪЯСНЕНИЕ падения r2 («хрупкость fp32») взято
     назад: оно противоречит flip_absdiff = 0.0.
     (r1: IndexError — flip по позициям, blk по строкам; r2: G3 красным при равных числах)
  G4 degenerate-rank (диагностика, ожидание = РОВНО 1.0000): imp = p_top1·Δh-проекция линейна
     по Δh ⇒ ранг по строкам не зависит от объекта ⇒ ρ(impA,impB) ≡ 1. Если гейт НЕ 1.0 —
     значит imp не тот объект, что заявлен, и выводы по нему пересматриваются.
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
R3 = str(ROOT / "results" / "E16s" / "tb9_object_validity_r3.json")
OUT = str(ROOT / "results" / "E16s" / "tb9_readout_r4.json")
RUN_NAME = "tb9_readout_r4"
REVISION = "r4"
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
                       config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "device": "cpu", "revision": REVISION, "store": STORE,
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
    cnt = np.array([(blk == b).sum() for b in range(64)])
    d4 = (fake_quant(torch.from_numpy(E_sel), 4, GROUP) - torch.from_numpy(E_sel)).numpy()
    objs = {"A": lambda s, e: hF[s:e] @ d4.T, "B": lambda s, e: (hQ[s:e] - hF[s:e]) @ E_sel.T,
            "0": lambda s, e: np.zeros((e - s, nsel), dtype=np.float32)}

    res: dict[str, dict] = {}
    imps: dict[str, np.ndarray] = {}
    chunk_gap: dict[str, dict] = {}
    posk: dict[str, np.ndarray] = {}
    for name, dz_fn in objs.items():
        flip = np.zeros(n, bool)
        t1b = np.zeros(n, dtype=np.int64)
        imp = np.zeros(nsel)
        kld = np.zeros(n)
        for chunk in (512, 1024):        # G3: два чанкования одной величины
            fl = np.zeros(n, bool); kk = np.zeros(n)
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                Z32 = hF[s:e] @ E_sel.T
                P = lsm(Z32.astype(np.float64))
                p = np.exp(P)
                dZ = dz_fn(s, e)
                d64 = dZ.astype(np.float64)
                t = Z32.argmax(1)
                if chunk == 512:
                    t1b[s:e] = blk[t]        # мост readout↔сетка: блок = блок строки топ-1 токена
                fl[s:e] = t != (Z32 + dZ).argmax(1)
                kk[s:e] = (p * (P - lsm(P + d64))).sum(1)
                if chunk == 512:
                    imp += (p[np.arange(e - s), t] * dZ[np.arange(e - s), t]).sum(0)
                    m = (p * d64).sum(1, keepdims=True)
                    posk.setdefault(name, np.zeros(n))[s:e] = (0.5 * p * (d64 - m) ** 2).sum(1)
                del dZ, d64, P, p
            if chunk == 512:
                flip, kld = fl, kk
            elif chunk == 1024:
                chunk_gap[name] = {"flip_absdiff": abs(float(flip.mean()) - float(fl.mean())),
                                   "kld_absdiff": abs(float(kld.mean()) - float(kk.mean()))}
                if chunk_gap[name]["flip_absdiff"] > 1e-5 or chunk_gap[name]["kld_absdiff"] > 1e-9:
                    FAILS.append(f"G3 чанки {name}: {chunk_gap[name]} вне допусков 1e-5 / 1e-9")
        imps[name] = imp / n
        res[name] = {"flip_share": float(flip.mean()), "kld_mean": float(kld.mean()),
                     "sum_imp": float(imp.sum()), "flip": flip, "pos_fisher": posk[name],
                     "t1_block": t1b}
        log(f"  {name}: agree@1-flip={flip.mean():.4f} KLD={kld.mean():.5f} "
            f"Σimp={imp.sum():+.4f} rss={rss_gb():.2f}")

    if abs(res["0"]["kld_mean"]) > 1e-12 or res["0"]["flip_share"] != 0.0 or res["0"]["sum_imp"] != 0.0:
        FAILS.append(f"G1 identity не ноль: KLD={res['0']['kld_mean']:.2e} "
                     f"flip={res['0']['flip_share']} imp={res['0']['sum_imp']:.2e}")
    r3 = json.load(open(R3))
    if abs(res["A"]["kld_mean"] - r3["objects"]["A_emb_quant"]["mean_kld"]) > 1e-6:
        FAILS.append(f"G2 KLD A={res['A']['kld_mean']:.6f} != r3")

    rho_imp = sp(imps["A"], imps["B"])
    if not (rho_imp > 0.9999):
        FAILS.append(f"G4 ожидалось rank-1 вырождение ρ(impA,impB)=1.0, получено {rho_imp:.4f} "
                     "— значит imp не тот объект, выводы пересматриваются")

    # readout-согласие на ОДНОМ объекте B:agree@1 (дискретный) vs Fisher-вклад (непрерывный)
    t1b = res["B"]["t1_block"]
    n_pos_b = np.array([(t1b == b).sum() for b in present])
    fb = np.array([res["B"]["flip"][t1b == b].mean() if (t1b == b).any() else np.nan
                   for b in present])
    ff = np.array([res["B"]["pos_fisher"][t1b == b].mean() if (t1b == b).any() else np.nan
                   for b in present])
    fs = np.array([res["B"]["pos_fisher"][t1b == b].sum() for b in present])
    # группы без позиций дают NaN и молча отравляют весь ρ и null-полосу — режем по n≥50
    ok = n_pos_b >= 50
    fb_k, ff_k, fs_k, np_k = fb[ok], ff[ok], fs[ok], n_pos_b[ok]
    rng = np.random.default_rng(0)
    null = [abs(sp(fb_k, rng.permutation(ff_k))) for _ in range(400)]

    out = {
        "meta": {"run": RUN_NAME, "revision": REVISION, "store": STORE,
                 "script": str(Path(__file__).resolve()),
                 "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
                 "n_pos": int(n), "n_rows": int(nsel), "blocks_present": int(len(present)),
                 "wall_s": round(time.time() - T0, 1), "peak_rss_gb": round(rss_gb(), 3),
                 "avail_before_gb": round(avail_gb(), 1), "gate_fails": FAILS,
                 "objects": {"A": "E→E_q 4 бит, h точная (объект всей линии TB8)",
                             "B": "h_Q из полностью квантового форварда, E целая (прод)",
                             "0": "Δz≡0 (identity-контроль)"},
                 "vocab_note": "усечённый vocab = 2609 строк-якорей (как во всей линии), "
                               "agree@1 = argmax по этим строкам, НЕ по полным 248320"},
        "per_object": {k: {kk: v for kk, v in d.items() if not isinstance(v, np.ndarray)}
                       for k, d in res.items()},
        "ratios_B_over_A": {
            "kld": res["B"]["kld_mean"] / res["A"]["kld_mean"],
            "flip_share": res["B"]["flip_share"] / res["A"]["flip_share"],
            "sum_imp_abs": abs(res["B"]["sum_imp"]) / abs(res["A"]["sum_imp"]),
            "note": "величина «во сколько раз прод больше» зависит от readout — это и есть "
                    "результат; порядок (B > A) во всех readout одинаков",
        },
        "dtype_fragility": {
            "chunk512_vs_1024": chunk_gap,
            "retract": "ОТЗЫВ: в r3 я вписала сюда, что flip чувствителен к порядку fp32-операций "
                       "(и объяснила этим падение G3 в r2). Этот же артефакт её опроверг: "
                       "flip_absdiff = 0.0 РОВНО на обоих объектах, т.е. agree@1 по чанкам "
                       "воспроизводится побайтово. Причина падения r2 — в моей логике сравнения "
                       "веток чанкования (числа были равны уже в r2: 0.167393 vs 0.167393), "
                       "она не измерена; объяснение механизмам не является фактом (п.11)",
        },
        "rank1_trap": {
            "spearman_impA_impB": rho_imp,
            "expected": 1.0,
            "why": "imp_строки = Σ_pos p_top1·Δz_top1 = Σ_pos p_top1·(Δh·E[строка]) линейна по Δh, "
                   "поэтому РАНГИ по строкам не зависят от объекта (A и B отличаются множителем "
                   "по позициям) ⇒ ρ≡1. Это НЕ перенос и НЕ подтверждение: статистика вырождена",
            "within_block_median": float(np.median([sp(imps["A"][blk == b], imps["B"][blk == b])
                                                    for b in present if (blk == b).sum() >= 30])),
        },
        "readout_agreement_on_B": {
            "spearman_blockflip_vs_blockfisher_mean": sp(fb_k, ff_k),
            "spearman_blockflip_vs_blockfisher_sum": sp(fb_k, fs_k),
            "rho_blocksize_vs_blockfishermean": sp(cnt[present][ok], ff_k),
            "n_blocks_with_ge_50_positions": int(ok.sum()),
            "n_pos_max_group": int(np_k.max()), "n_pos_min_group": int(np_k.min()),
            "degenerate_warning": "из 36 блоков топ-1 только 5 имеют ≥50 позиций, один блок "
                                  "содержит 28203 из 30748 позиций: по-блочный readout-контраст "
                                  "здесь фактически двухточечный и НЕ годится как подтверждение", 
            "excluded_blocks_nan_groups": int((~ok).sum()),
            "n_pos_per_top1_block_min": int(n_pos_b.min()), "n_pos_per_top1_block_max": int(n_pos_b.max()),
            "blocks_with_zero_positions": int((n_pos_b == 0).sum()),
            "agg_key": "позиции сгруппированы по БЛОКУ СТРОКИ ТОКЕНА ТОП-1 (иначе flip по "
                       "30748 позициям и blk по 2609 строкам несопоставимы — на этом r1 и упал)",
            "perm_null95_abs": float(np.percentile(null, 95)),
            "spearman_positionwise": sp(res["B"]["pos_fisher"], res["B"]["flip"].astype(float)),
            "se0_positionwise": 1.0 / np.sqrt(n - 1),
            "n_blocks": int(len(present)),
        },
    }
    dump_json_atomic(out, OUT)
    log(json.dumps(out["ratios_B_over_A"], ensure_ascii=False))
    log(json.dumps(out["readout_agreement_on_B"], ensure_ascii=False))
    log(f"gates={FAILS} wall={out['meta']['wall_s']}s")
    print("TB9_READOUT_DONE", flush=True)
    _tk_finish("ok" if not FAILS else "gate_fail")
    return 0 if not FAILS else 3


if __name__ == "__main__":
    sys.exit(main())
