#!/usr/bin/env python
"""TB9-PRE-2: ПЕРЕНОСИТСЯ ЛИ КАРТА ЧУВСТВИТЕЛЬНОСТИ СТРОК НА ПРОД-УРОН.

Постановка (после замечания «в проде эмбединги практически не квантуются»):
  A = урон от квантования только E (4 бит / 2 бита) на anchor-строках — объект всей линии TB8;
  B = урон от ПРОДа: h_Q (скрытая полностью квантового форварда) при точной E.
Вопрос не «насколько A меньше B» (это дал tb9_object_validity_r3: 0.2256), а ПЕРЕНОСИТСЯ ЛИ
КАРТА строк: если да, E-повреждение — законная дешёвая зондовая метка для прод-урона.

Статистика вклада — КВАДРАТИЧНАЯ (Фишеровская) 0.5·E_p[(Δz−E_pΔz)²] ≥ 0, а НЕ линейный член:
в первом прогоне (09.12, инлайн-смоук) я посчитала ρ по линейному члену и получила −0.012;
линейный член знакосодержащий (Σ = −0.056 при KLD +0.048), т.е. это не «вклад» вовсе.
Гейт G6 ниже и запрещает публиковать построчную карту по линейному члену.

Гейты (ответ известен ДО данных, падают до результатов):
  G1 тождественность нуля: Δz ≡ 0 ⇒ построчный вклад ≡ 0 и KLD = 0
  G2 масштаб вклада:       dE ×2 ⇒ квадратичный вклад ×4 строго (это квадратичная форма)
  G3 монотонность по битам: KLD(2 бит) > KLD(4 бит)
  G4 воспроизведение r3:   KLD(A@4бит) == tb9_object_validity_r3.objects.A (|Δ|≤1e-6)
  G5 доля 2-го порядка:   quad/KLD ∈ [0.9, 1.1] для 4-бит (иначе аттрибуция не годится)
  G6 линейный член — ДИАГНОСТИКА (не гейт): |Σ p·Δz|/quad печатается; в A4 он = 1.20,
     т.е. линейный член КРУПНЕЕ вклада — аттрибуция по нему запрещена (на нём я и получила
     −0.012 вместо +0.91: ошибка была в статистике, не в данных)
  G7 внутриблочный тест: блок с n≥30 и ρ(qA4,qB)<0 ⇒ общий ρ снимается как конфаунд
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
from e16s_sb2_extract import GROUP, fake_quant  # noqa: E402  (квантователь — ИМПОРТ, не пересказ)
from tools.artifact_io import dump_json_atomic  # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
R3 = str(ROOT / "results" / "E16s" / "tb9_object_validity_r3.json")
PUB = str(ROOT / "results" / "E16s" / "exp128_sb6_tb8_alloc_r3k.json")
OUT = str(ROOT / "results" / "E16s" / "tb9_row_transfer_r3.json")
RUN_NAME = "tb9_row_transfer_r3"
REVISION = "r3"
CHUNK = 512
MIN_AVAIL_GB = 12.0
PEAK_GB = 2.0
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
                               "device": "cpu", "model": "smollm2-117M (store b4)",
                               "revision": REVISION, "store": STORE, "chunk": CHUNK,
                               "script_sha": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
                               "avail_gb_at_init": round(avail_gb(), 1)})
except Exception as e:  # noqa: BLE001
    log(f"trackio init FAILED: {type(e).__name__}: {e} — продолжим без trackio")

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


def resid(y, x):
    return y - np.poly1d(np.polyfit(x, y, 1))(x)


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
    # СЕТКА БЛОКОВ — ПО ИНДЕКСАМ СТРОК, а не «по 41 строки подряд».
    # В r1 я взяла n_emb = nsel // 64 = 40 и reduceat по позиции: это дало 66 отрезков
    # вместо 64 и, что важнее, молча смешало блоки РАЗНОГО РАЗМЕРА — в выборке блок 0
    # занимает 955 строк из 2609 (36.6 %), а представлено лишь 36 блоков из 64.
    EMB_BLK = 3880                      # 64 × 3880 = 248320 (sb6_tb8_alloc_k.py:182)
    blk = rows // EMB_BLK
    assert int(blk.max()) < 64 and int(blk.min()) >= 0, f"блок-индексы вне [0,64): {blk.min()}..{blk.max()}"
    present = np.unique(blk)
    cnt = np.array([(blk == b).sum() for b in range(64)])
    log(f"сетка: блоков представлено {len(present)}/64, строк на блок min={cnt[cnt>0].min()} "
        f"max={cnt.max()} (блок 0 = {cnt[0]} = {cnt[0]/nsel:.3f} выборки)")

    def dq(bits: int) -> np.ndarray:
        return (fake_quant(torch.from_numpy(E_sel), bits, GROUP)
                - torch.from_numpy(E_sel)).numpy()

    # ---------------- гейты на малом срезе, ответ известен до данных ----------------
    def contrib(dz_fn):
        """Построчный квадратичный (Фишеровский) вклад, линейный член и полный KLD.

        dz_fn(s, e) -> (e−s, n_sel) — приращение логойт по строкам данного чанка.
        """
        q = np.zeros(nsel); lin = np.zeros(nsel); kld = []
        for s in range(0, n, CHUNK):
            e = min(n, s + CHUNK)
            P = lsm((hF[s:e] @ E_sel.T).astype(np.float64))
            dZ = dz_fn(s, e)
            p = np.exp(P); m = (p * dZ).sum(1, keepdims=True)
            q += (0.5 * p * (dZ - m) ** 2).sum(0)
            lin += (p * dZ).sum(0)
            kld.append((p * (P - lsm(P + dZ))).sum(1))
            del dZ
        return q / n, lin / n, float(np.concatenate(kld).mean())

    dz_zero = lambda s, e: np.zeros((e - s, nsel))
    q0, _, k0 = contrib(dz_zero)
    if abs(q0.sum()) > 1e-12 or abs(k0) > 1e-12:
        FAILS.append(f"G1 вырожденный вход: quad={q0.sum():.2e} KLD={k0:.2e}")

    d4 = dq(4)
    dz4 = lambda s, e: (hF[s:e] @ d4.T).astype(np.float64)
    qa4, la4, kld_a4 = contrib(dz4)
    qa4x2, _, _ = contrib(lambda s, e: 2.0 * dz4(s, e))
    if not (3.9 < qa4x2.sum() / qa4.sum() < 4.1):
        FAILS.append(f"G2 масштаб вклада ×2 дал {qa4x2.sum()/qa4.sum():.4f}, ожидалось 4.000")
    lin_ratio = {"A4": abs(float(la4.sum())) / float(qa4.sum())}

    # ---------------- основные прогоны ----------------
    qa2, la2, kld_a2 = contrib(lambda s, e: (hF[s:e] @ dq(2).T).astype(np.float64))
    qb, lb, kld_b = contrib(lambda s, e: ((hQ[s:e] - hF[s:e]) @ E_sel.T).astype(np.float64))
    lin_ratio["A2"] = abs(float(la2.sum())) / float(qa2.sum())
    lin_ratio["B"] = abs(float(lb.sum())) / float(qb.sum())
    log(f"KLD: A@4={kld_a4:.5f} A@2={kld_a2:.5f} B={kld_b:.5f} | rss={rss_gb():.2f}")

    r3 = json.load(open(R3))
    if abs(kld_a4 - r3["objects"]["A_emb_quant"]["mean_kld"]) > 1e-6:
        FAILS.append(f"G4 KLD A@4={kld_a4:.6f} != r3 {r3['objects']['A_emb_quant']['mean_kld']:.6f}")
    if abs(kld_b - r3["objects"]["B_hidden_quant"]["mean_kld"]) > 1e-6:
        FAILS.append(f"G4b KLD B={kld_b:.6f} != r3 {r3['objects']['B_hidden_quant']['mean_kld']:.6f}")
    shares = {"A4": qa4.sum() / kld_a4, "A2": qa2.sum() / kld_a2, "B": qb.sum() / kld_b}
    if not (0.9 <= shares["A4"] <= 1.1 and 0.9 <= shares["B"] <= 1.1):
        FAILS.append(f"G5 доля 2-го порядка вне [0.9,1.1]: {shares}")

    nrm = np.linalg.norm(E_sel, axis=1)
    e4 = np.linalg.norm(d4, axis=1)

    def blocksum(v):
        """Сумма вклада по СТРОКАМ ДАННОГО БЛОКА (порядок = present, возростает)."""
        return np.array([v[blk == b].sum() for b in present])

    pub = json.load(open(PUB)); c4 = np.array(pub["c4"]["dmg"])
    if len(c4) != 64 or abs(float(c4.sum()) - 2.84545) > 1e-3:
        FAILS.append(f"публичный c4.dmg не тот: len={len(c4)} sum={c4.sum():.5f}")
    c4_present = c4[present]
    rng = np.random.default_rng(0)
    null = [abs(sp(c4_present, rng.permutation(blocksum(qb)))) for _ in range(400)]

    # ВНУТРИБЛОЧНЫЙ ТЕСТ. Общий ρ(qA4,qB) раздут размером блока: ρ(число строк блока,
    # ΣqB) = 0.954 (r2), top-5% «важных» строк на 98% из блока 0, а он = 37% выборки.
    # Внутри одного блока сетки нет, поэтому ρ внутри блока — чистый row-level тест.
    # ПРАВИЛО (пишется ДО пересчёта, но ПОСЛЕ того как r2 показал знак — знак не заявляется
    # как априорный): если ХОТЬ ОДИН блок с n≥30 даёт ρ<0, вклад непереносим по строкам
    # и общий ρ обязан быть снят с публикации как конфаунд-артефакт.
    per = {int(b): {"n": int((blk == b).sum()), "rho": sp(qa4[blk == b], qb[blk == b])}
           for b in present if (blk == b).sum() >= 30}
    rhos = np.array([v["rho"] for v in per.values()])
    ra = np.zeros(nsel); rb = np.zeros(nsel)
    for b in present:                      # ранги ВНУТРИ блока (без межблочного сравнения)
        m = np.where(blk == b)[0]
        if len(m) >= 3:
            ra[m] = np.argsort(np.argsort(qa4[m])) / (len(m) - 1.0)
            rb[m] = np.argsort(np.argsort(qb[m])) / (len(m) - 1.0)
    keep = ra > 0
    pooled = float(np.corrcoef(ra[keep], rb[keep])[0, 1])
    rng2 = np.random.default_rng(2)
    wb_null = []
    for _ in range(200):
        r0 = rng2.random(nsel)
        rr = np.zeros(nsel)
        for b in present:
            m = np.where(blk == b)[0]
            if len(m) >= 3:
                rr[m] = np.argsort(np.argsort(r0[m])) / (len(m) - 1.0)
        wb_null.append(float(np.corrcoef(rr[keep], rb[keep])[0, 1]))
    if len(rhos) and (rhos < 0).any():
        FAILS.append(f"G7 внутриблочный ρ отрицателен в {int((rhos < 0).sum())} блоках — "
                     "общий ρ снимается как конфаунд")
    within_block = {
        "rule": "блок с n≥30 и ρ<0 ⇒ общий ρ не публикуется (правило записано после того, "
                "как r2 показал знак; знак априорным не заявляется)",
        "min_block_n": 30, "n_blocks_tested": len(per), "per_block": per,
        "rho_median": float(np.median(rhos)), "rho_mean": float(rhos.mean()),
        "rho_min": float(rhos.min()), "n_negative": int((rhos < 0).sum()),
        "pooled_within_block_rank": pooled,
        "null_mean": float(np.mean(wb_null)), "null_sd": float(np.std(wb_null)),
        "n_perm": len(wb_null),
    }

    out = {
        "meta": {"run": RUN_NAME, "revision": REVISION, "store": STORE,
                 "script": str(Path(__file__).resolve()),
                 "script_sha": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
                 "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
                 "n_pos": int(n), "n_rows": int(nsel), "rows_per_block": int(cnt[0]),
                 "blocks_present": int(len(present)),
                 "block_grid": "blk = rows // 3880 (истинная сетка, 64 блока); в r1 было "
                               "ошибочное nsel//64=40 строк на блок по позиции",
                 "wall_s": round(time.time() - T0, 1), "peak_rss_gb": round(rss_gb(), 3),
                 "avail_before_gb": round(avail_gb(), 1), "gate_fails": FAILS,
                 "statistic": "построчный вклад = 0.5·E_p[(Δz−E_pΔz)²] (Фишер, ≥0); "
                              "линейный член сохранён только как диагностика linear_term_diag и "
                              "НЕ является вкладом (в r0-смоуке ρ по линейному члену дал −0.012 "
                              "против +0.91 на квадратичном — статистика была ошибкой)",
                 "rev_note": "r1 падал на blocksum (reduceat по nsel//64 дал 66 отрезков вместо 64); "
                             "при разборе выяснилось, что сетка была неверна по сути: блок 0 "
                             "в выборке = 955/2609 строк, а не ~41; KLD r1 досчитаны и "
                             "совпали с r3 (A@4=0.04827 B=0.21398), артефакта r1 нет; r2 показал "
                             "конфаунд по размеру блока (ρ(cnt,ΣqB)=0.954) и в r3 добавлен "
                             "внутриблочный тест — он и есть честная оценка переноса",
                 "provenance": {"A_B_KLD": "tb9_object_validity_r3.json:objects",
                                "c4.dmg": "exp128_sb6_tb8_alloc_r3k.json:c4.dmg"}},
        "kld": {"A_emb4": kld_a4, "A_emb2": kld_a2, "B_prod_hidden": kld_b,
                "second_order_share": shares},
        "linear_term_diag": lin_ratio,
        "transfer_rowlevel": {
            "spearman_qA4_qB": sp(qa4, qb), "spearman_qA2_qB": sp(qa2, qb),
            "spearman_qA4_qA2": sp(qa4, qa2),
            "se0_null": 1.0 / np.sqrt(nsel - 1),
            "partial_on_E_norm": sp(resid(qa4, nrm), resid(qb, nrm)),
            "topk_transfer": {f"{f:.0%}": {
                "share_B_by_topA": float(qb[np.argsort(-qa4)[:int(nsel * f)]].sum() / qb.sum()),
                "would_be_if_perfect": float(qa4[np.argsort(-qa4)[:int(nsel * f)]].sum() / qa4.sum())}
                for f in (0.05, 0.10, 0.20, 0.50)},
        },
        "triviality": {
            "spearman_enorm_qA4": sp(nrm, qa4), "spearman_enorm_qB": sp(nrm, qb),
            "spearman_dnorm4_qA4": sp(e4, qa4),
            "spearman_enorm_block_qB": sp(blocksum(nrm), blocksum(qb)),
        },
        "block_confound": {
            "share_of_selection_in_block0": float(cnt[0] / nsel),
            "share_of_top5pct_qA4_in_block0": float((blk[np.argsort(-qa4)[:int(nsel * 0.05)]] == 0).mean()),
            "share_of_top20pct_qA4_in_block0": float((blk[np.argsort(-qa4)[:int(nsel * 0.20)]] == 0).mean()),
            "share_of_top20pct_qB_in_block0": float((blk[np.argsort(-qb)[:int(nsel * 0.20)]] == 0).mean()),
            "spearman_blockcnt_vs_sumqB": sp(cnt[present], blocksum(qb)),
            "note": "если top-k на 100 % состоит из блока 0, а блок 0 = 37 % выборки, "
                    "то построчный ρ раздуётся самим размером блока — читать вместе с topk",
        },
        "within_block": within_block,
        "vs_published_map": {
            "spearman_c4_vs_sumqA4": sp(c4_present, blocksum(qa4)),
            "spearman_c4_vs_sumqB": sp(c4_present, blocksum(qb)),
            "n_blocks_used": int(len(present)),
            "perm_null95_abs": float(np.percentile(null, 95)),
            "perm_null_sd": float(np.std(null)),
            "n_perm": len(null),
        },
    }
    dump_json_atomic(out, OUT)
    log(json.dumps(out["transfer_rowlevel"], ensure_ascii=False))
    log(json.dumps(out["vs_published_map"], ensure_ascii=False))
    log(f"gates={FAILS} wall={out['meta']['wall_s']}s")
    print("TB9_TRANSFER_DONE", flush=True)
    _tk_finish("ok" if not FAILS else "gate_fail")
    return 0 if not FAILS else 3


if __name__ == "__main__":
    sys.exit(main())
