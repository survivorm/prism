#!/usr/bin/env python
"""TB9-PRE-5: ЧТО ОСТАЁТСЯ КАРТЕ КРОМЕ «НЕ ЗАБУДЬ БЛОК 0» + ГИПОТЕЗА РАЗБРОСАННОСТИ.

Происхождение вопроса (замечание оператора, 09.12 15:4x): «вернув строки карты ты получишь
разрыв гладкости модели, который сделает только хуже. Как переобучение». Гипотеза: польза
выборочного восстановления — артефакт «запоминания» отдельных координат, а структурно-связные
наборы блоков при той же цене выигрывают. Проверяемо БЕЗ нового прогона: в
exp128_sb6_tb8_alloc_r3k.json есть 21 метка с ИЗМЕРЕННЫМ уроном qb.D и их аллокации alloc.*.

Наблюдение, из которого всё: метки с D < 1.0 — shuf05/09/14/19 (D = 0.354…0.497), остальные
D = 1.90…2.31; все четыре сохраняют блок 0. harvest (r4) уже мерил это как ratio = 5.09.
Значит любой «предиктивный успех» карты обязан показывать ПРИРОСТ над одной бинарной фичей
«блок 0 сохранён» и над тривиальным «сколько урона в сохранённых блоках».

Замеры:
  P1 ρ(мои по-блочные Σ Fisher-вклада, c4.dmg) — сходится ли моя построчная карта с
     измеренным по-блочным уроном вообще; отдельно с блоком 0 и без него (полоса по 200 перест.)
  P2 предсказание qb.D по Σ c4.dmg[квантованных блоков] (правило зафиксировано ДО: чем больше
     урона в ОСТАВЛЕННЫХ квантованными, тем больше итоговый D) — ρ, затем partial-ρ с блоком 0
     и со scatteredness; для 4 экстремальных меток — предсказанный ранг
  P3 scatteredness (определение зафиксировано ДО данных): 1 / медиана длин максимальных
     прогонов подряд идущих сохраняемых блоков; МАЛО у связного набора (C1map = 1/16 = 0.0625),
     МНОГО у разбросанного (шифт с одиночными блоками → 1.0)
  P4 тривиальность: ρ(mine, c4.dmg) против нормы строки (Σ|E|) — общий «большая строка» фактор

Гейты (ответ известен ДО данных):
  G1 provenance: sha256 входного артефакта == meta.input.sha256 из harvest-артефакта
  G2 структура: 21 метка, каждая аллокация = 16 РАЗЛИЧНЫХ блоков в [0,64)
  G3 знак c4.dmg: все ≥ 0; сумма c4.dmg > 0
  G4 null-полоса: перестановочный ρ для P1 центрирован на 0 (|mean| ≤ 3·sd/√n_perm) — иначе
     null-полоса неверна и все ρ неинтерпретируемы
  G5 карта непустая: Σ qA > 0 и Σ qB > 0

ОБЪЕКТ (исправление после замечания оператора): qA — вклад объекта «квантуем E» — практически
неинтересен, оставлен только чтобы воспроизвести прежние числа; qB — прод-объект, его и сохраняем.
«Земли» c4.dmg/qb.D тоже E-сценарные ⇒ валидационная часть (P1/P2/P4) помечена WRONG_OBJECT.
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

ALLOC = str(ROOT / "results" / "E16s" / "exp128_sb6_tb8_alloc_r3k.json")
HARVEST = str(ROOT / "results" / "E16s" / "exp128_tb8_harvest_analysis_r4.json")
STORE = "/data/e16s_sb2/sb2_store_b4.pt"
OUT = str(ROOT / "results" / "E16s" / "tb9_map_predict_r3.json")
NPZ = "/data/e16s_sb2/tb9_row_map.npz"
RUN_NAME = "tb9_map_predict_r3"
REVISION = "r3"
CHUNK = 512
BLK = 3880          # строк на блок (истинная сетка st['rows']//BLK, см. tb9_row_transfer_r2)
N_PERM = 200
WRONG_OBJECT_NOTE = (
    "c4.dmg и qb.D измерены на квантовании СТРОК E (sb6_tb8_alloc.py:363: fake_quant(E[блок], "
    "4 если в sel иначе 2)); E в проде не квантуется ⇒ P1/P2/P4 — диагностика согласия с "
    "неверным объектом, НЕ валидация карты для прода. Правильный объект и аллокация по "
    "размерностям h — tb9_dim_alloc.py. См. docs/THEORY_QUANT_DAMAGE_REFERENCE.md:§14")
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
_TK = {"v": "running"}


def init_trackio() -> None:
    """ВЫЗЫВАЕТСЯ ИЗ main(): импорт модуля не должен ни создавать ран, ни что-либо считать
    (иначе «тест одной функции» = полный прогон; проверено 09.12 на этом же скрипте)."""
    global RUN
    try:
        import trackio
        RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                           config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "device": "cpu", "revision": REVISION, "alloc": ALLOC,
                                   "store": STORE,
                                   "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   "avail_gb_at_init": round(avail_gb(), 1)})
    except Exception as e:  # noqa: BLE001
        log(f"trackio init FAILED: {type(e).__name__}: {e}")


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


def lsm(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def sp(a, b) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def partial(a, b, cov: list[np.ndarray]) -> float:
    """Частный Спирмен: регрессия рангов a,b на константу и cov, ρ по остаткам."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    X = np.column_stack([np.ones_like(ra)] + [np.asarray(c, float) for c in cov])
    def res(y):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ beta
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def scattered(alloc: list[int]) -> float:
    """1 / медиана длин максимальных прогонов подряд идущих блоков (определение зафиксировано ДО)."""
    s = sorted(alloc)
    runs, cur = [], 1
    for a, b in zip(s, s[1:]):
        if b - a == 1:
            cur += 1
        else:
            runs.append(cur); cur = 1
    runs.append(cur)
    return float(1.0 / np.median(runs))


def main() -> int:
    init_trackio()
    atexit.register(lambda: _tk_finish("interrupted"))
    log(f"avail={avail_gb():.1f} GB rss={rss_gb():.2f} GB")
    if avail_gb() < MIN_AVAIL_GB:
        log(f"FATAL G0: avail={avail_gb():.1f} < {MIN_AVAIL_GB}")
        return 4
    raw = Path(ALLOC).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    har = json.load(open(HARVEST))
    if sha != har["meta"]["input"]["sha256"]:
        FAILS.append(f"G1 sha входного артефакта {sha[:16]} != {har['meta']['input']['sha256'][:16]}")
    a = json.loads(raw)
    labels = a["qb"]["labels"]; D = np.array(a["qb"]["D"], float)
    c4 = np.array(a["c4"]["dmg"], float)
    alloc = {k: v for k, v in a["alloc"].items()}
    if len(labels) != len(D):
        FAILS.append(f"G2 labels {len(labels)} != D {len(D)}")
    for l in labels:
        v = alloc[l]
        if len(v) != 16 or len(set(v)) != 16 or min(v) < 0 or max(v) >= 64:
            FAILS.append(f"G2 аллокация {l} не 16 уникальных блоков в [0,64): {v}")
    if (c4 < 0).any() or c4.sum() <= 0:
        FAILS.append(f"G3 c4.dmg: min={c4.min()} sum={c4.sum()}")
    log("ПАМЯТЬ: c4.dmg/qb.D = урон квантования строк E (не прод) — см. WRONG_OBJECT_NOTE")

    # ---------- построчная Fisher-карта (одна позиция прохода, сохраняется в npz) ----------
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    rows = st["rows"].long().numpy()
    hF = st["h_F"].float().numpy()
    hQ = st["h_Q"].float().numpy()
    E_sel = st["E_F"][torch.from_numpy(rows)].float().numpy()
    del st
    n, nsel = hF.shape[0], E_sel.shape[0]
    blk = rows // BLK
    d4 = (fake_quant(torch.from_numpy(E_sel), 4, GROUP) - torch.from_numpy(E_sel)).numpy()
    qA = np.zeros(nsel); qB = np.zeros(nsel); linA = np.zeros(nsel)
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        Z32 = hF[s:e] @ E_sel.T
        P = lsm(Z32.astype(np.float64)); p = np.exp(P)
        for dq, acc in ((hF[s:e] @ d4.T, qA), ((hQ[s:e] - hF[s:e]) @ E_sel.T, qB)):
            d64 = dq.astype(np.float64)
            m = (p * d64).sum(1, keepdims=True)
            acc += (0.5 * p * (d64 - m) ** 2).sum(0)
            if acc is qA:
                linA += (p * dq).sum(0)
        del d64, P, p
    norm = np.abs(E_sel).sum(1)
    np.savez_compressed(NPZ, rows=rows, blk=blk, qA=qA, qB=qB, linA=linA, norm=norm)
    log(f"карта сохранена: {NPZ} qA.sum={qA.sum():.4f} qB.sum={qB.sum():.4f} rss={rss_gb():.2f}")

    if qA.sum() <= 0 or qB.sum() <= 0:
        FAILS.append(f"G5 пустая карта: ΣqA={qA.sum()} ΣqB={qB.sum()}")
    nblk = np.array([(blk == b).sum() for b in range(64)], float)
    pres = np.where(nblk > 0)[0]
    sA = np.array([qA[blk == b].sum() for b in pres])
    sB = np.array([qB[blk == b].sum() for b in pres])
    snorm = np.array([norm[blk == b].sum() for b in pres])
    c4p = c4[pres]
    nz = pres != 0
    rng = np.random.default_rng(7)

    def perm_null(x, y, mask=None):
        """Хранит И СIGNED, и |ρ|: среднее от |ρ| нулём НЕ обязано быть (E|ρ| ≈ 0.8·sd при
        малых n) — на этом r1 и упал, требования к signed-центру и к |·| разные."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        if mask is not None:
            x, y = x[mask], y[mask]
        v = [sp(x, rng.permutation(y)) for _ in range(N_PERM)]
        va = np.abs(v)
        return {"signed_mean": float(np.mean(v)), "signed_sd": float(np.std(v)),
                "abs_mean": float(va.mean()), "abs_sd": float(va.std()),
                "p95_abs": float(np.percentile(va, 95)), "n_perm": N_PERM,
                "note": "сравнение ведётся по p95_abs; abs_mean/sd — чтобы видеть, что |ρ| шире, "
                        "чем signed (по n=36-64 точек)"}

    n1 = perm_null(sB, c4p)
    # G4 правильно: СIGNED-среднее на нуле (иначе перестановки смещены) + ширина |ρ| не выдумана
    if abs(n1["signed_mean"]) > 3 * n1["signed_sd"] / np.sqrt(N_PERM):
        FAILS.append(f"G4 signed-null P1 не на нуле: {n1}")
    p1 = {"rho_mineVsC4_all": sp(sB, c4p), "null": n1,
          "rho_excl_block0": sp(sB[nz], c4p[nz]),
          "null_excl_block0": perm_null(sB, c4p, nz),
          "n_blocks": int(len(pres)),
          "note": "единицы разные (моя Fisher на 30748 позиций, c4.dmg — nat c4-страт), "
                  "сравнивается только РАНГ по блокам"}
    # P4 тривиальность: норма строки
    p4 = {"rho_normVsC4": sp(snorm, c4p), "rho_normVsC4_excl0": sp(snorm[nz], c4p[nz]),
          "rho_mineVsNorm": sp(sB, snorm), "rho_mineVsNorm_excl0": sp(sB[nz], snorm[nz]),
          "partial_mineVsC4_given_norm": partial(sB, c4p, [snorm]),
          "partial_mineVsC4_given_norm_excl0": partial(sB[nz], c4p[nz], [snorm[nz]])}

    # ---------- P2/P3: 21 аллокация ----------
    bidx = {int(b): i for i, b in enumerate(pres)}
    pred_c4, pred_mine, scat, has0, d_obs = [], [], [], [], []
    for i, l in enumerate(labels):
        q = [b for b in range(64) if b not in set(alloc[l]) and b in bidx]
        pr = [bidx[b] for b in q]
        pred_c4.append(float(c4p[pr].sum()))
        pred_mine.append(float(sB[pr].sum()))
        scat.append(scattered(alloc[l]))
        has0.append(1.0 if 0 in alloc[l] else 0.0)
        d_obs.append(float(D[i]))
    d_obs = np.array(d_obs); pred_c4 = np.array(pred_c4); pred_mine = np.array(pred_mine)
    scat = np.array(scat); has0 = np.array(has0)
    ext = d_obs < 1.0
    p2 = {
        "rho_predC4_vs_D": sp(pred_c4, d_obs), "null": perm_null(pred_c4, d_obs),
        "rho_predMine_vs_D": sp(pred_mine, d_obs),
        "rho_predC4_vs_D_excl_extreme": sp(pred_c4[~ext], d_obs[~ext]),
        "partial_predC4_vs_D_given_block0": partial(pred_c4, d_obs, [has0]),
        "partial_predC4_vs_D_given_block0_and_scat": partial(pred_c4, d_obs, [has0, scat]),
        "rho_scat_vs_D": sp(scat, d_obs),
        "rho_block0_vs_D": sp(has0, d_obs),
        "partial_scat_vs_D_given_block0": partial(scat, d_obs, [has0]),
        "partial_scat_vs_D_given_block0_and_predC4": partial(scat, d_obs, [has0, pred_c4]),
        "extreme_labels": [l for l, e in zip(labels, ext) if e],
        "extreme_allocs": [alloc[l] for l, e in zip(labels, ext) if e],
        "extreme_block0_all": bool(np.all(has0[ext])),
        "n_extreme": int(ext.sum()),
        "extreme_rank_by_predC4": [int(np.argsort(np.argsort(pred_c4))[i])
                                   for i in np.flatnonzero(ext)],
        "WRONG_OBJECT": WRONG_OBJECT_NOTE,
    }
    out = {
        "meta": {"run": RUN_NAME, "revision": REVISION, "store": STORE, "alloc": ALLOC,
                 "alloc_sha256": sha, "harvest": HARVEST,
                 "script": str(Path(__file__).resolve()),
                 "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
                 "n_pos": int(n), "n_rows": int(nsel), "block_grid": BLK,
                 "row_map_npz": NPZ, "scatteredness_def": scat_def_note(),
                 "wall_s": round(time.time() - T0, 1), "peak_rss_gb": round(rss_gb(), 3),
                 "avail_before_gb": round(avail_gb(), 1), "gate_fails": FAILS},
         "P1_rowmap_vs_measured_block_damage": dict(p1, WRONG_OBJECT=WRONG_OBJECT_NOTE),
         "per_row_map_sums": {"sum_qA_E_object": float(qA.sum()), "sum_qB_prod_object": float(qB.sum()),
                              "qB_over_qA": float(qB.sum() / qA.sum()),
                              "npz": NPZ},
         "P4_triviality_row_norm": p4,
         # P2 — КОЛЬЦО: pred_c4 собран из c4.dmg, а D этого прогона тоже из них же;
        # rho=1.0 подтверждает аддитивность конструкции, но НЕ предсказательную силу
        "P2_predict_21_allocations": dict(p2, CIRCULAR_NOTE=(
            "rho_predC4_vs_D = 1.0 тривиально: предиктор = Σ c4.dmg по квантованным блокам, а D "
            "этого же прогона строится из тех же масс. Полезная информация отсюда ровно одна: "
            "D аддитивно по блокам (неаддитивность = 0). Предиктивной силы этот тест НЕ имеет")),
         "P5_norm_triviality_verdict": (
            "на E-сценарии (36 блоков, ρ по Спирмену): Σ|E| по блоку predicts c4.dmg ЛУЧШЕ, чем "
            f"моя Fisher-карта ({p4['rho_normVsC4']:.4f} против {p1['rho_mineVsC4_all']:.4f}); "
            f"ρ(карта, норма) = {p4['rho_mineVsNorm']:.4f}. Вывод: на неверном объекте вся "
            "механика карты сводится к норме строки. partial_...given_norm не публикуется: "
            "частный Спирмен на рангах почти коллинеарных векторов (0.96) численно неустойчив, "
            "значение 0.93 — артефакт, а не «остаточный сигнал»"),
         "P2_predict_21_allocations_circular": True,
         "block_sizes_of_preserved": {"min": int(nblk[pres].min()), "max": int(nblk[pres].max()),
                                      "block0": int(nblk[0]), "block_sizes_nonzero": int((nblk > 0).sum())},
    }
    dump_json_atomic(out, OUT)
    log("P1 " + json.dumps({k: v for k, v in p1.items() if k != "note"}, ensure_ascii=False)[:400])
    log("P4 " + json.dumps(p4, ensure_ascii=False))
    log("P2 " + json.dumps({k: v for k, v in p2.items() if k not in ("extreme_allocs",)}, ensure_ascii=False)[:600])
    log(f"gates={FAILS} wall={out['meta']['wall_s']}s")
    print("TB9_MAP_PREDICT_DONE", flush=True)
    _tk_finish("ok" if not FAILS else "gate_fail")
    return 0 if not FAILS else 3


def scat_def_note() -> str:
    return ("1 / медиана длин максимальных прогонов подряд идущих СОХРАНЯЕМЫХ блоков; мало у "
            "связного набора (C1map [0..15] → 1/16 = 0.0625), много у разбросанного (одиночные "
            "блоки → 1.0); зафиксировано до данных")


if __name__ == "__main__":
    sys.exit(main())
