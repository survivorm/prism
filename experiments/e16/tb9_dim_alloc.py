#!/usr/bin/env python
"""TB9-DIM: АЛЛОКАЦИЯ ПО РАЗМЕРНОСТЯМ h НА ПРОД-ОБЪЕКТЕ + ГИПОТЕЗА «РАЗРЫВА ГЛАДКОСТИ».

ПОЧЕМУ ДРУГОЙ ОБЪЕКТ, А НЕ «ЕЩЁ ОДНА ПРОВЕРКА КАРТЫ НА E»
Предыдущие валидации карты опирались на `c4.dmg`/`qb.D`, а те измерены на квантовании СТРОК E
(experiments/e16/sb6_tb8_alloc.py:363: `fake_quant(E[блок], 4 if b in sel else 2, 128)`), которое
в проде не исполняется ⇒ валидация была невалидной, откат в
docs/THEORY_QUANT_DAMAGE_REFERENCE.md:§14. Здесь квантуется ТОЛЬКО h (как в проде), E целая;
единица аллокации — размерность/группа размерностей скрытого состояния.

Δz(S) = ((h_Q − h_F)·1[j ∉ S])·Eᵀ, где S — множество возвращённых в fp16 размерностей.

ВОПРОСЫ (правила решения зафиксированы ДО данных)
Q1 полезна ли карта: KLD(S=top-k по карте) < KLD(S=случайные k) при равном k? Правило: полезна,
   если KLD(map) меньше ВСЕХ n_rand arms того же k (n_rand = 8; сила различения ≤ 1/9, это и есть
   цена «дёшево» — при необходимости n увеличивается, а не интерпретация смягчается).
Q2 (гипотеза оператора) «вернув строки карты ты получишь разрыв гладкости… как переобучение»:
   при равном бюджете и равной ВЕРНУТОЙ МАССЕ КАРТЫ сравниваем набор размерностей
     scatter — k размерностей с наибольшим весом карты (разбросаны по индексу),
     contig  — один непрерывный интервал длины k, у которого Σ веса карты БЛИЖЕ ВСЕГО к Σ scatter,
     scatter4 — тот же бюджет, разложенный на 4 связных куски (промежуточная связность).
   Правило: KLD(contig) < KLD(scatter) ⇒ гипотеза подтверждена; наоборот ⇒ не подтверждена.
   Знак заранее не заявляется.
Q3 неаддитивность: Σ_b KLD(квантуем только группу b) против базового KLD(всё квантовано).

ГЕЙТЫ (ожидаемый ответ известен ДО данных)
  G1 identity: S = все размерности ⇒ Δz ≡ 0 ⇒ KLD = 0 РОВНО и flips = 0 РОВНО
  G2 база: S = ∅ ⇒ KLD == tb9_object_validity_r3:objects.B_hidden_quant.mean_kld (|Δ| ≤ 1e-6)
  G3 неаддитивность |Σsolo − base|/base ≤ 1.0 (больше ⇒ знаки вкладов бессмысленны)
  G4 монотонность по бюджету: KLD(f=0) ≥ KLD(0.5) ≥ KLD(0.75) ≥ KLD(0.9); нарушение = находка,
     пишется в артефакт отдельным полем, а не проглатывается
  G5 карта неотрицательна и Σ w_dim > 0; равновесие масс scatter/contig внутри 5 % (иначе Q2
     сравнивает разные бюджеты и термин «при равной массе карты» ложен)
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
from tools.artifact_io import dump_json_atomic  # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
BASE_ART = str(ROOT / "results" / "E16s" / "tb9_object_validity_r3.json")
OUT = str(ROOT / "results" / "E16s" / "tb9_dim_alloc_r1.json")
RUN_NAME = "tb9_dim_alloc_r1"
REVISION = "r1"
CHUNK = 512
NG = 8            # групп размерностей для оценки неаддитивности
N_RAND = 8        # случайных arms того же размера (Q1)
SEED = 11
MIN_AVAIL_GB = 12.0
T0 = time.time()
FAILS: list[str] = []
PEAK = {"rss": 0.0}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rss_gb() -> float:
    v = 0.0
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            v = int(line.split()[1]) / 1048576.0
    PEAK["rss"] = max(PEAK["rss"], v)
    return v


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
    """из main(): импорт модуля не должен создавать ран (проверено 09.12 на tb9_map_predict)."""
    global RUN
    try:
        import trackio
        RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                           config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "device": "cpu", "revision": REVISION, "store": STORE,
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


def main() -> int:
    init_trackio()
    atexit.register(lambda: _tk_finish("interrupted"))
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
    n, d, nsel = hF.shape[0], hF.shape[1], E_sel.shape[0]
    dQ = (hQ - hF).astype(np.float32)
    log(f"n={n} d_hidden={d} n_rows={nsel}")

    # --- карта по размерностям (диагональная Фишера-оценка, БЕЗ кросс-членов) ---
    # Δz_i = Σ_j Δh_ij E_ij ⇒ диагональный член Σ_i p_i Δz_i² ≥ Σ_j Δh_ij² (Σ_i p_i E_ij²),
    # публикуем именно как верхнюю оценку; кросс-члены измеряются отдельно как Q3-неаддитивность
    E2 = (E_sel.astype(np.float64) ** 2)
    w_dim = np.zeros(d)
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        P = lsm((hF[s:e] @ E_sel.T).astype(np.float64))
        p = np.exp(P)
        w_dim += ((dQ[s:e].astype(np.float64) ** 2) * (p @ E2)).sum(0)
        del P, p
    log(f"карта: Σ={w_dim.sum():.4g} max/med={w_dim.max() / np.median(w_dim):.1f} rss={rss_gb():.2f}")
    if w_dim.min() < 0 or w_dim.sum() <= 0:
        FAILS.append(f"G5 карта: min={w_dim.min():.3e} sum={w_dim.sum():.3e}")

    def kld_of(keep: np.ndarray) -> tuple[float, float]:
        """KLD nat/позиция и доля переворотов при fp16-маске keep (True = НЕ квантуем)."""
        kf = keep.astype(np.float32)
        tot = 0.0; fl = 0
        for s in range(0, n, CHUNK):
            e = min(n, s + CHUNK)
            Z32 = hF[s:e] @ E_sel.T
            P = lsm(Z32.astype(np.float64)); p = np.exp(P)
            dZ = (dQ[s:e] * (1.0 - kf)[None, :]) @ E_sel.T
            t = Z32.argmax(1)
            fl += int((t != (Z32 + dZ).argmax(1)).sum())
            tot += float((p * (P - lsm(P + dZ.astype(np.float64)))).sum())
            del dZ, P, p
        return tot / n, fl / n

    rng = np.random.default_rng(SEED)
    order = np.argsort(-w_dim)
    arms: dict[str, tuple[float, float, int, float]] = {}

    def run(name: str, sel: np.ndarray) -> None:
        keep = np.zeros(d, bool); keep[sel] = True
        kk, ff = kld_of(keep)
        arms[name] = (kk, ff, int(keep.sum()), float(w_dim[keep].sum() / w_dim.sum()))
        log(f"  {name}: KLD={kk:.5f} flip={ff:.4f} fp16={int(keep.sum())}/{d} "
            f"карты_вернуто={arms[name][3]:.4f}")

    for fr in (0.0, 0.25, 0.50, 0.75, 0.90, 1.0):
        k = int(round(fr * d))
        run(f"map_f{fr:g}", order[:k] if k else np.array([], np.int64))
    for fr in (0.25, 0.50):
        k = int(round(fr * d))
        for i in range(N_RAND):
            run(f"rand_f{fr:g}_{i}", rng.choice(d, size=k, replace=False))

    # Q2: scatter против contig при равном числе размерностей и близкой массе карты
    k25 = int(round(0.25 * d))
    sel_sc = order[:k25]
    mass_sc = float(w_dim[sel_sc].sum())
    csum = np.concatenate([[0.0], np.cumsum(w_dim)])      # натуральный порядок индексов
    best = int(min(range(d - k25 + 1), key=lambda a: abs((csum[a + k25] - csum[a]) - mass_sc)))
    sel_ct = np.arange(best, best + k25)
    mass_ct = float(w_dim[sel_ct].sum())
    run("scatter_top_f0.25", sel_sc)
    run("contig_top_f0.25", sel_ct)
    piece = max(1, k25 // 4)
    sel_4 = np.unique(np.concatenate([order[i * piece:(i + 1) * piece] + (i * 7) % d
                                      for i in range(4)]))[:k25]
    run("scatter4_top_f0.25", np.sort(sel_4 % d))

    # Q3: неаддитивность по NG группам размерностей
    grp = (np.arange(d) * NG // d)
    solo = {}
    for b in range(NG):
        sel = np.flatnonzero(grp != b)                    # всё, кроме группы b, возвращаем в fp16
        keep = np.zeros(d, bool); keep[sel] = True
        kk, ff = kld_of(keep)
        solo[b] = kk
        log(f"  solo_grp{b}: KLD={kk:.5f}")

    base = arms["map_f0"][0]
    nonadd = (sum(solo.values()) - (NG - 1) * base) / base
    # ---------- гейты ----------
    if arms["map_f1"][0] != 0.0 or arms["map_f1"][1] != 0.0:
        FAILS.append(f"G1 identity: KLD={arms['map_f1'][0]} flip={arms['map_f1'][1]}")
    b3 = json.load(open(BASE_ART))
    b3k = b3["objects"]["B_hidden_quant"]["mean_kld"]
    if abs(base - b3k) > 1e-6:
        FAILS.append(f"G2 база {base:.7f} != {b3k:.7f}")
    if abs(nonadd) > 1.0:
        FAILS.append(f"G3 неаддитивность {nonadd:.3f} > 1")
    seq = [arms[f"map_f{fr:g}"][0] for fr in (0.0, 0.50, 0.75, 0.90)]
    mono_ok = all(seq[i] >= seq[i + 1] - 1e-12 for i in range(len(seq) - 1))
    if not mono_ok:
        FAILS.append(f"G4 монотонность нарушена: {seq}")
    rel_gap = abs(mass_ct - mass_sc) / mass_sc
    if rel_gap > 0.05:
        FAILS.append(f"G5 массы scatter/contig различаются на {rel_gap:.3f} > 0.05 — Q2 невалиден")

    q1 = {}
    for fr in (0.25, 0.50):
        r = [arms[f"rand_f{fr:g}_{i}"][0] for i in range(N_RAND)]
        q1[f"f{fr:g}"] = {"map": arms[f"map_f{fr:g}"][0], "rand_min": min(r), "rand_max": max(r),
                          "rand_mean": float(np.mean(r)), "rand_sd": float(np.std(r)),
                          "map_beats_all_rand": bool(arms[f"map_f{fr:g}"][0] < min(r)),
                          "n_rand": N_RAND, "discrimination_cap": 1.0 / (N_RAND + 1)}
    out = {
        "meta": {"run": RUN_NAME, "revision": REVISION, "store": STORE, "seed": SEED,
                 "object": "прод-B: E целая, квантуется только h; S = размерности, возвращённые "
                           "в fp16; Δz = (Δh·1[j∉S])·Eᵀ",
                 "map_estimator": "диагональный Фишер Σ_pos Σ_i p_i Δh_ij² (Σ_i p_i E_ij²), "
                                  "верхняя оценка без кросс-членов",
                 "script": str(Path(__file__).resolve()),
                 "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
                 "n_pos": int(n), "d_hidden": int(d), "n_rows": int(nsel), "n_groups": NG,
                 "wall_s": round(time.time() - T0, 1), "peak_rss_gb": round(PEAK["rss"], 3),
                 "avail_before_gb": round(avail_gb(), 1), "gate_fails": FAILS,
                 "why_not_c4": "c4.dmg/qb.D = урон квантования СТРОК E (sb6_tb8_alloc.py:363), "
                               "в проде не исполняется ⇒ THEORY_...md:§14"},
        "arms": {k: {"kld": v[0], "flip": v[1], "n_fp16_dims": v[2], "map_mass_restored": v[3]}
                 for k, v in arms.items()},
        "Q1_map_vs_random": q1,
        "Q2_smoothness": {"hypothesis": "возврат по карте рвёт гладкость ⇒ хуже связного набора "
                                        "при равном бюджете (оператор, 09.12)",
                          "budget_dims": k25, "scatter_mass": mass_sc / w_dim.sum(),
                          "contig_interval": [best, best + k25],
                          "contig_mass": mass_ct / w_dim.sum(), "mass_rel_gap": rel_gap,
                          "kld_scatter": arms["scatter_top_f0.25"][0],
                          "kld_contig": arms["contig_top_f0.25"][0],
                          "kld_scatter4": arms["scatter4_top_f0.25"][0],
                          "flip_scatter": arms["scatter_top_f0.25"][1],
                          "flip_contig": arms["contig_top_f0.25"][1],
                          "flip_scatter4": arms["scatter4_top_f0.25"][1],
                          "verdict": ("ПОДТВЕРЖДЕНА (связный набор повреждает меньше)"
                                      if arms["contig_top_f0.25"][0] < arms["scatter_top_f0.25"][0]
                                      else "НЕ подтверждена (разбросанный повреждает не сильнее)"),
                          "delta_nat": arms["scatter_top_f0.25"][0] - arms["contig_top_f0.25"][0]},
        "Q3_nonadditivity": {"value": nonadd, "base_kld": base, "sum_solo": sum(solo.values()),
                             "expected_sum_if_additive": (NG - 1) * base, "solo": solo,
                             "n_groups": NG},
        "monotonicity": {"seq_kld_by_budget": seq, "ok": mono_ok},
    }
    dump_json_atomic(out, OUT)
    log("Q1 " + json.dumps(q1, ensure_ascii=False))
    log("Q2 " + json.dumps(out["Q2_smoothness"], ensure_ascii=False))
    log(f"Q3 nonadd={nonadd:.4f} gates={FAILS} wall={out['meta']['wall_s']}s")
    print("TB9_DIM_ALLOC_DONE", flush=True)
    _tk_finish("ok" if not FAILS else "gate_fail")
    return 0 if not FAILS else 3


if __name__ == "__main__":
    sys.exit(main())
