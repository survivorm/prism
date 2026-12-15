#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16s TRAJLENS / READOUT: ВТОРОЙ (readout-space) канал оценки урона — disk-only.

Второй репликат-канал по Р-праву (ось A: readout-space, не hidden-геометрия). Все величины —
из УЖЕ СОХРАНЁННЫХ бандлов /data/tlj_bundles/tlj_disc_{FP,Q8,Q4}.npz (сделаны gen1, свободная
траектория; модель здесь НЕ грузится, numpy-only, RSS < 1G ⇒ допустим параллельный запуск).

Каналы (все из того же форварда, что выбрал токен — см. _record в gen1):
  nll    = -log p(token_t | контекст)   — само-NLL сэмплируемого токена (логиты/вероятности);
  ent    = H(p)                         — энтропия распределения следующего токена;
  margin = p_top1 - p_top2              — уверенность ядра;
  top10  = sum top-10 p                 — концентрация массы.
  first_div[t] — индекс первого шага, где траектория плеча расходится с FP (тот же prompt,
                 тот же seed) — поведенческий канал (токены, не скаляры).

Статистика:
  1) средние по (строка × t) с SE (t≥1 и all отдельно: t=0 — первый токен из prefill-логитов);
  2) парный контраст (Qx − FP) по (строка, t) — 8192 наблюдения на пару;
  3) «дозиметрический» тест в этом канале: (mean_Q4 − mean_FP) / (mean_Q8 − mean_FP) против
     отношения доз 18.13 — линейность проверяется ЧИСЛОМ, а не словами;
  4) первый раскол: медиана/квантили first_div для Q8 и Q4.

ЧТО ИЗМЕРЯЕТ КОНТРОЛЬ (п.11e): nll/ent/margin/top10 — скаляры РАСПРЕДЕЛЕНИЯ следующего токена
в шаге t свободной траектории плеча; случайная величина — (prompt, seed, t). Это НЕ «NLL того
же токена в обоих плечах» (траектории расходятся, токен в шаге t у разных плеч — разные токены);
сравнивается маргинальная уверенность модели на глубине t. Знак урона в канале двусмыслен
априорно (квантование может как размыть, так и «заострить» распределение), поэтому вердикт
строят по ВЕЛИЧИНЕ и ДОЗОВОЙ МОНОТОННОСТИ, а не по знаку.

Запуск:  ./run_one.sh tl_readout ".venv/bin/python -u experiments/e16/e16s_trajlens_readout.py"
(лёгкий, но через run_one.sh — единая очередь и память-гейт)
"""
from __future__ import annotations

import hashlib
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

t0 = time.time()


def _log(m: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

BUNDLE_DIR = Path("/data/tlj_bundles")
ART_PATH = HERE.parent.parent / "results/E16s/sb8_trajlens_readout.json"
SCALARS = ("nll", "ent", "margin", "top10")
DOSE_RATIO = 18.13   # dose(Q4)/dose(Q8) из артефакта gen1 (trunk, см. gates QScope)


def paired_t(a: np.ndarray, b: np.ndarray) -> dict:
    """Одновыборочный t по разностям (a_i − b_i) против нуля; se по разностям."""
    d = a - b
    n = d.size
    m, s = float(d.mean()), float(d.std(ddof=1))
    se = s / np.sqrt(n)
    t = m / se if se > 1e-30 else float("inf") * (1 if m > 0 else -1)
    return {"mean_diff": m, "se": se, "t": float(t), "n": n}


def main() -> int:
    script_rel = str(Path(__file__).resolve().relative_to(ROOT))
    meta = {"script": script_rel,
            "script_sha": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
            "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip() or None,
            "seed": None}

    data = {}
    for arm in ("FP", "Q8", "Q4"):
        g = np.load(BUNDLE_DIR / f"tlj_disc_{arm}.npz")
        data[arm] = {k: g[k].astype(np.float64) for k in SCALARS}
        data[arm]["toks"] = g["toks"]
        _log(f"{arm}: {g['toks'].shape} (малые скаляры; h НЕ читается)")

    # форма обязана совпасть у всех плеч (одна сетка прогонов, gen1)
    fp = data["FP"]
    for arm in ("Q8", "Q4"):
        assert data[arm]["nll"].shape == fp["nll"].shape, f"{arm}: форма не совпала с FP"

    n_rows, H = fp["nll"].shape
    out = {"meta": meta, "n_rows": n_rows, "H": H, "dose_ratio": DOSE_RATIO, "scalars": {}}

    # --- 1) средние с SE (pooled по строкам и t; t>=1 отдельно от t=0) ---
    for k in SCALARS:
        per_arm = {}
        for arm in ("FP", "Q8", "Q4"):
            x = data[arm][k].ravel()
            x1 = data[arm][k][:, 1:].ravel()
            per_arm[arm] = {
                "mean_all": float(x.mean()), "se_all": float(x.std(ddof=1) / np.sqrt(x.size)),
                "mean_t1": float(x1.mean()), "se_t1": float(x1.std(ddof=1) / np.sqrt(x1.size)),
            }
        out["scalars"][k] = per_arm

    # --- 2) парный контраст (Qx − FP) по (строка, t) ---
    out["paired_vs_FP"] = {}
    for arm in ("Q8", "Q4"):
        out["paired_vs_FP"][arm] = {}
        for k in SCALARS:
            a = data[arm][k].ravel()
            b = fp[k].ravel()
            out["paired_vs_FP"][arm][k] = paired_t(a, b)

    # --- 3) дозиметрический тест в readout-канале ---
    out["dose_linearity"] = {}
    for k in SCALARS:
        m_fp = out["scalars"][k]["FP"]["mean_all"]
        m_8 = out["scalars"][k]["Q8"]["mean_all"]
        m_4 = out["scalars"][k]["Q4"]["mean_all"]
        d8, d4 = m_8 - m_fp, m_4 - m_fp
        # отношение определено только когда оба смещения не вырождены (иначе деление на ~0
        # фабрикует числа — тот же класс отказа, что ratio_sig в оптике)
        ok = bool(abs(d8) > 10 * out["paired_vs_FP"]["Q8"][k]["se"] and d8 != 0.0)
        out["dose_linearity"][k] = {
            "d_Q8_vs_FP": d8, "d_Q4_vs_FP": d4,
            "ratio_d4_over_d8": (d4 / d8) if ok else None,
            "expected_if_linear": DOSE_RATIO,
            "defined": ok,
            "note": ("отношение смещений средних; линейность = 18.13. Знак урона априорно "
                     "не зафиксирован — вердикт по величине и дозовой монотонности")}

    # --- 4) поведенческий канал: первый раскол траекторий против FP ---
    first_div = {}
    for arm in ("Q8", "Q4"):
        toks_fp, toks_a = fp["toks"], data[arm]["toks"]
        div = np.full(n_rows, -1, dtype=np.int64)   # -1 = не раскололись вовсе
        for i in range(n_rows):
            d = np.nonzero(toks_a[i] != toks_fp[i])[0]
            div[i] = int(d[0]) if d.size else -1
        frac_diverged = float((div >= 0).mean())
        med = float(np.median(div[div >= 0])) if frac_diverged > 0 else None
        first_div[arm] = {"fraction_diverged": frac_diverged,
                          "median_first_div_step": med,
                          "q25": float(np.quantile(div[div >= 0], 0.25)) if frac_diverged > 0 else None,
                          "q75": float(np.quantile(div[div >= 0], 0.75)) if frac_diverged > 0 else None}
    out["first_divergence_vs_FP"] = first_div

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    out["peak_rss_gb"] = rss
    out["note"] = ("disk-only: величины из бандлов gen1 (free trajectories); nll = само-NLL "
                   "выбранного токена из того же форварда; это маргинальная уверенность на "
                   "глубине t, НЕ NLL одного токена в обоих плечах (траектории расходятся)")
    dump_json_atomic(out, str(ART_PATH))

    _log(f"artifact {ART_PATH}; elapsed={time.time() - t0:.0f} с")
    for k in SCALARS:
        r = out["dose_linearity"][k]
        _log(f"{k:>7}: FP={out['scalars'][k]['FP']['mean_all']:.4f} Q8={out['scalars'][k]['Q8']['mean_all']:.4f} "
             f"Q4={out['scalars'][k]['Q4']['mean_all']:.4f} ratio_d4/d8={r['ratio_d4_over_d8']}")
    for arm in ("Q8", "Q4"):
        f = first_div[arm]
        _log(f"first_div {arm}: раскололись {f['fraction_diverged']:.1%}, медиана шага {f['median_first_div_step']}")
    print("READOUT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
