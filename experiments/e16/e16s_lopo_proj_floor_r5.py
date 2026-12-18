#!/usr/bin/env python3
"""LOPO-проекция R5: тот же эксперимент на ядре после ревизий 17.12 (TZ §10.1 п.1).

Почему новый файл: опубликованный артефакт results/E16s/sb8_lopo_proj_floor_r4.json
несёт script_sha r4-скрипта (G7: побайтовая воспроизводимость), поэтому r4-скрипт
НЕ ТРОГАЕТСЯ. Р5-машина = r4-эксперимент на ядре `prism/core/lopo.py` в состоянии:
  1. c498527e — общая формула статистик `_replica_stats` на обеих сторонах сравнения
     (AGENTS §1; r4-прогон считал band-сторону и power-сторону разными формулами,
     математически эквивалентными, но разным fp-порядком),
  2. 767b3644 — R==1 fix: row-iid-единица (вызов r4-скрипта L271
     `mix_band_power(projs.ravel()[:, None])`, K=8192, R=1) на ядре c498527e давала
     молчаливый NaN-путь (var одного элемента ddof=1 = NaN; 0·NaN = NaN в IEEE;
     lvar-power = 0.0 на всех α). Фикс: член (R−1)·Σw трактуется как 0 по смыслу,
     pooled-дисперсия при R=1 = дисперсия K значений слотов (ddof=1) — та же
     статистика, что считал power-сторона старого ядра в r4-прогоне
     (mat.var(axis=(1,2), ddof=1) по K*R=K ячейкам);
  3. F2 внешнего ревью ядра 17.12 (docs/dynamic/LOPO_CORE_REVIEW_R1.md): finiteness-
     guard'ы (ValueError, не молчаливый NaN) на входах mix_band_power (rows + band),
     cluster_multiset_stats (m_p/w_p/f_p), row_channels (vals + thr0).

Ожидаемое ДО данных (зафиксировано, как в r4-шапке): каналы mean/frac и lvar
обязаны совпасть с r4-артефактом в пределах MC-шума. Честная механика: формулы
статистик математически идентичны (law of total variance), seed и ПОРЯДОК
RNG-вызовов те же, НО маска замещения дравалась в старом ядре float32-двойным
(`rng.random(shape, dtype=np.float32)`) и в новом — float64: stream-значения
c этого вызова ДРУГИЕ, и последующие `rng.integers` (выборы следующего α)
следуют за ними. Последствия (зафиксировано ДО данных):
  - power(α=0): MC-выборы идентичны (маска не дравается — нет точек расхождения);
    различие с r4 — только fp-порядок формулы (raw-pooled vs law-of-total-variance),
    ~1e-12 относит., не байтовые;
  - power(α>0) — ОЦЕНКИ того же количества на независимых MC-выборах: различие
    = MC-шум (SE ≈ 0.005 при B=2000), без систематического направления;
  - alpha_min80 может сдвинуться на 1 шаг сетки (0.025), если rate на границе
    пересек порог 0.80 в другую сторону — это разрешение прибора, не смена правила;
  - G2-калибровка (power(α=0)) и decision rule НЕ изменены:
    mean-канал, mix-режим, traj-полоса, строго меньше = победа (r4: ANSWER_YES 5/5).
Цель прогона — опубликовать числа машины, где обе стороны сравнения буквально
одна формула (AGENTS §1) и R=1-юнит валиден (числа r4 остаются опубликованными, p.10).

Экспериментальный контент (объекты, null-иерархия, правило решения, G-гейты) —
см. докстринг e16s_lopo_proj_floor_r4.py (он же источник всех G5-констант);
разница в коде r5 от r4 — только имён (REVISION/LOG/OUT/trackio), meta-полей
(machine-версионирование, G7-исправление пути meta.script) и ядра.

Запуск (единственный разрешённый способ):
  setsid nohup ./run_one.sh e16s_lopo_proj_r5 ".venv/bin/python -u experiments/e16/e16s_lopo_proj_floor_r5.py" &
"""
from __future__ import annotations
import os, sys, time, json, hashlib, subprocess, resource
import numpy as np

# G9: новый эксп. скрипт обязан тянуть ядро (гейт tools/gate_core_import.py).
import prism  # noqa: F401
from prism.infra.artifact_io import dump_json_atomic
from prism.core.lopo import (
    DEFAULT_LOG_VAR_FLOOR,
    cluster_multiset_stats,
    lopo_direction,
    mix_band_power,
    row_channels,
)

BUND = "/data/tlj_bundles"
LAYERS = (4, 8, 12, 18, 23)     # ярлыки slab'ов 0..4 (e16s_trajlens_gen.py:73)
# G5-константы из ИСТОЧНИКА gen1 (e16s_trajlens_gen.py): L72 SEEDS=(13..20) = 8 сидов,
# L73 LAYERS 5 slab'ов, L69 MAX_NEW = 32 шага, L87-88 STAGE_WIN["disc"] = 32 промпта.
N_PROMPTS = 32
N_SEEDS = 8
N_TRAJ = N_PROMPTS * N_SEEDS    # 256 (индекс строки = pi*8+si)
N_STEPS = 32                    # MAX_NEW gen1
N_CELLS = N_TRAJ * N_STEPS      # 8192
SEED = 20261216
REVISION = "r5"
TRACK_NAME = f"exp16s_lopo_proj_{REVISION}"
LOG = "/tmp/e16s_lopo_proj_r5.log"
OUT = "results/E16s/sb8_lopo_proj_floor_r5.json"
N_MC = 2000                     # MC-реплик (null и мощность)
ALPHAS = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70)
# п.13: пик ПО ФОРМУЛЕ «резидентноэквивалент + пик фазы» (TZ R3.3).
# Пик фазы мощности ≈ 400 МБ (R5): vals (2000*K*R float64) 131 МБ + mixed
# (np.where, float64) 131 МБ + d_vals ((1-a)*vals, float64) 131 МБ + bool-маска
# 16 МБ (старое ядро р4: float32-маска 67 МБ — R5 меньше). Резидентноэквивалент
# ≈ 70 МБ: dose float64 (256,32,1024) = 67 МБ (фаза по slab'ам последовательная)
# + projs и статистики — малые. Бандлы mmap_mode="r" — в RSS не живут, только
# page cache (считаем 0, расхождение публикуется через peak_rss_gb).
# 0.40 + 0.07 ≈ 0.47 -> PEAK_GB = 0.9 с запасом (как в r2/r4; формула честнее,
# чем копирование константы).
PEAK_GB = 0.9
MIN_AVAIL_GB = 4.0
LOG_VAR_FLOOR = DEFAULT_LOG_VAR_FLOOR

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def avail_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    raise RuntimeError("MemAvailable не найден")


def script_sha():
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:                                        # noqa: BLE001
        return "unknown"


def null_band_traj(projs, rng, thr0):
    """traj-бутстрап (РЕШАЮЩИЙ): 256 кластеров по 32 шага. projs: (256,32)."""
    m_p = projs.mean(axis=1)
    w_p = projs.var(axis=1, ddof=1)
    f_p = (projs < thr0).mean(axis=1)
    idx = rng.integers(0, N_TRAJ, size=(N_MC, N_TRAJ))
    nm, nlv, nf = cluster_multiset_stats(idx, m_p, w_p, f_p, n_per_prompt=N_STEPS)
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            for k, v in (("mean", nm), ("lvar", nlv), ("frac", nf))}


def null_band_prompt(projs, rng, thr0, n_steps=N_STEPS):
    """prompt-бутстрап (консервативная): 32 кластера по 8 traj x n_steps ячеек.

    n_steps параметризован: основной объект = 32 шага, s0-объект = 31 шаг
    (баг r3-краша: хардкод N_STEPS на s0-матрице (256,31) = 7936 ячеек не
    переупаковывается в (32,256) — ValueError; фикс параметром, не магическим числом).
    """
    cells = projs.reshape(N_PROMPTS, (N_TRAJ // N_PROMPTS) * n_steps)   # (32, 8*n_steps)
    m_p = cells.mean(axis=1)
    w_p = cells.var(axis=1, ddof=1)
    f_p = (cells < thr0).mean(axis=1)
    idx = rng.integers(0, N_PROMPTS, size=(N_MC, N_PROMPTS))
    nm, nlv, nf = cluster_multiset_stats(idx, m_p, w_p, f_p, n_per_prompt=N_SEEDS * n_steps)
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            for k, v in (("mean", nm), ("lvar", nlv), ("frac", nf))}


def null_band_pos(projs, rng, thr0):
    """pos-бутстрап (sensitivity, объект r2): 32 кластера по 256 траекторий на шаге."""
    cells = projs.T                                       # (32, 256)
    m_p = cells.mean(axis=1)
    w_p = cells.var(axis=1, ddof=1)
    f_p = (cells < thr0).mean(axis=1)
    idx = rng.integers(0, N_STEPS, size=(N_MC, N_STEPS))
    nm, nlv, nf = cluster_multiset_stats(idx, m_p, w_p, f_p, n_per_prompt=N_TRAJ)
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            for k, v in (("mean", nm), ("lvar", nlv), ("frac", nf))}


def null_band_row(projs, rng, thr0):
    """row-iid (sensitivity): iid по всем 8192 ячейкам (узковата по конструкции)."""
    flat = projs.ravel()
    idx = rng.integers(0, flat.size, size=(N_MC, flat.size))
    samp = flat[idx]                                       # (2000, 8192)
    rm = samp.mean(axis=1)
    rv = np.log(np.maximum(samp.var(axis=1, ddof=1), LOG_VAR_FLOOR))
    rf = (samp < thr0).mean(axis=1)
    del samp
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            for k, v in (("mean", rm), ("lvar", rv), ("frac", rf))}


def selftest():
    """Быстрый self-test ядра на вырожденных входах — ДО данных (как в r2)."""
    m, lv, fr = row_channels(np.zeros(10), thr0=0.0)
    assert m == 0.0 and fr == 0.0 and lv == float(np.log(LOG_VAR_FLOOR))
    D = np.tile(np.array([1.0, 2.0]), (32, 1))
    _, cos = lopo_direction(D)
    assert float(np.abs(cos - 1.0).max()) < 1e-12
    return {"zero_row_lvar": float(lv), "identical_cos_max_abs": float(np.abs(cos - 1.0).max())}


def g5_axis_orientation(z_fp, z_q4, toks_fp):
    """G5 (known-answer, ответ зафиксирован ДО данных, TZ R3.2.6): объект не подменён.

    Формы бандла обязаны совпасть с источником gen1 (L69 MAX_NEW=32, L72 SEEDS=8,
    L73 LAYERS=5, L87-88 STAGE_N[disc]=32): h (256,32,5,1024), toks (256,32).
    Ловит молчаливую подмену объекта ориентацией осей (класс отказа r2): если
    будущий генератор поменяет сетку — скрипт падает ГРОМКО до данных.
    Граница честности (публикуется): перестановка ПОРЯДКА строк при сохранённых
    формах (pi*8+si -> si*32+pi) формами НЕ ловится — отдельная диагностика D1.
    """
    h_fp = z_fp["h"]
    h_q4 = z_q4["h"]
    checks = {
        "h_shape_256_32_5_1024": tuple(h_fp.shape) == (N_TRAJ, N_STEPS, 5, 1024),
        "h_q4_shape_matches": tuple(h_q4.shape) == tuple(h_fp.shape),
        "toks_shape_256_32": tuple(toks_fp.shape) == (N_TRAJ, N_STEPS),
        "256_eq_32x8": N_TRAJ == N_PROMPTS * N_SEEDS,
        "32_eq_MAX_NEW_gen1": N_STEPS == 32,
        "5_eq_LAYERS_gen1": len(LAYERS) == 5,
    }
    ok = all(checks.values())
    return {"checks": checks, "h_shape": list(h_fp.shape), "toks_shape": list(toks_fp.shape),
            "pass": bool(ok),
            "note": "G5 не верифицирует метки промптов/сидов (бандл их не несёт; "
                    "косметика TZ-ревью R1, Q4): '8 промптов x 32 сида' тоже даёт "
                    "256 строк и проходит численную идентичность 256 = 32x8"}


def d1_ordering_diagnostic(toks_fp):
    """D1 (диагностика, НЕ гейт): порядок строк pi*8+si vs si*32+pi.

    При порядке pi*8+si строки i и i+1 = тот же промпт, соседний сид — их
    генерации стартуют от ОДНОГО префикса, значит первые свободные токены
    пересекаются чаще, чем у пар (i, i+8) (другой промпт). При порядке si*32+pi
    наоборот. Число публикуется как диагностика живости порядка (не known-answer:
    сила сигнала зависит от данных — честно помечено).
    """
    toks_fp = np.asarray(toks_fp)
    n, H = toks_fp.shape
    first_tok = toks_fp[:, 0]
    near1 = sum(int(first_tok[i] == first_tok[i + 1]) for i in range(n - 1))
    near8 = sum(int(first_tok[i] == first_tok[i + 8]) for i in range(n - 8))
    return {"first_token_equal_near1": int(near1), "first_token_equal_near8": int(near8),
            "note": "при порядке pi*8+si ожидаемо near1 >= near8 (один префикс, два сида); "
                    "это диагностика, не гейт (порог не фиксирован — сигнал зависит от данных)"}


def slab_r3(z_fp, z_q4, rng):
    """R3-расчёт одного slab'а на основном объекте (256x32) + s0-объекте (256x31)."""
    out = {}
    for li, L in enumerate(LAYERS):
        fp = np.asarray(z_fp["h"][:, :, li, :], dtype=np.float64)   # (256,32,1024)
        q4 = np.asarray(z_q4["h"][:, :, li, :], dtype=np.float64)
        dose = q4 - fp                                               # (256,32,1024)

        # --- основной объект: ВСЕ 256 траекторий x 32 шага (шаг 0 входит) ---
        D_p = dose.mean(axis=0)                                      # (32,1024) по шагам
        u, cos = lopo_direction(D_p)
        projs = np.einsum("tsd,sd->ts", dose, u)                     # (256,32) traj x step
        dose_proj = float(projs.mean())
        thr0 = 0.5 * dose_proj

        cos_mean = float(cos.mean())
        assert cos_mean > 0.3, f"G1 L{L}: step-LOPO нестабилен: cos_mean={cos_mean}"

        # Null-полосы (все четыре единицы, TZ R3.2.4)
        bands = {
            "traj (РЕШАЮЩИЙ)": null_band_traj(projs, rng, thr0),
            "prompt (консервативная)": null_band_prompt(projs, rng, thr0),
            "pos (SENSITIVITY)": null_band_pos(projs, rng, thr0),
            "row-iid (SENSITIVITY)": null_band_row(projs, rng, thr0),
        }

        # Мощность: одна вызова mix_band_power на (unit, band) пару даёт
        # полную таблицу {alpha: {mix/diff: {mean/lvar/frac}}} (ядро).
        power = {
            "traj (РЕШАЮЩИЙ)": mix_band_power(projs, ALPHAS, n_mc=N_MC, seed=SEED,
                                              thr0=thr0, band=bands["traj (РЕШАЮЩИЙ)"]),
            "prompt (консервативная)": mix_band_power(
                projs.reshape(N_PROMPTS, N_SEEDS * N_STEPS), ALPHAS, n_mc=N_MC, seed=SEED,
                thr0=thr0, band=bands["prompt (консервативная)"]),
            "pos (SENSITIVITY)": mix_band_power(projs.T, ALPHAS, n_mc=N_MC, seed=SEED,
                                                thr0=thr0, band=bands["pos (SENSITIVITY)"]),
            "row-iid (SENSITIVITY)": mix_band_power(projs.ravel()[:, None], ALPHAS,
                                                    n_mc=N_MC, seed=SEED, thr0=thr0,
                                                    band=bands["row-iid (SENSITIVITY)"]),
        }

        # alpha_min80: первое α снизу, где мощность >= 0.80 (по каналу/режиму/полосе)
        alpha_min80 = {}
        for unit_key, pow_tab in power.items():
            for mode in ("mix", "diff"):
                for ch in ("mean", "lvar", "frac"):
                    am = None
                    for a in ALPHAS:
                        if pow_tab[f"{a}"][mode][ch] >= 0.80:
                            am = a
                            break
                    alpha_min80[f"{mode}_{unit_key}_{ch}"] = am

        # --- s0-объект (sensitivity): настоящий шаг 0 (axis1 index 0) исключён ---
        d_s0 = dose[:, 1:, :]                                        # (256,31,1024)
        D_s0 = d_s0.mean(axis=0)
        u_s0, cos_s0 = lopo_direction(D_s0)
        projs_s0 = np.einsum("tsd,sd->ts", d_s0, u_s0)               # (256,31)
        thr0_s0 = 0.5 * float(projs_s0.mean())
        band_s0_traj = null_band_traj(projs_s0, rng, thr0_s0)
        band_s0_prompt = null_band_prompt(projs_s0, rng, thr0_s0, n_steps=31)
        power_s0 = {
            "traj": mix_band_power(projs_s0, ALPHAS, n_mc=N_MC, seed=SEED,
                                   thr0=thr0_s0, band=band_s0_traj),
            "prompt": mix_band_power(
                projs_s0.reshape(N_PROMPTS, N_SEEDS * 31), ALPHAS, n_mc=N_MC, seed=SEED,
                thr0=thr0_s0, band=band_s0_prompt),
        }
        am80_s0 = {}
        for unit_key, pow_tab in power_s0.items():
            for ch in ("mean", "lvar", "frac"):
                for mode in ("mix", "diff"):
                    am = None
                    for a in ALPHAS:
                        if pow_tab[f"{a}"][mode][ch] >= 0.80:
                            am = a
                            break
                    am80_s0[f"{mode}_{unit_key}_{ch}"] = am

        # split-half even/odd траектории (ось C robustness, как в r2)
        even_mean = float(projs[0::2].mean())
        odd_mean = float(projs[1::2].mean())

        out[f"L{L}"] = {
            "object": "main (256 traj x 32 шага, шаг 0 входит)",
            "lopo_kind": "step-LOPO: D_p = среднее дозы по 256 траекториям на шаге p, "
                         "u_{-p} строится из 31 другого ШАГА (объект r2, честное имя)",
            "lopo_cos_mean": cos_mean,
            "lopo_cos_min": float(cos.min()),
            "dose_proj": dose_proj,
            "proj_sd": float(projs.std(ddof=1)),
            "thr0_frac_threshold": thr0,
            "bands": bands,
            "power": power,
            "alpha_min80": alpha_min80,
            "s0_object": {
                "object": "s0 (256 traj x 31 шага, настоящий шаг 0 axis1[0] исключён)",
                "lopo_cos_mean": float(cos_s0.mean()),
                "dose_proj": float(projs_s0.mean()),
                "bands": {"traj": band_s0_traj, "prompt": band_s0_prompt},
                "power": power_s0,
                "alpha_min80": am80_s0,
            },
            "splithalf_even_mean": even_mean,
            "splithalf_odd_mean": odd_mean,
            "splithalf_same_sign": bool(np.sign(even_mean) == np.sign(odd_mean)),
            "redundancy_label": "REPLICATED_BY_READOUT(3) x NULL_RULE(4); "
                                "оси A(readout mean/lvar/frac) + B(null-rule traj/prompt/pos/row) "
                                "+ C(split-half even/odd traj); NULL_RULE(4) не в счёт "
                                "репликации (METHODOLOGY_REDUNDANCY.md §2.4: REPLICATED_BY_ESTIMATOR)",
        }
        log(f"[slab L{L}] cos={cos_mean:.4f} dose_proj={dose_proj:.4f} sd={out[f'L{L}']['proj_sd']:.4f}")
        del fp, q4, dose, D_p, u, projs, d_s0, D_s0, u_s0, projs_s0
    return out


def main():
    avail = avail_gb()
    log(f"[start] avail={avail:.1f}GB peak_est={PEAK_GB}GB sha={script_sha()[:12]} "
        f"commit={git_commit()[:8]}")
    if avail < PEAK_GB + MIN_AVAIL_GB:
        log(f"FATAL avail={avail:.1f}GB < пик {PEAK_GB} + резерв {MIN_AVAIL_GB}")
        sys.exit(3)

    gates_self = selftest()
    log(f"[selftest] {gates_self}")

    tr = None
    try:
        import trackio
        tr = trackio.init(project="prism", name=TRACK_NAME,
                          config={"device": "cpu", "model": "bundles /data/tlj_bundles (FP,Q4)",
                                  "log": LOG, "revision": REVISION, "seed": SEED,
                                  "script_sha": script_sha(), "peak_est_gb": PEAK_GB,
                                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    except Exception as e:                                    # noqa: BLE001
        log(f"[trackio] off: {type(e).__name__}: {e}")

    def stage(name):
        if tr is None:
            return
        try:
            tr.log({"stage": name, "stage_s": round(time.time() - T0, 1),
                    "step": round(time.time() - T0)})
        except Exception:                                     # noqa: BLE001
            pass

    stage("load_bundles")
    z_fp = np.load(os.path.join(BUND, "tlj_disc_FP.npz"), mmap_mode="r")
    z_q4 = np.load(os.path.join(BUND, "tlj_disc_Q4.npz"), mmap_mode="r")
    toks_fp = np.asarray(z_fp["toks"])
    assert int((toks_fp < 0).sum()) == 0, "padding-токены появились — определение поехало"

    # G5 ДО данных: объект не подменён (TZ R3.2.6)
    g5 = g5_axis_orientation(z_fp, z_q4, toks_fp)
    log(f"[G5] axis-orientation: {g5['checks']} pass={g5['pass']}")
    assert g5["pass"], f"G5: объект подменён: {g5['checks']}"

    # D1 диагностика порядка строк (не гейт)
    d1 = d1_ordering_diagnostic(toks_fp)
    log(f"[D1] ordering diagnostic: {d1}")

    stage("lopo_per_slab")
    rng = np.random.default_rng(SEED)
    res = slab_r3(z_fp, z_q4, rng)

    # G3 (детерминированное тождество, как в r2; канал ориентации-независим):
    # проекция FP-строки на дозу тождественно 0 => при alpha=1 все ячейки = 0
    g3 = row_channels(np.zeros(N_CELLS), thr0=0.1)
    g3_mean, g3_lvar, g3_frac = (float(g3[0]), float(g3[1]), float(g3[2]))
    gates = {
        "selftest": gates_self,
        "G5_axis_orientation": g5,
        "G3_alpha1_mix_identity": {"mean": g3_mean, "lvar": g3_lvar, "frac": g3_frac},
        "D1_ordering_diagnostic": d1,
    }
    assert g3_mean == 0.0 and g3_frac == 1.0, f"G3 тождество нарушено: {g3_mean} {g3_frac}"
    assert abs(g3_lvar - float(np.log(LOG_VAR_FLOOR))) < 1e-12, f"G3 lvar floor: {g3_lvar}"

    # G2' (калибровка, скоуп = traj-полоса — решающая, TZ R3.2.7): power(α=0)
    # публикуется; STOP по §9 перенесён на traj-полосу.
    g2 = {}
    for L in LAYERS:
        for unit_key in ("traj (РЕШАЮЩИЙ)", "prompt (консервативная)",
                         "pos (SENSITIVITY)", "row-iid (SENSITIVITY)"):
            for ch in ("mean", "lvar", "frac"):
                g2[f"L{L}_{unit_key}_{ch}"] = res[f"L{L}"]["power"][unit_key]["0.0"]["mix"][ch]
    gates["G2_power_at_alpha0_nominal_0.05"] = g2
    g2_traj_max = max(v for k, v in g2.items() if "_traj" in k)
    log(f"[G2'] power(α=0) traj-полоса (решающая): max={g2_traj_max:.3f} "
        "(тавтологическое ≈5% — факт; >0.10 = STOP по TZ §9 для вывода)")

    # Сравнение со скалярными каналами sb8_alpha_semantics.json (disk-only)
    comp = {}
    try:
        with open("results/E16s/sb8_alpha_semantics.json") as f:
            sb8 = json.load(f)
        for k, v in sb8.get("layers", {}).items():
            comp[f"L{k}"] = {
                "alpha_min80_mean_channel": v.get("alpha_min80_mean_channel"),
                "alpha_detectable80_var_mix": v.get("alpha_detectable80_var_mix"),
                "alpha_detectable80_var_diff": v.get("alpha_detectable80_var_diff"),
            }
        comp["_source_sha256"] = hashlib.sha256(
            open("results/E16s/sb8_alpha_semantics.json", "rb").read()).hexdigest()
    except Exception as e:                                    # noqa: BLE001
        comp["_error"] = f"{type(e).__name__}: {e}"

    # Правило решения R3 (TZ R3.2.5, зафиксировано ДО данных):
    # mean-канал, mix-режим, TRAJ-полоса (решающая), основной объект vs скалярный
    # layers.<L>.alpha_min80_mean_channel. Строго меньше = победа (равенство = не победа).
    # Оговорка разрешения: alpha_min80_LOPO — первый ГРИД-точечный (сетка
    # {0.025...0.7}) с MC-мощностью >=0.80; скалярная формула sb8 — точное значение.
    # Разница разрешения в пользу LOPO <= один шаг сетки (0.025) — опубликовано
    # в rule-строке (TZ R3.2.5 поправка до данных).
    decision = {"rule": "ANSWER_YES_R3 if alpha_min80_LOPO(mean,mix,traj,main,L) < "
                        "alpha_min80_scalar_mean(L) СТРОГО на >=3 из 5 slab'ов; "
                        "None=+inf; равенство = не победа. Оговорка: LOPO-значение — "
                        "первый grid-пункт (сетка {0.025..0.7}), скаляр — точная "
                        "формула; разница разрешения <= 0.025 в пользу LOPO",
                "per_slab": {}, "wins": 0, "answer": None}
    if "_error" not in comp:
        for L in LAYERS:
            lo = res[f"L{L}"]["alpha_min80"]["mix_traj (РЕШАЮЩИЙ)_mean"]
            sc = comp[f"L{L}"]["alpha_min80_mean_channel"]
            lo_v = float("inf") if lo is None else float(lo)
            sc_v = float("inf") if sc is None else float(sc)
            win = bool(lo_v < sc_v)
            decision["per_slab"][f"L{L}"] = {"lopo": lo, "scalar": sc, "win": win}
            decision["wins"] += int(win)
        decision["answer"] = "ANSWER_YES_R3" if decision["wins"] >= 3 else "ANSWER_NO_R3"
    else:
        decision["answer"] = "UNDECIDABLE_NO_SCALAR_SOURCE"
        log(f"[decision] нет скалярного источника: {comp['_error']}")
    log(f"[decision] wins={decision['wins']}/5 -> {decision['answer']}")

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    art = {
        "meta": {
            "script": "experiments/e16/e16s_lopo_proj_floor_r5.py",
            "script_sha": script_sha(), "git_commit": git_commit(),
            "revision": REVISION, "seed": SEED,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "finished_at": None, "wall_s": None,
            "core_module": "prism.lopo (LOPO-машина в ядре, tests/test_lopo.py)",
            "bundles": {
                "FP": os.path.join(BUND, "tlj_disc_FP.npz"),
                "Q4": os.path.join(BUND, "tlj_disc_Q4.npz"),
            },
            "unit": ("cell = (traj, step); traj = (prompt,seed), 32x8 = 256 "
                     "(индекс = pi*8+si); step = 0..31 (t=0 помечен генератором особым). "
                     "Основной объект = ВСЕ 256x32 ячейки (шаг 0 входит); "
                     "s0-объект = 256x31 (настоящий шаг 0 axis1[0] исключён). "
                     "Семантика осей: TZ R3.0 (r2-артефакт несёт transposed labels — "
                     "см. TZ R3.1; вердикт r2 остаётся опубликованным, p.10)"),
            "machine": {
                "name": "e16s_lopo_proj_floor", "revision": REVISION,
                "machine_subrevision": ("core c498527e+_replica_stats; R==1 fix 767b3644; "
                                         "F2 finiteness-guard'ы (ревью ядра 17.12, машина r5)"),
                "core_commit": "см. git log prism/lopo.py: 767b3644 (R==1) после c498527e (общая формула) "
                                "+ finiteness-guard'ы F2 (коммит машины r5)",
                "null_rules": [
                    "traj (РЕШАЮЩИЙ): бутстрап по 256 траекториям (B=2000) — единица "
                    "эксперимента = траектория (32 шага внутри не обменчивы)",
                    "prompt (консервативная): бутстрап по 32 промптам (B=2000), кластер "
                    "= 8 traj x 32 шага = 256 ячеек",
                    "pos (SENSITIVITY): бутстрап по 32 шагам (B=2000) — объект r2, "
                    "переименован; НЕ решающий",
                    "row-iid (SENSITIVITY): iid по 8192 ячейкам (B=2000); узковата по "
                    "конструкции => избыточный rejection при alpha=0 легитимен; STOP по ней не срабатывает",
                    "все четыре = четыре оценщика ОДНОГО estimand'а (ось B, "
                    "METHODOLOGY_REDUNDANCY.md §2.4: REPLICATED_BY_ESTIMATOR, не репликация). "
                    "Оговорка (TZ R3.2.4): полоса = 2.5/97.5 квантили MC-распределения "
                    "СТАТИСТИКИ на наблюдаемых данных при alpha=0 (bootstrap-референс "
                    "вокруг наблюдения, не теоретическое H0-распределение) => "
                    "power(alpha=0) против собственной полосы ~= 5% тавтологично; "
                    "информативны ширина полосы и кривая мощности по alpha",
                ],
                "mix": "alpha_mix: alpha-доля ЯЧЕЕК (traj,step) заменяется на FP (проекция = 0)",
                "diff": "alpha_diff: ячейка = (1-alpha)*Q4_proj + alpha*0 (проекция FP = 0)",
            },
            "axes": ["A", "B", "C"],
            "axes_note": "A = 3 readout-канала (mean/lvar/frac) одной LOPO-проекции; "
                        "B = 4 правила null (traj/prompt/pos/row) — оценщики одного "
                        "estimand'а; C = split-half even/odd траектории (robustness). "
                        "NULL_RULE(4) НЕ считается в счёт репликации (METHODOLOGY §2.4). "
                        "Данные те же (одни 8192 ячейки) — это НЕ репликация эксперимента",
            "debts": [
                "CI-корреляции каналов mean/lvar/frac замерить ДО употребления "
                "REPLICATED_BY_READOUT(3) (п.11c: три свёртки одной проекции могут быть "
                "проекциями одного фактора) — P2 R1B",
                "Полный прогон r3 с сохранением MC-draws для 11c-замера (r3 публикует "
                "только агрегаты — для CI-корреляции каналов нужен повторный прогон с "
                "сохранением draws)",
                "F2 внешнего ревью ядра 17.12 (finiteness-guard'ы на входах "
                "mix_band_power/cluster_multiset_stats/row_channels) — закрыт машиной r5 "
                "(ValueError, known-answer-тесты tests/test_lopo.py)",
            ],
            "scope": "on-policy self-fit по сохранённым h; бандлы = discovery-набор "
                    "(те же 32 промпта, что и sb8) — мощность прибора, не подтверждение "
                    "вмешательства на holdout (AGENTS п.15)",
            "core_fix": "r5 = тот же эксперимент на ядре после ревизий 17.12: "
                        "(1) c498527e — общая формула _replica_stats на обеих сторонах сравнения "
                        "(AGENTS §1); r4-прогон считал band/power-стороны разными fp-порядками "
                        "математически эквивалентных формул; "
                        "(2) 767b3644 — R==1 fix (row-iid-юнит, вызов r4-скрипта L271; до фикса "
                        "ядро c498527e давало молчаливый NaN => lvar-power = 0.0 на всех α; "
                        "r4-прогон не затронут: старое ядро пулило по всем ячейкам, var определён); "
                        "(3) F2 finiteness-guard'ы входов. Формулы статистик математически "
                        "идентичны => r5-числа обязаны совпасть с r4-артефактом в пределах "
                        "MC-шума. Честная механика RNG: seed и порядок вызовов те же, но маска "
                        "замещения дравалась float32 (старое ядро) vs float64 (новое) — stream "
                        "расходится с первого mask-вызова => power(α=0): MC-выборы идентичны, "
                        "расхождение только fp-порядок формулы (~1e-12); "
                        "power(α>0) = оценки того же количества на независимых MC-выборах "
                        "(MC-шум, без систематического направления); alpha_min80 может сдвинуться "
                        "на 1 шаг сетки (0.025) у rate на границе порога 0.80.",
            "r4_publication_note": {
                "note": "Вердикт r4 (ANSWER_YES_R3 5/5 на mean-канале — имя правила "
                        "наследовано от r3, см. decision в sb8_lopo_proj_floor_r4.json) "
                        "остаётся опубликованным (p.10). "
                        "Дефект r4-провенанса (зафиксирован машиной r5): meta.script в "
                        "r4-артефакте = путь r3-скрипта, тогда как script_sha принадлежит "
                        "r4-скрипту (заголовок собран из двух незакоммиченных ревизий, класс "
                        "G7-дефекта). r5-артефакт несёт meta.script = свой путь.",
                "r4_artifact": "results/E16s/sb8_lopo_proj_floor_r4.json",
            },
            "peak_est_gb": PEAK_GB, "peak_rss_gb": round(peak_rss, 3),
            "log_var_floor": LOG_VAR_FLOOR,
        },
        "slabs": res,
        "gates_known_answer": gates,
        "comparison_scalar_channels": comp,
        "decision": decision,
        "r2_publication_note": {
            "note": "Вердикт r2 (ANSWER_YES 5/5) остаётся опубликованным (p.10) с пометкой: "
                    "r2-машина считала step-LOPO + position-bootstrap с ложными метками "
                    "(«32 промпта» = 32 шага; «cluster по промптам» = по позициям; «шаг 0 "
                    "исключён» = исключена первая траектория). Числа r2 — валидный "
                    "подсчёт на данных; невалидна публикационная интерпретация. "
                    "r3-вердикт — пересчёт disk-only на тех же бандлах (стор не перепускается).",
            "r2_artifact": "results/E16s/sb8_lopo_proj_floor.json (commit a7b8d5fb)",
        },
        "sanity": {
            "n_traj": N_TRAJ, "n_steps": N_STEPS, "n_prompts": N_PROMPTS,
            "n_seeds": N_SEEDS, "n_cells_per_slab": N_CELLS, "n_mc": N_MC,
            "alphas": list(ALPHAS),
        },
    }
    art["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    art["meta"]["wall_s"] = round(time.time() - T0, 2)
    dump_json_atomic(art, OUT)

    for L in LAYERS:
        am80 = res[f"L{L}"]["alpha_min80"]
        key_hits = " ".join(f"{k}={v}" for k, v in am80.items()
                            if v is not None and "traj" in k)
        log(f"L{L}: dose_proj={res[f'L{L}']['dose_proj']:.4f} | traj-band: {key_hits or 'нет на сетке'}")
    log(f"peak_rss_gb={art['meta']['peak_rss_gb']}")
    log(f"WROTE {OUT}")
    if tr is not None:
        tr.log({"duration": round(time.time() - T0), "status": "ok",
                "step": round(time.time() - T0),
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        tr.finish()


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:                                # noqa: BLE001
        # краш — не молча: run обязан стать «завершённым со статусом crash» (правило 7.2)
        try:
            import trackio
            trackio.init(project="prism", name=TRACK_NAME).log(
                {"status": f"crash:{type(e).__name__}", "step": round(time.time() - T0)})
        except Exception:                                     # noqa: BLE001
            pass
        raise
