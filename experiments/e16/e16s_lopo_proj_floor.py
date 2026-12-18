#!/usr/bin/env python3
"""LOPO-проекция: мощность детекции alpha_mix/alpha_diff на направлении дозы Q4-FP.

Закрытие §6 внешнего разбора (docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_ANS.md, раунд 2):
скалярные каналы sb8_alpha_semantics.json дают alpha_min80 = 0.290-0.461 и
var-канал «none». Проверяем, концентрирует ли проекция строки на LOPO-направление
дозы (u_{-p}, строится строго из 31 другого промпта) бимодальность в одном
направлении и даёт ли это меньший alpha_min80.

Общая математика (LOPO-направления, каналы, кластерные статистики, MC-мощность)
— в ядре prism.lopo (указание оператора 16.12: отлаживать один раз в ядре).
Этот скрипт — тонкий слой: загрузка бандлов, null-полосы, гейты, артефакт.

Диск-only: h уже сохранён в /data/tlj_bundles/tlj_disc_{FP,Q4}.npz,
h (256, 32, 5, 1024) float32 — T шагов x P промптов x 5 slab'ов x H.
Модель не грузится. Строка наблюдаемой = (t, p), t = 1..255 (шаг 0 исключён —
«свободные шаги», как в скелете ANS).

TZ: docs/TZ_E16S_LOPO_PROJ_FLOOR.md (ревью r1: docs/dynamic/*LOPO*REVIEW*).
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
LAYERS = (4, 8, 12, 18, 23)   # ярлыки slab'ов 0..4 (e16s_trajlens_gen.py:73)
N_PROMPTS = 32
N_T = 256                      # шагов на промпт; наблюдаемая идёт по t >= 1
N_ROWS = N_T - 1               # 255 строк на промпт
SEED = 20261216
REVISION = "r2"
TRACK_NAME = f"exp16s_lopo_proj_{REVISION}"
LOG = "/tmp/e16s_lopo_proj_r2.log"
OUT = "results/E16s/sb8_lopo_proj_floor.json"
N_MC = 2000                    # MC-реплик (null и мощность)
ALPHAS = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70)
# п.13: пик ПО ФОРМУЛЕ «резидентноэквивалент + пик фазы» (P1 R1-ревью).
# Пик фазы мощности ≈ 410 МБ (vals+mixed+d_vals = 3 x (2000*32*255*8Б = 131 МБ)
# + mask 16 МБ). Резидентноэквивалент ≈ 336 МБ: два бандла h f32 ~168 МБ каждый
# (в скрипте mmap_mode="r", т.е. RSS-вклад через page cache — считаем консервативно).
# 0.41 + 0.34 ≈ 0.75 -> PEAK_GB = 0.9 с запасом. Факт публикуется в peak_rss_gb.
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


def selftest():
    """Быстрый self-test ядра на вырожденных входах — ДО данных.

    Полные гейты с известным ответом живут в tests/test_lopo.py (ядро); здесь —
    только то, что обязан проверить сам прогон (модуль на месте, поведение
    на нулях корректное).
    """
    # нулевой ряд: mean = 0, frac(<0) = 0.0, lvar = floor (не -inf)
    m, lv, fr = row_channels(np.zeros(10), thr0=0.0)
    assert m == 0.0 and fr == 0.0 and lv == float(np.log(LOG_VAR_FLOOR))
    # идентичные векторы доз: cos = 1.0 ровно (известный ответ)
    D = np.tile(np.array([1.0, 2.0]), (32, 1))
    _, cos = lopo_direction(D)
    assert float(np.abs(cos - 1.0).max()) < 1e-12
    return {"zero_row_lvar": float(lv), "identical_cos_max_abs": float(np.abs(cos - 1.0).max())}


def slab_projections(z_fp, z_q4):
    """Доза, LOPO-направления, проекции строк по каждому slab'у."""
    out = {}
    for li, L in enumerate(LAYERS):
        fp = np.asarray(z_fp["h"][1:, :, li, :], dtype=np.float64)   # (255,32,1024)
        q4 = np.asarray(z_q4["h"][1:, :, li, :], dtype=np.float64)
        dose = q4 - fp
        D = dose.mean(axis=0)                                     # (32,1024)
        u, cos = lopo_direction(D)
        projs = np.einsum("tpd,pd->tp", dose, u)                  # (255,32)
        out[L] = {"projs": projs, "cos": cos}
        del fp, q4, dose, D, u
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

    stage("lopo_per_slab")
    aligned = slab_projections(z_fp, z_q4)

    # G4 ИЗ TZ УБРАН (само-аудит ДО кода, 16.12): «перестановка меток убивает дозу»
    # НЕ валидный known-answer гейт — (а) LOPO-направление перестановочно-эквивариантно
    # (u_{-p} строится из тех же переставленных векторов); (б) среднее дозы
    # доминируется глобальной дозой: E_p E_q [h_Q4[p] - h_FP[q]] = E_p h_Q4 - E_q h_FP
    # не меняется при перемешивании пар. Заменён ядровыми тестами tests/test_lopo.py
    # (геометрические known-answer гейты) + G1/G2 ниже.

    stage("null_and_power")
    rng = np.random.default_rng(SEED)
    res = {}
    gates = {"selftest": gates_self}
    for L in LAYERS:
        projs = aligned[L]["projs"]                 # (255, 32)
        cos = aligned[L]["cos"]
        # G1 (известный ответ): стабильность направления дозы cos > 0.3
        cos_mean = float(cos.mean())
        assert cos_mean > 0.3, f"G1 L{L}: LOPO-направление нестабильно: cos_mean={cos_mean}"
        dose_proj = float(projs.mean())
        thr0 = 0.5 * dose_proj
        m_p = projs.mean(axis=0)                    # (32,)
        w_p = projs.var(axis=0, ddof=1)
        f_p = (projs < thr0).mean(axis=0)

        # NULL 1 (основной, как у sb8-оценщиков): кластерный бутстрап по промптам
        idx_c = rng.integers(0, N_PROMPTS, size=(N_MC, N_PROMPTS))
        nm, nlv, nf = cluster_multiset_stats(idx_c, m_p, w_p, f_p, n_per_prompt=N_ROWS)
        band_cluster = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
                        for k, v in (("mean", nm), ("lvar", nlv), ("frac", nf))}
        # NULL 2 (как в скелете ANS): row-level — строки как независимые
        flat = projs.ravel()
        idx_r = rng.integers(0, flat.size, size=(N_MC, flat.size))
        samp = flat[idx_r]                          # (2000, 8160) float64
        rm = samp.mean(axis=1)
        rv = np.log(np.maximum(samp.var(axis=1, ddof=1), LOG_VAR_FLOOR))
        rf = (samp < thr0).mean(axis=1)
        del samp
        band_row = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
                    for k, v in (("mean", rm), ("lvar", rv), ("frac", rf))}
        del rm, rv, rf

        # Мощность (prism.lopo.mix_band_power): mix и diff на одних MC-выборах
        power = mix_band_power(projs.T, ALPHAS, n_mc=N_MC, seed=SEED,
                               thr0=thr0, band=band_cluster)
        power_row = mix_band_power(projs.T, ALPHAS, n_mc=N_MC, seed=SEED,
                                   thr0=thr0, band=band_row)
        power = {"cluster": power, "row": power_row}

        # alpha_min80 = первое α снизу, где мощность >= 0.80
        alpha_min80 = {}
        for null_key in ("cluster", "row"):
            for mode in ("mix", "diff"):
                for ch in ("mean", "lvar", "frac"):
                    am = None
                    for a in ALPHAS:
                        if power[null_key][f"{a}"][mode][ch] >= 0.80:
                            am = a
                            break
                    alpha_min80[f"{mode}_{null_key}_{ch}"] = am
        even_mean = float(projs[:, 0::2].mean())
        odd_mean = float(projs[:, 1::2].mean())
        res[f"L{L}"] = {
            "lopo_cos_mean": cos_mean,
            "lopo_cos_min": float(cos.min()),
            "dose_proj": dose_proj,
            "proj_sd": float(projs.std(ddof=1)),
            "thr0_frac_threshold": thr0,
            "bands": {"cluster": band_cluster, "row": band_row},
            "power": power,
            "alpha_min80": alpha_min80,
            "splithalf_even_mean": even_mean,
            "splithalf_odd_mean": odd_mean,
            "splithalf_same_sign": bool(np.sign(even_mean) == np.sign(odd_mean)),
            "redundancy_label": "REPLICATED_BY_READOUT(3) x NULL_RULE(2); "
                                "оси A(readout) + B(null-rule), split-half = ось C (robustness); "
                                "NULL_RULE(2) не в счёт репликации (P2 R1B)",
        }
        log(f"[slab L{L}] cos={cos_mean:.4f} dose_proj={dose_proj:.4f} "
            f"sd={res[f'L{L}']['proj_sd']:.4f}")

    # G3 (детерминированное тождество, ответ зафиксирован ДО данных): в этой
    # машине проекция FP-строки тождественно 0 (доза = h_Q4 - h_FP — рука FP
    # не вносит вклада в собственную дозу), значит при alpha=1 (mix) все
    # строки = 0 => mean = 0.0 ровно; frac(<порог) при любом положительном
    # пороге = 1.0 ровно (порог произвольный положительный 0.1 — НЕ данные,
    # чтобы тождество не зависело от знака dose_proj в данных). Проверяется
    # ЧЕРЕЗ машину — её же канал row_channels (п.11d: гейт обязан выполнять
    # проверяемый код, а не повторять его руками). lvar обязан = log(floor).
    g3 = row_channels(np.zeros(N_ROWS), thr0=0.1)
    g3_mean, g3_lvar, g3_frac = (float(g3[0]), float(g3[1]), float(g3[2]))
    gates["G3_alpha1_mix_identity"] = {"mean": g3_mean, "lvar": g3_lvar, "frac": g3_frac}
    assert g3_mean == 0.0 and g3_frac == 1.0, f"G3 тождество нарушено: {g3_mean} {g3_frac}"
    assert abs(g3_lvar - float(np.log(LOG_VAR_FLOOR))) < 1e-12, f"G3 lvar floor: {g3_lvar}"

    # G2 (калибровка): power при α=0 обязан ≈ номиналу 0.05. STOP-критерий
    # TZ §9: гейт НЕ убивает прогон — число публикуется, вывод гасится.
    g2 = {}
    for L in LAYERS:
        for null_key in ("cluster", "row"):
            for ch in ("mean", "lvar", "frac"):
                g2[f"L{L}_{null_key}_{ch}"] = res[f"L{L}"]["power"][null_key]["0.0"]["mix"][ch]
    gates["G2_power_at_alpha0_nominal_0.05"] = g2
    g2_max = max(g2[k] for k in g2 if "_cluster_" in k)
    log(f"[G2] power(α=0) cluster-полоса (решающая): max={g2_max:.3f} "
        "(номинал 0.05; >0.10 = STOP по TZ §9); row-полоса публикуется как sensitivity")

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

    # Правило решения (зафиксировано ДО данных, TZ §5, P1 R1B-ревью):
    # mean-канал, mix-режим, CLUSTER-полоса (решающая) против скалярного
    # layers.<L>.alpha_min80_mean_channel (аналитическая формула sb8 L249).
    # Ниже = чувствительнее; None = +inf. ANSWER_YES = победа на >=3 из 5 slab'ов.
    decision = {"rule": "ANSWER_YES if alpha_min80_LOPO(mean,mix,cluster,L) < "
                        "alpha_min80_scalar_mean(L) на >=3 из 5 slab'ов; None=+inf",
                "per_slab": {}, "wins": 0, "answer": None}
    if "_error" not in comp:
        for L in LAYERS:
            lo = res[f"L{L}"]["alpha_min80"]["mix_cluster_mean"]
            sc = comp[f"L{L}"]["alpha_min80_mean_channel"]
            lo_v = float("inf") if lo is None else float(lo)
            sc_v = float("inf") if sc is None else float(sc)
            win = bool(lo_v < sc_v)
            decision["per_slab"][f"L{L}"] = {"lopo": lo, "scalar": sc, "win": win}
            decision["wins"] += int(win)
        decision["answer"] = "ANSWER_YES" if decision["wins"] >= 3 else "ANSWER_NO"
    else:
        decision["answer"] = "UNDECIDABLE_NO_SCALAR_SOURCE"
        log(f"[decision] нет скалярного источника: {comp['_error']}")
    log(f"[decision] wins={decision['wins']}/5 -> {decision['answer']}")

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    art = {
        "meta": {
            "script": "experiments/e16/e16s_lopo_proj_floor.py",
            "script_sha": script_sha(), "git_commit": git_commit(),
            "revision": REVISION, "seed": SEED,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "finished_at": None, "wall_s": None,
            "core_module": "prism.lopo (LOPO-машина в ядре, tests/test_lopo.py)",
            "bundles": {
                "FP": os.path.join(BUND, "tlj_disc_FP.npz"),
                "Q4": os.path.join(BUND, "tlj_disc_Q4.npz"),
            },
            "unit": "row = (t,p), t=1..255 (шаг 0 исключён), 32 промпта, 5 slab'ов",
            "machine": {
                "revision": REVISION,
                "null_rules": ["cluster (РЕШАЮЩИЙ): бутстрап по 32 промптам (B=2000) — "
                               "правильная единица случайности (строки промпта = шаги "
                               "одной траектории)",
                               "row (SENSITIVITY, не со-равный): бутстрап по 8160 строкам "
                               "(B=2000); iid-резамплинг игнорирует внутри-промптную "
                               "корреляцию => избыточный rejection при alpha=0 легитимен "
                               "по конструкции (TZ §3, P1 R1-ревью)"],
                "mix": "alpha_mix: alpha-доля строк заменяется на FP (проекция = 0)",
                "diff": "alpha_diff: строка = (1-alpha)*Q4_proj + alpha*0 (проекция FP = 0)",
            },
            "axes": ["A", "B", "C"],
            "axes_note": "A = 3 readout-канала (mean/lvar/frac) одной LOPO-проекции; "
                        "B = 2 правила null (cluster vs row) — разные предположения о "
                        "единице вариации; C = split-half even/odd промпты (robustness). "
                        "NULL_RULE(2) НЕ считается в счёт репликации (P2 R1B). "
                        "Данные те же (одни 8160 строк) — это НЕ репликация эксперимента "
                        "(METHODOLOGY_REDUNDANCY.md §2.4)",
            "debts": ["CI-корреляции каналов mean/lvar/frac замерить ДО употребления "
                      "REPLICATED_BY_READOUT(3) (п.11c: три свёртки одной проекции могут "
                      "быть проекциями одного фактора) — P2 R1B"],
            "scope": "on-policy self-fit по сохранённым h; бандлы = discovery-набор "
                    "(те же 32 промпта, что и sb8) — мощность прибора, не подтверждение "
                    "вмешательства на holdout (AGENTS п.15)",
            "peak_est_gb": PEAK_GB, "peak_rss_gb": round(peak_rss, 3),
            "log_var_floor": LOG_VAR_FLOOR,
        },
        "slabs": res,
        "gates_known_answer": gates,
        "comparison_scalar_channels": comp,
        "decision": decision,
        "sanity": {
            "n_rows_per_slab": int(N_ROWS * N_PROMPTS),
            "n_prompts": N_PROMPTS,
            "n_mc": N_MC,
            "alphas": list(ALPHAS),
        },
    }
    art["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    art["meta"]["wall_s"] = round(time.time() - T0, 2)
    dump_json_atomic(art, OUT)

    for L in LAYERS:
        am80 = res[f"L{L}"]["alpha_min80"]
        hits = " ".join(f"{k}={v}" for k, v in am80.items() if v is not None)
        log(f"L{L}: dose_proj={res[f'L{L}']['dose_proj']:.4f} | {hits or 'нет alpha_min80 на сетке'}")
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
