#!/usr/bin/env python3
"""Q8 против FP2: парный тест «не значима» vs «не отличить от смены сида».

Внешний ревьюер (docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_ANS.md, 16.12 19:11) указал:
в ответе оператора эти два утверждения слились. «Урон на Q8 не отличить от смены
сида» НЕ измерялось; измерено только «не значима и того же порядка, кроме L23».

Дизайн: тот же промпт, те же токены; paired t по 32 промптам на разности
nll(Q8) - nll(FP2), где FP2 = та же модель, другой сид (= шум смены сида).
Тот же дизайн по ent/margin (axis A, другой readout) и послойно по скорости по h
(это их «тонкий след на L23»). Отдельно — величина дозы относительно собственного
разброса смены сида: «не значимо» и «равно нулю» публикуются раздельно.

Disk-only: nll/h уже сохранены в бандлях, модель не грузится.
"""
from __future__ import annotations
import os, sys, time, json, hashlib, subprocess, resource
import numpy as np
from scipy import stats

# G9: новый эксп. скрипт обязан тянуть ядро (гейт tools/gate_core_import.py).
import prism  # noqa: F401
from prism.infra.artifact_io import dump_json_atomic

BUND = "/data/tlj_bundles"
LAYERS = (4, 8, 12, 18, 23)   # ярлыки slab'ов 0..4, как в генераторе (e16s_trajlens_gen.py:73)
N_PROMPTS = 32
SEED = 20261216
REVISION = "r8"   # внешний ревью P1: оси/статус §2.4 рядом с числами + числитель ratio; P2: дублик. комментарий
TRACK_NAME = f"exp16s_q8_fp2_paired_{REVISION}"
LOG = "/tmp/e16s_q8_fp2_paired_r8.log"
OUT = "results/E16s/sb8_q8_vs_fp2_paired.json"

# п.13: пик считается ДО загрузки. h читается посрезно (256x1024 fp32 = 1.0 МБ/срез),
# в RAM живут только toks/nll/ent/margin (по ~0.2 МБ на тег) и агрегаты.
PEAK_GB = 0.6
MIN_AVAIL_GB = 4.0
N_PERM = 200          # контроль выравнивания: выровненная перестановка против случайных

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


def load(tag):
    z = np.load(os.path.join(BUND, f"tlj_disc_{tag}.npz"), mmap_mode="r")
    return {k: np.asarray(z[k]) for k in ("toks", "nll", "ent", "margin")}, z


def speed_per_prompt(z, toks):
    """s[p, slab] = mean_t ||h_t - h_{t-1}||.

    Загрузка ПО SLAB'AM, не по промптам. Первый вариант (r1..r3) резал mmap
    fancy-индексом `h[live, p, li, :]` по 640 раз — это 164k отдельных take-выборок,
    99 ГБ rchar и 691 с CPU при работе на ~1 с; убит на 12-й минуте. Slab-срез
    h[:, :, li, :] = 33 МБ копируется один раз, весь пик ~70 МБ.
    """
    n_t, n_p, n_slab, _ = z["h"].shape
    live = toks >= 0                       # (T, P); в этих бандлах всё живо
    out = np.zeros((n_p, n_slab), dtype=np.float64)
    for li in range(n_slab):
        hs = np.asarray(z["h"][:, :, li, :], dtype=np.float32)     # (T, P, H) ~33 МБ
        nrm = np.linalg.norm(np.diff(hs, axis=0), axis=2)          # (T-1, P)
        m = live[1:, :]
        for p in range(n_p):
            if m[:, p].any():
                out[p, li] = nrm[m[:, p], p].mean()
        del hs, nrm
    return out


def extra_channels(diff):
    """Оси B и C для тех же рядов: знаковый/перестановочный p (B) и сплит-хелф (C).

    Без них вывод держался бы на одном канале (одна t-формула + бутстрап внутри неё).
    """
    n = diff.size
    n_neg = int((diff < 0).sum())
    # B: знак (знаковый критерий) и точный перестановочный p по всем 2^n знакам не берём —
    #    берём перестановку знаков (randomization test), ответ при нулевой дозе = номинал
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1.0, 1.0], size=(20000, n))
    perm_stat = np.abs((diff * signs).mean(1))
    p_perm = float((np.sum(perm_stat >= abs(diff.mean())) + 1) / (perm_stat.size + 1))
    p_sign = float(stats.binomtest(n_neg, n, 0.5, alternative="two-sided").pvalue)
    # C: сплит-хелф по чётным/нечётным промптам (разные данные, не разные оценщики)
    even, odd = diff[0::2], diff[1::2]
    return {"p_sign_test": p_sign, "p_randomization": p_perm,
            "n_neg": n_neg, "n": n,
            "splithalf_even": float(even.mean()), "splithalf_odd": float(odd.mean()),
            "splithalf_spread": float(abs(even.mean() - odd.mean())),
            "splithalf_same_sign": bool(np.sign(even.mean()) == np.sign(odd.mean()))}


def selftest_extra_channels():
    """Гейт с заранее известным ответом (п.11d) — ДО данных, падает до чисел.

    Ожидаемые ответы зафиксированы до данных и ВЫВОДИМЫ, а не подогнаны:
      * нулевой ряд: randomization p == 1.0 ровно (все перестановки дают тот же |mean|=0),
        сплит-хелф spread == 0.0 ровно, n_neg == 0;
      * знаковый тест на ТОЧНЫХ нулях вырожден (ноль не «минус»), p обязан быть мал,
        и это ожидаемый артефакт определения, а не баг — поэтому он публикуется,
        а не используется как утверждение;
      * ряд из единиц: randomization p ~= 1/20001 (больше |mean| быть не может);
      * 24 вниз / 8 вверх: n_neg == 24, знаковый p < 0.05, сплиты одного знака.
    """
    z = extra_channels(np.zeros(32))
    assert z["p_randomization"] == 1.0, f"нулевая доза: p_perm={z['p_randomization']} != 1.0"
    assert z["splithalf_spread"] == 0.0, f"сплит-хелф на нуле: spread={z['splithalf_spread']}"
    assert z["n_neg"] == 0, f"на нулях не может быть отрицательных: {z['n_neg']}"
    one = extra_channels(np.ones(32))
    assert one["p_randomization"] < 1e-3, f"сдвиг=1: p_perm={one['p_randomization']} не мал"
    assert one["p_sign_test"] < 1e-6 and one["splithalf_same_sign"] is True
    mix = np.concatenate([-np.ones(24), np.ones(8)])
    m = extra_channels(mix)
    assert m["n_neg"] == 24 and m["p_sign_test"] < 0.05, f"знак на 24/8: {m['p_sign_test']}"
    assert m["splithalf_same_sign"] is True, "24/8: сплиты обязаны быть одного знака"
    return {"zero_p_perm": z["p_randomization"], "zero_p_sign_degenerate": z["p_sign_test"],
            "one_p_perm": one["p_randomization"], "mix_24_8_p_sign": m["p_sign_test"]}


def paired(diff, seed=SEED):
    """Один парный канал + гейт с известным ответом (п.11d): t scipy == ручная формула.

    dtype обязано быть float64: среднее по float32-массиву остаётся float32, и первый же
    прогон r2 это и поймал (t scipy -2.6526710987 против ручной -2.6526710843, т.е.
    расхождение 5e-9 relative = уровень float32, а не float64). Ядро даблится по чанку,
    весь стор остаётся float32 (п.13в).
    """
    diff = np.asarray(diff, dtype=np.float64)
    n = diff.size
    t, pval = stats.ttest_1samp(diff, 0.0)
    t_manual = diff.mean() / (diff.std(ddof=1) / np.sqrt(n))
    assert abs(float(t) - float(t_manual)) < 1e-12, f"t scipy {t} != ручной {t_manual}"
    rng = np.random.default_rng(seed)
    boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(4000)])
    return {
        "n_prompts": int(n),
        "dose": float(diff.mean()),
        "se_row_unpooled": float(diff.std(ddof=1) / np.sqrt(n)),
        "t": float(t), "p": float(pval),
        "ci95_boot_prompts": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n_prompts_negative": int((diff < 0).sum()),
        "n_prompts_positive": int((diff > 0).sum()),
    }


def alignment_gate(d):
    """Парный дизайн держится на «столбец p = тот же промпт». Ид промптов в бандл не
    пишут (поля: toks/h/ent/margin/top10/nll/step_len/n_keep), поэтому выравнивание
    измеряется: |rho| по поколоночному среднему обязан превосходить максимум |rho|
    после N_PERM случайных перестановок (известный ответ, п.11d).

    Второй канал — энтропия (не связанная с nll величина), тоже с перестановкой.
    """
    rng = np.random.default_rng(SEED)
    out = {}
    for key in ("nll", "ent"):
        col = {tag: np.asarray(d[tag][key]).mean(0) for tag in d}
        for a, b in (("FP", "FP2"), ("FP", "Q8"), ("Q4", "Q8"), ("FP", "Q4")):
            r_al = float(stats.pearsonr(col[a], col[b])[0])
            sh = [abs(stats.pearsonr(col[a], col[b][rng.permutation(col[b].size)])[0])
                  for _ in range(N_PERM)]
            p = (sum(s >= abs(r_al) for s in sh) + 1) / (len(sh) + 1)
            out[f"{key}_{a}_vs_{b}"] = {"rho_aligned": r_al, "rho_perm_max": float(max(sh)),
                                        "p_perm": float(p), "aligned_beats_all_perms": bool(abs(r_al) > max(sh))}
            assert abs(r_al) > max(sh), f"выравнивание колонок не доказано: {key} {a}/{b}"
            assert p < 0.05, f"p перестановки не значимо: {key} {a}/{b} p={p}"
    return out


def main():
    avail = avail_gb()
    log(f"[start] avail={avail:.1f}GB peak_est={PEAK_GB}GB sha={script_sha()[:12]} "
        f"commit={git_commit()[:8]}")
    if avail < PEAK_GB + MIN_AVAIL_GB:
        log(f"FATAL avail={avail:.1f}GB < пик {PEAK_GB} + резерв {MIN_AVAIL_GB}")
        sys.exit(3)

    # self-test каналов исполняется ДО чтения бандлов: падение должно быть раньше чисел
    gates_self = selftest_extra_channels()
    log(f"[selftest] extra_channels: {gates_self}")

    tr = None
    try:
        import trackio
        tr = trackio.init(project="prism", name=TRACK_NAME,
                          config={"device": "cpu", "model": "bundles /data/tlj_bundles",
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
    d, zb = {}, {}
    for tag in ("FP", "FP2", "Q4", "Q8"):
        d[tag], zb[tag] = load(tag)

    # ПАРИНОСТЬ ПО ПРОМПТУ, НЕ ПО ТОКЕНУ. Замер (не допущение): одинаковых токенов между
    # руками нет вовсе — Q8 vs FP 0/32, FP2 vs FP 0/32. Каждая рука генерирует СВОЙ
    # текст, поэтому покомпонентное сравнение nll незаконно; законно сравнение
    # поколамненных средних при подтверждённом выравнивании колонок (гейт ниже).
    ident = sum(bool(np.array_equal(d["Q8"]["toks"][p], d["FP2"]["toks"][p]))
                for p in range(N_PROMPTS))
    log(f"[align] одинаковых токенами промптов Q8/FP2: {ident}/32 — парность только по промпту")
    gates = {"align_identical_token_prompts": int(ident), "selftest_extra_channels": gates_self}
    gates.update(alignment_gate(d))

    per = {}
    for tag in ("FP", "FP2", "Q4", "Q8"):
        toks = d[tag]["toks"]
        live = [toks[:, p] >= 0 for p in range(N_PROMPTS)]
        per[tag] = {
            "mean_nll_live": np.array([d[tag]["nll"][:, p][m].mean() for p, m in enumerate(live)], dtype=np.float64),
            "mean_ent_live": np.array([d[tag]["ent"][:, p][m].mean() for p, m in enumerate(live)], dtype=np.float64),
            "mean_margin_live": np.array([d[tag]["margin"][:, p][m].mean() for p, m in enumerate(live)], dtype=np.float64),
            "n_live": np.array([int(m.sum()) for m in live]),
        }
    # маскирование «живых» токенов в этих бандлах — noop: ни одного -1 (проверено).
    # Кто раньше говорил «nll по живым токенам» — это «по всем 256 сгенерированным».
    n_live_all = np.concatenate([per[t]["n_live"] for t in per])
    gates["n_live_unique"] = sorted(set(int(x) for x in n_live_all))
    assert float((np.concatenate([d[t]["toks"].ravel() for t in d]) < 0).mean()) == 0.0, \
        "в бандлах появились padding-токены, определение наблюдаемой поехало"

    stage("paired_readout")
    res = {}
    per_prompt_rows = {}
    for key in ("mean_nll_live", "mean_ent_live", "mean_margin_live"):
        for a, b in (("Q8", "FP2"), ("Q8", "FP"), ("Q4", "FP"), ("FP2", "FP")):
            diff = per[a][key] - per[b][key]
            row = paired(diff)
            row.update(extra_channels(diff))
            # §2.4 (METHODOLOGY_REDUNDANCY.md): список осей рядом с числом, не подразумевания.
            # 4 оценщика (t/sign/randomization/boot-CI) на тех же 32 рядах = одна ось B.
            row["redundancy_label"] = "REPLICATED_BY_ESTIMATOR(4)"
            res[f"{a}_minus_{b}_{key}"] = row
            per_prompt_rows[f"{a}_minus_{b}_{key}"] = [float(x) for x in diff]

    # гейт аддитивности (известный ответ: 0): (Q8-FP)-(FP2-FP) == Q8-FP2
    lhs = ((per["Q8"]["mean_nll_live"] - per["FP"]["mean_nll_live"])
           - (per["FP2"]["mean_nll_live"] - per["FP"]["mean_nll_live"]))
    rhs = per["Q8"]["mean_nll_live"] - per["FP2"]["mean_nll_live"]
    gates["gate_additivity_max_abs"] = float(np.abs(lhs - rhs).max())
    assert gates["gate_additivity_max_abs"] < 1e-12, "аддитивность разностей сломана"

    # «шум смены сида» как отдельная наблюдаемая + явная граница вывода
    sd_seed = per["FP2"]["mean_nll_live"] - per["FP"]["mean_nll_live"]
    q8_fp = per["Q8"]["mean_nll_live"] - per["FP"]["mean_nll_live"]
    res["equivalence"] = {
        "sd_seed_shift_per_prompt": float(sd_seed.std(ddof=1)),
        "mean_seed_shift": float(sd_seed.mean()),
        "dose_Q8_vs_FP": float(q8_fp.mean()),
        "dose_Q8_vs_FP2": float((q8_fp - sd_seed).mean()),
        # P1 внешнего ревью r1: старый ratio_dose_over_seed_sd брал в числителе
        # |dose_Q8_vs_FP2| — значимую разность рук, т.е. НЕ меру эквивалентности.
        # Теперь оба отношения с явными именами и разными числителями.
        "distance_Q8_from_FP2_arm_in_seed_sd_units": float(abs((q8_fp - sd_seed).mean()) / sd_seed.std(ddof=1)),
        "ratio_Q8_dose_vs_seed_sd": float(abs(q8_fp.mean()) / sd_seed.std(ddof=1)),
        "note": "ratio_Q8_dose_vs_seed_sd (числитель dose_Q8_vs_FP) — отношение урона Q8 "
                "к шуму смены сида; distance_... — дистанция от FP2-руки в sd-единицах, "
                "разность рук значима (t=-2.65) и мерой эквивалентности НЕ является; "
                "один t эквивалентность не доказывает",
    }

    stage("paired_speed_by_slab")
    sp = {tag: speed_per_prompt(zb[tag], d[tag]["toks"]) for tag in ("FP", "FP2", "Q4", "Q8")}
    res["by_slab_speed"] = {}
    for li, L in enumerate(LAYERS):
        for a, b in (("Q8", "FP2"), ("Q8", "FP"), ("FP2", "FP")):
            row = paired(sp[a][:, li] - sp[b][:, li])
            row["redundancy_label"] = "REPLICATED_BY_ESTIMATOR(2)"   # только t + boot-CI
            res["by_slab_speed"][f"L{L}_{a}_minus_{b}"] = row
    # гейт с известным ответом: независимый пересчёт slab 0 для FP другим путём
    # (покомпонентная сумма квадратов вместо np.linalg.norm) обязан совпасть
    hs0 = np.asarray(zb["FP"]["h"][:, 0, 0, :], dtype=np.float64)   # промпт 0, slab 0
    alt = float(np.sqrt(((np.diff(hs0, axis=0)) ** 2).sum(1)).mean())
    gates["gate_speed_alt_formula_absdiff"] = float(abs(alt - sp["FP"][0, 0]))
    assert gates["gate_speed_alt_formula_absdiff"] < 1e-6, \
        f"две формулы скорости разошлись: {alt} vs {sp['FP'][0, 0]}"

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    art = {
        "meta": {
            "script": "experiments/e16/e16s_q8_vs_fp2_paired.py",
            "script_sha": script_sha(), "git_commit": git_commit(),
            "revision": REVISION, "seed": SEED,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "finished_at": None, "wall_s": None,
            "bundles": {t: os.path.join(BUND, f"tlj_disc_{t}.npz") for t in ("FP", "FP2", "Q4", "Q8")},
            "unit": "prompt (32); наблюдаемые: средний nll/ent/margin по 256 сгенерированным токенам, скорость по h",
        "pairing": "по столбцу (промпт); по токенам парности НЕТ (каждая рука генерирует свой текст)",
            "slab_labels": list(LAYERS),
            "peak_est_gb": PEAK_GB, "peak_rss_gb": round(peak_rss, 3),
            "why": "внешний ревью: «не значима» и «не отличить от смены сида» — разные утверждения",
            "axes": ["A", "B", "E"],
            "axes_note": "A = readout (nll/ent/margin/speed), B = оценщик (paired-t, sign, "
                        "randomization, boot-CI — на тех же 32 рядах, одна ось), "
                        "E = контроль (FP2-vs-FP = смена сида); split-half even/odd = "
                        "только robustness-чек (те же данные), репликацией не считается "
                        "(METHODOLOGY_REDUNDANCY.md §2.4, п.1)",
        },
        "pairs": res,
        "per_prompt_diff": per_prompt_rows,   # ряды — чтобы числа пересчитывались без прогона
        "per_prompt_means": {t: {k: [float(x) for x in v] for k, v in per[t].items()
                                 if k != "n_live"} for t in per},
        "gates_known_answer": gates,
        "sanity": {
            "n_token_rows": int(d["Q8"]["toks"].shape[0]),
            "n_prompts": int(d["Q8"]["toks"].shape[1]),
            "tokens_identical_Q8_FP2": bool(gates["align_identical_token_prompts"] == N_PROMPTS),
            "align_perm_p_max": max(v["p_perm"] for v in gates.values()
                          if isinstance(v, dict) and "p_perm" in v),
            "n_live_min": int(per["FP"]["n_live"].min()),
            "n_live_max": int(per["FP"]["n_live"].max()),
        },
    }
    art["meta"]["wall_s"] = round(time.time() - T0, 2)
    art["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    dump_json_atomic(art, OUT)   # сигнатура (obj, path)

    for k, v in res.items():
        if isinstance(v, dict) and "t" in v:
            print(f"{k:36s} dose={v['dose']:+.5f} se={v['se_row_unpooled']:.5f} "
                  f"t={v['t']:+.2f} p={v['p']:.3g} знак(-/+)={v['n_prompts_negative']}/{v['n_prompts_positive']}")
    print("equivalence:", json.dumps(res["equivalence"], ensure_ascii=False))
    print("gates:", json.dumps(gates), "peak_rss_gb:", art["meta"]["peak_rss_gb"])
    print("WROTE", OUT)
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
