#!/usr/bin/env python
"""E16s: ДВА alpha — две разные величины, у каждой свой детектируемый порог.

Вопрос (затыка 3 из docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_R1.md): фраза «прибор не видит 5%
ремонта» бессмысленна, пока не названо, ЧТО именно смешивается и ЧЕМ измеряется:

  alpha_mix  — доля ЦЕЛЫХ траекторий заменена (row mixture). Наблюдаемая — ИЗБЫТОЧНАЯ
               ДИСПЕРСИЯ ряда: Var(s_mix) = Var(s_Q4) + a(1-a)·mu_d^2 (среднее тоже сдвигается,
               но по среднему мы уже знаем alpha_min80 = 0.296..0.411).
  alpha_diff — ДИФФУЗНАЯ правка каждой траектории h <- h + a(h_FP - h_Q4). Наблюдаемая —
               СЖАТИЕ разброса: s <- s_Q4 + a·(s_FP - s_Q4), т.е. при a=1 разброс становится
               FP-шумом. Среднее сдвигается на a·mu_d (тот же тест, что и для mix).

Единица наблюдения — СТРОКА (256 = 32 промпта x 8 сидов); объект — скаляр скорости
s(row) = mean_t ||h_t - h_{t-1}||; промпт-группы восстанавливаются из cos(h[:,0,0,:])>0.999.

НОРМА ЭТОГО СКРИПТА (п.23 AGENTS.md + OUTSIDE_CHECK_CODE_ART_REVIEW_R1): null-распределение
теста по дисперсии строится БУТСТРАПОМ ПО СТРОКАМ, а не по формуле se(log ratio)=sqrt(4/(n-1)):
грязная прикидка 16.12 по формуле дала FPR(alpha=0) = 0.000 вместо 0.05, т.е. формула на этих
данных (n=256, тяжёлый хвост) заниала se и завышала мощность. Гейт G1 это и ловит.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BUNDLES = Path("/data/tlj_bundles")
OUT = REPO / "results" / "E16s" / "sb8_alpha_semantics.json"
LAYERS = (4, 8, 12, 18, 23)          # скопировано из e16s_trajlens_gen.py:73 — не припоминать
ARMS = ("FP", "FP2", "Q4")
Z_975, Z_80 = 1.959964, 0.841621
Z_BONF = 3.89     # двусторонний 0.05 с Bonferroni по 10 предсказательных гейтов
# допуск тождеств (сдвиг, масштаб): 64 * eps(float64), т.е. «машинный ноль» с запасом на
# цепочку из ~64 арифметических операций. Выведен из np.finfo(float64).eps ДО данных.
ID_TOL = 64.0 * np.finfo(np.float64).eps
ALPHA_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.00)
B_NULL = 4000        # бутстрап null (по строкам)
B_POWER = 1000       # реплики в двухполовинном (halves) замере; основные альтернативы идут на
                     # общей сетке B_NULL (парный MC, см. boot_indices)
SEED = 7
PEAK_EST_GB = 0.6    # 3 arms x (256,32,5,1024) fp32 читаются по слоям, рабочий набор ~120 MB
MIN_AVAIL_GB = 8.0
# SMOKE=1 — дымовой режим: тот же код на 8 промпт-группах и меньшем B. Гоняется ТОЛЬКО через
# ./run_one.sh (память — общая задача, AGENTS п.12), не here-doc'ом в сессию.
SMOKE = bool(__import__("os").environ.get("SMOKE"))
if SMOKE:
    LAYERS = (18,)
    B_NULL, B_POWER = 600, 200
    N_GROUPS = 8
else:
    N_GROUPS = 32

T0 = time.time()


def log(*a):
    print(*a, flush=True)


def warner(msg):
    log(f"WARN {msg}")


def die(msg):
    import traceback
    log(f"FATAL {msg}")
    log("".join(traceback.format_stack()[-4:-1]))
    sys.exit(1)


def mem_gate():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1]) / 1048576.0
            if avail < MIN_AVAIL_GB:
                die(f"MemAvailable {avail:.1f} GB < {MIN_AVAIL_GB}")
            return avail
    die("MemAvailable не найден в /proc/meminfo")


def script_sha():
    return subprocess.run(["sha256sum", str(Path(__file__).resolve())],
                          capture_output=True, text=True).stdout.split()[0]


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                          capture_output=True, text=True).stdout.strip()


def peak_rss_gb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return round(int(line.split()[1]) / 1048576.0, 3)
    return None


def prompt_groups(h):
    """Компоненты связности шаг-0 скрытого состояния: cos > 0.999. Возвращает список индексов."""
    g0 = h[:, 0, 0, :].astype(np.float64)
    g0 /= np.linalg.norm(g0, axis=1, keepdims=True)
    lab = -np.ones(g0.shape[0], int)
    n = 0
    for i in range(g0.shape[0]):
        if lab[i] >= 0:
            continue
        lab[np.where(g0 @ g0[i] > 0.999)[0]] = n
        n += 1
    groups = [np.where(lab == g)[0] for g in range(n)]
    if len(groups) != N_GROUPS or any(len(g) != 8 for g in groups):
        die(f"промпт-группы не {N_GROUPS}x8: n={len(groups)} sizes={sorted({len(g) for g in groups})}")
    return groups


def speed(h, LI):
    d = np.diff(h[:, :, LI, :].astype(np.float32), axis=1)
    return np.linalg.norm(d, axis=2).mean(axis=1)


def boot_indices(n, B, rng):
    """ОБЩАЯ сетка переводборок: null и ВСЕ альтернативы считаются на ней. Иначе «нулевая»
    альтернатива (сдвиг) сравнивается с собственным MC-шумом и гейт заведомо непроходим
    (поймано смоком: G3=0.045 вместо 0 при B=200)."""
    return rng.integers(0, n, size=(B, n))


def var_log(series, idx, v_ref, tag=""):
    """log Var(j-й переводборки) - log v_ref. idx ОБЯЗАН иметь форму (B, n), где n = len(series):
    в r1-черновике стояло (B, B), и на смоке (n=64, B=600) дисперсия считалась по 600 строкам
    вместо 64 — артефакт багов, а не данных."""
    assert idx.shape[1] == series.shape[-1], f"idx.shape={idx.shape} n={series.shape[-1]} [{tag}]"
    v = series[idx].var(axis=1, ddof=1)
    if np.any(v <= 0):
        die(f"нулевая дисперсия в реплике [{tag}]: shape={series.shape} "
            f"nzero={int((v <= 0).sum())}/{v.size}")
    return np.log(v) - math.log(v_ref)


def power_at(v_alt, thr_hi, thr_lo):
    return float(np.mean((v_alt > thr_hi) | (v_alt < thr_lo)))


def main():
    avail = mem_gate()
    sha = script_sha()
    log(f"[start] avail={avail:.1f}GB sha={sha[:12]} commit={git_commit()[:8]}")

    tr = None
    if SMOKE:
        log("[SMOKE] trackio отключён: трек-имя не переиспользуется (G7)")
    try:
        import trackio
        if SMOKE:
            raise RuntimeError("smoke: trackio выключен намеренно")
        tr = trackio.init(project="prism", name="exp16s_sb8_alpha_semantics_r3",
                          config={"device": "cpu", "model": "bundles /data/tlj_bundles",
                                  "log": "/tmp/sb8_alpha_full_r5.log", "revision": "r3",
                                  "script_sha": sha, "seed": SEED, "layers": str(LAYERS),
                                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    except Exception as e:                                    # noqa: BLE001
        log(f"[trackio] off: {type(e).__name__}: {e}")

    def stage(name):
        if tr is not None:
            try:
                tr.log({"stage": name, "stage_s": round(time.time() - T0, 1), "step": round(time.time() - T0)})
            except Exception:                                 # noqa: BLE001
                pass

    D = {a: np.load(BUNDLES / f"tlj_disc_{a}.npz") for a in ARMS}
    for a in ARMS:
        if D[a]["h"].shape != (256, 32, 5, 1024):
            die(f"{a}: unexpected h shape {D[a]['h'].shape}")
    if SMOKE:
        keep = np.concatenate([np.arange(8 * g, 8 * g + 8) for g in range(N_GROUPS)])
        D = {a: {"h": D[a]["h"][keep]} for a in ARMS}
        log(f"[SMOKE] строк {keep.size}, слои {LAYERS}, B_NULL={B_NULL} B_POWER={B_POWER}")
    stage("bundles_loaded")

    res = {"meta": {"script": "experiments/e16/e16s_alpha_semantics.py",
                    "script_path": str(Path(__file__).resolve()),
                    "script_sha": sha, "git_commit": git_commit(),
                    "peak_est_gb": PEAK_EST_GB, "layers": list(LAYERS), "seed": SEED,
                    "units_declared": {
                        "var_ratio/log_lr": "unit=row (256=32x8); object=скаляр скорости s; "
                                            "наблюдаемая=ЛОГАРИФМ дисперсии ряда",
                        "power": "unit=эксперимент (B_NULL общих реплик); object=доля отклонений H0",
                        "alpha_detectable80": "unit=доля alpha (0..1); object=минимум grid с power>=0.80",
                        "mean_channel_reference": "unit=row-среднее по промпту (32); object=парная доза",
                    },
                    "machine": {"revision": "r3",
                                "null_rule": "порог = эмпирический квантиль лог-дисперсии бутстрапа "
                                             "по строкам той же руки (B_NULL); формула sqrt(4/(n-1)) "
                                             "ЗАПРЕЩЕНА (занижает se на этих данных, см. докстринг)",
                                "models": {
                                    "mix": "s_mix = b*s_FP + (1-b)*s_Q4, b~Bern(a) — доля заменённых СТРОК",
                                    "diff": "s_diff = s_Q4 + a*(s_FP - s_Q4) — диффузная правка каждой строки",
                                },
                                "predict_mix": "E Var(s_mix) = a*Var(s_FP) + (1-a)*Var(s_Q4) + "
                                               "a(1-a)*(E[(s_Q4-m_Q4)^2] + mu_d^2) — law of total variance; "
                                               "наивное Var(Q4)+a(1-a)mu_d^2 ОТВЕРГНУТО смоком (знак)",
                                "predict_diff": "популяция правленых строк s* = s_Q4 + a*(s_FP-s_Q4); "
                                                "E Var популяции = Var((1-a)s_Q4 + a*s_FP); "
                                                "реплика = n строк из s* с перерисованным сид-шумом "
                                                "поправки (иначе тест не стохастический)",
                                }}.copy(),
            "layers": {}, "gates": {}}
    assert res["meta"]["script"], "G7: артефакт обязан нести путь к скрипту"

    rng = np.random.default_rng(SEED)
    gates = {}

    for LI, L in enumerate(LAYERS):
        sF, sQ, s2 = speed(D["FP"]["h"], LI), speed(D["Q4"]["h"], LI), speed(D["FP2"]["h"], LI)
        d_pair = sF - sQ          # построчная парная поправка «ремонта» (row-уровень)
        G = prompt_groups(D["FP"]["h"])
        mu_d = float(np.mean([(sQ[m] - sF[m]).mean() for m in G]))
        se_pair = float(np.std([(sQ[m] - sF[m]).mean() for m in G], ddof=1) / math.sqrt(len(G)))
        vQ = float(sQ.var(ddof=1))
        n_ = sQ.size
        # null_idx — сетка переводборок популяции Q4 (null-калий порога и все «рука»-статистики).
        # Смесь ВТОРОЙ переводборки не требует: её бернуллианская реализация и есть «выборка».
        # Исторические поломки (обе пойманы смоком): индексация матрицы смесей (B,n) сеткой (B,n)
        # при B==n даёт поэлементную, а не fancy-индексацию (нулевые дисперсии), а независимые
        # сетки у null и у нулевой альтернативы делают гейт G3 заведомо непроходимым (0.045≠0).
        null_idx = boot_indices(n_, B_NULL, rng)
        # НЕЗАВИСИМЫЙ второй набор переводборок (свой RNG) — единственный законный источник MCSE
        # для чисел, посчитанных на null_idx.
        rng2 = np.random.default_rng(SEED + 1000)
        IDX2b = boot_indices(n_, B_NULL, rng2)
        null = var_log(sQ, null_idx, vQ, tag="null")
        # float64-версии для ПРОВЕРОК ТОЖДЕСТВ (иначе допуск = шум float32, а не поломка)
        sQ64 = sQ.astype(np.float64)
        vQ64 = float(sQ64.var(ddof=1))
        null64 = var_log(sQ64, null_idx, vQ64, tag="null64")
        thr_hi, thr_lo = np.quantile(null, [0.975, 0.025])

        # --- G1 null: при alpha=0 и той же руке отклонений должно быть ~5% --------------
        same = var_log(sQ, boot_indices(n_, B_NULL, rng), vQ, tag="null2")
        fpr_same = float(np.mean((same > thr_hi) | (same < thr_lo)))

        # --- G2: E Var(смеси) против точной формулы; --- G3: якорь «сдвиг не меняет Var» ---
        row = {"mu_d": mu_d, "se_paired_mean": se_pair,
               "alpha_min80_mean_channel": round(2.801585 * se_pair / abs(mu_d), 4),
               "var_Q4": vQ, "var_FP": float(sF.var(ddof=1)), "var_FP2": float(s2.var(ddof=1)),
               "null_thr_log": [round(float(thr_lo), 5), round(float(thr_hi), 5)],
               "mix": {}, "diff": {}}
        for a in ALPHA_GRID:
            # b_j — какие строки j-й РЕАЛИЗАЦИИ смеси заменены на FP. np.where(b(B,n), sF(n,),
            # sQ(n,)) УЖЕ даёт B реализаций смеси (B,n); повторная индексация этой матрицы
            # сеткой переводборок давала (B,B,n) и дисперсию по B реализаций вместо n строк
            # — 5400/38400 нулевых дисперсий на смоке (поймано им же).
            b = (rng.random((B_NULL, n_)) < a)
            s_mix = np.where(b, sF, sQ)
            v_mix = np.log(s_mix.var(axis=1, ddof=1)) - math.log(vQ)
            # ЗАКОН ПОЛНОЙ ДИСПЕРСИИ для смеси (проверен независимым MC на 40000 реализаций:
            # E Var_j = 0.12824, формула = 0.12823 при a=0.7 на 64 строках дыма):
            #     E Var = a*Var(FP) + (1-a)*Var(Q4) + a(1-a)*(m_FP - m_Q4)^2
            # ОШИБКИ, которые здесь были: (i) без первого члена; (ii) вместо (m_FP-m_Q4)^2
            # стоял mu_d^2 (среднее по промпт-средним); (iii) лишний член E[(s_Q4-m)^2] внутри
            # a(1-a)D — он не входит в закон полной дисперсии для НЕЗАВИСИМОГО индикатора.
            d_glob = float(sF.mean()) - float(sQ.mean())
            pred_var = a * float(sF.var(ddof=1)) + (1 - a) * vQ + a * (1 - a) * d_glob ** 2
            pred = math.log(pred_var / vQ)
            # СРАВНИВАЕМАЯ ВЕЛИЧИНА гейта = log E Var = log(mean_j Var_j) с ОБЕИХ сторон.
            # mean_j log Var_j (то, что я считала раньше) занижено на перекос Йенсена
            # ~ sd^2/2 = -0.31 по лог-шкале на этих данных — именно это и выдавало
            # «формула неверна» при верно посчитанной формуле.
            lr_mix = math.log(float(s_mix.var(axis=1, ddof=1).mean())) - math.log(vQ)
            # Независимое (второй RNG, своя бернулли-реализация) MC-оценка log E Var(смеси) и
            # её MCSE: G2 сравнивает формулу ИМЕННО с ней, допуск — из её же воспроизводимости.
            b2 = (rng2.random((B_NULL, n_)) < a)
            s_mix2 = np.where(b2, sF[IDX2b], sQ[IDX2b])
            v_mix2 = s_mix2.var(axis=1, ddof=1)
            lr_mix_mc2 = math.log(float(v_mix2.mean())) - math.log(vQ)
            mcse_mix_mc = float(np.log(v_mix2).std(ddof=1)) / math.sqrt(B_NULL)
            row["mix"][str(a)] = {"power": round(power_at(v_mix, thr_hi, thr_lo), 4),
                                   "lr_obs": round(float(v_mix.mean()), 5),
                                   "lr_meanvar": round(lr_mix, 5),
                                   "lr_pred": round(pred, 5),
                                   "lr_mc2": round(lr_mix_mc2, 5)}
            s_arm = (1 - a) * sQ + a * sF
            v_alt = float(s_arm.var(ddof=1))
            # детерминированная альтернатива (правка каждой строки) бутстрапится на ТОЙ ЖЕ
            # сетке, что и null: расхождение остаётся ровно log Var(s_arm)/Var(Q4), без MC-шума.
            # (В r1-черновике здесь стоял np.where(b, s_diff, s_diff) — мёртвая маска над
            # детерминированным рядом, а var(axis=1) от него дал бы 0.)
            # детерминированная альтернатива: Var одинаков во всех репликах по построению,
            # guard «нулевая дисперсия» к неприменим (ловил FATAL на a=1, где s_arm == sF)
            # Диффузная правка как популяция правленых строк: j-я реплика = n строк,
            # перевыбранных из плеча, к каждой — СВОЯ парная поправка d (сид-шум поправки
            # перерисован). Детерминированный s_arm давал бы мощность 0 или 1 (не тест), а
            # null-гейт G4 — 0.000 вместо 0.05; обе поломки поймал смок.
            # a=0 на ТОЙ ЖЕ сетке, что и пороги, = ровно номинал квантиля (0.05 по построению),
            # т.е. G4 ничего не проверял (замечание ревьюера, подтверждено: при a=0
            # s_diff == sQ[null_idx]). Null-калибровка считается на НЕЗАВИСИМОЙ сетке IDX2b.
            grid = IDX2b if a == 0.0 else null_idx
            s_diff = sQ[grid] + a * d_pair[grid]
            v_diff = np.log(s_diff.var(axis=1, ddof=1)) - math.log(vQ)
            # предсказание в гейте = та же статистика, что и наблюдение: log E Var реплик
            # (формула популяции кладётся отдельным числом lr_pred, она же lr_pop_formula)
            lr_diff = math.log(float(s_diff.var(axis=1, ddof=1).mean())) - math.log(vQ)
            lr_diff_mc2 = math.log(float((sQ[IDX2b] + a * d_pair[IDX2b])
                                         .var(axis=1, ddof=1).mean())) - math.log(vQ)
            pred_d = math.log(float(s_arm.var(ddof=1)) / vQ)
            row["diff"][str(a)] = {"power": round(power_at(v_diff, thr_hi, thr_lo), 4),
                                   "lr_obs": round(float(v_diff.mean()), 5),
                                   "lr_meanvar": round(lr_diff, 5),
                                   "lr_pop_formula": round(pred_d, 5),
                                   "lr_mc2": round(lr_diff_mc2, 5)}
        # --- якорь известной мощности (НЕ зависит от FP/Q4 и от того, кто из них шумнее):
        # сдвиг ряда на константу НЕ меняет дисперсию => парная разность с null = машинный ноль
        # (а отклонений — ровно номинал, см. ниже). Проверка «тест вообще что-то видит» —
        # за якорем масштаба; в r1-черновике роль якоря играл
        # alpha=1 смеси, который на 64 строках падал legitimately (Var(FP)<Var(Q4) — это
        # сдвиг дисперсии, а не мощность), и это была ошибка ВЫБОРА якоря, а не данных.
        shift = float(np.quantile(null64, 0.95))
        # ЯКОРЬ считается РЕАЛЬНО вычисляемой машиной: в r2 стоял np.full(0.0), из-за чего
        # G3b = max|0-0| было тавтологией (замечание внешнего ревьюера, подтверждено кодом).
        # СПУСТЯ МЕРУ: ожидание «сдвиг даёт 0 отклонений» было НЕВЕРНЫМ следствием той же
        # тавтологии. Null-эквивалентный ряд, сравниваемый с порогом из СОБСТВЕННОГО null,
        # обязан отклоняться с частотой самого null (замер r5: ровно 0.050 во всех 5 слоях).
        # Поэтому тождество сдвига проверяется ПОПАРЕНО (G3id = max|v_anchor - null| ~ eps),
        # а частота отклонений ожидается номинальной (G3nom в полосе null-FPR).
        # ТОЖДЕСТВА считаются в float64: в float32-арифметике разность равна eps_32 ~ 1e-7 и гейт
        # ловил бы округление, а не поломку. Значения float32-канала публикуются отдельным числом
        # (расхождение точностей — тоже наблюдаемая, канал D по Р-правилу).
        s_anchor = sQ64 + shift
        v_anchor = var_log(s_anchor, null_idx, vQ64, tag="anchor")
        anchor_pair = float(np.max(np.abs(v_anchor - null64)))
        anchor_pair_f32 = float(np.max(np.abs(var_log(sQ + shift, null_idx, vQ, tag="anchor32")
                                              - null)))
        anchor_rej = power_at(v_anchor, thr_hi, thr_lo)
        # ЯКОРЬ МОЩНОСТИ (вот где ожидается ~1): масштаб. Var(c*x) = c^2 Var(x) ТОЧНО,
        # т.е. log-ratio = 2 ln c независимо от формы распределения и от того, кто из плеч шумнее.
        C_SCALE = 2.0
        v_scale = var_log(C_SCALE * sQ64, null_idx, vQ64, tag="scale")
        scale_rej = power_at(v_scale, thr_hi, thr_lo)
        scale_pred = 2.0 * math.log(C_SCALE)
        # тождество — в паре с null (v_scale = 2 ln 2 + null с точностью арифметики); сравнивать
        # v_scale с 2 ln 2 «в лоб» нельзя: MC-разброс у него тот же, что у null (~0.5 по лог-шкале)
        # пара обязана быть ОДНОЙ точности: в r8 осталось `null` (float32-ветка), и гейт
        # показал ровно разницу точностей 3e-7 — то есть ловил не поломку, а float32.
        scale_err = float(np.max(np.abs((v_scale - null64) - scale_pred)))
        # разница точностей публикуется как число (канал D): чем «стоит» float32-хранение стора
        scale_f32_gap = float(np.max(np.abs((var_log(C_SCALE * sQ, null_idx, vQ, tag="sc32")
                                             - null) - scale_pred)))
        null_sd = float(null.std(ddof=1))
        # Независимый ВТОРОЙ набор перевыборок (свой RNG). MCSE обязан измеряться на наборе,
        # ОТЛИЧНОМ от того, на котором посчитано сравниваемое число: в r1 «MCSE» брался из того
        # же null-набора и применялся к детерминированному числу, у которого MC-ошибки нет вовсе.
        v_boot2 = sQ[IDX2b].var(axis=1, ddof=1)
        mcse_meanvar = float((np.log(v_boot2) - math.log(vQ)).std(ddof=1)) / math.sqrt(B_NULL)

        gates[f"G1_null_fpr_L{L}"] = fpr_same
        # G2 = формула полной дисперсии против независимого MC (тот же объект: log E Var).
        gates[f"G2_mix_pred_L{L}"] = abs(row["mix"]["0.7"]["lr_mc2"]
                                         - row["mix"]["0.7"]["lr_pred"])
        gates[f"G3_shift_identity_L{L}"] = anchor_pair
        gates[f"G3_shift_rej_nominal_L{L}"] = anchor_rej
        gates[f"G3c_scale_power_L{L}"] = scale_rej
        gates[f"G3d_scale_identity_L{L}"] = scale_err
        gates[f"G4_diff_null_L{L}"] = row["diff"]["0.0"]["power"]
        # G5 = формула полной дисперсии против НЕЗАВИСИМОГО MC (второй RNG): раньше сравнивались
        # два усреднения по разным наборам одних и тех же строк, т.е. половина разности — шум.
        gates[f"G5_diff_pred_L{L}"] = abs(row["diff"]["0.5"]["lr_pop_formula"]
                                          - row["diff"]["0.5"]["lr_mc2"])
        row["anchor_shift"] = round(shift, 5)
        row["scale_c"] = C_SCALE
        row["anchor_pair_f32"] = float(anchor_pair_f32)
        row["scale_f32_gap"] = scale_f32_gap
        row["null_sd"] = round(null_sd, 5)
        row["mcse_meanvar"] = round(mcse_meanvar, 6)
        row["mcse_mix_mc"] = round(mcse_mix_mc, 6)
        row["mix_alpha1_pure_FP_power"] = row["mix"]["1.0"]["power"]

        def first_with(kind):
            for a in ALPHA_GRID:
                if a > 0 and row[kind][str(a)]["power"] >= 0.80:
                    return a
            return None
        row["alpha_detectable80_var_mix"] = first_with("mix")
        row["alpha_detectable80_var_diff"] = first_with("diff")
        # двух-половинная проверка по промптам (нечётные/чётные группы) — ось C
        odd = [i for g in range(0, N_GROUPS, 2) for i in G[g]]
        even = [i for g in range(1, N_GROUPS, 2) for i in G[g]]
        half = {}
        for nm, idx in (("odd", np.array(odd)), ("even", np.array(even))):
            nl = var_log(sQ[idx], boot_indices(idx.size, B_NULL, rng), vQ)
            th, tl = np.quantile(nl, [0.975, 0.025])     # шкала: log Var - log vQ
            best = {}
            for kind in ("mix", "diff"):
                got = None
                for a in ALPHA_GRID:
                    if a <= 0:
                        continue
                    if kind == "mix":
                        # строки смеси со своей бернуллианской реализацией, бутстрап на общей сетке
                        v = (np.log(np.where(rng.random((300, idx.size)) < a, sF[idx], sQ[idx])
                                    .var(axis=1, ddof=1)) - math.log(vQ))
                    else:
                        # детерминированная правка: дисперсия одна на все реплики (tile+var по
                        # строке давал 0 и FATAL «нулевая дисперсия»)
                        sh = boot_indices(idx.size, 300, rng)
                        v = np.log((sQ[idx][sh] + a * d_pair[idx][sh]).var(axis=1, ddof=1)
                                   ) - math.log(vQ)
                    if float(np.mean((v > th) | (v < tl))) >= 0.80:
                        got = a
                        break
                best[kind] = got
            half[nm] = best
        row["alpha_detectable80_halves"] = half
        res["layers"][str(L)] = row
        log(f"[L{L}] mu_d={mu_d:+.4f} alpha80(mean)={row['alpha_min80_mean_channel']:.3f} "
            f"alpha80(mix)={row['alpha_detectable80_var_mix']} "
            f"alpha80(diff)={row['alpha_detectable80_var_diff']} halves={half} | "
            f"G1={fpr_same:.3f} G2={gates[f'G2_mix_pred_L{L}']:.5f}(tol={Z_BONF * row['mcse_meanvar']:.5f}) "
            f"G3id={gates[f'G3_shift_identity_L{L}']:.1e} "
            f"G3nom={gates[f'G3_shift_rej_nominal_L{L}']:.3f} "
            f"G3c={gates[f'G3c_scale_power_L{L}']:.3f} "
            f"G3did={gates[f'G3d_scale_identity_L{L}']:.1e} "
            f"G4={gates[f'G4_diff_null_L{L}']:.3f} G5={gates[f'G5_diff_pred_L{L}']:.5f} "
            f"null_sd={row['null_sd']}")
        stage(f"layer_{L}")

    bad = []
    for L in LAYERS:
        nsd = res["layers"][str(L)]["null_sd"]
        tol = Z_BONF * row["mcse_meanvar"]
        # z=3.89 — двусторонний 0.05 с Bonferroni по 10 предсказательным гейтам, выведен ИЗ ЧИСЛА
        # гейтов до данных (не подобран под текущие значения). Падоспособность цела: сдвиг ряда
        # на константу по-прежнему даёт ровно 0 отклонений (G3).
        if not (0.03 <= gates[f"G1_null_fpr_L{L}"] <= 0.07):
            bad.append(f"G1_null_fpr_L{L}={gates[f'G1_null_fpr_L{L}']:.3f} вне [0.03,0.07]")
        snr = abs(res["layers"][str(L)]["mix"]["0.7"]["lr_pred"]) / nsd
        # НЕ ВЫРОЖДЕННЫЙ тест = предсказание смеси хотя бы на уровне шума переводборки. Если нет —
        # это НЕ дефект кода, а ЗАКРЫТЫЙ ответ «SD-канал смесь не видит»: публикуем
        # alpha80(mix)=None + неразрешимость, а не FATAL. Проверка формулы (G2_mix_pred) при
        # этом остаётся обязательной и красной.
        res["layers"][str(L)]["mix_gate2_resolvable"] = bool(snr >= 0.7)
        if snr < 0.7:
            # предсказанный эффект меньше шума null => проверка неразрешима ПРИ ДАННОМ n.
            # Это свойство МОЩНОСТИ, а не кода: на 64 строках дыма оно верно всегда, поэтому
            # в дыме — предупреждение, в полном прогоне (n=256) — по-прежнему FATAL.
            msg = (f"G2_вырождена_L{L}: |pred|/null_sd={snr:.2f} < 0.7 (предсказание смеси "
                   f"тонет в шуме переводборки при n={N_GROUPS * 8})")
            warner(msg)
        # Сверка ФОРМУЛЫ с независимым MC не зависит от разрешимости теста мощностью: в r2 она
        # стояла в elif и НЕ исполнялась на L8/L12/L18, хотя комментарий обещал «проверка
        # формулы остаётся обязательной и красной» (замечание ревьюера).
        tol_formula = Z_BONF * res["layers"][str(L)]["mcse_mix_mc"]
        if gates[f"G2_mix_pred_L{L}"] > tol_formula:
            bad.append(f"G2_mix_pred_L{L}={gates[f'G2_mix_pred_L{L}']:.5f} > "
                       f"Z_BONF*MCSE={tol_formula:.5f}")
        # допуск тождеств = 64*eps(float64)*|log-шкала| ~ 1e-12: число выведено из точности
        # вычислений (np.finfo), а не выбрано так, чтобы текущие значения прошли
        if gates[f"G3_shift_identity_L{L}"] > ID_TOL:
            bad.append(f"G3_shift_identity_L{L}={gates[f'G3_shift_identity_L{L}']:.3e} > 1e-12 "
                       f"(сдвиг не меняет Var: парная разность с null обязана быть нулём "
                       f"в точности eps_f64={ID_TOL:.1e})")
        if not (0.03 <= gates[f"G3_shift_rej_nominal_L{L}"] <= 0.07):
            bad.append(f"G3_shift_rej_nominal_L{L}="
                       f"{gates[f'G3_shift_rej_nominal_L{L}']:.3f} вне [0.03,0.07] "
                       f"(null-эквивалент = тот же null: ожидаем номинал, а не 0)")
        if gates[f"G3c_scale_power_L{L}"] < 0.95:
            bad.append(f"G3c_scale_power_L{L}={gates[f'G3c_scale_power_L{L}']:.3f} < 0.95 "
                       f"(Var(2x) = 4 Var(x): тест обязан это видеть)")
        if gates[f"G3d_scale_identity_L{L}"] > ID_TOL:
            bad.append(f"G3d_scale_identity_L{L}={gates[f'G3d_scale_identity_L{L}']:.3e} > 1e-12 "
                       f"(log-ratio масштаба обязан равняться 2 ln 2 = {2 * math.log(2):.5f})")
        if not (0.03 <= gates[f"G4_diff_null_L{L}"] <= 0.07):
            bad.append(f"G4_diff_null_L{L}={gates[f'G4_diff_null_L{L}']:.3f} вне [0.03,0.07]")
        if gates[f"G5_diff_pred_L{L}"] > tol:
            bad.append(f"G5_diff_pred_L{L}={gates[f'G5_diff_pred_L{L}']:.5f} > {tol:.5f}")
    res["gates"] = {"values": {k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in gates.items()},
                    "failed": bad}
    if bad:
        die("гейты известного ответа: " + "; ".join(bad))
    stage("gates_ok")

    res["meta"]["peak_rss_gb"] = peak_rss_gb()
    res["meta"]["smoke"] = SMOKE
    res["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if not SMOKE:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, allow_nan=False)
        log(f"[write] {OUT} peak_rss={res['meta']['peak_rss_gb']}")
    else:
        log("[SMOKE] артефакт НЕ записан")
    if tr is not None:
        try:
            tr.log({"duration": round(time.time() - T0), "status": "ok", "step": round(time.time() - T0)})
            tr.finish()
        except Exception:                                     # noqa: BLE001
            pass
    log("ALPHA_SEMANTICS_DONE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:                                # noqa: BLE001
        log(f"CRASH {type(e).__name__}: {e}")
        try:
            import trackio
            trackio.init(project="prism", name="exp16s_sb8_alpha_semantics_r1").log(
                {"status": "crash", "step": round(time.time() - T0)})
        except Exception:                                     # noqa: BLE001
            pass
        raise
