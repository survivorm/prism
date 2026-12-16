#!/usr/bin/env python3
"""E16s: проверка предсказаний внешних моделей (ASK_OUTSIDE_STUCKPOINTS_ANS.md) на уже
сохранённом диске. НОВЫХ прогонов нет. Каждая публикуемая величина печатается с парой
(unit=..., object=...) — по требованию затыки 4.

Каналы (все — disk-only, /data/tlj_bundles/tlj_disc_<ARM>.npz):
  M1 cluster-bootstrap se дозы по 32 промптам vs Welch row-unit se (модель B 1a)
  M2 профиль дозы по шагам: плоский или нет (решает, дают ли шаги мощность, B 1b)
  M3 desync: растёт ли внутрипромптный разброс FP со step (утверждение модели A «шаг 1.6»)
  M4 отбеленная скорость w: ICC и alpha_min80 (тест B 2b) — ответ «переписывать ли машину»
  M5 стабильное направление сдвига: LOPO-проекция v_i (модель A 2, |t|>10 => отбеливание
     работает; <=7.5 => изотропно)

Память: PEAK_GB по формуле = max_arm(2*h_float32_одного_среза) ; срез (256,33,1024) fp32=34 МБ,
двойники для норм = 68 МБ; PEAK_EST < 0.5 GB. Гейт avail > 6 GB ДО загрузки.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _script_sha():
    try:
        p = Path(__file__).resolve()
        import hashlib
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except Exception:                                        # noqa: BLE001
        return "unrecoverable"


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=str(Path(__file__).resolve().parents[2])).stdout.strip()
    except Exception:                                        # noqa: BLE001
        return "unknown"


def _rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1e6
    except Exception:                                        # noqa: BLE001
        pass
    return float("nan")

BUNDLES = Path("/data/tlj_bundles")
ARMS = ("FP", "FP2", "Q4", "Q8")
# Имена слоёв — ИЗ ГЕНЕРАТОРА (e16s_trajlens_gen.py:73 LAYERS = (4, 8, 12, 18, 23)),
# порядок слоёв в b["h"] = порядок LAYERS (gen:597,600). Не пересказывать по памяти.
LAYERS = (4, 8, 12, 18, 23)
K_SEEDS = 8
N_PROMPT = 32
Z_A = 1.959964
Z_B = 0.841621                    # мощность 0.80
ALPHA_MIN_COEF = Z_A + Z_B        # 2.802
# PEAK по формуле: 4 плеча h float32 = 4*256*32*5*1024*4 = 671 МБ (держим целиком, чтобы
# группировка шла по шагу 0 всех плеч) + рабочий срез одного слоя (dh 4x + hh + временные)
# 4*(256*31*1024*4)=130 МБ + ~4 реплики (нормы/whitened) ~ 0.2 ГБ => итог ~1.0 ГБ.
PEAK_EST_GB = 1.1
MIN_AVAIL_GB = 6.0


def die(msg):
    print(f"FATAL {msg}")
    sys.exit(1)


def gate_mem():
    lines = Path("/proc/meminfo").read_text().splitlines()
    hit = [l for l in lines if l.startswith("MemAvailable:")]
    if not hit:
        die("MemAvailable не прочитан")
    av = int(hit[0].split()[1]) / 1e6
    print(f"[mem] avail={av:.1f} GB peak_est={PEAK_EST_GB} GB")
    if av < MIN_AVAIL_GB:
        die(f"avail {av:.1f} < {MIN_AVAIL_GB} GB — запуск запрещён (п.13)")
    return av


def groups_from_h0(h0, thr=0.999):
    """Группирует строки по prefill-крышке h[:,0,:]; возвращает список индексов, проверенный
    на 32 компонента ровно по K_SEEDS. Компоненты связности по косинусной близости."""
    import scipy.sparse as sp
    import scipy.sparse.csgraph as cs
    X = h0.astype(np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = X @ X.T
    np.fill_diagonal(C, -9.0)
    M = (C > thr).astype(np.int8) + np.eye(len(X), dtype=np.int8)
    nc, lab = cs.connected_components(sp.csr_matrix(M), directed=False)
    groups = [list(np.where(lab == k)[0]) for k in range(nc)]
    if nc != N_PROMPT or any(len(g) != K_SEEDS for g in groups):
        die(f"группировка не 32x8: nc={nc} sizes={sorted({len(g) for g in groups})}")
    # порядок строк prompt-major по 8 — сверяем и публикуем факт
    prompt_major = all(sorted(g) == list(range(i * K_SEEDS, (i + 1) * K_SEEDS))
                       for i, g in enumerate(groups))
    return groups, prompt_major, float(C[C > thr].min())


def cluster_stat(x, groups):
    """x: (n_rows,) row-unit величина. Возвращает dict с парными/непарными и cluster-оценками."""
    n = len(x)
    G = np.array([x[g].mean() for g in groups])
    k = K_SEEDS
    msb = k * G.var(ddof=1)
    msw = sum(((x[g] - x[g].mean()) ** 2).sum() for g in groups) / (n - len(groups))
    tau2 = max(0.0, (msb - msw) / k)
    icc = tau2 / (tau2 + msw)
    return {
        "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
        "icc_prompt": float(icc), "deff": float(1 + (k - 1) * icc),
        "prompt_means": G, "msw": float(msw),
    }


def welch(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / na + vb / nb)
    return float(b.mean() - a.mean()), se


def paired(a, b):
    d = b - a
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def cluster_boot(a, b, groups, B=4000, seed=7):
    """Кластерный бутстрап по 32 промптам (модель B 1a): тянем промпты с возвращением, берём
    все сиды. Возвращает se дозы и CI.
    r4: self-test на скалярность реплики + коридор относительно se промпт-средних (в r-версии
    universality та же задача дала SD одиночных разностей вместо se среднего — молча)."""
    rng = np.random.default_rng(seed)
    A = np.array([a[g] for g in groups])          # (32,8)
    Bv = np.array([b[g] for g in groups])
    m = len(groups)
    out = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, m, m)
        rep = Bv[idx].mean() - A[idx].mean()
        assert np.ndim(rep) == 0, f"реплика не скаляр: ndim={np.ndim(rep)}"
        out[i] = rep
    se_ref = float((Bv - A).mean(1).std(ddof=1) / math.sqrt(m))
    if not (0.2 * se_ref <= out.std(ddof=1) <= se_ref * math.sqrt(1 + (K_SEEDS - 1) / m) * 1.5):
        die(f"cluster_boot вне коридора: se={out.std(ddof=1):.5f} ref={se_ref:.5f}")
    return float(out.std(ddof=1)), (float(np.percentile(out, 2.5)),
                                    float(np.percentile(out, 97.5)))


def alpha_min(dose, se):
    return float(ALPHA_MIN_COEF * se / abs(dose)) if dose != 0 else float("inf")


def main():
    gate_mem()
    t0 = time.time()
    tr = None
    try:
        import trackio
        tr = trackio.init(
            project="prism", name="exp16s_sb8_outside_check_r4",
            config={"device": "cpu", "model": "bundles /data/tlj_bundles",
                    "log": "/tmp/sb8_outside_check_r4.log",
                    "revision": "r4", "seed": 7, "layers": str(LAYERS),
                    "script_sha": _script_sha(), "started_at": _now()},
        )
        tr.log({"step": 0.0, "stage": "init", "stage_s": 0.0})
    except Exception as e:                                   # noqa: BLE001
        print(f"[trackio] недоступен: {type(e).__name__}: {e}")

    def _stage(name):
        if tr is None:
            return
        try:
            tr.log({"step": time.time() - t0, "stage": name, "stage_s": time.time() - t0})
        except Exception:                                    # noqa: BLE001
            pass

    res = {"meta": {"script": "experiments/e16/e16s_outside_answers_check.py",
                   "script_path": str(Path(__file__).resolve()),
                   "peak_est_gb": PEAK_EST_GB, "coef": ALPHA_MIN_COEF, "layers": list(LAYERS),
                   "machine": {
                       "revision": "r4",
                       "estimands": "dose = mean(Q4) - mean(FP) по row-скалярам; "
                                    "spd(row) = mean_t ||h_t - h_{t-1}||",
                       "formulas": {
                           "se_welch_rows": "sqrt(var_Q4/n + var_FP/n), n=256 строк (Антиконсервативен при ICC>0)",
                           "se_paired": "std(ddof=1)(row-разности)/sqrt(256), промпт+сид фиксированы",
                           "se_boot_cluster": "SD по 4000 перевыборок промптов (B=4000, seed=7), "
                                              "реплика = mean(Bv[idx])-mean(A[idx])",
                           "se_promptmean": "std(ddof=1)(32 промпт-средних разностей)/sqrt(32), df=31",
                           "icc_anova": "tau2=max(0,(MSB-MSW/K))/K; ICC=tau2/(tau2+MSW); deff=1+(K-1)ICC",
                           "alpha_min80": "2.8016*se/|dose| (z_{0.975}+z_{0.80})",
                           "whitened_speed": "w=mean_t ||dh/sqrt(D)||, D=покомпонентная дисперсия FP-остатков "
                                             "(среднее FP вычтено), оценка по 256x31 векторам",
                           "lopo_projection": "s_i = <v_i, mu_(-i)/var_(-i)>, v_i=средняя дельта по строкам/шагам",
                           "step_profile": "per-step дозовыe t по 32 промпт-средним; flat_ratio=noise_var/obs_var",
                           "desync": "SD по 8 сидам внутри промпта величины ||h_t||, среднее по 32 промптам",
                       },
                   },
                   "units_declared": {
                       "dose/se/alpha_min": "unit=row (n=256), cluster=prompt (32x8)",
                       "step_profile": "unit=prompt (32) на каждый step; объект=приращение шага",
                       "desync": "unit=prompt (32), объект=SD по сидам внутри промпта по шагам",
                       "lopo_projection": "unit=prompt (32), объект=скалярная проекция v_i",
                   },
                   "script_sha": _script_sha(), "git_commit": _git_commit()},
           "layers": {}}
    assert res["meta"]["script"], "G7: артефакт обязан нести путь к скрипту"
    D = {a: np.load(BUNDLES / f"tlj_disc_{a}.npz") for a in ARMS}
    groups, prompt_major, mincos = groups_from_h0(D["FP"]["h"][:, 0, 0, :])
    for a in ARMS:                                            # провенанс формы
        assert D[a]["h"].shape == (256, 32, 5, 1024), (a, D[a]["h"].shape)
    res["row_order_prompt_major"] = bool(prompt_major)
    res["group_min_cos_within"] = mincos
    print(f"[groups] prompt_major={prompt_major} min_cos_within={mincos:.4f} "
          f"n_groups={len(groups)} k={K_SEEDS}")
    _stage("groups_done")

    # ---- ГЕЙТЫ ИЗВЕСТНОГО ОТВЕТА (ожидаемые значения зафиксированы аналитически ДО запуска,
    #      r2: первый прогон упал на гейте, потому что я вписала «SD(t)~1» для заведомо
    #      кластерных данных и разделила row-среднее (n=256) на se промпт-среднего (n=32) —
    #      ровно та подмена единиц, ради которой этот гейт и пишется).
    #      Аналитика (K сидов на промпт, N промптов, tau2 межпромтная, sig2 внутр): deff=1+(K-1)*ICC,
    #      ICC=tau2/(tau2+sig2); SD(t_row-naive)=sqrt(deff), SD(t_cluster)=1, SD(t_iid)=1.
    rng = np.random.default_rng(0)
    tau2_t, sig2_t, K_t, NP_t = 0.3, 0.7, 8, 32
    NR_t = NP_t * K_t                       # 256 строк; НЕ путать с NP_t=32 промптов
    icc_t = tau2_t / (tau2_t + sig2_t)
    deff_t = 1 + (K_t - 1) * icc_t
    se_theory = math.sqrt((tau2_t + sig2_t / K_t) / NP_t)
    exp_sd_trow = math.sqrt(deff_t)         # = 1.7607

    def sim_icc(seed, reps=400):
        r = np.random.default_rng(seed)
        out = np.empty((reps, NR_t))
        for i in range(reps):
            u = r.normal(0, math.sqrt(tau2_t), NP_t)
            out[i] = (u[:, None] + r.normal(0, math.sqrt(sig2_t), (NP_t, K_t))).ravel()
        return out

    Ys = sim_icc(0)
    Ys2 = sim_icc(11)                       # независимый MC-эталон другим seed
    se_emp = Ys.mean(1).std(ddof=1)
    se_emp2 = Ys2.mean(1).std(ddof=1)
    se_row_formula = float(np.mean([math.sqrt(v.var(ddof=1) / NR_t) for v in Ys]))
    checks = {
        "se_cluster_emp_vs_analytic": (se_emp / se_theory, 0.85, 1.15),
        "se_cluster_two_seeds": (se_emp2 / se_emp, 0.85, 1.15),
        # аналитическое ожидание: se_cluster / se_row = sqrt(deff) (row-unit занижен в 1.76x)
        "row_unit_understates_by_sqrt_deff": (se_emp / se_row_formula,
                                              0.9 * math.sqrt(deff_t), 1.1 * math.sqrt(deff_t)),
    }
    t_row = Ys.mean(1) / (Ys.std(1, ddof=1) / math.sqrt(NR_t))
    # cluster-t: по 32 промпт-средним (единица = промпт, df=31)
    Gm = Ys.reshape(-1, NP_t, K_t).mean(2)                  # (reps, 32)
    t_clu = Gm.mean(1) / (Gm.std(1, ddof=1) / math.sqrt(NP_t))
    checks["sd_t_row_naive_vs_sqrt_deff"] = (float(t_row.std(ddof=1)),
                                             0.9 * exp_sd_trow, 1.1 * exp_sd_trow)
    checks["sd_t_cluster_vs_one"] = (float(t_clu.std(ddof=1)), 0.9, 1.1)
    # iid-референс (ICC=0): SD(t)=1.000 (MC-эталон 1.0009, другой генератор)
    Yi = np.random.default_rng(3).normal(0, 1.0, (400, NR_t))
    t_iid = Yi.mean(1) / (Yi.std(1, ddof=1) / math.sqrt(NR_t))
    checks["sd_t_iid_vs_one"] = (float(t_iid.std(ddof=1)), 0.9, 1.1)
    res["gates_known_answer"] = {
        "params": {"tau2": tau2_t, "sigma2": sig2_t, "K": K_t, "N_prompt": NP_t, "N_rows": NR_t,
                   "icc_expected": icc_t, "deff_expected": deff_t,
                   "se_analytic": se_theory, "sd_t_row_expected": exp_sd_trow},
        "se_cluster_empirical": se_emp, "se_cluster_empirical_seed2": se_emp2,
        "se_rowunit_formula": se_row_formula,
        "sd_t_row": float(t_row.std(ddof=1)), "sd_t_cluster": float(t_clu.std(ddof=1)),
        "sd_t_iid": float(t_iid.std(ddof=1)), "max_abs_t_row": float(np.abs(t_row).max()),
        "values": {k: float(v[0]) for k, v in checks.items()},
        "failed": [k for k, (v, lo, hi) in checks.items() if not (lo <= v <= hi)],
    }
    for k, (v, lo, hi) in checks.items():
        print(f"[GATE {k}] {v:.4f} вне[{lo:.3f},{hi:.3f}] {'FAIL' if not (lo<=v<=hi) else 'ok'}")
    if res["gates_known_answer"]["failed"]:
        die(f"гейты известного ответа не пройдены: {res['gates_known_answer']['failed']}")
    print(f"[GATE] row-unit se занижен в {se_emp/se_row_formula:.2f}x = sqrt(deff)="
          f"{math.sqrt(deff_t):.2f} — антиконсервативность row-unit t подтверждена аналитикой")
    _stage("gates_done")

    for LI, L in enumerate(LAYERS):
        # h: (256, 33, 1024) fp32 — один слой за раз
        dh = {a: np.diff(D[a]["h"][:, :, LI, :].astype(np.float32), axis=1) for a in ARMS}
        spd = {a: np.asarray(np.linalg.norm(dh[a], axis=2).mean(axis=1), dtype=np.float32)
                   .ravel().astype(float) for a in ARMS}
        st = {a: cluster_stat(spd[a], groups) for a in ("FP", "FP2", "Q4")}
        dose, se_w = welch(spd["FP"], spd["Q4"])
        d_p, se_p = paired(spd["FP"], spd["Q4"])
        se_b, ci_b = cluster_boot(spd["FP"], spd["Q4"], groups)
        # cluster se из ANOVA-компонент (по промпт-средним)
        Gd = st["Q4"]["prompt_means"] - st["FP"]["prompt_means"]
        se_clu = float(Gd.std(ddof=1) / math.sqrt(N_PROMPT))
        row = {
            "layer": L,
            "dose_rows": dose, "se_welch_rows": se_w, "alpha_min80_welch": alpha_min(dose, se_w),
            "dose_paired": d_p, "se_paired": se_p, "alpha_min80_paired": alpha_min(d_p, se_p),
            "se_boot_cluster": se_b, "ci_boot": ci_b, "alpha_min80_boot": alpha_min(dose, se_b),
            "se_promptmean": se_clu, "alpha_min80_promptmean": alpha_min(dose, se_clu),
            "icc_fp": st["FP"]["icc_prompt"], "icc_q4": st["Q4"]["icc_prompt"],
            "deff_fp": st["FP"]["deff"],
            "gain_paired": se_w / se_p, "gain_boot": se_w / se_b,
            "fp2_descriptive": paired(spd["FP"], spd["FP2"])[0],
        }
        # M2: профиль дозы по шагам (unit=step, объект = доза на шаг, по 32 промпт-средним)
        step_dose = np.array([[ (dh["Q4"][g, t].mean() - dh["FP"][g, t].mean()) for g in groups]
                              for t in range(dh["FP"].shape[1])])       # (32 шага, 32 промта)
        sp_t = step_dose.mean(1)
        sp_se = step_dose.std(1, ddof=1) / math.sqrt(N_PROMPT)
        tt = sp_t / sp_se
        # плоскость: доля разброса sp_t, объяснённая шагом vs ожидаемая от шума
        obs_var = float(sp_t.var(ddof=1))
        noise_var = float((sp_se ** 2).mean())
        row["step_profile"] = {
            "t_min": float(tt.min()), "t_max": float(tt.max()),
            "obs_var_of_t": obs_var, "noise_var_of_t": noise_var,
            "flat_ratio": float(noise_var / obs_var) if obs_var > 0 else float("nan"),
            "first_t_where_significant": (int(np.argmax(np.abs(tt) > Z_A))
                                          if (np.abs(tt) > Z_A).any() else None),
            "n_steps": int(step_dose.shape[0]),
        }
        # M3: desync — внутрипромптный разброс ||h_t|| FP по шагам (шагов 32: 0..31)
        hh = D["FP"]["h"][:, :, LI, :].astype(np.float32)
        n_steps = hh.shape[1]
        within = np.array([np.linalg.norm(hh[g, t, :], axis=1).std(ddof=1) for g in groups
                           for t in range(n_steps)], dtype=float)
        within = within.reshape(len(groups), n_steps)
        wm = within.mean(0)
        row["desync"] = {
            "n_steps": int(n_steps),
            "within_prompt_sd_step0": float(wm[0]), "step1": float(wm[1]),
            "step4": float(wm[4]), "step8": float(wm[8]), "step16": float(wm[16]),
            "step31": float(wm[-1]), "ratio_last_first": float(wm[-1] / max(wm[1], 1e-12)),
            "first_step_where_sd_above_2x_step1": (int(np.argmax(wm > 2 * wm[1]))
                                                   if (wm > 2 * wm[1]).any() else None),
        }
        # M4: отбеленная скорость w (диагональная D по FP-остаткам внутри промпта)
        r = dh["FP"] - dh["FP"].mean(axis=0, keepdims=True)     # вычесть покомпонентное среднее FP
        Dvec = r.reshape(-1, r.shape[2]).var(axis=0, ddof=1) + 1e-8
        W = {a: np.asarray(np.linalg.norm(dh[a] / np.sqrt(Dvec), axis=2).mean(axis=1),
                           dtype=np.float32).ravel().astype(float) for a in ("FP", "Q4")}
        sw = {a: cluster_stat(W[a], groups) for a in ("FP", "Q4")}
        dw, sew = welch(W["FP"], W["Q4"])
        Gw = sw["Q4"]["prompt_means"] - sw["FP"]["prompt_means"]
        sewc = float(Gw.std(ddof=1) / math.sqrt(N_PROMPT))
        row["whitened_speed"] = {
            "dose": dw, "se_welch": sew, "se_cluster": sewc,
            "alpha_min80_welch": alpha_min(dw, sew), "alpha_min80_cluster": alpha_min(dw, sewc),
            "icc_fp": sw["FP"]["icc_prompt"], "deff_fp": sw["FP"]["deff"],
            "gain_vs_scalar_cluster": (alpha_min(dose, se_clu) /
                                       alpha_min(dw, sewc)) if dw != 0 else float("nan"),
        }
        # M5: LOPO-проекция вектора дозы по промптам (направление сдвига стабильно?)
        v = np.array([(dh["Q4"][g] - dh["FP"][g]).mean(axis=(0, 1)) for g in groups])  # (32,1024)
        s = np.empty(len(v))
        sg_summary = []
        for i in range(len(v)):
            rest = np.delete(v, i, 0)
            mu = rest.mean(0)
            sg = rest.var(0, ddof=1) + 1e-8
            sg_summary.append(sg)
            s[i] = float(v[i] @ (mu / sg))
        SGall = np.array(sg_summary)
        t_s = s.mean() / (s.std(ddof=1) / math.sqrt(len(s)))
        row["lopo_projection"] = {
            "t_s": float(t_s), "alpha_min80": alpha_min(float(s.mean()),
                                                        float(s.std(ddof=1) / math.sqrt(len(s)))),
            "frac_positive": float((s > 0).mean()),
            # диагнostика надёжности: sg оценена по 31 вектору на размерность (df=30) —
            # веса 1/sg шумные; это публикуем, чтобы не выдать shoddy-оценку за открытие
            "sg_median": float(np.median(SGall)), "sg_p95_over_median": float(
                np.percentile(SGall, 95) / max(np.median(SGall), 1e-12)),
            "n_units": len(v),
            "verdict_rule": "t>10 => устойчивое направление; <=7.5 => изотропно",
        }
        res["layers"][str(L)] = row
        print(f"[L{L}] dose={dose:+.4f} se_w={se_w:.4f} se_boot={se_b:.4f} se_prompt={se_clu:.4f} "
              f"a80: w={row['alpha_min80_welch']:.2f} boot={row['alpha_min80_boot']:.2f} "
              f"prompt={row['alpha_min80_promptmean']:.2f} | ICC={st['FP']['icc_prompt']:.3f}")
        print(f"        [M2 step] t∈[{row['step_profile']['t_min']:.1f},"
              f"{row['step_profile']['t_max']:.1f}] flat_ratio={row['step_profile']['flat_ratio']:.2f}"
              f" first_sig_t={row['step_profile']['first_t_where_significant']}")
        print(f"        [M3 desync FP] sd_step1={row['desync']['step1']:.4f} "
              f"step8={row['desync']['step8']:.4f} step31={row['desync']['step31']:.4f} "
              f"x{row['desync']['ratio_last_first']:.1f} first>2x={row['desync']['first_step_where_sd_above_2x_step1']}")
        print(f"        [M4 whitened] dose={dw:+.4f} a80_cluster={row['whitened_speed']['alpha_min80_cluster']:.2f} "
              f"ICC={sw['FP']['icc_prompt']:.3f} gain_vs_scalar={row['whitened_speed']['gain_vs_scalar_cluster']:.2f}x")
        print(f"        [M5 lopo] t_s={row['lopo_projection']['t_s']:.2f} "
              f"frac_pos={row['lopo_projection']['frac_positive']:.2f}")
        del dh, hh, r, W, v
        _stage(f"layer{L}_done")

    res["meta"]["peak_rss_gb"] = _rss_gb()
    print(f"[mem] peak_rss={res['meta']['peak_rss_gb']:.2f} GB (оценка {PEAK_EST_GB})")

    out = Path("results/E16s/sb8_outside_answers_check.json")
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, ensure_ascii=False, allow_nan=False, indent=1)
    tmp.replace(out)
    print(f"[write] {out}")
    if tr is not None:
        try:
            tr.log({"step": time.time() - t0, "stage": "done", "stage_s": time.time() - t0,
                    "finished_at": _now(), "status": "ok", "duration_s": time.time() - t0})
            tr.finish()
        except Exception:                                    # noqa: BLE001
            pass
    print("OUTSIDE_CHECK_DONE")


if __name__ == "__main__":
    main()
