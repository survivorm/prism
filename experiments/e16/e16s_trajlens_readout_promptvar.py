#!/usr/bin/env python3
"""E16s lens: prompt-cluster проверка row-level readout (долг ROWLEVEL_REVIEW_R1 Q1(b)).

ВОПРОС: 256 строк = 32 промпта × 8 сидов; 8 строк одного промпта разделяют его
эффект μ_p, т.е. НЕ независимы. «Q4 виден в readout (3.2–4.4σ row-level)» выдержано
только при межпромптной независимости — ревьюер (ROWLEVEL_REVIEW_R1, Q1(b)) просит
замер. Дешёвый disk-only замер: one-way random-effects ANOVA в закрытой форме
(сбалансированный дизайн P=32 промпта, A=8 сидов на промпт):

    d_row[r] = среднее по t разности (Qx[k][r,t] − FP[k][r,t])      (N=256)
    MS_w = Σ_p Σ_i (d_pi − d̄_p)² / (P(A−1))                         внутрипромптная дисперсия
    MS_b = A Σ_p (d̄_p − d̄)² / (P−1)                                 межпромптная (с множителем A)
    σ²_prompt = max(0, (MS_b − MS_w)/A),   σ²_within = MS_w
    ICC = σ²_prompt / (σ²_prompt + σ²_within)   (и raw-версия без клиппинга)
    se_cluster² = σ²_within/N + σ²_prompt/P  (и классический MS_b/(A·P) — то же
                 при неклиппированном σ²_prompt)
    t_cluster = m / se_cluster, df ≈ P−1 = 31

Строка бандла = (prompt*8 + si): gen.py строит rows = [(pi, si) for pi in range(n_p)
for si in range(k_seeds)] — проверено по коду генератора, не по памяти.

Данные: ТОТ ЖЕ disc-бандл gen1 (tlj_disc_{FP,Q8,Q4}.npz, скаляры (256,32) float32)
— диск, модель не грузится.

Гейты известного ответа (п.11d, до данных, фиксированный сид 0):
  G1_no_prompt_effect: iid-шум (σ²_p = 0) ⇒ E[ICC_raw] = 0 и E[t_cluster/t_row] = 1.
     Ревизия r2: в первой ревизии гейт был на ОДНОМ MC-выбросе с терпимостью 0.05
     на ratio — и сам упал: при df(MS_b) = 31 MC-шум одного выброса ~25–45 %,
     терпимость недостижима. Правильный «известный ответ» — среднее по
     MC-выбросам: 1000 iid-реплик, |mean(ICC_raw)| < 0.03 и
     |mean(ratio) − 1| < 0.05 (терпимость ratio ≈ 12 MC-стандартных ошибок
     среднего; ICC ≈ 28 SE — пересчёт с тем же seed=0; прежняя формулировка
     «≈ 3.7–8 SE» была ошибочной в √10 — PROMPTVAR_REVIEW_R1).
  G2_injected_prompt: вброс σ²_p = 1/3 при σ²_w = 1 (истинный ICC = 0.25) ⇒
     ICC_est ∈ [0.10, 0.40] и σ²_p_est ∈ [0.20, 0.50] (MC-терпимость одного
     выброса).
  G0_provenance: t_row, пересчитанный здесь из бандла, обязан совпасть с
     опубликованным results/E16s/sb8_trajlens_readout_rowlevel.json
     (by_scalar.<k>.all_t.<arm>.t) до 1e-6 — иначе мы читаем не то, что
     опубликовано (класс ошибки из Q2(3) ревью).

Критерий (записан ДО данных): если t_cluster(Q4, nll, all_t) ≥ 2 — «Q4 виден в
readout» (nll — нижний из четырёх каналов) устойчив и к промптной кластеризации;
иначе — «реален» читается как «реален при межпромптной независимости», и нижний
канал публикуют с cluster-se. ICC публикуют по всем 8 ячейкам (arm×скаляр).

Артефакт: results/E16s/sb8_trajlens_readout_promptvar.json. Маркер: PROMPTVAR_DONE.
Trackio (обязателен, правило 7.2): tl_readout_promptvar_r1. numpy-only, пик <1 GB.
"""
from __future__ import annotations

import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

BUNDLE_DIR = Path("/data/tlj_bundles")   # тот же каталог, что у rowlevel-скрипта
SCALARS = ("nll", "ent", "margin", "top10")
N_ROWS = 256          # 32 промпта × 8 сидов (порядок строк: prompt*8 + si, gen.py:370)
P_PROMPTS = 32
A_SEEDS = 8
H = 32
OUT_PATH = ROOT / "results/E16s/sb8_trajlens_readout_promptvar.json"
ROWLEVEL_ART = ROOT / "results/E16s/sb8_trajlens_readout_rowlevel.json"
G_SEED = 0            # фиксированный сид гейтов (детерминированный, воспроизводимый)


def _log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


T0 = time.time()


def anova_prompt(d_row: np.ndarray) -> dict:
    """Одноразовая random-effects ANOVA (сбалансированный дизайн P×A). d_row: (N= P*A)."""
    d = d_row.reshape(P_PROMPTS, A_SEEDS)
    p_mean = d.mean(axis=1)
    grand = d.mean()
    ms_w = float(((d - p_mean[:, None]) ** 2).sum() / (P_PROMPTS * (A_SEEDS - 1)))
    ms_b = float(A_SEEDS * ((p_mean - grand) ** 2).sum() / (P_PROMPTS - 1))
    sig2_p_raw = (ms_b - ms_w) / A_SEEDS
    sig2_p = max(0.0, sig2_p_raw)
    sig2_w = ms_w
    icc_raw = float(sig2_p_raw / (sig2_p_raw + sig2_w)) if (sig2_p_raw + sig2_w) > 1e-30 else 0.0
    icc = float(sig2_p / (sig2_p + sig2_w)) if (sig2_p + sig2_w) > 1e-30 else 0.0
    m = float(grand)
    # две версии se: mixed-model (с клиппингом) и классическая ANOVA (без клиппинга)
    se_mixed = float(np.sqrt(sig2_w / (P_PROMPTS * A_SEEDS) + sig2_p / P_PROMPTS))
    se_anova = float(np.sqrt(ms_b / (A_SEEDS * P_PROMPTS)))
    se_row = float(d_row.std(ddof=1) / np.sqrt(N_ROWS))
    return {"m": m, "ms_within": ms_w, "ms_between": ms_b,
            "sigma2_prompt_raw": float(sig2_p_raw), "sigma2_prompt": sig2_p,
            "sigma2_within": sig2_w, "icc_raw": icc_raw, "icc": icc,
            "se_row": se_row, "se_mixed": se_mixed, "se_anova": se_anova,
            "t_row": m / se_row, "t_cluster_mixed": m / se_mixed if se_mixed > 0 else 0.0,
            "t_cluster_anova": m / se_anova if se_anova > 0 else 0.0,
            "df_approx": P_PROMPTS - 1,
            "sigma2_prompt_over_within": (sig2_p / sig2_w) if sig2_w > 1e-30 else 0.0}


def known_answer_gates() -> dict:
    rng = np.random.default_rng(G_SEED)
    # G1 (ревизия r2): MC-среднее по 1000 iid-реплик — E[ICC_raw] = 0, E[ratio] = 1
    # (одного выброса недостаточно: df(MS_b) = 31 даёт MC-шум ratio ~25–45 %)
    n_mc = 1000
    iccs, ratios = [], []
    for _ in range(n_mc):
        d1 = (0.5 + rng.normal(0.0, 1.0, size=N_ROWS)).reshape(P_PROMPTS, A_SEEDS).ravel()
        a1 = anova_prompt(d1)
        iccs.append(a1["icc_raw"])
        ratios.append(a1["t_cluster_anova"] / a1["t_row"])
    icc_mean = float(np.mean(iccs))
    ratio_mean = float(np.mean(ratios))
    g1 = {"n_mc": n_mc, "mean_icc_raw": icc_mean,
          "mean_ratio_t_cluster_t_row": ratio_mean,
          "pass": bool(abs(icc_mean) < 0.03 and abs(ratio_mean - 1.0) < 0.05)}
    # G2: вброшенный промптный эффект σ²_p = 1/3 при σ²_w = 1 (истинный ICC = 0.25)
    mu_p = rng.normal(0.0, np.sqrt(1.0 / 3.0), size=P_PROMPTS)
    d2 = (mu_p[:, None] + rng.normal(0.0, 1.0, size=(P_PROMPTS, A_SEEDS))).ravel()
    a2 = anova_prompt(d2)
    g2 = {"icc": a2["icc"], "sigma2_prompt_est": a2["sigma2_prompt"],
          "true_icc": 0.25, "true_sigma2_prompt": float(1.0 / 3.0),
          "pass": bool(0.10 <= a2["icc"] <= 0.40 and 0.20 <= a2["sigma2_prompt"] <= 0.50)}
    return {"G1_no_prompt_effect": g1, "G2_injected_prompt_effect": g2}


def peak_estimate() -> float:
    """Пик RAM по формуле (п.13): 3 бандла × (4 скаляра × N×H × 4 B f32) + работа."""
    return 3 * (4 * N_ROWS * H * 4 + 16 * N_ROWS * H) / 1e9  # < 0.01 GB


def main() -> int:
    script_rel = str(Path(__file__).resolve().relative_to(ROOT))
    meta = {"script": script_rel,
            "script_sha": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
            "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip() or None,
            "seed": G_SEED}

    cfg = {"script": script_rel, "device": "cpu-disk-only", "revision": "r3",
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "script_sha": meta["script_sha"][:12], "seed": G_SEED}
    try:
        import trackio
    except Exception:
        trackio = None
    if trackio is not None:
        try:
            trackio.init(project="prism", name="tl_readout_promptvar_r3", group="E16s",
                         config={k: (v if isinstance(v, (int, float, bool)) else str(v))
                                 for k, v in cfg.items()})
            trackio.log({"t": 0.0, "stage": "start"}, step=0)
        except Exception as E:
            _log(f"WARN trackio init: {E}")

    status = "crash"   # trackio-ран обязан закончиться с явным статусом (краш — не молча)
    try:
        gates = known_answer_gates()
        for name, g in gates.items():
            summary = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in g.items()}
            _log(f"{name}: {summary} pass={g['pass']}")
        if not (gates["G1_no_prompt_effect"]["pass"] and gates["G2_injected_prompt_effect"]["pass"]):
            _log("FATAL: гейт известного ответа не прошёл — ANOVA-формулы не то, что измеряют; "
                 "реальные данные НЕ интерпретируются")
            status = "fatal_known_answer_gate"
            dump_json_atomic({"meta": meta, "gates": gates,
                              "status": "FATAL_known_answer_gate_failed"}, str(OUT_PATH))
            return 1

        # G0 provenance: тот же бандл → те же t_row, что в опубликованном rowlevel-артефакте
        rl = json.load(open(ROWLEVEL_ART))
        data = {}
        for arm in ("FP", "Q8", "Q4"):
            g = np.load(BUNDLE_DIR / f"tlj_disc_{arm}.npz")
            data[arm] = {k: g[k].astype(np.float64) for k in SCALARS}
        fp = data["FP"]
        g0 = {}
        max_rel = 0.0
        for k in SCALARS:
            for arm in ("Q8", "Q4"):
                d_row = (data[arm][k] - fp[k]).mean(axis=1)
                t_here = float(d_row.mean() / (d_row.std(ddof=1) / np.sqrt(N_ROWS)))
                t_pub = float(rl["by_scalar"][k]["all_t"][arm]["t"])
                rel = abs(t_here - t_pub) / abs(t_pub) if t_pub != 0 else float("inf")
                g0[f"{arm}_{k}"] = {"t_here": t_here, "t_published": t_pub,
                                    "rel_diff": float(rel)}
                max_rel = max(max_rel, float(rel))
        g0_meta = {"max_rel_diff": float(max_rel), "tol": 1e-6,
                   "pass": bool(max_rel < 1e-6)}
        _log(f"G0_provenance: max_rel_diff={g0_meta['max_rel_diff']:.2e} pass={g0_meta['pass']}")
        if not g0_meta["pass"]:
            _log("FATAL: бандл даёт НЕ те t_row, что опубликованы — читаем не тот объект")
            status = "fatal_provenance"
            dump_json_atomic({"meta": meta, "gates": gates, "g0_provenance": g0,
                              "status": "FATAL_provenance_failed"}, str(OUT_PATH))
            return 1
        gates["G0_provenance_vs_rowlevel_artifact"] = g0_meta

        out = {"meta": meta, "gates": gates,
               "n_rows": N_ROWS, "n_prompts": P_PROMPTS, "a_seeds": A_SEEDS, "H": H}
        for variant, sl in (("all_t", slice(0, H)), ("t1", slice(1, H))):
            out[variant] = {}
            for arm in ("Q8", "Q4"):
                out[variant][arm] = {}
                for k in SCALARS:
                    d_row = (data[arm][k][:, sl] - fp[k][:, sl]).mean(axis=1)
                    out[variant][arm][k] = anova_prompt(d_row)

        # --- критерий (записан в заголовке ДО данных) ---
        t_crit = out["all_t"]["Q4"]["nll"]["t_cluster_anova"]
        out["criterion_Q4_nll_cluster_above_2"] = {
            "t_cluster_Q4_nll_all_t": float(t_crit),
            "pass": bool(t_crit >= 2.0),
            "rule": "t_cluster(Q4, nll, all_t) >= 2 (классическая ANOVA-se) => «Q4 виден в "
                    "readout» (nll — нижний канал) устойчив и к промптной кластеризации; "
                    "иначе «реален» читается как «реален при межпромптной независимости»"}
        out["meta"]["peak_est_gb"] = float(peak_estimate())
        out["meta"]["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        out["meta"]["duration_s"] = time.time() - T0
        out["meta"]["status"] = "ok"
        dump_json_atomic(out, str(OUT_PATH))
        _log(f"PROMPTVAR_DONE  → {OUT_PATH}")
        status = "ok"
    except Exception as E:
        _log(f"CRASH: {type(E).__name__}: {E}")
        raise
    finally:
        if trackio is not None:
            try:
                trackio.log({"t": time.time() - T0, "stage": "end", "status": status},
                            step=int(time.time() - T0))
                trackio.finish()
            except Exception as E:
                _log(f"WARN trackio finish: {E}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
