"""STRAYED C8 — E-13 + E-38d: нули overlap (r/K, r/D), ρ без sentinel с CI, таблица ρ(r).

TZ: docs/dynamic/TZ_STRAYED_C8.md (v1.0). Machine: exp13_e38d_null_ci r1 —
disk-only РЕАНАЛИЗ (без прогонов/модели/trackio-рана — правило 7.2 про прогоны;
прецедент C2/C3/C4).

Протокол (TZ §2, пре-рег):
  §2.1 нули: r/K = 8/64 = 0.125 (token) — сверка с N5 (аналитика + MC-шум);
  r/D = 8/1024 = 0.0078125 (hidden) — MC: 2000 дро двух независимых
  ортонормированных 8-фреймов в R^1024 (QR гауссова, seed 42),
  критерий |mean − analytic| < 3·sd.
  §2.2 ρ без sentinel: 2 точки (18->13, 24->18) — Spearman вырожден (±1);
  bootstrap по 8 документам (B=10000, seed 42): slope = mean(L24) − mean(L18),
  CI95 percentile; doc_sign_frac + Clopper–Pearson (scipy binomtest).
  §2.3 ρ(r): 6 слоёв × 4 r (16/32/64/128) из exp38d; CI95 Fisher z, n=32:
  tanh(atanh(ρ) ± 1.96/√(n−3)).
Вердикт (TZ §3): nulls_match_registry (r/K = N5.analytic; MC r/D в 3·sd;
N5.analytic = 0.125) И rho_sign_consistent (8/8 документов, знак slope < 0,
все 4 домена).

Источники (disk-only): results/exp13_domain_esg.json,
results/exp38d_holonomy_spectrum.json, results/_audit_checks/null_registry.json,
results/_audit_checks/audit_checks.json.

Финальный маркер: C8_DONE (stdout + последняя строка сводки).
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

from scipy.stats import spearmanr, binomtest  # type: ignore[import-untyped]  # noqa: E402
from artifact_io import dump_json_atomic  # noqa: E402

EXP13 = os.path.join(ROOT, "results", "exp13_domain_esg.json")
EXP38D = os.path.join(ROOT, "results", "exp38d_holonomy_spectrum.json")
NULLREG = os.path.join(ROOT, "results", "_audit_checks", "null_registry.json")
AUDIT = os.path.join(ROOT, "results", "_audit_checks", "audit_checks.json")
ARTIFACT = os.path.join(ROOT, "results", "exp13_e38d_null_ci.json")
SUMMARY = os.path.join(ROOT, "docs", "dynamic", "STRAYED_C8_RESULT.md")
SCRIPT_PATH = os.path.join(ROOT, "experiments", "_audit_checks", "c8_e13_e38d_null_ci.py")

SEED = 42
MACHINE_SUBREVISION = "r5"
B_BOOT = 10000
N_MC = 2000
R_K, K_DIM = 8, 64          # token: r=8, K=64
R_D, D_DIM = 8, 1024        # hidden: r=8, D=1024
LAYERS_NONSENT = ["18->13", "24->18"]  # TZ §2.2
OVERLAY_LAYERS = ["0", "6", "12", "18"]  # ×нуля-таблица (L23 — readout-контроль отдельно)
X_NULL_PAIRS = ["wikixmath", "wikixcode", "wikixchat"]
DOMAINS = ["wiki", "math", "code", "chat"]
DOm_IDX = {d: i for i, d in enumerate(DOMAINS)}
RHO_SENTINEL_EXPECTED = -0.8944271909999157  # exp13 monotonicity (все 4 домена)


def stage(name, t0):
    print(f"[C8] STAGE {name} t={time.time() - t0:.1f}", flush=True)


def _sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def overlap_frames(d, r, n_draws, seed):
    """MC: overlap = ||U1^T U2||_F^2 / r для независимых случайных r-фреймов в R^d."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        u1 = np.linalg.qr(rng.standard_normal((d, r)))[0]
        u2 = np.linalg.qr(rng.standard_normal((d, r)))[0]
        out.append(float(np.sum((u1.T @ u2) ** 2)) / r)
    return np.array(out)


def fisher_ci(rho, n, z=1.96):
    """CI95 для корреляции (Fisher z, асимптотика): tanh(atanh(ρ) ± z/√(n−3))."""
    zz = np.arctanh(np.clip(rho, -1 + 1e-12, 1 - 1e-12))
    lo = float(np.tanh(zz - z / np.sqrt(n - 3)))
    hi = float(np.tanh(zz + z / np.sqrt(n - 3)))
    return lo, hi


def main():
    t0 = time.time()
    stage("start", t0)

    # ---------- загрузка источников ----------
    stage("load_sources", t0)
    e13 = json.load(open(EXP13, encoding="utf-8"))
    e38 = json.load(open(EXP38D, encoding="utf-8"))
    nreg = json.load(open(NULLREG, encoding="utf-8"))
    _audit = json.load(open(AUDIT, encoding="utf-8"))

    nulls_reg = {n["id"]: n for n in nreg["nulls"]}
    n5 = nulls_reg["N5_overlap_random_subspaces_r8_K64"]
    n6 = nulls_reg["N6_overlap_random_subspaces_r12_r102"]

    # ---------- §2.1 нули ----------
    stage("nulls", t0)
    r_k_analytic = R_K / K_DIM            # 0.125
    r_d_analytic = R_D / D_DIM            # 0.0078125

    # сверка r/K с N5
    diff_n5_value = abs(r_k_analytic - n5["null_value"])
    diff_n5_analytic = abs(r_k_analytic - n5["analytic"])
    n5_mc_ok = diff_n5_value < n5["null_sd"]  # MC-шум: |diff| < null_sd

    # MC для r/D (записи в реестре для r=8/D=1024 нет; N6 — другая пара)
    mc_d = overlap_frames(D_DIM, R_D, N_MC, SEED)
    mc_d_mean, mc_d_sd = float(mc_d.mean()), float(mc_d.std(ddof=1))
    diff_d = abs(mc_d_mean - r_d_analytic)
    if mc_d_mean > 0.02:
        raise RuntimeError(f"MC r/D mean = {mc_d_mean} > 0.02 — STOP (TZ §6): "
                           "метрика/размерность не та")
    mc_d_ok = diff_d < 3 * mc_d_sd  # TZ §2.1 (mean > 0.02 — hard STOP выше)

    # N6 — другая пара (12×102), сверка аналитики только для полноты
    n6_analytic_check = abs(102 / 1024 - n6["analytic"])

    # ---------- «×нуля» таблица (E-13, из артефакта) ----------
    stage("x_null_table", t0)
    x_null_table = {}
    for side, null in (("token", r_k_analytic), ("hidden", r_d_analytic)):
        src = e13["overlap_token" if side == "token" else "overlap_hidden"]
        for pair in X_NULL_PAIRS:
            row = {}
            for L in OVERLAY_LAYERS:
                v = float(src[pair][L])
                row[L] = {"value": v, "null": null, "x_null": v / null}
            v23 = float(src[pair]["23"])
            row["23_readout_control"] = {
                "value": v23, "null": null, "x_null": v23 / null,
                "note": "readout-слой: ≈1 по построению (SNR L22→L23 5.5→199.3), "
                        "контроль, не сигнал (Q2-а)",
            }
            x_null_table[f"{side}:{pair}"] = row

    # ---------- §2.2 ρ без sentinel ----------
    stage("rho_no_sentinel", t0)
    # hard-STOP (TZ §6, ревью MINOR-3): NaN/missing в per_sample не проходят
    for d in DOMAINS:
        for x in e13[f"bridge_{d}"]:
            ps = np.array(x["per_sample"], dtype=float)
            if not np.isfinite(ps).all():
                raise RuntimeError(f"NaN/missing в per_sample {d}/{x['layer']} — STOP (TZ §6)")
    # проверка: пересчёт ρ с sentinel (среднее per layer, Spearman по 5 слоям)
    verify = {}
    for d in DOMAINS:
        b = e13[f"bridge_{d}"]
        per_layer_mean = [float(np.mean(x["per_sample"])) for x in b]
        rho, _ = spearmanr(range(len(per_layer_mean)), per_layer_mean)
        if abs(float(rho) - RHO_SENTINEL_EXPECTED) > 1e-6:
            raise RuntimeError(
                f"пересчёт ρ с sentinel ({rho}) ≠ {RHO_SENTINEL_EXPECTED} ±1e-6 "
                f"— STOP (TZ §6): данные не те")
        verify[d] = float(rho)

    # 2 точки: Spearman вырожден; bootstrap по 8 документам
    rho_ns = {}
    for d in DOMAINS:
        b = e13[f"bridge_{d}"]
        l18 = np.array([v for x in b if x["layer"] == LAYERS_NONSENT[0] for v in x["per_sample"]])
        l24 = np.array([v for x in b if x["layer"] == LAYERS_NONSENT[1] for v in x["per_sample"]])
        assert l18.shape == (8,) and l24.shape == (8,), f"per_sample не по 8: {d}"
        # TZ §2.2: 2-точечный Spearman (глубина [18,24] vs средние gap) — ±1, вырожден
        mean_l18, mean_l24 = float(l18.mean()), float(l24.mean())
        rho2, _ = spearmanr([18, 24], [mean_l18, mean_l24])
        # доп. диагностика (не в TZ): пер-документная межслойная корреляция (8 доков)
        rho_xdoc, _ = spearmanr(l18, l24)
        # bootstrap по документам (отдельный поток на домен: seed = SEED*100 + i,
        # ревью NIT-1: общий поток между доменами — коррелированные резервы)
        rng = np.random.default_rng(SEED * 100 + DOm_IDX[d])
        idx = rng.integers(0, 8, size=(B_BOOT, 8))
        slopes = l24[idx].mean(axis=1) - l18[idx].mean(axis=1)
        ci95 = [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))]
        doc_sign = int((l24 - l18 < 0).sum())
        cp = binomtest(doc_sign, 8, alternative="greater").proportion_ci(
            confidence_level=0.95, method="exact")  # CI95 для P(sign<0)
        rho_ns[d] = {
            "rho_2pt": float(rho2),
            "rho_2pt_note": ("вырождено: 2 точки → Spearman = ±1 (TZ §2.2); "
                             "sign = направление monotone (gap L24 vs gap L18)"),
            "mean_gap_L18": mean_l18,
            "mean_gap_L24": mean_l24,
            "per_doc_cross_layer_spearman": float(rho_xdoc),
            "per_doc_note": ("доп. диагностика (не в TZ): корреляция per-doc gap "
                             "L18 vs L24 по 8 документам"),
            "n_docs": 8,
            "bootstrap": {"B": B_BOOT, "seed": SEED * 100 + DOm_IDX[d],
                          "seed_note": "отдельный поток на домен (ревью NIT-1)",
                          "slope_mean": float(slopes.mean()), "ci95": ci95},
            "doc_sign_frac": doc_sign / 8,
            "doc_sign_note": "доля документов со знаком slope < 0 (gap L24 < gap L18)",
            "clopper_pearson_ci95": [float(cp.low), float(cp.high)],
            "clopper_pearson_note": "CI95 для P(sign<0), scipy binomtest greater",
        }

    # ---------- §2.3 таблица ρ(r) ----------
    stage("rho_r_table", t0)
    rho_r_table = {}
    n_cells = 0
    for L in ["6", "12", "18", "19", "22", "23"]:
        for rv in ["16", "32", "64", "128"]:
            c = e38["metrics"][L][rv]["trH_vs_omega"]
            rho = float(c["rho_median"])
            n = int(c["n_positions"])
            if n != 32 or not np.isfinite(rho):
                raise RuntimeError(f"ячейка L{L} r{rv}: n={n}, rho={rho} — STOP (TZ §6)")
            lo, hi = fisher_ci(rho, n)
            rho_r_table[f"L{L}/r{rv}"] = {"rho": rho, "n": n,
                                           "ci95_lower": lo, "ci95_upper": hi,
                                           "p_med": float(c["p_med"])}
            n_cells += 1
    if n_cells != 24:
        raise RuntimeError(f"ячеек {n_cells} ≠ 24 — STOP (TZ §6)")

    # ---------- §3 вердикт ----------
    stage("verdict", t0)
    nulls_ok = (diff_n5_analytic < 1e-12) and (n5_mc_ok) and (mc_d_ok)
    sign_ok = all(rho_ns[d]["doc_sign_frac"] == 1.0 for d in DOMAINS)
    verdict = ("nulls_match_registry_and_rho_sign_consistent"
               if (nulls_ok and sign_ok) else "MISMATCH")

    # ---------- артефакт ----------
    stage("artifact", t0)
    meta = {
        "machine": "exp13_e38d_null_ci",
        "machine_subrevision": MACHINE_SUBREVISION,
        "machine_note": ("r1 = disk-only реанализ по TZ §2 (без прогонов/модели; "
                         "trackio-ран не создаётся — правило 7.2 про прогоны; "
                         "прецедент disk-only без trackio — C2/C3; C4 — иной "
                         "прецедент: реанализ С прогоном через run_one.sh + "
                         "trackio); r2 = ревью-самоаудит: r1-код считал "
                         "spearmanr(l18, l24) — корреляцию 8 доков — и помечал "
                         "её rho_2pt, отклонившись от TZ §2.2 (2-точечный "
                         "Spearman ±1); r2: rho_2pt по TZ + "
                         "per_doc_cross_layer_spearman как явно помеченная доп. "
                         "диагностика; r3 = TZ-ревью R1 PASS (3 MINOR + 4 NIT, "
                         "docs/dynamic/TZ_STRAYED_C8_REVIEW.md): MINOR-1 "
                         "динамический subrevision в сводке (был хардкод «r1»), "
                         "MINOR-2 точный прецедент (C2/C3, не C4), MINOR-3 "
                         "hard-STOP (isfinite per_sample; MC r/D mean > 0.02 → "
                         "RuntimeError), NIT-4 (цитата note N6 → факт params), "
                         "NIT-6 (интерпретация n_positions=32 — в note); "
                         "числа r2→r3 побайто идентичны (детерминизм: seed 42, "
                         "те же источники, правки — текст/гварды, не формулы); "
                         "r4 = самоаудит NIT-6: note был неточен ("
                         "«per-позиционная медиана по 32 документам»); факт "
                         "(rho_at в exp38d): per-position Spearman по 32 "
                         "ДОКУМЕНТАМ, t = 0,4,...,124 — 32 позиции, ρ = "
                         "медиана по позициям, n_positions = число ПОЗИЦИЙ; "
                         "Fisher z (n=32) — аппроксимация для одной "
                         "per-position корреляции; медиана по 32 позициям "
                         "устойчивее → CI, скорее всего, шире необходимого "
                         "(консервативно). Числа r3→r4 побайто идентичны "
                         "(правка — только note); r5 = C8-артефакт-ревью R1 PASS "
                         "(3 NIT, docs/dynamic/C8_artifact_review.md): NIT-1 — "
                         "bootstrap-поток теперь отдельный на домен "
                         "(seed = SEED*100 + i; был общий seed 42 на каждый "
                         "домен → идентичные резервы между доменами; per-domain "
                         "CI были валидны, но резервы коррелировали); "
                         "bootstrap-числа r4→r5 меняются (новые независимые "
                         "дрожайвы); MC/×нуля/ρ(r)/verdict побайто идентичны"),
        "seed": SEED,
        "device": "cpu",
        "started_at": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "script_sha256": _sha256_of(SCRIPT_PATH),
        "git_commit": _git_commit(),
        "sources": {
            "exp13": {"path": "results/exp13_domain_esg.json",
                      "sha256": _sha256_of(EXP13)},
            "exp38d": {"path": "results/exp38d_holonomy_spectrum.json",
                       "sha256": _sha256_of(EXP38D)},
            "null_registry": {"path": "results/_audit_checks/null_registry.json",
                              "sha256": _sha256_of(NULLREG)},
            "audit_checks": {"path": "results/_audit_checks/audit_checks.json",
                             "sha256": _sha256_of(AUDIT)},
        },
        "sources_note": "audit_checks.json — источник чисел N5/N6 (registry sources_sha)",
    }
    artifact = {
        "meta": meta,
        "nulls": {
            "r_K": {
                "analytic": r_k_analytic, "params": {"r": R_K, "K": K_DIM},
                "registry_N5": {"null_value": n5["null_value"],
                                "null_sd": n5["null_sd"], "analytic": n5["analytic"],
                                "n_draws": n5["params"]["n_draws"]},
                "diff_vs_N5_value": diff_n5_value,
                "diff_vs_N5_analytic": diff_n5_analytic,
                "N5_within_mc_sd": n5_mc_ok,
            },
            "r_D": {
                "analytic": r_d_analytic, "params": {"r": R_D, "D": D_DIM},
                "registry": ("нет записи для r=8, D=1024: N6 — другая пара "
                             "(params r1=12, r2=102, D=1024; analytic = "
                             "102/1024 = 0.099609375) — не применима к r=8"),
                "mc": {"n_draws": N_MC, "seed": SEED, "mean": mc_d_mean,
                       "sd": mc_d_sd, "diff_vs_analytic": diff_d,
                       "within_3sd": mc_d_ok},
            },
            "crosscheck_N6": {
                "analytic_102_over_1024": 102 / 1024,
                "registry_analytic": n6["analytic"],
                "diff": n6_analytic_check,
                "note": "N6 не применима к r=8 (TZ §1.2; note реестра: 'не путать')",
            },
        },
        "x_null_table": x_null_table,
        "rho_no_sentinel": {
            "verify_rho_with_sentinel": verify,
            "per_domain": rho_ns,
            "n_docs": 8,
            "formulation": ("честная формулировка (Q2-в): осталось 2 точки — "
                            "«мало точек, знак совпадает во всех доменах» (a priori "
                            "Spearman на 2 точках вырожден); направление подтверждено "
                            "bootstrap по документам (N=8) и точной долевой долей"),
        },
        "rho_r_table": rho_r_table,
        "rho_r_ci_note": ("Факт семантики (exp38d_holonomy_spectrum.py, rho_at): "
                          "каждый per-position Spearman — по 32 ДОКУМЕНТАМ на "
                          "фиксированной позиции t (t = 0, 4, ..., 124 — 32 "
                          "позиции), ρ = медиана по этим 32 позициям; "
                          "n_positions = 32 = ЧИСЛО ПОЗИЦИЙ (не документов). "
                          "CI95 Fisher z с n = 32 — аппроксимация для "
                          "ОДНОЙ per-position корреляции (32 док-наблюдений); "
                          "медиана по 32 (коррелированных соседних) позициям "
                          "устойчивее, поэтому CI, скорее всего, ШИРЕ "
                          "необходимого (консервативный сдвиг, не ложная "
                          "значимость); точный bootstrap по позициям/документам "
                          "невозможен — per-doc (trH, Ω)-пары в артефакте "
                          "exp38d не сохранены (ограничение, TZ §2.3)"),
        "verdict": {
            "rule": ("TZ §3: nulls_match_registry (r/K = N5.analytic; MC r/D в 3·sd; "
                     "N5.analytic = 0.125) И rho_sign_consistent (8/8 документов, "
                     "sign<0, все 4 домена)"),
            "nulls": "nulls_match_registry" if nulls_ok else "null_mismatch",
            "rho": "rho_sign_consistent" if sign_ok else "sign_not_consistent",
            "verdict": verdict,
        },
    }
    dump_json_atomic(artifact, ARTIFACT)
    print(f"[C8] artifact: {ARTIFACT}", flush=True)

    # ---------- сводка ----------
    stage("summary", t0)
    lines = []
    lines.append("# STRAYED C8 — E-13 + E-38d: нули overlap (r/K, r/D), ρ без sentinel с CI, ρ(r)\n")
    lines.append(f"**Вердикт: `{verdict}`** — нули: r/K = 0.125 = N5.analytic "
                 f"(MC: {n5['null_value']:.4f} ± {n5['null_sd']:.4f}, diff "
                 f"{diff_n5_value:.2e} < sd); r/D = 0.0078125 (MC {N_MC} дро: "
                 f"{mc_d_mean:.6f} ± {mc_d_sd:.6f}, diff {diff_d:.2e} < 3·sd); "
                 f"знак slope < 0: 8/8 документов во всех 4 доменах. Правило: TZ §3.\n")
    lines.append("## Нули и «×нуля» (из артефакта results/exp13_e38d_null_ci.json)\n")
    lines.append(f"- **r/K (token)** = 8/64 = **{r_k_analytic}** — N5: null_value "
                 f"{n5['null_value']:.6f}, analytic {n5['analytic']}, sd "
                 f"{n5['null_sd']:.6f} (2000 дро) — **совпадает с реестром**")
    lines.append(f"- **r/D (hidden)** = 8/1024 = **{r_d_analytic}** — в реестре "
                 f"записи для r=8 НЕТ (N6 — пара 12×102, не применима); MC-проверка: "
                 f"mean {mc_d_mean:.6f} ± {mc_d_sd:.6f} ({N_MC} дро, seed 42), "
                 f"diff {diff_d:.2e} < 3·sd = {3*mc_d_sd:.2e} — **подтверждено**")
    lines.append("")
    lines.append("token (K=64, нуль 0.125) — пары wiki×{math,code,chat}:\n")
    lines.append("| слой | wiki×math | wiki×code | wiki×chat |")
    lines.append("| --- | --- | --- | --- |")
    for L in OVERLAY_LAYERS:
        cells = [f"{x_null_table[f'token:{p}'][L]['value']:.3f} "
                 f"({x_null_table[f'token:{p}'][L]['x_null']:.1f}×)"
                 for p in X_NULL_PAIRS]
        lines.append(f"| L{L} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("hidden (D=1024, нуль 0.0078125) — пары wiki×{math,code,chat}:\n")
    lines.append("| слой | wiki×math | wiki×code | wiki×chat |")
    lines.append("| --- | --- | --- | --- |")
    for L in OVERLAY_LAYERS:
        cells = [f"{x_null_table[f'hidden:{p}'][L]['value']:.4f} "
                 f"({x_null_table[f'hidden:{p}'][L]['x_null']:.1f}×)"
                 for p in X_NULL_PAIRS]
        lines.append(f"| L{L} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("L23 (readout-контроль, «по построению ≈1», не сигнал — Q2-а): "
                 + "; ".join(f"{s}: {x_null_table[f'{s}:wikixmath']['23_readout_control']['value']:.3f}"
                             for s in ("token", "hidden")) + "\n")
    lines.append("## ρ без sentinel (E-13, N = 8 документов)\n")
    lines.append(f"Сверка: ρ с sentinel пересчитан из per_sample = "
                 f"{verify['wiki']:.16f} (все 4 домена) — совпадает с JSON.\n")
    lines.append("| домен | ρ (2 точки, TZ §2.2) | средн. gap L18/L24 | per-doc ρ (диагн.) | bootstrap slope (B=10000) | CI95 | доля доков sign<0 | Clopper–Pearson CI95 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for d in DOMAINS:
        v = rho_ns[d]
        lines.append(f"| {d} | {v['rho_2pt']:.2f} (вырождено, 2 точки) | "
                     f"{v['mean_gap_L18']:.4f} / {v['mean_gap_L24']:.4f} | "
                     f"{v['per_doc_cross_layer_spearman']:.2f} | "
                     f"{v['bootstrap']['slope_mean']:.4f} | "
                     f"[{v['bootstrap']['ci95'][0]:.4f}, {v['bootstrap']['ci95'][1]:.4f}] | "
                     f"{v['doc_sign_frac']:.2f} (8/8) | "
                     f"[{v['clopper_pearson_ci95'][0]:.3f}, {v['clopper_pearson_ci95'][1]:.3f}] |")
    lines.append("")
    lines.append("Честная формулировка (Q2-в): «осталось 2 точки — мало точек, знак "
                 "совпадает во всех 4 доменах и 8/8 документах (CI)».\n")
    lines.append("## Таблица ρ(r) (E-38d; n = 32 документов на позиции; CI95 Fisher z)\n")
    lines.append("| слой | r=16 | r=32 | r=64 | r=128 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for L in ["6", "12", "18", "19", "22", "23"]:
        cells = []
        for rv in ["16", "32", "64", "128"]:
            c = rho_r_table[f"L{L}/r{rv}"]
            cells.append(f"{c['rho']:.3f} [{c['ci95_lower']:.3f}, {c['ci95_upper']:.3f}]")
        lines.append(f"| L{L} | " + " | ".join(cells) + " |")
    lines.append("\n24/24 ячейки; p_med из артефакта в JSON (не в таблице).\n")
    lines.append("## Провенанс\n")
    lines.append(f"- machine: exp13_e38d_null_ci **{meta['machine_subrevision']}** "
                 f"(disk-only реанализ, без trackio-рана — правило 7.2 для прогонов, "
                 f"прецедент disk-only без trackio: C2/C3; C4 — иной прецедент "
                 f"(реанализ с прогоном + trackio)); "
                 f"script_sha256 `{meta['script_sha256'][:16]}…`, git `{meta['git_commit']}`, "
                 f"seed 42 (RNG: MC + bootstrap), device cpu")
    lines.append(f"- started_at {meta['started_at']} (UTC); лог /tmp/c8_run.log")
    lines.append("- источники: exp13_domain_esg.json (sha "
                 f"{meta['sources']['exp13']['sha256'][:16]}…), "
                 f"exp38d_holonomy_spectrum.json (sha {meta['sources']['exp38d']['sha256'][:16]}…), "
                 f"null_registry.json (sha {meta['sources']['null_registry']['sha256'][:16]}…), "
                 f"audit_checks.json (sha {meta['sources']['audit_checks']['sha256'][:16]}… — источник N5/N6)")
    lines.append("- machine_note: " + meta["machine_note"])
    lines.append("")
    # динамические диапазоны из таблицы (не хардкод)
    tok_l0 = [x_null_table[f"token:{p}"]["0"]["x_null"] for p in X_NULL_PAIRS]
    hid_l0 = [x_null_table[f"hidden:{p}"]["0"]["x_null"] for p in X_NULL_PAIRS]
    hid_l18 = [x_null_table[f"hidden:{p}"]["18"]["x_null"] for p in X_NULL_PAIRS]
    slopes_neg = [d for d in DOMAINS if rho_ns[d]["bootstrap"]["slope_mean"] < 0]
    ci_excl_zero = [d for d in DOMAINS if min(rho_ns[d]["bootstrap"]["ci95"]) > 0
                    or max(rho_ns[d]["bootstrap"]["ci95"]) < 0]
    cp_lo = min(v["clopper_pearson_ci95"][0] for v in rho_ns.values())
    lines.append("## Вывод (по числам выше)\n")
    lines.append(f"1. **Нули вставлены**: token overlap читается как «×нуля» "
                 f"(L0: {min(tok_l0):.1f}–{max(tok_l0):.1f}× — «доменно-специфично» = "
                 f"выше случайного, а не «мало»); hidden overlap — "
                 f"{min(hid_l0):.1f}× (L0) … {max(hid_l18):.0f}× (L18; диапазон "
                 f"{min(hid_l18):.0f}–{max(hid_l18):.0f}×) — монотонно с глубиной. "
                 f"L23 ≈ 1 — readout-контроль по построению (SNR 199.3), не сигнал.")
    lines.append(f"2. **ρ без sentinel**: 2-точечный Spearman (TZ §2.2) = "
                 f"{rho_ns['wiki']['rho_2pt']:.2f} (вырождено, 2 точки) во всех 4 доменах; "
                 f"знак monotone (gap L24 < gap L18) подтверждён 8/8 документов во всех "
                 f"4 доменах; bootstrap slope < 0 в {len(slopes_neg)}/4 доменах"
                 + (f" ({', '.join(slopes_neg)})" if slopes_neg else "")
                 + f", CI95 не покрывает 0 в {len(ci_excl_zero)}/4 доменах"
                 + (f" ({', '.join(ci_excl_zero)})" if ci_excl_zero else " — не во всех")
                 + f"; Clopper–Pearson P(sign<0) ≥ {cp_lo:.3f} во всех доменах. "
                 f"Формулировка карточки: «мало точек, знак совпадает во всех "
                 f"доменах», а не «ρ = −1».")
    lines.append("3. **ρ(r) (E-38d)**: 24/24 ячейки с CI95 (n = 32). Ограничение: "
                 "per-doc (trH, Ω)-пары в exp38d не сохранены — bootstrap по "
                 "документам невозможен, CI95 — Fisher z (асимптотика); численные "
                 "сравнения по таблицам выше.")
    lines.append("")
    lines.append("C8_DONE")
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[C8] summary: {SUMMARY}", flush=True)
    stage("finish", t0)
    print("C8_DONE", flush=True)


if __name__ == "__main__":
    main()
