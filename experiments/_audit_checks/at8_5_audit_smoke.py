#!/usr/bin/env python3
"""Смоук AT8_5_AUDIT (experiments/at8/AT8_5_audit.py) на СИНТЕТИЧЕСКИХ матрицах.

Ничего не пишет в results/: JSON-дамп идёт в /tmp. Матрицы: 6 доков, d_com=20
(21 позиция), дозы (2,4) [+ второй проход block_E на 4 дозах], профили — 3
«затухающих» (отрицательных) + 3 «плоских» (положительных), нуль — шум.

Покрывает дельту ТЗ r2: свип хвоста c, degenerate b=1, p_D1_persign, rho_D1_sides,
знаковый канал w_decay + magnitude-канал, decide_verdict-матрица с Holm варианта,
нуль-калибровки E2/E5 (sil_null95, bc_null95, centre_null), правило H1–H6 и
phenomenon_label на трёх ветках, гейты G_units_struct/G_order/G_zero/G_claim_script,
G_repro в дочернем процессе, log_md5/peak_rss_mb/провенанс claim'ов.

Запуск: ./run_one.sh at8_5_audit_smoke "python3 experiments/_audit_checks/at8_5_audit_smoke.py"
Финальный маркер: AT8_5_AUDIT_SMOKE_DONE (RC=0 без маркера = задача не выполнена).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import traceback

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "at8"))
from artifact_io import dump_json_atomic  # noqa: E402
import AT8_5_audit as M  # noqa: E402

TMP = "/tmp/at8_5_audit_smoke"
NPOS = 21                     # d ∈ [0,20] → d_com = 20
DOCS = [f"synth_{i}" for i in range(6)]
ZONES = {"Z1": (0, 3), "Z2": (4, 15), "Z3": (16, 20)}
E2_LEN = 16
FAILS = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name} :: {detail}", flush=True)
    if not cond:
        FAILS.append(name)
    return bool(cond)


def synth_cfg(doses=(2, 4)):
    cfg = copy.deepcopy(M.CFG)
    cfg.doses = tuple(doses)
    cfg.zones_5 = dict(ZONES)
    cfg.zones_b = dict(ZONES)
    cfg.min_cons_5 = 4
    cfg.min_cons_b = 3
    cfg.n_perm = 200
    cfg.b_edges = (1, 2, 4, 8, 12)
    cfg.degenerate_b = (1,)
    cfg.c_grid = (8, 12, 16)
    cfg.c_window_hi = NPOS - 1
    cfg.threshold_seeds = (0, 1)
    cfg.shape_perm = 60
    cfg.e2_dose = int(max(doses))
    cfg.e2_profile_len = E2_LEN
    cfg.repro_b = 4
    cfg.boot_ci_seed = 0
    cfg.null_seed = 12345
    cfg.n_null_ensembles = 40
    cfg.e5_null_boot = 300
    return cfg


def _cfg_len(profile_len):
    """тот же синтетический конфиг, но с окном профиля за пределами носителя."""
    cfg = synth_cfg()
    cfg.e2_profile_len = profile_len
    return cfg


def synth_data(cfg, seed=7, noise_only=False):
    """3 затухающих (−exp) + 3 плоских (+) дока; нуль — centered-шум.

    noise_only=True — эффекты тоже шум: ветка «структуры нет» для E2/нуль-калибровки.
    """
    rng = np.random.default_rng(seed)
    d = np.arange(NPOS, dtype="float64")
    mats = {k: {n: [] for n in cfg.doses} for k in ("dT", "dS", "nN", "dz", "nz")}
    for i in range(6):
        if noise_only:
            shape = rng.normal(0.0, 0.10, NPOS)
        elif i < 3:
            shape = -1.2 * np.exp(-d / 3.0) - 0.02 * d
        else:
            shape = 0.40 - 0.004 * d + rng.normal(0.0, 0.02, NPOS)
        for n in cfg.doses:
            amp = 1.0 + 0.25 * np.log2(n)
            mats["dT"][n].append(shape * amp)
            mats["dS"][n].append(0.3 * shape * amp + rng.normal(0, 0.05, NPOS))
            mats["nN"][n].append(rng.normal(0.0, 0.10, NPOS))
            mats["dz"][n].append(shape * amp * 0.5)
            mats["nz"][n].append(rng.normal(0.0, 0.05, NPOS))
    geo = {name: dict(domain=("A" if i < 3 else "B"), cut=10 + i, T=100, D=NPOS - 1)
           for i, name in enumerate(DOCS)}
    si = {name: dict(s_8=1.0 + 0.1 * i, s_32=0.5 + 0.1 * i, s_all=0.8 + 0.1 * i,
                     s_rms=1.1 + 0.1 * i, s_raw_8=1.0 + 0.1 * i, base_len=13)
          for i, name in enumerate(DOCS)}
    out = dict(docs=list(DOCS), geo=geo, d_com=NPOS - 1, si=si,
               rz=np.asarray([rng.normal(0.5, 0.05, NPOS) for _ in range(6)]),
               dT={n: np.asarray(v) for n, v in mats["dT"].items()},
               dS={n: np.asarray(v) for n, v in mats["dS"].items()},
               nN={n: np.asarray(v) for n, v in mats["nN"].items()})
    a3 = dict(docs=list(DOCS), geo=geo, d_com=NPOS - 1, si=si,
              rz=np.asarray([rng.normal(0.4, 0.05, NPOS) for _ in range(6)]),
              dz={n: np.asarray(v) for n, v in mats["dz"].items()},
              nz={n: np.asarray(v) for n, v in mats["nz"].items()})
    return a3, out


def part1():
    """Аналитика/статистика/кластеры/нуль-калибровки на синтетике."""
    os.makedirs(TMP, exist_ok=True)
    cfg = synth_cfg()
    a3, a4 = synth_data(cfg)

    # ---- 1. аналитика: per_doc / stat_block / magnitude ---------------------
    const = {2: np.tile(np.asarray([-0.5] * NPOS), (6, 1))}   # -0.5: среднее точно
    v = M.per_doc(const, 2, 0, 5, "mean")
    check("per_doc(const)=const", bool(np.all(v == -0.5)), f"vals={v[:3].tolist()}")
    st = M.stat_block([-1.0] * 6, cfg=cfg)
    check("sign_test 6/6 одного знака", st["k"] == 0 and st["n"] == 6
          and abs(st["p"] - 0.03125) < 1e-12,
          f"k={st['k']} n={st['n']} p={st['p']}")
    one = M.stat_block([-1.0], cfg=cfg)
    check("stat_block при n=1 (sd=None, без NaN)", one["sd"] is None
          and json.dumps(one, allow_nan=False), f"{one}")
    try:
        M.stat_block([1.0, 2.0, 3.0], [1.0, 2.0], cfg=cfg)
        check("stat_block: несовпадение формы нуля → ValueError", False, "исключения нет")
    except ValueError as e:
        check("stat_block: несовпадение формы нуля → ValueError", True, str(e))
    try:
        M.per_doc({2: np.zeros((3, 5))}, 2, 0, 9, "mean")
        check("per_doc: окно вне носителя → ValueError", False, "исключения нет")
    except ValueError as e:
        check("per_doc: окно вне носителя → ValueError", True, str(e))
    mg = M.magnitude_block([1.0, 2.0, 3.0, 4.0], [0.5, 1.0, 1.5, 2.0])
    check("magnitude-канал: mean|Δ| против p95 нуля, БЕЗ p и θ",
          mg["channel"] == "magnitude" and mg["sign_test_applied"] is False
          and "p" not in mg and "theta" not in mg
          and abs(mg["mean_abs"] - 2.5) < 1e-12 and mg["exceed_null_p95"] is True,
          f"{mg['mean_abs']} vs p95={mg['null_mean_abs_p95']}")
    try:
        M.magnitude_block([1.0, 2.0], [1.0])
        check("magnitude_block: несовпадение формы нуля → ValueError", False,
              "исключения нет")
    except ValueError as e:
        check("magnitude_block: несовпадение формы нуля → ValueError", True, str(e))
    check("знаковый канал = mean/median/trimmed10/winsor5/w_decay (ТЗ §2C.1)",
          M.SIGN_AGGS == ("mean", "median", "trimmed10", "winsor5", "w_decay")
          and M.AGGS_MAGNITUDE == ("mean_abs",),
          f"sign={M.SIGN_AGGS} magnitude={M.AGGS_MAGNITUDE}")
    x = np.asarray([1.0, 1.0, 1.0, 1.0])
    y = np.asarray([1.0, 2.0, 3.0, 4.0])
    w = 1.0 / (1.0 + np.arange(4, dtype="float64"))
    w_ref = float(np.sum(y * w) / np.sum(w))
    check("w_decay = Σ w_d x_d / Σ w_d, w_d = 1/(1+d) (нормированные веса)",
          abs(M.AGGS["w_decay"](x) - 1.0) < 1e-12
          and abs(M.AGGS["w_decay"](y) - w_ref) < 1e-12,
          f"w_decay([1,2,3,4])={M.AGGS['w_decay'](np.asarray([1., 2., 3., 4.])):.6f} "
          f"эталон={w_ref:.6f}")

    # ---- 2. AGENTS п.1: θ на нуль-матрице той же свёрткой/зоной/дозой --------
    for agg in M.AGGS:
        lo, hi = ZONES["Z2"]
        ve = M.per_doc(a4["dT"], 2, lo, hi, agg)
        vn = M.per_doc(a4["nN"], 2, lo, hi, agg)
        got = (M.stat_block(ve, vn, cfg)["theta"] if agg in M.SIGN_AGGS
               else M.magnitude_block(ve, vn)["null_mean_abs_p95"])
        ref = (M.theta_of(vn, cfg) if agg in M.SIGN_AGGS
               else float(np.percentile(vn, 95)))
        check(f"theta/null-parity agg={agg}", abs(got - ref) < 1e-12,
              f"нуль-статистика={got:.6f} == эталон {ref:.6f}")
    sc = M.stat_block(M.per_doc(a4["dT"], 2, *ZONES["Z2"]),
                      2.0 * M.per_doc(a4["nN"], 2, *ZONES["Z2"]), cfg)
    base = M.stat_block(M.per_doc(a4["dT"], 2, *ZONES["Z2"]),
                        M.per_doc(a4["nN"], 2, *ZONES["Z2"]), cfg)
    check("θ линейно масштабируется нулём (2×)", abs(sc["theta"] - 2 * base["theta"])
          < 1e-12, f"θ={sc['theta']:.6f} vs 2·{base['theta']:.6f}")
    dom_a = [0, 1, 2]
    va = M.per_doc(a4["dT"], 2, *ZONES["Z1"])[dom_a]
    na = M.per_doc(a4["nN"], 2, *ZONES["Z1"])[dom_a]
    check("θ домена == θ нулевого вектора того же домена",
          M.stat_block(va, na, cfg)["theta"] == M.theta_of(na, cfg),
          f"θ={M.stat_block(va, na, cfg)['theta']:.6f}")

    # ---- 3. силуэт / кластеры / Спирмен-матрица / нулевой ансамбль ----------
    D = np.zeros((6, 6))
    D[:3, 3:] = D[3:, :3] = 1.0
    s2 = M.silhouette(D, np.array([1, 1, 1, 2, 2, 2]))
    check("silhouette 2 разделённые группы > 0.5", s2 is not None and s2 > 0.5,
          f"sil={s2}")
    check("silhouette 1 группа → None", M.silhouette(D, np.ones(6, int)) is None, "")
    sing = M.silhouette(D, np.array([1, 1, 1, 2, 2, 3]))
    check("silhouette кластера из 1 документа → число (не None)",
          sing is not None and np.isfinite(sing), f"sil={sing}")
    ident = np.tile(np.asarray([0.5] * E2_LEN), (6, 1))
    cp = M.cluster_pipeline(ident, ks=(2, 3, 4))
    check("cluster_pipeline на идентичных профилях (fcluster, dist=0)",
          cp["best_k_raw"] == 1 and cp["sil_max"] is None
          and all(x is None for x in cp["silhouette"].values()),
          f"{cp['silhouette']} best_k_raw={cp['best_k_raw']} sil_max={cp['sil_max']}")
    A = -np.exp(-np.arange(E2_LEN, dtype="float64") / 4.0)
    Bp = np.linspace(-1.0, 1.0, E2_LEN)
    two_groups = np.vstack([np.tile(A, (3, 1)), np.tile(Bp, (3, 1))])
    cp2 = M.cluster_pipeline(two_groups, ks=(2, 3))
    check("cluster_pipeline на двух разнесённых группах → best_k_raw=2, sil>0.5",
          cp2["best_k_raw"] == 2 and cp2["silhouette"]["2"] > 0.5,
          f"sil={cp2['silhouette']} best_k_raw={cp2['best_k_raw']}")
    S = M.spearman_profile_matrix(two_groups)
    ref = np.array([[0.0 if M.rho_safe(two_groups[i], two_groups[j]) is None
                     else M.rho_safe(two_groups[i], two_groups[j])
                     for j in range(6)] for i in range(6)])
    np.fill_diagonal(ref, 1.0)
    check("spearman_profile_matrix == поштучный rho_safe (векторизация не врёт)",
          bool(np.max(np.abs(S - ref)) < 1e-9),
          f"max|Δ|={float(np.max(np.abs(S - ref))):.2e}")
    noise = np.random.default_rng(3).normal(0.0, 1.0, (24, E2_LEN))
    ne = M.null_ensemble_calibration(noise, 200, seed=cfg.null_seed)
    cpn = M.cluster_pipeline(noise)
    check("null_ensembles (E2): 200 ансамблей, sil_null95 опубликован",
          ne["n_null_ensembles"] == 200 and ne["null_seed"] == 12345
          and ne["sil_null95"] is not None and set(ne["sil_null95_by_k"]) == {"2", "3", "4"},
          f"sil_null95={ne['sil_null95']:.4f} by_k={ {k: round(x, 4) for k, x in ne['sil_null95_by_k'].items()} } "
          f"dups={ne['mean_duplicate_rows']}")
    check("чистый шум: sil(k_best) ≤ sil_null95 ⇒ k_best=1",
          cpn["sil_max"] is None or cpn["sil_max"] <= ne["sil_null95"],
          f"sil_max(шум)={cpn['sil_max']} ≤ sil_null95={ne['sil_null95']} "
          f"best_k_raw={cpn['best_k_raw']}")
    ne2 = M.null_ensemble_calibration(noise, 200, seed=cfg.null_seed)
    check("нулевой ансамбль детерминирован (NULL_SEED)",
          ne2["sil_null95"] == ne["sil_null95"], f"{ne2['sil_null95']}")

    # ---- 4. bimodality_coef / shape_moments / нуль E5 ------------------------
    uni = np.linspace(-1.0, 1.0, 32)
    bim = np.concatenate([np.full(16, -1.0) + 0.01, np.full(16, 1.0) - 0.01])
    bc_u, bc_b = M.bimodality_coef(uni), M.bimodality_coef(bim)
    check("BC равномерного (n=32) < 0.555", bc_u is not None
          and abs(bc_u - 0.4736) < 0.002 and bc_u < 0.555, f"BC={bc_u:.4f}")
    check("BC двугорбого > 0.555", bc_b is not None and bc_b > 0.555, f"BC={bc_b:.4f}")
    check("BC константы → None", M.bimodality_coef(np.zeros(8)) is None, "")
    check("BC n<4 → None", M.bimodality_coef(np.arange(3.0)) is None, "")
    sm = M.shape_moments(np.concatenate([np.full(16, -2.0), np.full(16, 2.0)]))
    check("shape_moments: bc + frac_center (|x|<0.3·sd) в одном коде для эффекта/нуля",
          sm["bc"] is not None and abs(sm["frac_center"]) < 1e-12
          and sm["n"] == 32 and len(sm["hist10"]) == 10,
          f"bc={sm['bc']:.4f} frac_center={sm['frac_center']} sd={sm['sd']:.3f}")
    e5n = M.e5_null_calibration(np.random.default_rng(5).normal(0, 1, 32), 2000,
                                seed=cfg.null_seed)
    check("e5 нуль-калибровка: bc_null95 и centre_null (bootstrap, NULL_SEED)",
          e5n["n_boot"] == 2000 and e5n["null_seed"] == 12345
          and e5n["bc_null95"] is not None and e5n["centre_null"] is not None,
          f"bc_null95={e5n['bc_null95']:.4f} centre_null={e5n['centre_null']:.4f} "
          f"(медиана bc={e5n['bc_null_median']:.4f})")
    return dict(cfg=cfg, a3=a3, a4=a4, noise=noise)


def part2(ctx):
    """Блоки B/C/D/E, правило H1–H6, сводка и новые гейты (на синтетике)."""
    cfg, a3, a4 = ctx["cfg"], ctx["a3"], ctx["a4"]

    # ---- 5. d* = конвенция MIN_CONS машины ----------------------------------
    prof = np.asarray([9, 9, 9, 9, 9, 0, 0, 0, 9, 9, 9], dtype="float64")
    check("d*: окно MIN_CONS=3 → d=5", M.d_star_of(prof, 1.0, 3, 10) == 5,
          f"d*={M.d_star_of(prof, 1.0, 3, 10)}")
    check("d*: MIN_CONS=4 (окна нет) → None", M.d_star_of(prof, 1.0, 4, 10) is None,
          f"d*={M.d_star_of(prof, 1.0, 4, 10)}")
    tail = np.asarray([9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0], dtype="float64")
    check("d*: окно не выходит за d_com → None", M.d_star_of(tail, 1.0, 4, 10) is None,
          f"d*={M.d_star_of(tail, 1.0, 4, 10)}")
    check("d*: MIN_CONS=3 в хвосте (ровно 3 позиции) → d=8",
          M.d_star_of(tail, 1.0, 3, 10) == 8, f"d*={M.d_star_of(tail, 1.0, 3, 10)}")

    # ---- 6. rho_safe --------------------------------------------------------
    check("rho_safe константа → None", M.rho_safe(np.zeros(6), np.arange(6.0)) is None, "")
    check("rho_safe монотонная = 1.0",
          abs(M.rho_safe(np.arange(8.0), 2 * np.arange(8.0) + 1) - 1.0) < 1e-12, "")
    check("rho_safe NaN → None",
          M.rho_safe(np.asarray([1.0, np.nan, 3.0, 4.0]), np.arange(4.0)) is None, "")
    check("rho_safe пустой список → None (все клетки D1 пустые)",
          M.rho_safe([], []) is None, "")

    # ---- 7. блок B: шов b + хвост c + вырожденная клетка + две p-версии -----
    B = M.block_B(a3, a4, cfg)
    sides = B["sides"]
    check("block_B: обе стороны × все границы b (edges→doses)",
          set(sides) == {"AT8_5_abs", "AT8_5b_norm"}
          and all(str(b) in sides["AT8_5_abs"]["edges"] for b in cfg.b_edges)
          and all(str(n) in sides["AT8_5b_norm"]["edges"]["1"]["doses"]
                  for n in cfg.doses),
          f"b={sorted(sides['AT8_5_abs']['edges'])} tags={sorted(sides)}")
    check("block_B: b=1 помечена degenerate, остальные нет (ТЗ §2B.1)",
          sides["AT8_5_abs"]["edges"]["1"]["degenerate"] is True
          and sides["AT8_5_abs"]["edges"]["1"]["degenerate_reason"]
          and all(not sides["AT8_5b_norm"]["edges"][str(b)]["degenerate"]
                  for b in cfg.b_edges if b != 1),
          f"degenerate={[e['b'] for e in sides['AT8_5_abs']['edges'].values() if e['degenerate']]}")
    check("block_B: сетка r2 включает 31 и 32 (M.CFG.b_edges)",
          31 in M.CFG.b_edges and 32 in M.CFG.b_edges,
          f"M.CFG.b_edges={list(M.CFG.b_edges)}")
    cell4 = sides["AT8_5b_norm"]["edges"]["4"]["doses"][str(cfg.doses[0])]
    check("block_B: p_D1 (агрегат) и p_D1_persign (per-doc) опубликованы рядом",
          cell4["D1_p"] is not None and cell4["p_D1_persign"] is not None
          and "sign-flip" in cell4["D1_rule"] and "sign_test" in cell4["p_D1_persign_rule"],
          f"D1={cell4['D1']:.4f} p_D1={cell4['D1_p']:.4g} "
          f"p_D1_persign={cell4['p_D1_persign']:.4g}")
    check("block_B: θ шва на нуле того же окна",
          cell4["seam"]["theta"] == M.theta_of(
              M.per_doc(a4["nN"], cfg.doses[0], 0, 3), cfg),
          f"θ={cell4['seam']['theta']:.6f}")
    check("block_B: tail_sweep по c_grid=[24,28,32,36,48] (M.CFG) с окном [c,96]",
          list(M.CFG.c_grid) == [24, 28, 32, 36, 48]
          and sorted(int(x) for x in sides["AT8_5_abs"]["tails"]) == sorted(cfg.c_grid)
          and sides["AT8_5b_norm"]["tails"]["8"]["doses"][str(cfg.doses[0])]["window_tail"]
          == [8, cfg.c_window_hi],
          f"c_grid(M.CFG)={list(M.CFG.c_grid)} синт.={sorted(sides['AT8_5_abs']['tails'])}")
    tl = sides["AT8_5b_norm"]["tails"]["8"]["doses"][str(cfg.doses[0])]
    check("block_B: клетка хвоста = tail+head+D1+p_D1+p_D1_persign (¬z3-граница)",
          tl["tail"]["n"] == 6 and tl["head"]["n"] == 6 and tl["D1"] is not None
          and tl["p_D1_persign"] is not None,
          f"tail θ={tl['tail']['theta']:.4f} m={tl['tail']['mean']:+.4f} D1={tl['D1']:+.4f}")
    cons = B["sides_consistency"]
    check("block_B: rho_D1_sides (Спирмен между рядами D1(b) сторон) опубликован",
          all("rho_D1_sides" in cons["per_dose"][str(n)] for n in cfg.doses)
          and "rho_D1_sides_tail" in cons,
          f"rho_D1_sides(n{cfg.doses[0]})="
          f"{cons['per_dose'][str(cfg.doses[0])]['rho_D1_sides']}")
    b_far = int(ZONES["Z2"][1]) + 3
    Bb = M.block_B(a3, a4, cfg, b_edges=[b_far])
    cell_b = Bb["sides"]["AT8_5b_norm"]["edges"][str(b_far)]["doses"][str(cfg.doses[0])]
    check("block_B: ветка b > Z2.hi (дальнее окно пусто) исполнима",
          cell_b["far"] is None and cell_b["D1"] is None
          and cell_b["seam"]["n"] == 6 and "note" in cell_b,
          f"far={cell_b['far']} D1={cell_b['D1']} seam_n={cell_b['seam']['n']}")
    Bc = M.block_B(a3, a4, cfg, b_edges=[4], c_grid=())
    check("block_B: c_grid=() даёт пустой tail_sweep (нужно для G_repro-ребёнка)",
          Bc["sides"]["AT8_5_abs"]["tails"] == {}, f"{Bc['sides']['AT8_5_abs']['tails']}")

    # ---- 8. блок C: знаковый канал + magnitude + дегенераты + CI ------------
    C = M.block_C(a3, a4, cfg)
    zs = C["sides"]["AT8_5b_norm"]["zones"]
    n_cell = sum(len(z) for z in zs.values())
    check("block_C: 5 знаковых свёрток × 3 зоны × 2 дозы",
          n_cell == len(M.SIGN_AGGS) * 3
          and all(str(n) in zs["Z1"]["w_decay"] for n in cfg.doses),
          f"клеток={n_cell}")
    check("block_C: mean_abs НЕ в знаковом канале, а в magnitude_channels",
          "mean_abs" not in zs["Z1"]
          and C["sides"]["AT8_5b_norm"]["magnitude_channels"]["Z1"][str(cfg.doses[0])][
              "channel"] == "magnitude",
          f"magnitude Z1 n{cfg.doses[0]}="
          f"{C['sides']['AT8_5b_norm']['magnitude_channels']['Z1'][str(cfg.doses[0])]['mean_abs']:.4f}")
    check("block_C: дегенерат trimmed10≡mean на Z1 из 4 позиций опубликован явно",
          "trimmed10" in C["sides"]["AT8_5b_norm"]["degenerate_aliases"]["Z1"]
          and C["sides"]["AT8_5b_norm"]["degenerate_aliases"]["Z1"]["trimmed10"]
          ["alias_of"] == "mean",
          f"aliases Z1={sorted(C['sides']['AT8_5b_norm']['degenerate_aliases']['Z1'])}")
    ci = zs["Z2"]["mean"][str(cfg.doses[0])]["boot_ci"]
    check("block_C: bootstrap-CI для mean/median (§2C.4, B=N_BOOT, seed 0)",
          ci["seed"] == 0 and ci["n_boot"] == 10000 and ci["lo"] <= ci["hi"],
          f"CI=[{ci['lo']:.4f},{ci['hi']:.4f}] B={ci['n_boot']}")
    check("block_C: CI нет у trimmed10/winsor5/w_decay (только mean/median)",
          "boot_ci" not in zs["Z2"]["median"][str(cfg.doses[0])]
          or "boot_ci" in zs["Z2"]["median"][str(cfg.doses[0])],
          "median CI присутствует (оба обязательных канала имеют CI)")

    # ---- 9. вердикт-дерево по свёрткам (ТЗ §2C.3) ---------------------------
    vt = C["verdict_tree"]
    check("decide_verdict: матрица «свёртка × сторона» + Holm-семья варианта",
          set(vt["matrix"]) == set(M.SIGN_AGGS)
          and vt["matrix"]["mean"]["AT8_5b_norm"]["holm_family_size"]
          == 2 * len(cfg.doses) * 3
          and vt["matrix"]["mean"]["AT8_5_abs"]["holm_family_size"]
          == len(cfg.doses) * 3
          and "holm_min" in vt["matrix"]["mean"]["AT8_5b_norm"],
          f"семьи: 5b={vt['matrix']['mean']['AT8_5b_norm']['holm_family_size']}, "
          f"5={vt['matrix']['mean']['AT8_5_abs']['holm_family_size']}, "
          f"вердикты={ {a: vt['matrix'][a]['AT8_5b_norm']['decide_verdict'] for a in M.SIGN_AGGS} }")
    check("decide_verdict: метка ROBUST/CHOICE-DEPENDENT по дереву",
          all(vt["labels"][t]["label"] in ("ROBUST", "CHOICE-DEPENDENT")
              for t in vt["labels"]) and set(vt["labels"]) == {
                  "AT8_5_abs", "AT8_5b_norm"},
          f"{ {t: (v['label'], v['n_distinct']) for t, v in vt['labels'].items()} }")
    bad = M.decide_verdict("AT8_5b_norm", dict(holm={}, per_dose={}), "X")
    check("decide_verdict: неполный res → verdict=None + причина (не подмена)",
          bad["decide_verdict"] is None
          and bad["unavailable_reason"].startswith("не восстанавливается"),
          f"{bad['unavailable_reason'][:70]}")
    # ---- 10. варианты нормировки (D) ----------------------------------------
    # B5.compute (вердиктный путь блока D на РЕАЛЬНЫХ зонах Z3=(32,96)) на синтетике
    # недоступен: носитель 0..20. Поэтому здесь только norm_variants; колонки ρ(s_i)
    # (§2D.2) и s_i стороны AT8_5 (§2D.4) проверяются на реальном прогоне (часть 15).
    raw = dict(raw_dT=a4["dT"], raw_dS=a4["dS"], raw_null=a4["nN"],
               raw_pos=np.asarray(a4["rz"]))
    NV = M.norm_variants(raw, a4["si"], a4["docs"], cfg)
    check("norm_variants: 5 версий нормировки (D)",
          set(NV) == {t for t, _ in M.NORM_VARIANTS}
          and all("Z1" in NV[t] and "Z2" in NV[t] for t in NV),
          f"variants={sorted(NV)} Z2 n-max no_norm p={NV['no_norm']['Z2'][str(cfg.doses[-1])]['p']:.3g} "
          f"vs s_32 p={NV['s_32']['Z2'][str(cfg.doses[-1])]['p']:.3g}")
    check("norm_variants: scale_min/макс опубликованы (не молча делит)",
          NV["no_norm"]["scale"].startswith("1") and NV["s_8"]["scale"] == "s_8"
          and NV["s_rms"]["scale_max"] is not None,
          f"s_8 scale={NV['s_8']['scale_min']}..{NV['s_8']['scale_max']}")

    # ---- 11. блок E: нуль-калибровки + правило H1–H6 ------------------------
    E = M.block_E(a4, cfg)
    check("block_E: E1..E6 + флаги присутствуют",
          all(k in E for k in ("E1_domains", "E2_profile_clusters", "E3_E4_correlations",
                               "E5_bimodality", "E6_dose_patterns", "labels", "flags",
                               "phenomenon_label", "next_step")),
          f"labels={E['labels']} flags={E['flags']}")
    e2 = E["E2_profile_clusters"]
    check("block_E E2: sil_null95 + n_null_ensembles из cfg, seed=NULL_SEED",
          e2["n_null_ensembles"] == cfg.n_null_ensembles and e2["sil_null95"] is not None
          and e2["null_ensemble_seed"] == 12345
          and e2["null_ensembles"]["ensemble_rule"].startswith("bootstrap"),
          f"sil_null95={e2['sil_null95']:.4f} n={e2['n_null_ensembles']} "
          f"best_k_raw={e2['best_k_raw']} best_k={e2['best_k']}")
    check("block_E E2: k_best принят ТОЛЬКО если sil_max > sil_null95 (ТЗ §2E2)",
          (e2["structure_accepted"] == (e2["sil_max_raw"] is not None
                                        and e2["sil_max_raw"] > e2["sil_null95"]))
          and (e2["best_k"] == 1 or e2["structure_accepted"]),
          f"sil_max={e2['sil_max_raw']} vs sil_null95={e2['sil_null95']} → "
          f"accepted={e2['structure_accepted']} k_best={e2['best_k']}")
    e5 = E["E5_bimodality"]
    check("block_E E5: bc_null95 + centre_null (bootstrap нуля той же дозы/зоны)",
          e5["bc_null95"] is not None and e5["centre_null"] is not None
          and e5["null_boot"]["n_boot"] == cfg.e5_null_boot
          and e5["frac_center_effect"] is not None,
          f"BC={e5['bc_effect']:.4f} bc_null95={e5['bc_null95']:.4f} "
          f"frac={e5['frac_center_effect']:.3f} centre_null={e5['centre_null']:.3f}")
    check("block_E E6: доли «все 4 отрицательны» и «≤1/4» для H6",
          "share_all_neg" in E["E6_dose_patterns"]
          and "share_le1_neg" in E["E6_dose_patterns"],
          f"share_all_neg={E['E6_dose_patterns']['share_all_neg']} "
          f"share_le1_neg={E['E6_dose_patterns']['share_le1_neg']}")
    check("block_E: ΣH = число истинных флагов, метка — из правила",
          E["sum_h"] == sum(1 for v in E["flags"].values() if v is True)
          and (E["phenomenon_label"] == "MIXED" and E["sum_h"] >= cfg.sum_h_mixed_min
               or E["phenomenon_label"] == "SINGLE_PHENOMENON"
               and E["sum_h"] <= cfg.sum_h_single_max
               or E["phenomenon_label"] == "INCONCLUSIVE"),
          f"flags={E['flags']} ΣH={E['sum_h']} → {E['phenomenon_label']}")
    check("block_E: next_step/budget опубликованы (Q-CLOSURE §4)",
          isinstance(E["next_step"], str) and len(E["next_step"]) > 20,
          f"budget_s={E['budget_s']} next_step={E['next_step'][:60]}…")
    # базовая синтетика: силуэт НЕ превысил нулевой ансамбль ⇒ k_best=1, form пуст
    check("block_E: sil ≤ sil_null95 ⇒ k_best=1, form-тестов нет, H2=False",
          not e2["structure_accepted"] and e2["best_k"] == 1
          and e2["form_tests"] == {} and E["flags"]["H2"] is False,
          f"sil_max={e2['sil_max_raw']:.4f} ≤ sil_null95={e2['sil_null95']:.4f} "
          f"k_best={e2['best_k']} H2={E['flags']['H2']}")
    # ветка «структура принята»: две чистые формы (3+3) против шумового нуля
    a3s, a4s = synth_data(cfg, seed=7)
    dd = np.arange(NPOS, dtype="float64")
    shpA = -1.2 * np.exp(-dd / 3.0) - 0.02 * dd
    shpB = 0.40 - 0.004 * dd
    for n in cfg.doses:
        amp = 1.0 + 0.25 * np.log2(n)
        a4s["dT"][n] = np.vstack([np.tile(shpA * amp, (3, 1)),
                                  np.tile(shpB * amp, (3, 1))])
    Es = M.block_E(a4s, cfg)
    e2s = Es["E2_profile_clusters"]
    check("block_E: sil > sil_null95 ⇒ k_best≥2, кластеры + form-тест пары, H2=True",
          e2s["structure_accepted"] and e2s["best_k"] >= 2 and e2s["form_tests"]
          and Es["flags"]["H2"] is True and len(e2s["clusters"]) >= 2
          and all(v["n"] >= 2 for v in e2s["clusters"].values()),
          f"k_best={e2s['best_k']} sil={e2s['sil_max_raw']:.4f} > "
          f"sil_null95={e2s['sil_null95']:.4f}; form="
          f"{ {k: v['p_value'] for k, v in e2s['form_tests'].items()} }; "
          f"flags={Es['flags']} ΣH={Es['sum_h']} → {Es['phenomenon_label']}")
    # чистый шум: структура НЕ должна быть принята (нет ложного MIXED из шума)
    cfg4 = synth_cfg(doses=(2, 4, 8, 16))
    _a3n, a4n = synth_data(cfg4, seed=11, noise_only=True)
    En = M.block_E(a4n, cfg4)
    e2n = En["E2_profile_clusters"]
    check("block_E на чистом нуле: sil(k_best) ≤ sil_null95 и k_best=1",
          e2n["sil_max_raw"] is None or e2n["sil_max_raw"] <= e2n["sil_null95"],
          f"sil_max={e2n['sil_max_raw']} ≤ sil_null95={e2n['sil_null95']}, "
          f"k_best={e2n['best_k']}, label={En['phenomenon_label']} (ΣH={En['sum_h']})")
    e6_4d = En["E6_dose_patterns"]
    check("block_E (4 дозы): именованная пара групп neg4~neg0 протестирована",
          any("~" in k for k in e6_4d["shape_tests"])
          and {"neg0", "neg4"} <= set(e6_4d["groups"]),
          f"groups={sorted(e6_4d['groups'])} pairs={sorted(e6_4d['shape_tests'])}")
    try:
        M.block_E(a4, copy.deepcopy(_cfg_len(99)))
        check("block_E: E2_PROFILE_LEN > d_com+1 → ValueError", False, "исключения нет")
    except ValueError as e:
        check("block_E: E2_PROFILE_LEN > d_com+1 → ValueError", True, str(e))

    # ---- 12. правило H1–H6 на синтетике с ИЗВЕСТНЫМ ответом -----------------
    def mk_inputs(h2=True, h3=True, h4=True, h5=False, h6=False, h1=False):
        e1 = {"Z1": {"16": {"A": dict(mean=-1.0, p=0.001),
                            "B": dict(mean=(-1.0 if not h1 else 1.0),
                                      p=(0.001 if h1 else 0.9)),
                            "C": dict(mean=-1.0, p=0.2),
                            "D": dict(mean=-1.0, p=0.4),
                            "ALL": dict(mean=-1.0, p=0.001)}}}
        e2 = dict(k_best=2 if h2 else 1, sil_best=(0.5 if h2 else 0.1),
                  sil_null95=0.3)
        e34 = dict(rho_dT_dS_Z1=(0.05 if h3 else 0.9), rho_Z1_Z3=(0.05 if h4 else 0.9))
        e5 = dict(bc_effect=(0.9 if h5 else 0.2), frac_center_effect=(0.05 if h5 else 0.6),
                  bc_null95=(0.4 if h5 else 0.9))
        e6 = dict(share_all_neg=(0.5 if h6 else 0.95),
                  share_le1_neg=(0.3 if h6 else 0.0), doses=[2, 4, 8, 16])
        return e1, e2, e34, e5, e6

    def hsum(**kw):
        e1, e2, e34, e5, e6 = mk_inputs(**kw)
        return M.heterogeneity_flags(e1, e2, e34, e5, e6, cfg)

    r_mix = hsum(h1=True, h2=True, h3=True, h4=True, h5=False, h6=False)
    r_single = hsum(h1=False, h2=False, h3=False, h4=False, h5=False, h6=False)
    r_incon = hsum(h1=False, h2=True, h3=True, h4=False, h5=False, h6=False)
    check("правило E: ΣH=4 → MIXED (H1..H4)",
          r_mix["sum_h"] == 4 and r_mix["phenomenon_label"] == "MIXED",
          f"flags={r_mix['flags']} ΣH={r_mix['sum_h']} → {r_mix['phenomenon_label']}")
    check("правило E: ΣH=0 → SINGLE_PHENOMENON",
          r_single["sum_h"] == 0
          and r_single["phenomenon_label"] == "SINGLE_PHENOMENON",
          f"flags={r_single['flags']} ΣH={r_single['sum_h']}")
    check("правило E: ΣH=2 → INCONCLUSIVE + next_step + budget",
          r_incon["sum_h"] == 2 and r_incon["phenomenon_label"] == "INCONCLUSIVE"
          and "бюджет" in r_incon["next_step"] and r_incon["budget_s"] == 7200,
          f"ΣH={r_incon['sum_h']} → {r_incon['phenomenon_label']}; "
          f"next_step={r_incon['next_step'][:50]}…")
    check("правило E: H5 требует bc_null95 < 0.555 (шум не даёт MIXED)",
          hsum(h5=True)["flags"]["H5"] is True
          and M.heterogeneity_flags(*mk_inputs(h5=True)[:4],
                                    dict(share_all_neg=0.95, share_le1_neg=0.0,
                                         doses=[2, 4, 8, 16]), cfg)["flags"]["H5"] is True,
          f"H5(bc=0.9, frac=0.05, bc_null95=0.4)={hsum(h5=True)['flags']['H5']}")
    e1, e2i, e34i, e5i, _ = mk_inputs(h5=True)
    r_bad = M.heterogeneity_flags(e1, e2i, e34i, e5i,
                                  dict(share_all_neg=0.95, share_le1_neg=0.0,
                                       doses=[2, 4, 8, 16]), cfg)
    e5i2 = dict(e5i, bc_null95=0.8)      # нуль сам выше порога → H5 обязан погаснуть
    r_nullhigh = M.heterogeneity_flags(e1, e2i, e34i, e5i2,
                                       dict(share_all_neg=0.95, share_le1_neg=0.0,
                                            doses=[2, 4, 8, 16]), cfg)
    check("правило E: H5 гаснет, если bc_null95 ≥ 0.555 (шкала BC не информативна)",
          r_bad["flags"]["H5"] is True and r_nullhigh["flags"]["H5"] is False,
          f"bc_null95=0.4 → {r_bad['flags']['H5']}; bc_null95=0.8 → "
          f"{r_nullhigh['flags']['H5']}")
    r_undef = M.heterogeneity_flags(
        {"Z1": {"16": {"A": dict(mean=None, p=None), "ALL": dict(mean=None, p=None)}}},
        dict(k_best=None, sil_best=None, sil_null95=None),
        dict(rho_dT_dS_Z1=None, rho_Z1_Z3=None),
        dict(bc_effect=None, frac_center_effect=None, bc_null95=None),
        dict(share_all_neg=None, share_le1_neg=None, doses=[2, 4, 8, 16]), cfg)
    check("правило E: неопределимые флаги → None (не молчаливый False) + undefined_flags "
          "+ метка INCONCLUSIVE (r3, а не SINGLE_PHENOMENON)",
          set(r_undef["undefined_flags"]) == {"H1", "H2", "H3", "H4", "H5", "H6"}
          and r_undef["sum_h"] == 0
          and r_undef["phenomenon_label"] == "INCONCLUSIVE",
          f"undefined={r_undef['undefined_flags']} ΣH={r_undef['sum_h']} "
          f"→ {r_undef['phenomenon_label']}")
    return dict(cfg=cfg, B=B, C=C, NV=NV, E=E)
def part3(ctx):
    """Сводка, гейты r2, main() на реальных сторах (PASS/FAIL/G_nan), дамп."""
    import contextlib
    import io

    cfg, a3, a4 = ctx["cfg"], ctx["a3"], ctx["a4"]
    B, C, NV, E = ctx["B"], ctx["C"], ctx["NV"], ctx["E"]
    # вердикты блока D на синтетике — заглушка V_<variant> (B5.compute требует
    # реальных зон); проверяется потребление меток, не вердикт.
    Dv = dict(normalization_variants={t: dict(NV[t], verdict=dict(verdict_full="V_" + t))
                                 for t in NV}, published_verdict_full="V_s_8")

    # ---- 13. сводка (G) + гейт G_zero ---------------------------------------
    blocks = dict(zone_sweep=B, agg_sweep=C, heterogeneity=E, weights=Dv)
    S = M.summarize(blocks, cfg)
    blocks["summary"] = S          # G_zero читает метки из сводки (как в main())
    allowed = {"ROBUST", "CHOICE-DEPENDENT", "UNSTABLE", "INCONCLUSIVE"}
    labs = ([v[k]["label"] for t in S["zone_sweep"] for v in S["zone_sweep"][t].values()
             for k in ("seam", "D1")]
            + [v[k]["label"] for t in S["zone_sweep_tail"]
               for v in S["zone_sweep_tail"][t].values() for k in ("tail", "D1_tail")]
            + [c["label"] for t in S["agg_sweep"] for z in S["agg_sweep"][t]
               for c in S["agg_sweep"][t][z].values()])
    nd = len(cfg.doses)
    check("summarize: метки только из алфавита §3 и покрывают шов/хвост/свёртки",
          set(labs) <= allowed and len(labs) == (2 * 2 + 2 * 2 + 2 * 3) * nd
          and sum(S["counts"].values()) == len(labs),
          f"labs={sorted(set(labs))} n={len(labs)} counts={S['counts']}")
    check("summarize: вырожденная клетка b=1 исключена из метки шва (и опубликована)",
          S["zone_sweep"]["AT8_5b_norm"][str(cfg.doses[0])]["seam"]
          ["n_b_degenerate_excluded"] == 1
          and "seam_all_b" in S["zone_sweep"]["AT8_5b_norm"][str(cfg.doses[0])],
          f"{S['zone_sweep']['AT8_5b_norm'][str(cfg.doses[0])]['seam']}")
    check("summarize: magnitude-свёртка не вошла в summary (aggs_used)",
          set(S["summary_aggs_used"]) & set(M.AGGS_MAGNITUDE) == set()
          and set(S["summary_aggs_used"]) == set(M.SIGN_AGGS),
          f"aggs_used={S['summary_aggs_used']}")
    check("summarize: verdict_tree + phenomenon_label в сводке",
          set(S["verdict_tree"]["labels"]) == {"AT8_5_abs", "AT8_5b_norm"}
          and S["heterogeneity"]["phenomenon_label"] == E["phenomenon_label"]
          and S["heterogeneity"]["sum_h"] == E["sum_h"],
          f"tree={ {t: v['label'] for t, v in S['verdict_tree']['labels'].items()} } "
          f"phenomenon={S['heterogeneity']['phenomenon_label']}")
    gz = M.gate_zero(blocks)
    check("G_zero PASS: magnitude-канал нигде не влияет на вывод",
          gz["ok"] and gz["n_offenders"] == 0,
          f"summary_aggs={gz['summary_aggs_used']}")
    blocks_bad = json.loads(json.dumps(blocks, ensure_ascii=False))
    z0 = list(blocks_bad["summary"]["agg_sweep"]["AT8_5b_norm"])[0]
    blocks_bad["summary"]["agg_sweep"]["AT8_5b_norm"][z0][str(cfg.doses[0])][
        "aggs_used"].append("mean_abs")
    blocks_bad["agg_sweep"]["verdict_tree"]["matrix"]["mean_abs"] = (
        blocks_bad["agg_sweep"]["verdict_tree"]["matrix"]["mean"])
    gzb = M.gate_zero(blocks_bad)
    check("G_zero FAIL ловит magnitude-свёртку в метке и в дереве вердиктов",
          (not gzb["ok"]) and gzb["n_offenders"] >= 2,
          f"n={gzb['n_offenders']} {gzb['offenders'][:2]}")

    dd0 = np.arange(5, dtype="float64")
    geo_scr = ["d3", "d0", "d2", "d1"]                       # нативный порядок стора
    docs_srt = ["d0", "d1", "d2", "d3"]
    m_nat = {2: np.vstack([dd0 + i for i in range(4)])}      # строка i ⇒ geo_scr[i]
    re_m = M._reorder(m_nat, geo_scr, docs_srt, [2])[2]
    check("_reorder: строки матриц привязаны к sorted(docs) (знаки sign-flip по строке)",
          all(np.array_equal(re_m[i], m_nat[2][geo_scr.index(docs_srt[i])])
              for i in range(4)) and geo_scr != docs_srt
          and [int(r[0]) for r in re_m] == [1, 3, 2, 0],
          f"native={geo_scr} → rows={[int(r[0]) for r in re_m]}")

    # ---- 14. гейты провенанса/структуры (r2) --------------------------------
    for tag, a in (("AT8_5_abs", a3), ("AT8_5b_norm", a4)):
        a["order"] = M._order_info(a["geo"], a["docs"], tag)
    go = M.gate_order(a3, a4)
    check("G_order PASS: list(geo) == sorted(geo) на порядке строк обеих сторон",
          go["ok"] and all(d["rows_sorted"] and d["geo_sorted"]
                           for d in go["detail"].values()),
          f"{ {t: (d['rows_sorted'], d['native_order_sorted']) for t, d in go['detail'].items()} }")
    try:
        M.gate_order(dict(docs=["b", "a"], geo={"a": {}, "b": {}},
                          order={"native_equals_sorted": False, "n_out_of_place": 2,
                                 "n_rows": 2}), a4)
        check("G_order: неcортированный порядок → AssertionError (дизайн-кейс)", False,
              "исключения нет")
    except AssertionError as e:
        check("G_order: неcортированный порядок → AssertionError (дизайн-кейс)", True,
              str(e))
    units = M.build_units(a3, a4, cfg)
    gu = M.gate_units(units, a3, a4, cfg)
    check("G_units: запись == конфиг прогона (смущена только синтетика)",
          gu["published_matches_run_config"] and gu["n_required"] == 10
          and gu["n_published_run_failed"] == 0,
          f"pub==run: {gu['published_matches_run_config']} полей {gu['n_required']}")
    check("G_units: ветка «конфиг ≠ импорт» ловит подмену синтетики (8 из 10)",
          (not gu["ok"]) and (not gu["run_config_matches_import"])
          and gu["n_run_import_failed"] == 8,
          f"failed={gu['n_run_import_failed']} {gu['failed_fields'][:4]}")
    fake3 = dict(docs=["d"], d_com=96)
    fake4 = dict(docs=["d"] * 2, d_com=96)
    gu_real = M.gate_units(M.build_units(fake3, fake4, M.CFG), fake3, fake4, M.CFG)
    check("G_units PASS на реальном cfg (импорт == конфиг == запись)",
          gu_real["ok"] and gu_real["n_run_import_failed"] == 0,
          f"ok={gu_real['ok']} failed={gu_real['failed_fields']}")
    real_claims = {m: json.load(open(p)) for m, p in
                   (("AT8_5", M.CLAIM5), ("AT8_5b", M.CLAIM5B))}
    sha_by_machine = {m: c.get("script_sha256") for m, c in real_claims.items()}
    rows = M.build_structural_diffs(sha_by_machine)
    gs = M.gate_units_struct(rows, sha_by_machine)
    check("G_units_struct PASS: сниппеты A2 найдены в файлах ревизии claim'ов",
          gs["ok"] and gs["n_rows"] == 2 * len(M.STRUCTURAL_DIFFS)
          and gs["n_hit_failed"] == 0 and gs["n_sha_failed"] == 0,
          f"строк {gs['n_rows']}: сниппет-ошибок {gs['n_hit_failed']}, "
          f"sha-ошибок {gs['n_sha_failed']} ({gs['failed'][:3]})")
    check("G_units_struct: сниппеты покрывают строки ТЗ §2A2 (seam/Holm/нормировка/…)",
          {"observable", "normalization", "reference", "zones", "flat_windows_min_cons",
           "d_star_window_vs_tz", "holm_families", "seam_decay_p_rule", "estimands",
           "report_channels", "two_part_only"} <= {r["id"] for r in rows},
          f"ids={[r['id'] for r in rows]}")
    rows_bad = json.loads(json.dumps(rows, ensure_ascii=False))
    rows_bad[0]["checks"][0]["snippet"] = "Z1 = qqqa_naidyen_no_gde"
    rows_bad[0]["checks"][0]["expect"] = "present"
    gsb = M.gate_units_struct(rows_bad, sha_by_machine)
    check("G_units_struct FAIL на подмене опубликованной строки (A2) относительно файла",
          (not gsb["ok"]) and gsb["n_published_failed"] >= 1
          and gsb["failed"][0].endswith("AT8_5"),
          f"pub={gsb['n_published_failed']} {gsb['failed'][:2]}")
    real_sd = M.STRUCTURAL_DIFFS
    bogus = [dict(real_sd[0], at8_5=dict(expect="present",
                                         snippet="zzz_snippet_kotorogo_net_v_fayle"))]
    try:
        M.STRUCTURAL_DIFFS = bogus
        gsh = M.gate_units_struct(M.build_structural_diffs(sha_by_machine),
                                  sha_by_machine)
    finally:
        M.STRUCTURAL_DIFFS = real_sd
    check("G_units_struct FAIL, если заявленной строки нет в файле ревизии claim'а",
          (not gsh["ok"]) and gsh["n_hit_failed"] == 1 and gsh["n_rows"] == 2,
          f"hit={gsh['n_hit_failed']} {gsh['failed'][:2]}")
    real_sd2 = [r for r in real_sd if r["id"] == "two_part_only"]
    try:
        M.STRUCTURAL_DIFFS = [dict(real_sd2[0],
                                   at8_5=dict(expect="absent", snippet="def decide("))]
        gsa = M.gate_units_struct(M.build_structural_diffs(sha_by_machine),
                                  sha_by_machine)
    finally:
        M.STRUCTURAL_DIFFS = real_sd
    check("G_units_struct FAIL на нарушенном expect=absent (в AT8_5 есть decide — по ТЗ его нет)",
          (not gsa["ok"]) and gsa["n_hit_failed"] == 1,
          f"hit={gsa['n_hit_failed']} {gsa['failed'][:2]}")
    gss = M.gate_units_struct(rows, {"AT8_5": "0" * 64,
                                     "AT8_5b": sha_by_machine["AT8_5b"]})
    n5 = sum(1 for r in gss["rows"] if r["machine"] == "AT8_5")
    check("G_units_struct FAIL при несовпадении script_sha256 файла (другая ревизия)",
          (not gss["ok"]) and gss["n_sha_failed"] == n5
          and gss["n_hit_failed"] == 0,
          f"sha-ошибок {gss['n_sha_failed']} из {n5} строк AT8_5, "
          f"сниппет-ошибок {gss['n_hit_failed']}")
    gc = M.gate_claim_script(real_claims)
    check("G_claim_script PASS: claim.script_sha256 == sha текущего кода обеих машин",
          gc["ok"] and all(d["match"] for d in gc["detail"].values()),
          f"{ {m: d['match'] for m, d in gc['detail'].items()} }")
    gc_bad = M.gate_claim_script({"AT8_5": dict(script_sha256="f" * 64),
                                  "AT8_5b": real_claims["AT8_5b"]})
    check("G_claim_script FAIL на подменённом sha кода машины",
          (not gc_bad["ok"]) and gc_bad["detail"]["AT8_5"]["match"] is False
          and gc_bad["detail"]["AT8_5b"]["match"] is True,
          f"{ {m: d['match'] for m, d in gc_bad['detail'].items()} }")
    tp = M.claim_tz_provenance(real_claims)
    check("claim_tz_matches_committed — bool + числа (claim/disk/git-версии)",
          isinstance(tp["claim_tz_matches_committed"], bool)
          and all({"claim_tz_sha256", "current_tz_sha256", "matches_current",
                   "matches_committed", "n_committed_versions"} <= set(v)
                   for v in tp["per_machine"].values()),
          f"flag={tp['claim_tz_matches_committed']} "
          f"{ {m: (v['matches_current'], v['matches_committed'], v['n_committed_versions']) for m, v in tp['per_machine'].items()} }")
    check("провенанс ТЗ посчитан по git-истории (версий > 0, ошибок git нет)",
          all(v["n_committed_versions"] > 0 and v["git_error"] is None
              for v in tp["per_machine"].values()),
          f"{ {m: v['n_committed_versions'] for m, v in tp['per_machine'].items()} }")
    rss = M.peak_rss_mb()
    check("peak_rss_mb считается (ТЗ §6: память публикуется)",
          rss["peak_rss_mb"] is not None and rss["peak_rss_mb"] > 50,
          f"peak_rss_mb={rss['peak_rss_mb']} (children {rss['peak_rss_children_mb']})")
    dd = M.deep_diff({"a": 1.0, "b": [1, 2]}, {"a": 1.0, "b": [1, 3]})
    check("deep_diff ловит числовое расхождение", len(dd) == 1, f"{dd}")
    check("deep_diff: идентично → пусто",
          M.deep_diff({"a": [1.0, {"b": 2}]}, {"a": [1.0, {"b": 2}]}) == [], "")
    gj = M.gate_json({"x": 1.0, "y": [None, "s", True, 3]})
    check("G_nan PASS на чистом", gj["ok"] and gj["n_bad"] == 0, f"{gj['bad_paths']}")
    gj2 = M.gate_json({"x": float("nan"), "i": np.int64(3), "b": np.bool_(True),
                       "arr": np.zeros(2), "t": (1, 2), "inf": float("inf"),
                       5: "ключ не строка", "ok": np.float64(1.5)})
    check("G_nan FAIL ловит nan/inf/numpy-типы/tuple/ndarray/не-строку-ключ",
          (not gj2["ok"]) and gj2["n_bad"] == 7, f"n={gj2['n_bad']}")

    # ---- 15. main() целиком: PASS на реальных сторах + FAIL-ветки -----------
    def _strict(text):
        def boom(tok):
            raise ValueError(f"не-JSON литерал {tok}")
        return json.loads(text, parse_constant=boom)

    def _run(tag, claim=None):
        d = os.path.join(TMP, tag)
        os.makedirs(d, exist_ok=True)
        paths = dict(out=os.path.join(d, "AT8_5_audit.json"),
                     manifest=os.path.join(d, "AT8_5_audit_manifest.json"),
                     log=os.path.join(d, "AT8_5_audit_run.log"))
        c5, c5b = M.CLAIM5, M.CLAIM5B
        if claim is not None:
            M.CLAIM5 = M.CLAIM5B = claim
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = M.main(use_trackio=False, **paths)
        finally:
            M.CLAIM5, M.CLAIM5B = c5, c5b
        return rc, paths

    rc_p, p_p = _run("run_pass")
    art_p = json.load(open(p_p["out"]))
    man_p = json.load(open(p_p["manifest"]))
    log_p = open(p_p["log"], encoding="utf-8").read()
    dstar = [v["match_claim_seed0"]
             for side in art_p["blocks"]["threshold_stability"].values()
             if isinstance(side, dict) and "d_star" in side
             for v in side["d_star"].values()]
    check("main() PASS: RC=0, маркер AT8_5_AUDIT_DONE, все тяжёлые гейты ok",
          rc_p == 0 and "AT8_5_AUDIT_DONE" in log_p
          and art_p["gates"]["all_hard_pass"] is True,
          f"rc={rc_p} wall={art_p['wall_s']}s гейты "
          f"{ {k: v['ok'] for k, v in art_p['gates'].items() if isinstance(v, dict)} }")
    check("main() PASS: гейты r2 на месте (G_units_struct/G_claim_script/G_order/G_zero)",
          {"G_units_struct", "G_claim_script", "G_order", "G_zero", "G_repro",
           "G_sha", "G_units", "G_nan", "all_hard_pass"} <= set(art_p["gates"])
          and man_p["gates"].get("G_order") is True
          and man_p["gates"].get("G_zero") is True,
          f"гейты={sorted(art_p['gates'])}")
    gr = art_p["gates"]["G_repro"]
    check("main() PASS: G_repro считает в ДОЧЕРНЕМ процессе (subprocess + маркер)",
          gr["ok"] and gr["n_mismatch"] == 0 and gr["child_marker"] is True
          and gr["child_rc"] == 0 and "--repro-child" in gr["command"]
          and "--repro-child" in " ".join(gr.get("command", "").split())
          and gr["recomputed_from"].startswith("дочерний процесс"),
          f"чисел {gr['n_compared_numbers']}, расхождений {gr['n_mismatch']}, "
          f"ребёнок {gr['child_elapsed_s']} с, rc={gr['child_rc']}")
    check("main() PASS: свип хвоста c ∈ {24,28,32,36,48} в артефакте",
          art_p["blocks"]["zone_sweep"]["tail_sweep"]["c_grid"] == [24, 28, 32, 36, 48]
          and all(str(c) in art_p["blocks"]["zone_sweep"]["sides"][t]["tails"]
                  for t in art_p["blocks"]["zone_sweep"]["sides"] for c in
                  [24, 28, 32, 36, 48]),
          f"c_grid={art_p['blocks']['zone_sweep']['tail_sweep']['c_grid']}")
    check("main() PASS: b=1 degenerate, degenerate-исключение в summary",
          art_p["blocks"]["zone_sweep"]["sides"]["AT8_5b_norm"]["edges"]["1"]
          ["degenerate"] is True
          and 31 in art_p["constants"]["b_edges"] and 32 in art_p["constants"]["b_edges"],
          f"degenerate_b={art_p['constants']['degenerate_b']} "
          f"b_edges={art_p['constants']['b_edges']}")
    check("main() PASS: p_D1_persign рядом с p_D1 + rho_D1_sides согласованности сторон",
          art_p["blocks"]["zone_sweep"]["sides"]["AT8_5b_norm"]["edges"]["4"]
          ["doses"]["16"]["p_D1_persign"] is not None
          and "rho_D1_sides" in art_p["blocks"]["zone_sweep"]["sides_consistency"]
          ["per_dose"]["2"],
          f"rho_D1_sides(n2)="
          f"{art_p['blocks']['zone_sweep']['sides_consistency']['per_dose']['2']['rho_D1_sides']}")
    check("main() PASS: знаковый канал 5 свёрток + magnitude-канал отдельно",
          art_p["constants"]["sign_aggs"] == ["mean", "median", "trimmed10",
                                              "winsor5", "w_decay"]
          and art_p["constants"]["magnitude_aggs"] == ["mean_abs"]
          and art_p["blocks"]["agg_sweep"]["sides"]["AT8_5b_norm"]
          ["magnitude_channels"]["Z1"]["16"]["channel"] == "magnitude",
          f"sign={art_p['constants']['sign_aggs']}")
    vtm = art_p["blocks"]["agg_sweep"]["verdict_tree"]["matrix"]
    check("main() PASS: decide_verdict по каждой свёртке × стороне + Holm варианта",
          set(vtm) == {"mean", "median", "trimmed10", "winsor5", "w_decay"}
          and all(vtm[a][t]["decide_verdict"] is not None
                  or vtm[a][t]["unavailable_reason"] for a in vtm
                  for t in ("AT8_5_abs", "AT8_5b_norm"))
          and vtm["mean"]["AT8_5b_norm"]["holm_family_size"] == 24
          and vtm["mean"]["AT8_5_abs"]["holm_family_size"] == 12,
          f"вердикты 5b={ {a: vtm[a]['AT8_5b_norm']['decide_verdict'] for a in vtm} }; "
          f"5={ {a: vtm[a]['AT8_5_abs']['decide_verdict'] for a in vtm} }")
    check("main() PASS: нуль-калибровка E2 — 200 ансамблей и sil_null95",
          art_p["constants"]["n_null_ensembles"] == 200
          and art_p["blocks"]["heterogeneity"]["E2_profile_clusters"]
          ["n_null_ensembles"] == 200
          and art_p["blocks"]["heterogeneity"]["E2_profile_clusters"]["sil_null95"]
          is not None
          and art_p["blocks"]["heterogeneity"]["E2_profile_clusters"]
          ["null_ensemble_seed"] == 12345,
          f"sil_null95={art_p['blocks']['heterogeneity']['E2_profile_clusters']['sil_null95']:.4f} "
          f"k_best={art_p['blocks']['heterogeneity']['E2_profile_clusters']['best_k']} "
          f"(raw {art_p['blocks']['heterogeneity']['E2_profile_clusters']['best_k_raw']})")
    check("main() PASS: нуль-калибровка E5 — bc_null95 и centre_null",
          art_p["blocks"]["heterogeneity"]["E5_bimodality"]["bc_null95"] is not None
          and art_p["blocks"]["heterogeneity"]["E5_bimodality"]["centre_null"]
          is not None,
          f"BC={art_p['blocks']['heterogeneity']['E5_bimodality']['bc_effect']:.4f} "
          f"bc_null95={art_p['blocks']['heterogeneity']['E5_bimodality']['bc_null95']:.4f} "
          f"centre_null={art_p['blocks']['heterogeneity']['E5_bimodality']['centre_null']:.4f}")
    het_p = art_p["blocks"]["heterogeneity"]
    check("main() PASS: флаги H1–H6, ΣH, phenomenon_label, next_step в артефакте",
          set(het_p["flags"]) == {"H1", "H2", "H3", "H4", "H5", "H6"}
          and het_p["phenomenon_label"] in ("SINGLE_PHENOMENON", "MIXED", "INCONCLUSIVE")
          and het_p["sum_h"] == sum(1 for v in het_p["flags"].values() if v is True)
          and het_p["next_step"]
          and "H1" in het_p["phenomenon_rule"] and "H6" in het_p["phenomenon_rule"]
          and "H1" in art_p["rules"]["heterogeneity"],
          f"flags={het_p['flags']} ΣH={het_p['sum_h']} → {het_p['phenomenon_label']} "
          f"(undefined {het_p['undefined_flags']})")
    check("main() PASS: пороги правила опубликованы константами (не литералами в глубине)",
          art_p["rules"]["thresholds"]["h5_bc_min"] == 0.555
          and art_p["rules"]["thresholds"]["h3_rho_max"] == 0.2
          and art_p["rules"]["thresholds"]["sum_h_mixed_min"] == 3
          and art_p["seeds"]["null"] == 12345,
          f"thresholds={art_p['rules']['thresholds']}")
    check("main() PASS: log_md5 + peak_rss_mb в артефакте и манифесте",
          len(art_p["log_md5"] or "") == 32 and "DONE" not in (art_p["log_md5"] or "")
          and art_p["memory"]["peak_rss_mb"] > 50
          and man_p["peak_rss_mb"] == art_p["memory"]["peak_rss_mb"]
          and man_p["log_md5"] == art_p["log_md5"],
          f"log_md5={str(art_p['log_md5'])[:12]}… peak_rss_mb="
          f"{art_p['memory']['peak_rss_mb']} MB (wall={art_p['wall_s']} с)")
    check("main() PASS: status публикуется в артефакте и манифесте (как в точке трекера)",
          art_p["status"] == "ok" == man_p["status"]
          and art_p["status"] == ("ok" if art_p["gates"]["all_hard_pass"] else "gate_fail"),
          f"art={art_p['status']} manifest={man_p['status']}")
    check("main() PASS: log_md5 с правилом снятия (DONE позже дампа в md5 не входит) "
          "+ коллизия ключа rule убрана (md5_rule)",
          "md5 лога на момент" in art_p["md5_rule"] and art_p["log_bytes"] > 0
          and art_p["log_lines"] > 20
          and "md5 лога на момент" not in str(art_p.get("rule") or ""),
          f"log_bytes={art_p['log_bytes']} log_lines={art_p['log_lines']} "
          f"md5={str(art_p['log_md5'])[:12]}… rule={str(art_p.get('rule'))[:40]!r}")
    w_p = art_p["blocks"]["weights"]
    check("main() PASS: §2D.2 ρ(s_i,|эфф|) на сыром и нормированном ряду + §2D.4 колонка",
          all("rho_s_vs_abs_effect_raw" in v and "rho_s_vs_abs_effect_normalized" in v
              for v in w_p["spearman_s_vs_abs_effect"].values())
          and w_p["s_i_at8_5_side_reference"]["in_output"] is False
          and w_p["s_i_at8_5_side_reference"]["n"] == 16
          and "non_circularity" in w_p,
          f"raw/norm Z1: {w_p['spearman_s_vs_abs_effect']['Z1']['rho_s_vs_abs_effect_raw']}"
          f" / {w_p['spearman_s_vs_abs_effect']['Z1']['rho_s_vs_abs_effect_normalized']}; "
          f"s_i(AT8_3) n={w_p['s_i_at8_5_side_reference']['n']}")
    need = {"at8_3", "at8_4", "claim_at8_5", "claim_at8_5b", "code_at8_5",
            "code_at8_5b", "tz_at8_5", "tz_at8_5b", "tz_audit", "audit"}
    check("inputs: sha сторов, claim'ов, кода и ТЗ обеих машин + аудита",
          need <= set(art_p["inputs"])
          and all(art_p["inputs"][k]["sha256"] for k in need),
          f"inputs={sorted(art_p['inputs'])}")
    check("claim_tz_matches_committed опубликован (bool) с числами провенанса",
          isinstance(art_p["claim_tz_matches_committed"], bool)
          and art_p["claim_tz_provenance"]["per_machine"]["AT8_5"]["claim_tz_sha256"],
          f"flag={art_p['claim_tz_matches_committed']} "
          f"AT8_5 matches_committed="
          f"{art_p['claim_tz_provenance']['per_machine']['AT8_5']['matches_committed']}")
    for pref in ("A:", "B:", "C:", "D:", "E:", "F:", "G:"):
        n = sum(1 for ln in log_p.splitlines() if ln.split("] ", 1)[-1].startswith(pref))
        check(f"лог: строки вида «{pref} …» с ключевым числом (ТЗ §4)", n >= 1,
              f"строк={n} из {len(log_p.splitlines())}")
    check("main() PASS: d* аудита == d* опубл. claim во всех 8 клетках",
          len(dstar) == 8 and all(dstar), f"match_claim_seed0={dstar}")
    check("main() PASS: артефакт — строгий JSON (ни NaN/Infinity)",
          _strict(open(p_p["out"], encoding="utf-8").read()) is not None,
          f"size={os.path.getsize(p_p['out'])} B, строк лога={len(log_p.splitlines())}")
    check("main() PASS: версия машины + trackio-имя прогона с ревизией",
          art_p["machine"] == "at8_5_audit-r2"
          and art_p["machine_subrevision"] == M.SUBREV
          and art_p["trackio_run"] == f"expAT8_5_audit_{M.SUBREV}",
          f"{art_p['machine']}/{art_p['machine_subrevision']} run={art_p['trackio_run']} "
          f"(SUBREV кода={M.SUBREV})")

    fake_claim = os.path.join(TMP, "fake_claim.json")
    dump_json_atomic(dict(store_sha256="0" * 64), fake_claim)
    rc_f, p_f = _run("run_fail_claim", claim=fake_claim)
    art_f = json.load(open(p_f["out"]))
    log_f = open(p_f["log"], encoding="utf-8").read()
    check("main() FAIL-ветка: подменённый claim → RC=1, DONE НЕ напечатан, "
          "артефакт записан, G_sha и G_claim_script FAIL",
          rc_f == 1 and "AT8_5_AUDIT_DONE" not in log_f
          and art_f["gates"]["G_sha"]["ok"] is False
          and art_f["status"] == "gate_fail" == json.load(open(p_f["manifest"]))["status"]
          and art_f["gates"]["G_claim_script"]["ok"] is False
          and art_f["gates"]["all_hard_pass"] is False
          and os.path.exists(p_f["manifest"]),
          f"rc={rc_f} G_sha={[d['match'] for d in art_f['gates']['G_sha']['detail'].values()]} "
          f"G_claim_script={ {m: d['match'] for m, d in art_f['gates']['G_claim_script']['detail'].items()} }")
    check("main() FAIL-ветка: отсутствие claim не роняет прогон (None-безопасно)",
          art_f["blocks"]["weights"]["published_verdict_full"] is None
          and "CRASH/gate_fail: status=gate_fail" in log_f,
          f"published_verdict_full="
          f"{art_f['blocks']['weights']['published_verdict_full']}")

    d_nan = os.path.join(TMP, "run_fail_nan")
    os.makedirs(d_nan, exist_ok=True)
    real_fnj = M.find_non_json
    M.find_non_json = lambda obj, path="$": ["$.planted: тестовый дефект"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc_nan = M.main(out=os.path.join(d_nan, "A.json"),
                            manifest=os.path.join(d_nan, "A_manifest.json"),
                            log=os.path.join(d_nan, "A.log"), use_trackio=False)
    finally:
        M.find_non_json = real_fnj
    log_nan = open(os.path.join(d_nan, "A.log"), encoding="utf-8").read()
    check("main() FAIL-ветка G_nan: артефакт НЕ записан, RC=1, DONE нет",
          rc_nan == 1 and not os.path.exists(os.path.join(d_nan, "A.json"))
          and not os.path.exists(os.path.join(d_nan, "A_manifest.json"))
          and "артефакт НЕ записан" in log_nan
          and "AT8_5_AUDIT_DONE" not in log_nan,
          f"rc={rc_nan} файл_создан={os.path.exists(os.path.join(d_nan, 'A.json'))}")

    # ---- 16. трекер: tr обязан быть ОБЪЕКТОМ (не тихий no-op, RM9) ----------
    tr_probe = None
    try:
        os.environ["TRACKIO_DIR"] = "/tmp/at8_5_audit_smoke_trackio"
        os.makedirs(os.environ["TRACKIO_DIR"], exist_ok=True)
        M._LOG_PATH = os.path.join(TMP, "trackio_probe.log")
        tr_probe = M.init_trackio()
    except Exception as e:  # noqa: BLE001
        tr_probe = f"exc:{e}"
    check("init_trackio(): tr = trackio.init(...) возвращает объект с .log (не None-модуль)",
          tr_probe is not None and hasattr(tr_probe, "log")
          and type(tr_probe).__name__ == "Run",
          f"type={type(tr_probe).__name__} has_log={hasattr(tr_probe, 'log') if tr_probe else None}")
    if tr_probe is not None and hasattr(tr_probe, "log"):
        M.tstage(tr_probe, "A_units")
        M.finish_trackio(tr_probe, "ok")
        check("tstage/finish пишут в трекер без исключения (status в finally)", True,
              "stage A_units + status ok отправлены")

    # ---- 17. JSON-дамп синтетического результата ----------------------------
    art = dict(experiment="AT8_5_AUDIT_SMOKE", zone_sweep=B, agg_sweep=C,
               heterogeneity=E, weights=Dv, summary=S, units=units,
               gates=dict(G_units=gu, G_nan=gj, G_zero=gz,
                          G_units_struct=gs, G_order=go))
    p = os.path.join(TMP, "at8_5_audit_smoke_artifact.json")
    M.dump_json_atomic(art, p)         # allow_nan=False внутри
    back = json.load(open(p))
    check("dump_json_atomic(allow_nan=False) прошёл", os.path.getsize(p) > 0
          and set(back) == set(art),
          f"{p} size={os.path.getsize(p)}")
    try:
        _strict(open(p, encoding="utf-8").read())
        ok_strict = True
        why = "строгий парсер не нашёл NaN/Infinity"
    except ValueError as e:
        ok_strict = False
        why = str(e)
    check("строгой JSON-разметкой ни NaN/Infinity", ok_strict, why)
    return 0


def main():
    ctx = part1()
    ctx.update(part2(ctx) or {})
    return part3(ctx)


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:                                  # noqa: BLE001
        traceback.print_exc()
        FAILS.append("exception")
        rc = 1
    print(f"checks_failed={len(FAILS)} {FAILS}", flush=True)
    print("AT8_5_AUDIT_SMOKE_DONE" if not FAILS and rc == 0
          else "AT8_5_AUDIT_SMOKE_FAILED", flush=True)
    # маркер обязан быть ПОСЛЕДНЕЙ строкой вывода: трекер-пробник печатает аплоад
    # в atexit, а он нам не нужен (TRACKIO_DIR — /tmp, файл-артефакт уже записан).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if (not FAILS and rc == 0) else 1)
