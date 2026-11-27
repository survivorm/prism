#!/usr/bin/env python3
"""AT2e: программная сводка артефакта (TZ r6, ревью r6: «сводку прогона
генерировать функцией, не прозой»; ревью r7: выигрыши подъёма — из функции,
N2 — единый критерий verify["mode"], явные скобки, метка состояния gnorm).

Читает at2e_s1_r*.json и выдаёт (stdout + JSON):
  1. run_summary  — счётчики вердиктов, docs_found, pos_spec-n, глобальный
     вердикт + контрфактуалы (что не хватает до каждой глобальной метки);
  2. linear_gate_decomp — по каждому NOT_TESTABLE: КАКОЙ под-гейт упал
     (единый критерий: verify["mode"] ∈ {normal, denom_below_floor}),
     κ-статистики по всем k (сырые s_k — БЕЗ шумовой классификации: S_floor,k
     в артефакте r3 отсутствует — measure_floor сохраняет только q(k=0);
     самокалибруемый запас — только в r4, TZ r6 п.4), linear_ok_pre_U1
     (пересчёт ЛИНЕЙНОГО гейта L1+L2 без κ-конъюнкции; не «клетка прошла бы»);
  3. ascent_table — 16 клеток: t/t'-подъёмы (converged, stop, gnorm — на
     состоянии стопа / ПОСЛЕДНИЙ ИЗМЕРЕННЫЙ для не-сошедшихся), gain_t /
     gain_tprime (λ(v*)/λ(v0) — собственный выигрыш подъёма), gain_1st_step,
     needed_tprime = gap/GAP_MARGIN (требуемый множитель: >1 — подъём нужен;
     <1 — уже pass с запасом), pencil/λ(v*) (Rayleigh-Ritz-сертификат),
     n_traj_t (принятые шаги, r6.2), v0_pencil_used (r6.2), 1d gap,
     ratio_tprime_to_tstar = 1/gap = λ(v*_{t′};t′)/λ(v*;t′), stop_iter_tprime;
  4. run_summary: global_under_r6_tree (единая функция _global_r6 с
     контрфактуалами, r6.2), gaps_to_labels.blockers, tprime_fix_monotonicity
     (t'-фикс монотонен — только добавляет кандидатов); recovery_fallback_check (N1: fallback-правило 100 калибровано под
     первичный a_lo=3e-4; recovery a_lo=1e-4 ⇒ margin/9 — кто бы умер),
     counterfactuals CF1/CF2 (TZ r6.2 (г): два непротиворечивых правила,
     disk-only; заменяет r5 kappa_scope_counterfactual — commit-ный
     не реконструируется), tprime_gain_margin (мин полный gain_tprime / макс
     needed_tprime — 2.997 из r7 как машина-поле);
  6. r10 R2/R3: ВСЕ диагностические циклы (mono, recovery_fallback_check,
     counterfactuals, tprime_gain_margin, ascent_not_converged_n,
     tprime_early_stop_n, per_cell, linear_gate_decomp, ascent_table) —
     primary-only (cells_p): r3 no-op, r4 — recovery-записи не попадают в
     поля с primary-семантикой; n_recovery_cells + global_recovery —
     машинная видимость фильтра. unresolved_k → flagged_k (R3: «unresolved»
     — классификация, которой нет без S_floor; статус целей — верхняя
     граница, не утверждение).
  7. r6.2 (TZ r6.2 (д)): summary-дополнения (disk-only, 0 форвардов):
     null_stage1b (null-блок: verdict/eps0/ε-share/λ-ratio/q_t/floor per
     док — headline ARCHITECTURE подкреплён машинно), recovery_block
     (primary/recovery fail_cause + fallback-диагностика +
     fallback_applied_to_recovery=false), verify_blocks (verify по ВСЕМ
     первичным клеткам), kappa_s_per_k_all (per-k s_k по всем клеткам),
     t_ascent_n_traj (принятые шаги).
  8. r6.4 (TZ r6.4 (а)/(б)): pos_robustness (cos = |v*(t)ᵀv*(t′)|, gate 0.95
     PROVISIONAL) + effort_test (gap < gap_null.p50, 0 ф.-э.).
  9. r6.5 (TZ r6.5 (б)/(в), disk-only, 0 ф.-э.): sham_fpr (per-cell A_Q/
     cos_Q/A_real/max_A_sham + global cos_gate_r65 [GLOBAL p90] + A_Q-
     распределение + H1-check: A_Q=0 для всех клеток ⇒ v* не special, H₁ не
     подтверждено) + qfut (per-cell qfut_pct + would_be_qfut_co + насыщение)
     — оба report-only (драйвером r6.6+).

Использование:
    python3 experiments/at2/at2e_artifact_summary.py <путь к артефакту.json>
"""
import json
import sys
import numpy as np  # TZ r6.4 (а): pos_robustness (dot произведение сохранённых векторов)

GAP_MARGIN = 0.3          # TZ §3.11: 1d pass при gap = λ(v*;t')/λ(v*_t';t') <= 0.3
A_HI_REL = 1e-3           # AT2e.py L97: a_hi = 1e-3*||h_t|| (для t': a_p = 1e-3*||h_t'||)
L1_MAX = 0.10             # TZ §3.5: L1 <= 0.10
L2_MIN, L2_MAX = 1.9, 2.1  # TZ §3.5: 1.9 <= L2 <= 2.1
KAPPA_ABS = 0.5           # TZ §3.5: flag при |2κ-q|/max(q,floor) > 0.5
S_FLOOR_NOISE = 3.0       # TZ r6.2 (б): решательный s_k > 0.5 И s_k > 3·S_floor,k·floor/max(q_k,floor)
R_D_SYS = 6.75            # TZ r6.3 (к): a-scale порог (геом. середина полос 4.1/11.1)
FLOOR_FACTOR = 10         # TZ §3.9: denom-гейты 10*floor
KAPPA_WINDOW = {1, 2, 4, 8}   # M2 (р8): K1∪K2 — только эти k блокируют
RECOVERY_ALO2 = (1e-4 / 3e-4) ** 2  # r9 N1: (a_lo_recovery/a_lo_primary)² = 1/9
FALLBACK_TOL = 100.0      # TZ r5.2 F3: median q_t(a_lo)/floor < 100 → NOT_TESTABLE
TAU_STRS = ("0.001", "0.01", "0.05")  # str(t) для t in TAUS=(1e-3, 1e-2, 5e-2)


def _lam_k1(qd, a, eps0, tau=1e-2):
    """λ^{K1}(v) = 2*qbar_K1/(q0 + a^2*tau*eps0) — тот же объект, что в ascent()
    (K1 = (1,2) — AT2e.py L106; ключи qd — str(k))."""
    K1 = (1, 2)  # AT2e.py: K1 = (1, 2), K2 = (4, 8)
    qd = {int(k): v for k, v in qd.items()}
    return float(2.0 * sum(qd[k] for k in K1) / len(K1)
                 / (qd[0] + a * a * tau * eps0))


def _stop_info(a):
    """(gnorm, n_iters, converged, gnorm_at). gnorm_at — состояние, в котором
    измерен ‖g‖: ранний стоп — состояние стопа (v0 при стопе на i=1);
    8 итераций — ПОСЛЕДНИЙ ИЗМЕРЕННЫЙ ‖g(v_{n-1})‖ (на v* градиента нет —
    финальный проход FD-only), т.е. power-лимит, не «на v*»."""
    if a["ascent_converged"]:
        it = a["early_stop_iter"]
        g = a["v0_recheck"]["gnorm"] if it == 1 else a["traj"][it - 2]["gnorm"]
        return g, it, True, "v_stop"
    last = [r for r in a["traj"] if "gnorm" in r]
    return last[-1]["gnorm"], len(a["traj"]), False, "v_last_measured"


def _s_k_of(c):
    """Per-k s_k при a_hi из артефакта (q_k, κ_k, floor). None — rec_min (нет пробы)."""
    per = (c["verify"].get("per_amp") or {}).get("a_hi") or {}
    if "kappa" not in per or "q" not in per:
        return None
    fq = c["floor"]["used"]
    return {k: abs(2.0 * per["kappa"][str(k)] - per["q"][str(k)])
            / max(per["q"][str(k)], fq) for k in range(9)}


def _s_floor_of(c):
    """Per-k S_floor из артефакта (r4+). None — r3 / rec_min."""
    sf = c["verify"].get("s_floor") or {}
    if "per_k" not in sf:
        return None
    return [float(x) for x in sf["per_k"]]


def _cf_block_r3(c):
    """CF1 (TZ r6.2 (г)): r3-правило + M2-окно — блок ⟺ ∃k ∈ {1,2,4,8}: s_k > 0.5.
    «Без S_floor-шумового разрешения». None — s_k недоступно (rec_min)."""
    s = _s_k_of(c)
    if s is None:
        return None
    return bool(any(s[k] > KAPPA_ABS for k in KAPPA_WINDOW))


def _cf_block_emp(c):
    """CF2 (TZ r6.2 (г)): без аналитической ветки (r4/r6.2-правило на данных стора):
    блок ⟺ ∃k ∈ окно: s_k > 0.5 И s_k > 3·S_floor,k·floor/max(q_k,floor). None —
    S_floor недоступно (r3-артефакт). Для r5-стора S_floor — a_floor max-18 (из
    стора, заведомо завышенный) — исход калиброво-зависим (TZ r6.2 (в))."""
    s = _s_k_of(c)
    sf = _s_floor_of(c)
    if s is None or sf is None:
        return None
    per = c["verify"]["per_amp"]["a_hi"]
    fq = c["floor"]["used"]
    for k in KAPPA_WINDOW:
        if s[k] > KAPPA_ABS and s[k] > S_FLOOR_NOISE * sf[k] * fq / max(per["q"][str(k)], fq):
            return True
    return False


def _cf_block_r63(c):
    """CF2 r6.3 (TZ r6.3 (к)): a-scale дискриминатор — блок ⟺ ∃k ∈ окно:
    s_hi,k > 0.5 И r_D,k = D_hi/k/max(D_lo,k, floor) >= 6.75. D_k(a) = |2κ_k(a)−q_k(a)|
    из per_amp обеих амплитуд (0 доп. форвардов). S_floor не используется (структурно
    не шумовая шкала s_k — въедливый аудит r6 §4). None — per_amp неполно (r3)."""
    per_amp = c["verify"].get("per_amp") or {}
    lo, hi = per_amp.get("a_lo") or {}, per_amp.get("a_hi") or {}
    if "kappa" not in hi or "q" not in hi or "kappa" not in lo or "q" not in lo:
        return None
    fq = c["floor"]["used"]
    for k in KAPPA_WINDOW:
        D_lo = abs(2.0 * lo["kappa"][str(k)] - lo["q"][str(k)])
        D_hi = abs(2.0 * hi["kappa"][str(k)] - hi["q"][str(k)])
        s_hi = D_hi / max(hi["q"][str(k)], fq)
        r_d = D_hi / max(D_lo, fq)
        if s_hi > KAPPA_ABS and r_d >= R_D_SYS:
            return True
    return False


def _global_r6(n_found_sho, n_found, docs, n_pg, n_red, n_dw, n_ok8):
    """r6-дерево (р7 п.3 + TZ r6 §5) — единая функция для run_summary и
    контрфактуалов (TZ r6.2 (г): headline под каждым правилом)."""
    if n_found_sho >= 4 and n_found >= 2 and len(docs) >= 2:
        return "SCRATCHPAD_CANDIDATE"
    if n_found_sho >= 1 and n_found >= 1 and len(docs) >= 1:
        return "SUB_THRESHOLD_FOUND"
    if n_found_sho == 0 and n_pg >= 8:
        return "POSITION_GENERIC_DOMINANT"
    if n_found_sho == 0 and n_red >= 8:
        return "REDUNDANT_DOMINANT"
    if n_found_sho == 0 and n_dw >= 8:
        return "DEAD_WEIGHT"
    if n_found_sho == 0 and n_ok8 >= 8 and n_pg < 8 and n_red < 8:
        return "NOT_FOUND_IN_SUBSPACE"
    return "NOT_RESOLVED"


def _verdict_krule(c, block_fn):
    """r6.2 (TZ r6.2 (г)): вердикт клетки при произвольном κ-блокирующем правиле
    (disk-only контрфактуал). block_fn(c) -> True/False/None (None — правило не
    применимо к клетке → κ-гейт считается пройденным, как rec_min-ветка). Всё
    остальное идентично cell_verdict (тот же приоритет, те же гейты)."""
    v = c["verify"]
    lin = v["linear"]
    blk = block_fn(c)
    kappa_ok = not bool(blk) if blk is not None else True
    if v["mode"] == "normal":
        l12 = (lin["L1"] is not None and lin["L1"] <= L1_MAX
               and L2_MIN <= lin["L2"] <= L2_MAX)
    else:
        # dead_response (rec_min) — L1_num/L2_num отсутствуют
        l12 = (lin.get("L1_num") is not None and lin.get("L1_num") <= L1_MAX
               and L2_MIN <= lin.get("L2_num") <= L2_MAX)
    lin_ok = bool(l12 and kappa_ok)
    s1d = c.get("stage1d")
    if (not lin_ok or not v["denom_gate_cell"] or not v["companion_ok"]
            or v.get("fallback_grid_triggered")
            or (s1d and s1d["test_guard"])):
        return "NOT_TESTABLE"
    rank1_k1 = sum(1 for tau in TAU_STRS if c["rank"]["K1"][tau] == 1)
    rank1_k2 = sum(1 for tau in TAU_STRS if c["rank"]["K2"][tau] == 1)
    rho = v["rho"]
    signature = bool((rho is not None and c["rho_ref_p90"] is not None
                      and rho > c["rho_ref_p90"])
                     or (not v["denom_gate_vstar"]))
    is_1d = bool(c.get("pos_spec") is not None and rank1_k1 >= 2 and signature)
    if is_1d:
        if not c["pos_spec"]["screen_ok"]:
            return "POSITION_GENERIC"  # early-exit, 1d не гоняется
        if s1d["gate"]["pass"]:
            return "FOUND" if rank1_k2 >= 2 else "SHORT_HORIZON_ONLY"
        return "POSITION_GENERIC"
    if (rank1_k1 >= 2 and v["denom_gate_vstar"]
            and c["rho_rank"] is not None
            and c["rho_ref_p10"] <= c["rho_rank"] <= c["rho_ref_p90"]):
        return "REDUNDANT"
    return "NOT_FOUND"


def _cf_summary(cells_p, block_fn, rule):
    """Контрфактуал: изменения вердиктов + счётчики + headline под правилом
    (TZ r6.2 (г): оба контрфактуала публикуются; r6.1-контрфактуал с багом
    (len(cells)/смешение правил) заменён)."""
    vs = [_verdict_krule(c, block_fn) for c in cells_p]
    found = [i for i, x in enumerate(vs) if x == "FOUND"]
    sho = [i for i, x in enumerate(vs) if x == "SHORT_HORIZON_ONLY"]
    docs = sorted({cells_p[i]["doc"] for i in found + sho})
    n_dw = sum(1 for i, c in enumerate(cells_p)
               if (c["verify"]["per_amp"]["a_hi"]["q"]["0"]
                   <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["verify"]["per_amp"]["a_hi"]["qbar_fut"]
                   <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qt_ahi_max"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qbar_fut_max"] <= FLOOR_FACTOR * c["floor"]["used"]))
    n_ok8 = sum(1 for i, c in enumerate(cells_p)
                if c["verify"]["denom_gate_cell"] and c["verify"]["companion_ok"]
                and vs[i] != "NOT_TESTABLE")
    changes = {}
    for i, c in enumerate(cells_p):
        if vs[i] != c["verdict"]:
            changes[f"c{c['cell_id']}"] = {"old": c["verdict"], "new": vs[i]}
    counts = {
        "n_found": len(found),
        "n_sho": len(sho),
        "n_not_testable": sum(1 for x in vs if x == "NOT_TESTABLE"),
        "n_pg": sum(1 for x in vs if x == "POSITION_GENERIC"),
        "n_red": sum(1 for x in vs if x == "REDUNDANT"),
    }
    return {
        "rule": rule,
        "changes": changes,
        "unchanged_n": len(cells_p) - len(changes),  # r5-баг len(cells) устранён
        "counts": counts,
        "n_found_sho": len(found) + len(sho),
        "docs_found": docs,
        "headline": _global_r6(len(found) + len(sho), len(found), docs,
                               counts["n_pg"], counts["n_red"], n_dw, n_ok8),
    }


def _null_stage1b_block(d):
    """TZ r6.2 (д-1): null-блок (stage1b) — per null-клетка: verdict, eps0,
    ε-share τ=0.01 a_hi (null vs trained по тому же (doc, L12, t32)), λ_K1
    (trained/null), q_t/floor (response-floor: отклик null НЕ в шумовом поле),
    stage1b-verdict + seed_null. Headline ARCHITECTURE подкреплён машинно."""
    s1b = d.get("stage1b")
    if not s1b or "cells" not in s1b:
        return None
    trained = {c["doc"]: c for c in d["cells"]
               if c.get("amplitude_grid", "primary") == "primary"
               and c["L"] == 12 and c["t"] == 32}
    out = {"seed_null": s1b.get("seed_null"), "n_cells": s1b.get("n_cells"),
           "stage1b_verdict": s1b.get("verdict"),
           "final": d["verdicts"].get("final"), "cells": {}}
    for c in s1b["cells"]:
        per = c["verify"]["per_amp"]["a_hi"]
        tr = trained.get(c["doc"])
        tr_per = tr["verify"]["per_amp"]["a_hi"] if tr else None
        lam_n = per["lambda_K1_tau"]["0.01"]
        out["cells"][c["doc"]] = {
            "cell_id": c["cell_id"],
            "verdict": c["verdict"],
            "mode": c["verify"]["mode"],
            "eps0": c["eps0"],
            "eps_share_tau01_a_hi": per["denom_eps_share_tau"]["0.01"],
            "eps_share_trained": (tr_per["denom_eps_share_tau"]["0.01"]
                                  if tr_per else None),
            "lambda_K1_trained": (tr_per["lambda_K1_tau"]["0.01"]
                                  if tr_per else None),
            "lambda_K1_null": lam_n,
            "lambda_ratio_trained_vs_null": (tr_per["lambda_K1_tau"]["0.01"] / lam_n
                                             if tr_per and lam_n > 0 else None),
            "q_t_over_floor": per["q"]["0"] / c["floor"]["used"],
        }
    return out


def _recovery_block(d):
    """TZ r6.2 (д-2): recovery-блок — per клетка: primary fail_cause, recovery
    fail_cause/L1/L2, would_trigger_fallback_100 (диагностика),
    fallback_applied_to_recovery = False (r9 N1: fallback-правило только
    первичная сетка — c4/c13 (67.6/44.3 < 100) убиты были бы арифметикой без
    фикса; их NT — genuine-линейные/κ-провалы recovery-сетки)."""
    cells = d["cells"]
    prim = {c["cell_id"]: c for c in cells
            if c.get("amplitude_grid", "primary") == "primary"}
    recs = [c for c in cells if c.get("amplitude_grid") == "recovery"]
    if not recs:
        return None
    out = {"fallback_applied_to_recovery": False,  # r9 N1: константа правила
           "cells": {}}
    for c in recs:
        p = prim.get(c["cell_id"])
        pl = p["verify"]["linear"] if p else {}
        rl = c["verify"]["linear"]
        margin = c["b0_qt_alo_median"] / c["floor"]["used"]
        out["cells"][f"c{c['cell_id']}"] = {
            "doc": c["doc"],
            "primary_verdict": p["verdict"] if p else None,
            "primary_fail_cause": pl.get("fail_cause"),
            "recovery_verdict": c["verdict"],
            "recovery_mode": c["verify"]["mode"],
            "recovery_fail_cause": rl.get("fail_cause"),
            "recovery_linear_ok": rl.get("ok"),
            "recovery_L1": rl.get("L1", rl.get("L1_num")),
            "recovery_L2": rl.get("L2", rl.get("L2_num")),
            "recovery_margin_median_qt_alo_over_floor": margin,
            "would_trigger_fallback_100_at_recovery":
                bool(margin < FALLBACK_TOL),
        }
    return out


def _verify_blocks(cells_p):
    """TZ r6.2 (д-3): verify (linear + κ-поля) по ВСЕМ первичным клеткам
    (r5-сводка имела их только в linear_gate_decomp по NT-клеткам — c1 явно)."""
    out = {}
    for c in cells_p:
        v = c["verify"]
        lin = v["linear"]
        kfl = lin.get("kappa_flags") or lin.get("kappa_flags_hi") or {}
        out[f"c{c['cell_id']}"] = {
            "mode": v["mode"],
            "linear_ok": lin.get("ok"),
            "L1": lin.get("L1", lin.get("L1_num")),
            "L2": lin.get("L2", lin.get("L2_num")),
            "kappa_blocked": v.get("kappa_blocked"),
            "kappa_decisive_k": sorted(int(k) for k, f in kfl.items() if f),
            "kappa_noise_unresolved_k": v.get("kappa_noise_unresolved_k") or [],
            "fail_cause": lin.get("fail_cause"),
            "denom_gate_vstar": v["denom_gate_vstar"],
            "denom_gate_cell": v["denom_gate_cell"],
            "companion_ok": v.get("companion_ok"),
            "rho": v.get("rho"),
            "s_floor_mode": (v.get("s_floor") or {}).get("mode"),
        }
    return out


def run_summary(d):
    cells = d["cells"]
    # r9 N3: обе tree-оценки — только по ПЕРВИЧНОЙ сетке; recovery-клетки
    # (amplitude_grid: recovery, r4) учитываются своим первичным исходом.
    # r3: no-op (поля нет) — r4: исключение recovery-записей из счётчиков.
    cells_p = [c for c in cells if c.get("amplitude_grid", "primary") == "primary"]
    n_recovery = len(cells) - len(cells_p)  # r10 R2: фильтр видим машинно
    vs = [c["verdict"] for c in cells_p]
    found = [c for c in cells_p if c["verdict"] == "FOUND"]
    sho = [c for c in cells_p if c["verdict"] == "SHORT_HORIZON_ONLY"]
    docs_found = sorted({c["doc"] for c in found + sho})
    n_found_sho = len(found) + len(sho)
    n_pg = sum(1 for v in vs if v == "POSITION_GENERIC")
    n_red = sum(1 for v in vs if v == "REDUNDANT")
    n_nt = sum(1 for v in vs if v == "NOT_TESTABLE")
    n_nf = sum(1 for v in vs if v == "NOT_FOUND")
    n_ok8 = sum(1 for c in cells_p
                if c["verify"]["denom_gate_cell"] and c["verify"]["companion_ok"]
                and c["verdict"] != "NOT_TESTABLE")
    # r4 (TZ r6 §5): r6-дерево включает DEAD_WEIGHT-ветку (как r5.2)
    n_dw = sum(1 for c in cells_p
               if (c["verify"]["per_amp"]["a_hi"]["q"]["0"]
                   <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["verify"]["per_amp"]["a_hi"]["qbar_fut"]
                   <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qt_ahi_max"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qbar_fut_max"] <= FLOOR_FACTOR * c["floor"]["used"]))
    n_ps = sum(1 for c in cells_p if c.get("pos_spec"))
    # контрфактуалы до меток §5 (+ blockers — р8: где стоит 0, а есть блокер)
    def _blockers():
        return [f"n_found_sho={n_found_sho}≠0"] if n_found_sho > 0 else []
    gaps = {
        "SCRATCHPAD_CANDIDATE": {
            "n_found_sho": max(0, 4 - n_found_sho),
            "n_found": max(0, 2 - len(found)),
            "docs": max(0, 2 - len(docs_found)),
        },
        "POSITION_GENERIC_DOMINANT": {"n_found_sho": max(0, 1 - n_found_sho),
                                      "n_pg": max(0, 8 - n_pg),
                                      "blockers": _blockers()},
        "REDUNDANT_DOMINANT": {"n_found_sho": max(0, 1 - n_found_sho),
                               "n_red": max(0, 8 - n_red),
                               "blockers": _blockers()},
        "NOT_FOUND_IN_SUBSPACE": {"n_found_sho": max(0, 1 - n_found_sho),
                                  "n_ok8": max(0, 8 - n_ok8),
                                  "blockers": _blockers()},
    }
    # р6-дерево (р7 п.3; TZ r6.2 (г) — единая функция с контрфактуалами)
    g_r6 = _global_r6(n_found_sho, len(found), docs_found, n_pg, n_red, n_dw, n_ok8)
    # т'-фикс монотонен (р8 §3): больше поиска в t' ⇒ λ(v*_t')↑ ⇒ gap↓ ⇒
    # pass легче. Кандидаты, у которых t'-подъём полный (траектория
    # не изменится после фикса) ИЛИ уже pass с gain=1.0 — робастны;
    # PG-клетки с gain=1.0 — их gap = ВЕРХНЯЯ граница (могут pass).
    # t-фикс НЕ монотонен по v*, но на r3 данных трогает только
    # early-stop клетки (все blocked или rank1_K1=0) — тоже только добавляет.
    mono = {"robust_found_sho": [], "pg_upper_bound_gap": [],
            "t_ascent_early_stop_cells": []}
    for c in cells_p:  # r10 R2: primary-only
        s1d = c.get("stage1d")
        a = c.get("ascent")
        if a is None:  # мёртвая клетка (rec_min, eps0<=0) — без ascent
            continue
        if a["ascent_converged"] and len(a["traj"]) == 0:
            mono["t_ascent_early_stop_cells"].append(f"c{c['cell_id']}")
        if s1d is None:
            continue
        atp = s1d["ascent_tprime"]
        tp_early = bool(atp["ascent_converged"] and len(atp["traj"]) == 0)
        gap = s1d["gap"]
        if c["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY") and \
                (not tp_early or (gap is not None and gap < GAP_MARGIN)):
            mono["robust_found_sho"].append(f"c{c['cell_id']}")
        elif c["verdict"] == "POSITION_GENERIC" and tp_early:
            mono["pg_upper_bound_gap"].append(f"c{c['cell_id']}")
    # r6.3 (д): property — data-driven (устаревший шаблон «бюджет исчерпан» —
    # MINOR-2 ревью артефакта r6.3: для r6.3 неверно у 6 клеток — eta_floor)
    _tp_conv = sum(1 for c in cells_p if c.get("stage1d") and
                   c["stage1d"]["ascent_tprime"]["ascent_converged"])
    _tp_eta = [f"c{c['cell_id']}" for c in cells_p if c.get("stage1d") and
               c["stage1d"]["ascent_tprime"]["ascent_stop"] == "eta_floor"]
    mono["property"] = ("t'-фикс монотонен (больше поиска ⇒ gap падает ⇒ pass легче): "
                        f"t'-подъёмы: {_tp_conv}/{len(cells_p)} converged, "
                        f"eta_floor-стоп: {len(_tp_eta)} ("
                        + ",".join(_tp_eta) + "); "
                        "robust_found_sho — по списку (нет PG, нет early-stop в"
                        " генераторном смысле: rel-stop на i=1 — 0 случаев); "
                        "tprime_gain_margin — N/A (все gap ≤ GAP_MARGIN, см. флаг)")
    # r9 N1: recovery-цели = клетки с linear-fail (κ или L1/L2) на mode
    # normal; below_floor/denom-провалы (c3/c11) в recovery не входят (р7).
    # M2: внеоконный κ больше не блокирует — c12 перестаёт быть целью.
    rfc = {}
    for c in cells_p:  # r10 R2: recovery-цели — первичные записи
        v = c["verify"]
        lin = v["linear"]
        if lin["ok"] or v["mode"] == "denom_below_floor":
            continue
        kfl = lin.get("kappa_flags_hi") or lin.get("kappa_flags") or {}
        flagged = {int(k) for k, f in kfl.items() if f}
        in_win = bool(flagged & KAPPA_WINDOW)
        l12 = (lin["L1"] is not None and lin["L1"] <= L1_MAX
               and L2_MIN <= lin["L2"] <= L2_MAX)
        m = c["b0_qt_alo_median"] / c["floor"]["used"]
        kappa_linfail = bool(c["verify"].get("kappa_blocked", bool(in_win)))  # r4/r3
        rfc[f"c{c['cell_id']}"] = {
            "fail_reason": "L1L2" if not l12 else "kappa",
            # r10 R3: flagged_k — НЕ «unresolved»: без S_floor (r3-артефакт)
            # флаг ≠ «нерешиемый»; в r4 S_floor решит часть флагов, но клетка
            # останется recovery-целью по genuine-нелинейности — множество
            # целей не меняется. Статус — верхняя граница, не утверждение.
            "flagged_k": sorted(flagged),
            "kappa_linfail": kappa_linfail,  # r4: решательный в окне (kappa_blocked); r3: любой в окне
            "target_under_old_rule": True,
            "target_under_new_rule_M2": bool(kappa_linfail or not l12),
            "target_under_new_rule_M2_is_upper_bound": True,
            "primary_margin_median_qt_alo_over_floor": m,
            "recovery_margin_at_a_lo_1e-4": m * RECOVERY_ALO2,
            "would_trigger_fallback_100_at_recovery":
                bool(m * RECOVERY_ALO2 < FALLBACK_TOL),
        }
    # TZ r6.2 (г): два непротиворечивых контрфактуала (disk-only, из сохранённых
    # s_k/S_floor) — заменяют r5 kappa_scope_counterfactual (commit-ный
    # «c1 SHO→NT, c9 NT→FOUND, unchanged_n=14» не реконструируется ни из
    # заявленного правила, ни из одного однородного: реализация _verdict_m2
    # переиспользовала r6.1-классификацию (decisive∪noise) и молча отбрасывала
    # disagree-k — TZ r6.2 (г), ответка на третье ревью §3).
    cf1 = _cf_summary(cells_p, _cf_block_r3,
                      "CF1 (r3-правило + M2-окно; без S_floor-шумового разрешения): "
                      "блок ⟺ ∃k ∈ {1,2,4,8}: s_k > 0.5")
    # r6.3 (к): CF2 — правило МАШИНЫ артефакта: r6.3-стор (verify.r_d_per_k) →
    # a-scale r_D; r6 и старше → замороженное r6.2-правило (не задним числом)
    is_r63 = any((c["verify"].get("r_d_per_k") is not None) for c in cells_p)
    if is_r63:
        cf2 = _cf_summary(cells_p, _cf_block_r63,
                          "CF2 (r6.3-правило, a-scale дискриминатор): блок ⟺ ∃k ∈ окно: "
                          "s_hi > 0.5 И r_D = D_hi/max(D_lo,floor) >= 6.75")
        cf2_applicable = any(_cf_block_r63(c) is not None for c in cells_p)
    else:
        cf2 = _cf_summary(cells_p, _cf_block_emp,
                          "CF2 (без аналитической ветки; r4/r6.2-правило на данных стора): "
                          "блок ⟺ ∃k ∈ окно: s_k > 0.5 И s_k > 3·S_floor,k·floor/max(q_k,floor)")
        cf2_applicable = any(_s_floor_of(c) is not None for c in cells_p
                             if _s_k_of(c) is not None)
    if not cf2_applicable:
        cf2 = {"rule": cf2["rule"], "applicable": False,
               "note": "S_floor отсутствует в артефакте (r3)"}
    else:
        cf2["applicable"] = True
    cf1["applicable"] = any(_s_k_of(c) is not None for c in cells_p)
    # р9 п.5: tprime_gain_margin = min(полный gain_tprime) / max(needed)
    full_gains, needed = [], []  # (doc, cell_id, value) — r10 нитка 3: docs
    for c in cells_p:  # r10 R2: primary-only
        s1d = c.get("stage1d")
        if s1d is None:
            continue
        atp = s1d["ascent_tprime"]
        a_p = A_HI_REL * c["hnorm_prime"]
        lam_v0_tp = max(_lam_k1(b, a_p, c["eps0"])
                        for b in s1d["probe_b0_tprime"])
        # r4: gap=None — мёртвое t' (test_guard); не влезает в margin-счёт
        if s1d["gap"] is not None:
            needed.append((c["doc"], c["cell_id"], s1d["gap"] / GAP_MARGIN))
        if not (atp["ascent_converged"] and len(atp["traj"]) == 0) and lam_v0_tp > 0:
            full_gains.append((c["doc"], c["cell_id"],
                               atp["lambda_vstar_tprime"] / lam_v0_tp))
    # r9 п.5: tprime_gain_margin = min(полный gain_tprime) / max(needed)
    # (gap=None — мёртвое t' (test_guard); empty — нет stage1d-клеток)
    min_full = (min(v for _, _, v in full_gains) if full_gains else None)
    max_needed = (max(v for _, _, v in needed) if needed else None)
    tpm = (min_full / max_needed
           if (min_full is not None and max_needed)
           else None)
    # r5 (TZ r6.1 (г)-2): max_needed ≤ 1 — все клетки уже t'-pass (gap ≤ GAP_MARGIN);
    # маржа как ПРАВИЛЬЩИК «флипнут ли» — вакуумна; значение — провенанс
    tpm_na = bool(max_needed is not None and max_needed <= 1.0)
    return {"per_cell": {f"c{c['cell_id']}": f"{c['doc']} L{c['L']} t{c['t']}={c['verdict']}"
                         for c in cells_p},  # r10 R2: primary-only (r4: ключи-дублики)
            # r6.3 (д): устойчивость сигнатуры (аудит §7c): ρ без κ-флагнутых k —
            # окно защищает λ_K1/λ_K2, но НЕ ρ (k=7-хотспот: s₇>0.5 у 7/16, вне окна,
            # но входит в ρ)
            "rho_no_flagged_k": {
                f"c{c['cell_id']}": (
                    (sum(c["verify"]["per_amp"]["a_hi"]["q"][str(k)]
                         for k in range(1, 9)
                         if not c["verify"].get("kappa_flags", {}).get(str(k), False))
                     / max(1, 8 - sum(1 for k in range(1, 9)
                                     if c["verify"].get("kappa_flags", {}).get(str(k), False)))
                     / c["verify"]["per_amp"]["a_hi"]["q"]["0"])
                    if c["verify"].get("kappa_flags") and c["verify"].get("denom_gate_vstar")
                    else None)
                for c in cells_p},
            "n_recovery_cells": n_recovery,
            "global": d["verdicts"]["global"], "final": d["verdicts"]["final"],
            # r9 N3: recovery-исход — отдельный exploratory-счёт (r4)
            "global_recovery": d["verdicts"].get("global_recovery"),
            "global_under_r6_tree": g_r6,
            "n_found": len(found), "n_sho": len(sho), "n_found_sho": n_found_sho,
            "docs_found": docs_found, "n_pg": n_pg, "n_red": n_red,
            "n_not_testable": n_nt, "n_not_found": n_nf, "n_ok8": n_ok8,
            "pos_spec_n": n_ps,
            "gaps_to_labels": gaps,
            "tprime_fix_monotonicity": mono,
            "ascent_not_converged_n": sum(
                1 for c in cells_p if c.get("ascent")
                and not c["ascent"]["ascent_converged"]),  # r10 R2
            # r3: точные early_stop_iter t'-подъёма не в артефакте (N3);
            # conv=True И n_traj==0 — единственный наблюдаемый след стопа
            "tprime_early_stop_n": sum(
                1 for c in cells_p if c.get("stage1d")  # r10 R2
                and c["stage1d"]["ascent_tprime"].get("ascent_converged")
                and len(c["stage1d"]["ascent_tprime"]["traj"]) == 0),
            # ---- r9 N1: recovery-сетка × fallback-правило ----
            # Fallback (r5 F3: median q_t(a_lo)/floor < 100) калиброван под
            # первичный a_lo = 3e-4·||h||; recovery-сетка {1e-4, 3e-4} имеет
            # a_lo втрое меньше ⇒ q ∝ a² ⇒ margin /9. Правило на recovery-сетке
            # убивает клетки с первичным margin < 900 (р3: c6 252→28 и
            # c13 399→44 — умирают; c12 926→103 — 2.8% запаса). TZ r6 фикс:
            # правило — только первичная сетка; на recovery — только
            # 10·floor denom-гейт. Поле — машинная видимость (р9 п.4).
            "recovery_fallback_check": rfc,
            # ---- TZ r6.2 (г): контрфактуалы CF1/CF2 (заменяют r5
            # kappa_scope_counterfactual — commit-ный не реконструируется) ----
            "counterfactuals": {"CF1": cf1, "CF2": cf2},
            # ---- р9 п.5: tprime_gain_margin (2.997 из r7 §2.2 как поле) ----
            "tprime_gain_margin": tpm,
            # r5 (TZ r6.1 (г)-2): N/A-флаг — все клетки уже t'-pass, предиктора нет
            "tprime_gain_margin_na": tpm_na,
            "tprime_gain_margin_components": {
                "min_full_gain_tprime": min_full,
                # r10 нитка 3: экстраполяция wiki видима машинно, не только
                # в прозе (оговорка M4 из TZ)
                "min_full_gain_tprime_cells": [
                    f"c{ci}" for d_, ci, v in full_gains if v == min_full],
                "min_full_gain_tprime_docs": sorted(
                    {d_ for d_, _, v in full_gains if v == min_full}),
                "max_needed_tprime": max_needed,
                "max_needed_tprime_cells": [
                    f"c{ci}" for d_, ci, v in needed if v == max_needed],
                "max_needed_tprime_docs": sorted(
                    {d_ for d_, _, v in needed if v == max_needed}),
            },
            # ---- TZ r6.2 (б): правило κ-гейта (машинная видимость) ----
            "kappa_rule": (
                ("r6.3: a-scale дискриминатор: решательный = s_hi,k > 0.5 И "
                 "r_D,k = D_hi,max(D_lo,k,floor) >= 6.75 (D_k(a) = |2κ_k(a)−q_k(a)|, "
                 "обе амплитуды, 0 форвардов; полосы: шум ≤4.1, a²≈11.1, a³≈37); "
                 "S_floor — report-only (структурно не шумовая шкала s_k — въедливый "
                 "аудит r6 §4); внутриоконный решательный (k ∈ {1,2,4,8}) → blocked; "
                 "шумовой — report-only; below_floor — r3-правило (заморожен); "
                 "аналитика — диагностик (d_over_bound_per_k: D_hi/floor vs A'_k — "
                 "правильные единицы; s_over_a_prime — legacy)"
                 if any(c["verify"].get("r_d_per_k") is not None for c in cells_p)
                 else ("r6.2: эмпирика первична: решательный s_k > 0.5 И "
                 "s_k > 3·S_floor,k·floor/max(q_k,floor) (S_floor = ± асимметрия "
                 "на a_hi, 0 форвардов); внутриоконный решательный (k ∈ {1,2,4,8}) → "
                 "blocked; шумовой — report-only; degenerate (асимметрия бит-0) → "
                 "A'_k = 5·(ULP32·zmax_k)²·pmax_k/floor; below_floor — r3-правило "
                 "(любой s_k > 0.5); аналитика — диагностик (s_over_a_prime, "
                 "analytic_bound_violated_k)"
                 if any((c["verify"].get("s_floor") or {}).get("mode") == "asym_hi"
                        for c in cells_p)
                 else ("r5: решательный s_k > 0.5 И s_k > 3*A_k*floor/max(q_k,floor) "
                       "И s_k > 3*S_floor,k*floor/max(q_k,floor) (двойной порог: "
                       "аналитика 18 направлений + эмпирика; расхождение в окне "
                       "{1,2,4,8} → blocked; S_floor,k == 0 → A_k (R1-гард))"
                       if any("s_floor" in c["verify"] and
                              "analytic_per_k" in (c["verify"].get("s_floor") or {})
                              for c in cells_p)
                       else ("r4: решательный s_k > 0.5 И s_k > 3*S_floor,k*floor/max(q_k,floor); "
                             "блокирует только k ∈ {1,2,4,8} (M2); шумовой — report-only; "
                             "S_floor,k == 0 → 2*q_quant_k/floor (R1-гард)"
                             if any("s_floor" in c["verify"] for c in cells_p)
                             else "r3: флаг s_k > 0.5 (все k) → NOT_TESTABLE"))))),
            "n_sfloor_degenerate_cells": sum(
                1 for c in cells_p
                if (c["verify"].get("s_floor") or {}).get("degenerate_k")),
            # ---- TZ r6.2 (д): summary-дополнения (disk-only, 0 форвардов) ----
            # (д-1) null-блок (stage1b): per null-клетка — verdict, eps0, ε-share
            # τ=0.01 a_hi (null vs trained по тому же (doc, L12, t32)), λ_K1 ratio,
            # q_t/floor (response-floor: отклик null НЕ в шумовом поле)
            "null_stage1b": _null_stage1b_block(d),
            # (д-2) recovery-блок: per клетка — primary/recovery fail_cause, L1/L2,
            # fallback-диагностика; fallback_applied_to_recovery = False (r9 N1:
            # fallback-правило только первичная сетка — c4/c13 recovery-NT —
            # genuine-провалы, не арифметика)
            "recovery_block": _recovery_block(d),
            # (д-3) verify (linear + κ-поля) по ВСЕМ первичным клеткам (r5:
            # только NT-клетки в linear_gate_decomp — c1 явно)
            "verify_blocks": _verify_blocks(cells_p),
            # (д-6) per-k s_k — по ВСЕМ первичным клеткам (не только NT)
            "kappa_s_per_k_all": {
                f"c{c['cell_id']}": {str(k): round(s[k], 4) for k in range(9)}
                for c in cells_p if (s := _s_k_of(c)) is not None},
            # (д-4) t-подъёмы: принятые шаги (n_traj_t в ascent_table; текст —
            # «бюджет исчерпан, принятых n_traj», не «полные»)
            "t_ascent_n_traj": {
                f"c{c['cell_id']}": (len(c["ascent"]["traj"])
                                     if c.get("ascent") else None)
                for c in cells_p},
            # ---- TZ r6.4 (а)/(б): 1d-переделка (disk-only, 0 ф.-э.) ----
            # (а) pos_robustness: cos = |v*(t)ᵀv*(t′)| из сохранённых векторов
            # (ascent.v + stage1d.vstar_tprime — оба в артефакте r6.3+);
            # gate 0.95 (18.19°) — PROVISIONAL до r6.5-Sham-калибровки (m6);
            # скоуп: все 21 запись со stage1d (16 primary + 1 recovery + 4 null);
            # клеймы — 13 primary FOUND/SHO (m3/m4)
            "pos_robustness": _pos_robustness_block(d),
            # (б) effort_test: gap < gap_null.p50 (matched-effort B0-пара без
            # подъёма); ожидаемый исход 21/21 True — подтверждение, не
            # дискриминатор (min p10 0.132 > max gap 0.037, m7)
            "effort_test": _effort_test_block(d),
            # ---- TZ r6.5 (б)/(в): Sham-FPR + qfut (disk-only, 0 ф.-э.) ----
            # (б) Sham-FPR: per-cell A_Q/cos_Q + global cos_gate_r65 (GLOBAL
            # p90); report-only (драйвером r6.6+). A_Q=0 для всех клеток —
            # H₁ не подтверждено (въедливый аудит §2: 1d = тест оптимизатора).
            "sham_fpr": _sham_fpr_block(d),
            # (в) qfut co-диагностик (абсолютная сила, не специфичность);
            # насыщение (все 100) — машинная видимость.
            "qfut": _qfut_block(d),
            # ---- TZ r6.7: matched-effort r6.7 (S_sel/S_rand/M1) — primary-предикат ----
            # X = #{primary: строгий максимум A_real в пуле {real, 3×S_sel}, M0};
            # S_rand — только связка с r6.5 (не тест); null — n=4, в X не входят.
            "r6_7": _r67_block(d),
        }


def _r67_block(d):
    """TZ r6.7: matched-effort r6.7 (S_sel/S_rand/M1) — сводка корневого блока + per-cell."""
    g = d.get("r6_7") or {}
    if not g:
        return {"status": "нет r6_7-блока (не r6.7-артефакт)"}
    per_cell = {}
    for c in d["cells"]:
        blk = (c.get("stage1d") or {}).get("r6_7")
        if blk is None:
            continue
        ms = blk.get("matched_sel") or {}
        per_cell[f"c{c['cell_id']}"] = {
            "A_real": blk.get("A_real"),
            "A_real_M1": blk.get("A_real_M1"),
            "sel_idx": ms.get("sel_idx"),
            "lam_t_ratio": ms.get("lam_t_ratio"),
            "A_sham_M0": ms.get("A_sham_M0"),
            "A_sham_M1": ms.get("A_sham_M1"),
            "A_Q_M0": ms.get("A_Q_M0"),
            "A_Q_M1": ms.get("A_Q_M1"),
            "n_iters_used": ms.get("n_iters_used"),
            "A_Q_M0_rand": (blk.get("matched_rand") or {}).get("A_Q_M0"),
            "strict_max": blk.get("strict_max"),
            "strict_max_M1": blk.get("strict_max_M1"),
            "strict_max_rand": blk.get("strict_max_rand"),
        }
    for c in (d.get("stage1b") or {}).get("cells", []):
        blk = (c.get("stage1d") or {}).get("r6_7")
        if blk is not None:
            per_cell[f"null{c['cell_id']}"] = {
                "A_Q_M0": (blk.get("matched_sel") or {}).get("A_Q_M0"),
                "A_real": blk.get("A_real"),
            }
    return {
        "machine": g.get("machine"),
        "machine_subrevision": g.get("machine_subrevision"),
        "X": g.get("X"), "X_M1": g.get("X_M1"), "X_rand": g.get("X_rand"),
        "n_primary": g.get("n_primary"),
        "n_cells_ratio_lt09": g.get("n_cells_ratio_lt09"),
        "transfer_only_advantage": g.get("transfer_only_advantage"),
        "verdict_r67": g.get("verdict_r67"),
        "verdict_reason": g.get("verdict_reason"),
        "rule": g.get("rule"),
        "r6_7_null": g.get("r6_7_null"),
        "binom": g.get("binom"),
        "prereg_sha256": g.get("prereg_sha256"),
        "script_sha": g.get("script_sha"),
        "per_cell": per_cell,
    }


def _all_stage1d_records(d):
    """TZ r6.4 m4: все записи со stage1d — 16 primary + 1 recovery + 4 null
    (stage1b.cells). Возврат: [(tag, cell), ...] (tag: c{id} / null c{id} / rec c{id})."""
    out = []
    for c in d["cells"]:
        tag = (f"rec c{c['cell_id']}" if c.get("amplitude_grid") == "recovery"
               else f"c{c['cell_id']}")
        out.append((tag, c))
    for c in (d.get("stage1b", {}) or {}).get("cells", []) or []:
        out.append((f"null c{c['cell_id']}", c))
    return out


def _pos_robustness_block(d):
    """TZ r6.4 (а): cos = |v*(t)ᵀv*(t′)| (unit-векторы, знак-гейдж модуль) из
    сохранённых ascent.v + stage1d.vstar_tprime. Gate 0.95 (18.19°) — PROVISIONAL
    до r6.5-Sham-калибровки углового шума (m6). Клеймы: primary trained
    stage1-pass (FOUND/SHO) — «позиционно-робастное/зависимое направление»; eta_floor
    i=1 (нет принятых шагов) — «выровнено с лучшим t′-кандидатом» (m5)."""
    COS_GATE = 0.95
    per_rec, claims = {}, []
    for tag, c in _all_stage1d_records(d):
        s1d = c.get("stage1d")
        asc = c.get("ascent")
        if s1d is None or asc is None or asc.get("v") is None or s1d.get("vstar_tprime") is None:
            continue  # M5-early-exit — поле ОТСУТСТВУЕТ (не null, m4)
        cos = abs(float(np.dot(np.array(asc["v"], dtype=np.float64),
                               np.array(s1d["vstar_tprime"], dtype=np.float64))))
        atp = s1d["ascent_tprime"]
        # Ревью артефакта r6.4 MINOR-1: «нет принятых шагов» (v* = старт) —
        # len(traj)==0 (в т.ч. eta_floor i=1: c3/c11), не «rel-stop на i=1»
        start_only = bool(len(atp.get("traj", [])) == 0)
        per_rec[tag] = {"cos": round(cos, 6), "pass": bool(cos >= COS_GATE),
                        "vstar_tprime_is_start": start_only}
        if c.get("amplitude_grid", "primary") == "primary" and \
                c["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY") and \
                not tag.startswith(("null", "rec")):
            claims.append({"cell": tag, "cos": round(cos, 6),
                           "pass": bool(cos >= COS_GATE),
                           "interpretation": ("выровнено с лучшим t′-кандидатом"
                                              if start_only else "направление подъёма")})
    n_pass = sum(1 for r in claims if r["pass"])
    return {"cos_gate": COS_GATE,
            "gate_status": "PROVISIONAL до r6.5-Sham-калибровки (m6)",
            "per_record": per_rec,
            "claims_primary_found_sho": {"n": len(claims), "n_pass": n_pass,
                                         "cells": claims},
            "property": ("pos_robustness — principal angle между v*(t) и v*(t′) "
                         "(независимые подъёмы); pass = |cos| ≥ 0.95 (18.19°); "
                         "PROVISIONAL: t′-подъёмы r6.3-машины — power_limit/eta_floor "
                         "при незатухающем градиенте — v*(t′) не сошедшееся «бассейн-» "
                         "направление; до r6.5-Sham интерпретация pass/fail provisional")}


def _effort_test_block(d):
    """TZ r6.4 (б): ascent_reduced_gap = gap < gap_null.p50 (matched-effort B0-пара
    без подъёма; те же λ-отношения, один eps_fixed). Ожидаемый исход: все True —
    подтверждение, не дискриминатор (m7)."""
    per_rec = {}
    for tag, c in _all_stage1d_records(d):
        s1d = c.get("stage1d")
        if s1d is None or s1d.get("gap") is None or s1d.get("gap_null") is None:
            continue
        gn = s1d["gap_null"]
        p50 = gn.get("p50")
        if p50 is None:
            continue
        per_rec[tag] = {"gap": s1d["gap"], "gap_null_p50": p50,
                        "gap_null_p10": gn.get("p10"),
                        "ascent_reduced_gap": bool(s1d["gap"] < p50)}
    n_true = sum(1 for r in per_rec.values() if r["ascent_reduced_gap"])
    return {"rule": "gap < gap_null.p50 (медиана null: оптимизированный перенос "
            "лучше половины неоптимизированных; p10 — report)",
            "per_record": per_rec,
            "n_true": n_true, "n_total": len(per_rec),
            "expected": "все True (min gap_null.p10 > max gap) — подтверждение, "
                        "не дискриминатор (m7)"}


def _sham_fpr_block(d):
    """TZ r6.5 (б): Sham-FPR (FPR-калибровка A + углового шума) — report-only.
    Per запись (ВСЕ stage1d: 16 primary + 4 null = 20): A_real, max(A_sham),
    A_real_gt_max_sham, A_Q, cos_real, cos_Q, would_be_1d_pass_sham (A_Q>=75, M3),
    real_tprime_no_steps, n_sham. Global: cos_gate_r65 (GLOBAL p90 по ВСЕМ
    cos_sham — НЕ per-cell), cos_sham_n, A_Q-распределение, n_AQ_ge75, H1-check
    (A_Q=0 для всех клеток ⇒ v* не special, H₁ не подтверждено — въедливый
    аудит §2: 1d gap-гейт = тест оптимизатора, не scratchpad-специфичность)."""
    per_rec, a_qs = {}, []
    for tag, c in _all_stage1d_records(d):
        s1d = c.get("stage1d")
        sf = (s1d or {}).get("sham_fpr")
        if sf is None:
            continue
        a_sham = [ax.get("A_sham") for ax in sf.get("ascents", [])]
        a_sham = [x for x in a_sham if x is not None]
        max_sham = max(a_sham) if a_sham else None
        a_real = sf.get("A_real")
        a_q = sf.get("A_Q")
        if a_q is not None:
            a_qs.append(a_q)
        per_rec[tag] = {
            "A_real": a_real,
            "max_A_sham": max_sham,
            "A_real_gt_max_sham": (bool(a_real > max_sham)
                                   if (a_real is not None and max_sham is not None)
                                   else None),
            "A_Q": a_q,
            "cos_real": sf.get("cos_real"),
            "cos_Q": sf.get("cos_Q"),
            "would_be_1d_pass_sham": sf.get("would_be_1d_pass_sham"),
            "real_tprime_no_steps": sf.get("real_tprime_no_steps"),
            "n_sham": sf.get("n_sham"),
        }
    g = d.get("r6_5") or {}
    aq_sorted = sorted(a_qs)

    def _pctl(vals, p):
        if not vals:
            return None
        v = sorted(vals)
        k = (len(v) - 1) * p
        f = int(k)
        c2 = min(f + 1, len(v) - 1)
        return v[f] + (k - f) * (v[c2] - v[f])

    n_ge75 = sum(1 for x in a_qs if x >= 75)
    n_gt = sum(1 for r in per_rec.values() if r.get("A_real_gt_max_sham") is True)
    all_zero = bool(a_qs) and all(x == 0 for x in a_qs)
    h1 = (("A_Q = 0.0 для ВСЕХ {} записей (trained+null) ⇒ v* не special; "
           "H₁-прогноз (FOUND → высокий A_Q) НЕ подтверждён; Sham-FPR не "
           "разделяет H₁/H₀ в предсказанном направлении — 1d gap-гейт = тест "
           "оптимизатора (раздувание знаменателя), не scratchpad-специфичность "
           "(въедливый аудит §2)").format(len(a_qs))
          if all_zero else
          ("A_Q не нулевой везде (n_zero={}/{}); H₁-прогноз требует "
            "перекрёстной проверки FOUND vs null").format(
                sum(1 for x in a_qs if x == 0), len(a_qs)))
    return {
        "status": "report-only (r6.5); драйвером — r6.6+ (св. пререг)",
        "m3_convention": ("A_Q >= 75 ⇔ A_real = strict-max пула; при обменности "
                          "(H₀) FPR(H₀) = 1/4 = 0.25"),
        "per_record": per_rec,
        "n_cells": len(per_rec),
        "cos_gate_r65": g.get("cos_gate_r65"),
        "cos_gate_scope": "GLOBAL p90 по ВСЕМ cos_sham (не per-cell)",
        "cos_sham_n": g.get("cos_sham_n"),
        "A_Q_distribution": {"min": (aq_sorted[0] if aq_sorted else None),
                             "median": _pctl(a_qs, 0.5),
                             "max": (aq_sorted[-1] if aq_sorted else None),
                             "n": len(a_qs)},
        "n_AQ_ge75": n_ge75,
        "n_A_real_gt_max_A_sham": n_gt,
        "all_AQ_zero": all_zero,
        "h1_check": h1,
    }


def _qfut_block(d):
    """TZ r6.5 (в): qfut_pct co-диагностик (абсолютная сила, НЕ специфичность) —
    report-only. Per primary FOUND/SHO-клетка: qfut_pct, would_be_qfut_co
    (qfut_pct >= 50). Global: n_primary_found_sho, n_qfut_pass, rule. Насыщение
    (все 100) — абсолютная сила, не специфичность."""
    g = d.get("r6_5") or {}
    gq = g.get("qfut") or {}
    per_rec = {}
    for c in d["cells"]:
        if c.get("amplitude_grid", "primary") != "primary":
            continue
        if c["verdict"] not in ("FOUND", "SHORT_HORIZON_ONLY"):
            continue
        q = c.get("b2", {}).get("qfut_pct")
        if q is None:
            continue
        per_rec[f"c{c['cell_id']}"] = {"qfut_pct": q,
                                       "would_be_qfut_co": bool(q >= 50)}
    vals = [v["qfut_pct"] for v in per_rec.values()]
    saturated = bool(vals) and all(v == 100 for v in vals)
    return {
        "status": "report-only (r6.5); co-драйвером — след. ревизия (св. пререг)",
        "rule": gq.get("rule", "qfut_pct >= 50 (AND с 1d-гейтом) — would-be co-гейт"),
        "per_cell": per_rec,
        "n_primary_found_sho": gq.get("n_primary_found_sho"),
        "n_qfut_pass": gq.get("n_qfut_pass"),
        "n_qfut_pct_100": sum(1 for v in vals if v == 100),
        "saturated": saturated,
        "note": ("насыщение (все qfut_pct = 100) — абсолютная сила, НЕ "
                 "специфичность" if saturated else "не насыщено"),
    }


def linear_gate_decomp(d):
    """По каждому NOT_TESTABLE (primary, r10 R2): какой под-гейт упал
    (единый критерий: verify["mode"]) + κ-статистики по всем k (сырые)."""
    out = {}
    for c in d["cells"]:
        if c.get("amplitude_grid", "primary") != "primary":  # r10 R2
            continue
        if c["verdict"] != "NOT_TESTABLE":
            continue
        v = c["verify"]
        lin = v["linear"]
        mode = v["mode"]  # "normal" | "denom_below_floor" — ЕДИНСТВЕННЫЙ критерий
        kfl = lin.get("kappa_flags_hi") or lin.get("kappa_flags") or {}
        fl_k = sorted(int(k) for k, f in kfl.items() if f)
        sub = {}
        if mode == "normal":
            l1, l2 = lin.get("L1"), lin.get("L2")
            sub["L1"] = {"val": l1, "ok": l1 is not None and l1 <= L1_MAX}
            sub["L2"] = {"val": l2,
                         "ok": l2 is not None and L2_MIN <= l2 <= L2_MAX}
        elif mode == "denom_below_floor":
            l1, l2 = lin.get("L1_num"), lin.get("L2_num")
            sub["L1_num"] = {"val": l1, "ok": l1 is not None and l1 <= L1_MAX}
            sub["L2_num"] = {"val": l2,
                             "ok": l2 is not None and L2_MIN <= l2 <= L2_MAX}
        else:
            raise ValueError(f"неизвестный verify.mode: {mode!r} (c{c['cell_id']})")
        # r4 (TZ r6 3.5): kappa-субгейт — решательные/шумовые + k-окно + S_floor
        # (r3-артефакт: flags = все флаги, S_floor отсутствует — старая форма)
        if "s_floor" in v:
            sf = v["s_floor"]
            dec_k = sorted(int(k) for k, f in kfl.items() if f)
            nois_k = sorted(int(k) for k in (v.get("kappa_noise_unresolved_k") or []))
            # r6.2: шумовой в окне (НЕ блокирует; метка для реанализа/CF1);
            # r5-артефакт: расхождение порогов (аналитика+эмпирика)
            nw_k = sorted(int(k) for k in
                          (v.get("kappa_noise_window_k")
                           or v.get("kappa_analytic_disagree_k") or []))
            ana = sf.get("analytic_per_k")
            if mode == "denom_below_floor":
                # TZ r6 §3.5: below_floor-режим — r3-правило (ЛЮБОЙ флаг s_k > 0.5),
                # r6 k-окно НЕ применяется (артефакт: linear.kappa_fail = any-флаг)
                sub["kappa"] = {
                    "decisive_k": dec_k,
                    "noise_unresolved_k": nois_k,
                    "r3_rule_flagged_k": sorted(set(dec_k) | set(nois_k)),
                    "blocked_in_window": v.get("kappa_blocked"),
                    "s_floor_per_k": [round(float(x), 6) for x in sf["per_k"]],
                    # TZ r6.2 (д-5): A'_k для below_floor-клеток (уже в артефакте)
                    **({"s_floor_analytic_per_k": [round(float(x), 6) for x in ana]}
                       if ana else {}),
                    "s_floor_degenerate_k": sf.get("degenerate_k") or [],
                    "rule": ("below_floor: r3-правило (любой s_k > 0.5); k-окно НЕ "
                             "применяется; fail_cause = kappa_r3_rule (r6.2-фикс)"
                             if sf.get("mode") == "asym_hi" else
                             "below_floor: r3-правило (любой s_k > 0.5); k-окно НЕ применяется"),
                    "ok": not (set(dec_k) | set(nois_k)),
                }
            else:
                sub["kappa"] = {
                    "decisive_k": dec_k,
                    "noise_unresolved_k": nois_k,
                    # r6.2: шумовой в окне (не блокирует); r5: расхождение порогов
                    **({"noise_window_k": nw_k} if v.get("kappa_noise_window_k") is not None
                       else {"analytic_disagree_k": nw_k}),
                    "blocked_in_window": v.get("kappa_blocked"),
                    "s_floor_per_k": [round(float(x), 6) for x in sf["per_k"]],
                    # r6.2: A'_k (5·) — диагностик (s_over_a_prime_per_k);
                    # r5: A_k (2·) — второй порог
                    **({"s_floor_analytic_per_k": [round(float(x), 6) for x in ana]}
                       if ana else {}),
                    **({"s_over_a_prime_per_k": [
                        round(float(x), 4) if x is not None else None
                        for x in v.get("s_over_a_prime_per_k") or []]}
                       if v.get("s_over_a_prime_per_k") else {}),
                    **({"analytic_bound_violated_k":
                        list(v.get("analytic_bound_violated_k") or [])}
                       if v.get("analytic_bound_violated_k") is not None else {}),
                    "s_floor_degenerate_k": sf.get("degenerate_k") or [],
                    "rule": (
                        "r6.2: эмпирика первична (решательный s_k > 0.5 И "
                        "s_k > 3·S_floor,k·floor/max(q_k,floor); S_floor = ± асимметрия "
                        "на a_hi); шумовой в окне — НЕ блокирует; аналитика — "
                        "диагностик" if sf.get("mode") == "asym_hi" else
                        ("r6.1: двойной порог (аналитика+эмпирика), расхождение в "
                         "окне → blocked" if ana else
                         "r6: решательный + k-окно M2 + S_floor")),
                    "ok": not v.get("kappa_blocked"),
                }
        else:
            sub["kappa"] = {"flagged_k": fl_k, "ok": not fl_k}
        sub["denom_gate_vstar"] = v["denom_gate_vstar"]
        sub["denom_gate_cell"] = v["denom_gate_cell"]
        sub["companion_ok"] = v.get("companion_ok", False)
        # r5 (TZ r6.1 (г)): причины провала разведены (L2 < 1 — шум, не нелинейность)
        if lin.get("fail_cause") is not None:
            sub["fail_cause"] = lin["fail_cause"]
        # r4: rec_min (мёртвая клетка) — без fallback-поля
        sub["fallback_grid_triggered"] = v.get("fallback_grid_triggered", False)
        # N2(a): явные скобки; сработавший fallback ВИДИМ в failed (он и есть
        # причина NOT_TESTABLE для c3/c11 по TZ r5.2: fallback-правило -> NOT_TESTABLE)
        failed = []
        for k, x in sub.items():
            if k == "fallback_grid_triggered":
                inc = bool(x)
            else:
                inc = (isinstance(x, dict) and not x["ok"]) \
                      or (isinstance(x, bool) and not x)
            if inc:
                failed.append(k)
        sub["failed"] = sorted(failed)
        # κ-статистики по всем k (при a_hi): s_k = |2κ_k - q_k|/max(q_k, floor) —
        # СЫРЫЕ значения. Шумовая классификация (шумовой/решительный) НЕ делается:
        # S_floor,k отсутствует в артефакте r3 (measure_floor хранит только q(k=0));
        # самокалибруемый шумовой запас — r4 (TZ r6 п.4).
        per = v["per_amp"]["a_hi"]
        fq = c["floor"]["used"]
        # r4: rec_min (мёртвая клетка) — per_amp без kappa (замера нет)
        stats = ({str(k): round(float(abs(2.0 * per["kappa"][str(k)]
                                        - per["q"][str(k)]) / max(per["q"][str(k)], fq)), 4)
                 for k in range(9)} if "kappa" in per else {})
        # linear_ok_pre_U1: пересчёт ЛИНЕЙНОГО гейта (L1+L2 без κ) — тем же
        # критерием (mode); клетка всё равно может пасть по denom/fallback.
        # r4: dead_response — L1/L2 отсутствуют (None)
        pre_u1 = bool(l1 is not None and l1 <= L1_MAX
                      and l2 is not None and L2_MIN <= l2 <= L2_MAX)
        out[f"c{c['cell_id']}"] = {
            "cell": f"{c['doc']} L{c['L']} t{c['t']}", "mode": mode,
            "sub_gates": sub, "kappa_stats_per_k": stats,
            # р8: pre-U1 = пересчёт ЛИНЕЙНОГО гейта (L1+L2 без κ) — клетка всё
            # равно может пасть по denom/fallback; имя без «прошла бы»
            "linear_ok_pre_U1": pre_u1,
            "linear_ok": lin["ok"]}
    return out


def ascent_table(d):
    """16 клеток (primary, r10 R2): подъёмы (t и t') + выигрыши + pencil-
    сертификат + 1d."""
    rows = []
    for c in d["cells"]:
        if c.get("amplitude_grid", "primary") != "primary":  # r10 R2
            continue
        if "ascent" not in c:  # r4: rec_min (мёртвая клетка) — без подъёма
            continue
        a = c["ascent"]
        g, it, conv, g_at = _stop_info(a)
        a2 = c["a_hi"] ** 2
        # r4: v0_lambda_obj (λ(v0) объекта); r3: v0_lambda_K1
        lam_v0_t = a.get("v0_lambda_obj", a.get("v0_lambda_K1"))
        # t-подъём: v0 = argmax B0 при t (λ(v0) из B0-батча)
        gain_t = a["lambda_vstar"] / lam_v0_t
        lam_1st_t = a["traj"][0]["lambda_K1"] if a["traj"] else None
        # r4: rel_gn на состоянии стопа (‖g‖/g_scale; r3-артефакт — нет поля)
        rel_gn_stop = None
        if conv:
            rel_gn_stop = (a["v0_recheck"].get("rel_gn") if it == 1
                           else a["traj"][it - 2].get("rel_gn"))
        # r5 (TZ r6.1 (в)): rel_gn_last — для ВСЕХ клеток (power-limit-диагностика;
        # r4: только при converged ⇒ null у всех 16 power_limit). Последний ИЗМЕРЕННЫЙ
        # rel_gn: при power-limit запись v_n градиента не получает (нет итерации n+1)
        # — последний измеренный ‖g(v_{n-1})‖ в traj[-2]; при rel-stop/early-stop —
        # в последней записи. Ищем последнюю запись с полем rel_gn.
        rel_gn_last = next((r.get("rel_gn") for r in reversed(a["traj"])
                            if "rel_gn" in r),
                          (a.get("v0_recheck") or {}).get("rel_gn"))
        s1d = c.get("stage1d")
        if s1d is None:
            row_tp = {"present": False, "gap_1d": None, "near_threshold": None}
        else:
            atp = s1d["ascent_tprime"]
            n = len(atp["traj"])
            tp_conv = bool(atp["ascent_converged"])
            tp_early = bool(tp_conv and n == 0)  # r3: единственный наблюдаемый след
            trj = [r for r in atp["traj"] if "gnorm" in r]
            tp_g = trj[-1]["gnorm"] if trj else None
            # собственный выигрыш t'-подъёма: v0 = argmax B0 при t' (из
            # probe_b0_tprime — в артефакте r3); амплитуда — a_p = 1e-3*||h_t'||
            # (AT2e.py A_HI_REL=1e-3, hnorm_prime), НЕ a_hi при t (проверено:
            # max_j λ(B0_j;t') == λ(v*_t') по 16 цифр для v*=v0-клеток);
            # r4: v0_lambda_K1 будет сохранён
            a_p = s1d.get("a_prime") or (A_HI_REL * c["hnorm_prime"])  # r4: a_prime из артефакта
            lam_v0_tp = max(_lam_k1(b, a_p, c["eps0"])
                            for b in s1d["probe_b0_tprime"])
            lam_vs_tp = atp["lambda_vstar_tprime"]
            gap = s1d["gap"]
            row_tp = {
                "present": True,
                "converged": tp_conv, "early_stop": tp_early, "n_traj": n,
                # r3: gnorm t'-стопа НЕ в артефакте (N3) — только в логе;
                # для 8-итераций — последний измеренный ‖g(v_{n-1})‖
                "gnorm_last_measured": tp_g,
                "gnorm_at": "v_stop(log-only)" if tp_early else (
                    "v_last_measured" if trj else None),
                "lambda_v0_tprime": lam_v0_tp,
                "lambda_vstar_tprime": lam_vs_tp,
                "gain_tprime": lam_vs_tp / lam_v0_tp,
                "gain_1st_step_tprime": (atp["traj"][0]["lambda_K1"] / lam_v0_tp
                                         if atp["traj"] else None),
                # r8 M1: 1/gap = λ(v*_{t′};t′)/λ(v*;t′) — tprime over tstar
                # (ранее имя/комментарий были инвертированы)
                "ratio_tprime_to_tstar": (1.0 / gap if gap else None),
                # требуемый множитель: во сколько раз λ(v*_t';t') должен
                # превзойти λ(v*;t') для 1d-pass; >1 — нужен рост, <1 — pass
                # с запасом (c15: 0.513 = уже pass, c0: 0.064 = pass с запасом)
                "needed_tprime": (gap / GAP_MARGIN if gap else None),
                # r8: выведено бесплатно (N3-часть): conv=True ⇒ записей
                # i−1 ⇒ stop_iter = n_traj+1 (0→1, 7→8); не-conv → None.
                # r6.3 (д): в r6.3-сторе — точный early_stop_iter (аудит §6.7:
                # len(traj) = early_stop_iter−1: c3 2→3, c11 11→12, c4 4→5)
                "stop_iter_tprime": (atp["early_stop_iter"] if atp.get("early_stop_iter") is not None
                                    else (n + 1 if tp_conv else None)),
                # r6.3 (д): A-разложение (аудит §2): A = λ(v*;t′)/λ(B0max;t′) —
                # перенос v* относительно НЕОПТИМИЗИРОВАННОГО B0-максимума; gap = A/gain
                "b0max_lam_tprime": s1d.get("b0max_lam_tprime", lam_v0_tp),
                "A_transfer": (s1d.get("A_transfer") if s1d.get("A_transfer") is not None
                               else (gap * lam_vs_tp / lam_v0_tp if gap else None)),
                "gap_null": s1d.get("gap_null"),  # p10/p50 — report-диагностик (не гейт)
                "rel_gn_last_tprime": atp.get("rel_gn_last"),
                "gap_1d": gap,
                "near_threshold": s1d.get("near_threshold_flag"),
            }
        rows.append({
            "cell": f"c{c['cell_id']} {c['doc']} L{c['L']} t{c['t']} t'={c['t_prime']}",
            "verdict": c["verdict"],
            "t_ascent": {"converged": conv, "stop": a.get("ascent_stop"),
                         "stop_iter": it, "gnorm": g, "rel_gn": rel_gn_stop,
                         "rel_gn_last": rel_gn_last,  # r5: все клетки
                         # r6.2 (д-4): принятые шаги (backtracking; не итерации)
                         "n_traj_t": len(a["traj"]),
                         # r6.2 (а): pencil v0 (33-й кандидат) — использовался?
                         "v0_pencil_used": a.get("v0_pencil_used"),
                         "gnorm_at": g_at,
                         "a_hi": c["a_hi"], "a_hi2": a2,
                         "gnorm_over_a2": g / a2,
                         "abs_thr_over_a2": 1e-8 / a2},
            "lambda_v0_t": lam_v0_t,
            "lambda_vstar_t": a["lambda_vstar"],
            "gain_t": gain_t,
            "gain_1st_step_t": (lam_1st_t / lam_v0_t
                                if lam_1st_t is not None else None),
            "pencil_over_lambda_vstar": float(c["pencil_report"] / a["lambda_vstar"]),
            "tprime_ascent": row_tp,
        })
    return rows


def main(path):
    d = json.load(open(path))
    res = {"artifact": path,
           "run_summary": run_summary(d),
           "linear_gate_decomp": linear_gate_decomp(d),
           "ascent_table": ascent_table(d)}
    print(json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False))
    base = path.rsplit(".", 1)[0] + "_summary"
    with open(base + ".json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"-> {base}.json", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
