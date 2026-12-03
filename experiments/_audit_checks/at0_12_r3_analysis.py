"""AT0_12 r3 — аналитические блоки как функции от (CE_g, CE_t, match_mask).

Выделено из `at0_12_generation.py` (r2), чтобы те же формулы применялись к (а) каждому
домену отдельно, (б) пулу 32 доков, (в) math-подмножеству — и гейт C7 мог сверить
воспроизведение опубликованных чисел r2.

Пре-регистрация: docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md (§2.2–§2.4).
Формулы A/B/C и нулей — БУКВАЛЬНО из r2 (перенос, не переизобретение):
  * drift(L, W_post)  = среднее (CE_g − CE_t) по позициям W_post всех доков пула;
  * N1 sign-null      = mean(s_p·d_p), B итераций, s_p = ±1 (сид 1200+L);
  * N2 r2-окно        = mean_di Spearman(p, CE_g[L23, di, W_match]), нуль — перестановка
                        значений внутри дока (сид 1300);
  * margin            = max(null p99, 0.05);  A/B/C — прежние правила.
Новое (r3): b2_full — тот же вопрос о релаксации, но на ПОЛНОМ человеческом окне
(все позиции 128..254), наблюдаемая Spearman(p, CE_t), пул — среднее per-doc rho,
нуль — внутридоковая перестановка CE_t (сид 1300 + L).
"""
import numpy as np

MARGIN_MIN = 0.05
L23 = 23


def spearman(x, y):
    """Спирмен = Пирсон по рангам (ties: средний ранг не нужен — p без повторов)."""
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else None


def sign_null(d, seed, n_null):
    """N1: парный знаковый нуль — среднее s_p·d_p, n_null итераций (формула r2)."""
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(n_null)
    for b in range(n_null):
        s = rng.choice([-1.0, 1.0], size=n)
        means[b] = (s * d).mean()
    return (float(means.mean()), float(means.std(ddof=1)),
            float(np.percentile(np.abs(means), 99)), means)


def analyze_pool(CEg, CEt, match_mask, layers, idx, n_null,
                 seeds=(1200, 1300), l23=L23, margin_min=MARGIN_MIN):
    """Блоки A/B/C + нули на подмножестве доков `idx` (формулы r2 буквально).

    CEg, CEt: [n_layers, nd, n_pos]; match_mask: bool [nd, n_pos].
    Возвращает dict: n1, rho_ctl (r2-окно), verdicts, n_post/n_match, c4_ratios.
    """
    idx = list(idx)
    _nd = len(idx)
    n_pos = CEg.shape[2]
    li = {L: layers.index(L) for L in layers}

    n1, n1_d = {}, {}
    for L in layers:
        vals = [CEg[li[L], di, ~match_mask[di]] - CEt[li[L], di, ~match_mask[di]]
                for di in idx if (~match_mask[di]).any()]
        if not vals or sum(len(v) for v in vals) < 4:
            n1[str(L)] = {"delta": None, "null_mean_sd": None, "null_mean_p99_abs": None,
                          "z": None, "margin": None, "n_positions": 0}
            continue
        d = np.concatenate(vals)
        n1_d[str(L)] = d
        nm, nsd, np99, _ = sign_null(d, seeds[0] + L, n_null)
        per_doc_d = [float((CEg[li[L], di, ~match_mask[di]]
                            - CEt[li[L], di, ~match_mask[di]]).mean())
                     for di in idx if (~match_mask[di]).any()]
        n1[str(L)] = {"delta": float(d.mean()), "null_mean_mean": nm,
                      "null_mean_sd": nsd, "null_mean_p99_abs": np99,
                      "z": (float(d.mean()) - nm) / nsd if nsd > 0 else None,
                      "margin": max(np99, margin_min), "n_positions": int(len(d)),
                      "n_docs_post": len(per_doc_d),
                      "null_perdoc_sd": (float(np.std(per_doc_d, ddof=1))
                                         if len(per_doc_d) >= 2 else None)}

    # ---- N2: r2-окно (W_match, наблюдаемая CE_g ≡ CE_t, но берём CE_g как в r2) ----
    pos = np.arange(n_pos)
    rho_docs = []
    for di in idx:
        m = match_mask[di]
        if m.sum() < 4:
            continue
        r = spearman(pos[m], CEg[li[l23], di, m])
        if r is not None:
            rho_docs.append(r)
    rho_pooled = float(np.mean(rho_docs)) if rho_docs else None
    n_match = int(sum(int(match_mask[di].sum()) for di in idx))
    n_post = int(sum(int((~match_mask[di]).sum()) for di in idx))

    rho_ctl = {"rho_pooled": rho_pooled, "n_docs": len(rho_docs),
               "n_match_positions": n_match, "n_rho_docs": len(rho_docs)}
    if rho_pooled is not None:
        rng = np.random.default_rng(seeds[1])
        vals = np.empty(n_null)
        for b in range(n_null):
            rs = []
            for di in idx:
                m = match_mask[di]
                if m.sum() < 4:
                    continue
                y = CEg[li[l23], di, m].copy()
                rng.shuffle(y)
                r = spearman(pos[m], y)
                if r is not None:
                    rs.append(r)
            vals[b] = float(np.mean(rs)) if rs else np.nan
        vals = vals[np.isfinite(vals)]
        nm2 = float(vals.mean())
        nsd2 = float(vals.std(ddof=1))
        np99_2 = float(np.percentile(np.abs(vals), 99))
        rho_ctl.update({"null_mean_mean": nm2, "null_mean_sd": nsd2,
                        "null_mean_p99_abs": np99_2,
                        "z": (rho_pooled - nm2) / nsd2 if nsd2 > 0 else None})

    # ---- вердикты A / B / C (правила r2) ----
    a23 = n1[str(l23)]
    if n_post < 16 or a23.get("delta") is None:
        vA, detailA = "NOT_TESTABLE_DIVERGE", {"reason": f"|W_post|={n_post} < 16 "
                                                         f"или Δ не считается",
                                               "n_post": n_post}
    else:
        margin = a23["margin"]
        vA = ("PATH_HOLDS" if abs(a23["delta"]) <= margin
              else ("PATH_LOSES" if a23["delta"] > margin else "PATH_BETTER"))
        detailA = {"delta_L23_post": a23["delta"], "z": a23["z"],
                   "null_mean_p99_abs": a23["null_mean_p99_abs"], "margin": margin,
                   "n_post": n_post}
    if n_match < 16 or rho_pooled is None or len(rho_docs) < 2:
        vB = "NOT_TESTABLE_MATCH"
    elif rho_ctl["rho_pooled"] < 0 and abs(rho_ctl["z"] or 0) >= 3:
        vB = "CE_RELAXES"
    elif rho_ctl["rho_pooled"] > 0 and abs(rho_ctl["z"] or 0) >= 3:
        vB = "CE_RISES"
    else:
        vB = "CE_FLAT"
    if n_post < 16:
        vC, early = "NOT_TESTABLE", []
    else:
        early = [L for L in layers if L < l23
                 and n1[str(L)]["delta"] is not None
                 and n1[str(L)]["delta"] > max(n1[str(L)]["null_mean_p99_abs"], margin_min)]
        vC = "DRIFT_EARLY" if early else "DRIFT_READOUT_ONLY"

    # ---- C4: проверка генератора знакового нуля (формула r2) ----
    c4 = {"rule": ("ratio = null_mean_sd_набл / (sqrt(Σd²)/n) ∈ [0.75,1.30] "
                   "по каждому слою (проверка генератора знакового нуля)"),
          "per_layer": {}}
    ok4 = True
    for L in layers:
        v, d = n1[str(L)], n1_d.get(str(L))
        if v.get("null_mean_sd") is None or d is None or len(d) < 4:
            continue
        n = len(d)
        sd_theory = float(np.sqrt((d * d).sum()) / n)
        ratio = float(v["null_mean_sd"] / sd_theory) if sd_theory > 0 else None
        c4["per_layer"][str(L)] = {"null_mean_sd": v["null_mean_sd"],
                                   "sd_theory_signflip": sd_theory, "ratio": ratio,
                                   "null_perdoc_sd_report": v.get("null_perdoc_sd"),
                                   "n_positions": n}
        ok4 = ok4 and (ratio is not None and 0.75 <= ratio <= 1.30)
    c4["ratio_L23"] = (c4["per_layer"].get(str(l23)) or {}).get("ratio")
    if n_post >= 16:
        ok4 = ok4 and (c4["ratio_L23"] is not None)
    c4["ok"] = bool(ok4)

    return {"n1": n1, "n1_d": n1_d, "rho_ctl": rho_ctl, "c4": c4,
            "n_post": n_post, "n_match": n_match,
            "blocks": {"A_path_post": {"verdict": vA, **detailA},
                       "B_relaxation_match": {"verdict": vB, **rho_ctl},
                       "C_drift_depth": {"verdict": vC, "early_layers": early,
                                         "per_layer_delta": {str(L): n1[str(L)]["delta"]
                                                             for L in layers}}},
            "verdicts": {"A": vA, "B": vB, "C": vC}}


def b2_full(CEt, layers, idx, n_null, seed=1300, margin_min=MARGIN_MIN):
    """B2 (r3): тренд CE_t по ПОЛНОМУ человеческому окну, пул = среднее per-doc rho.

    Наблюдаемая: rho_di(L) = Spearman(p, CE_t[L, di, p]) по всем p окна;
    пул: среднее по докам (равные веса); нуль: внутридоковая перестановка CE_t;
    правило: CE_RISES при z ≥ +3, CE_RELAXES при z ≤ −3, иначе CE_FLAT.
    """
    li = {L: layers.index(L) for L in layers}
    n_pos = CEt.shape[2]
    pos = np.arange(n_pos)
    out = {}
    for L in layers:
        rhos = [spearman(pos, CEt[li[L], di, :])
                for di in idx if np.isfinite(CEt[li[L], di, :]).all()]
        rho = float(np.mean(rhos)) if rhos else None
        rec = {"rho_pooled": rho, "n_docs": len(rhos),
               "per_doc_rho": [round(r, 4) for r in rhos]}
        if rho is not None:
            rng = np.random.default_rng(seed + L)
            vals = np.empty(n_null)
            for b in range(n_null):
                rs = []
                for di in idx:
                    y = CEt[li[L], di, :].copy()
                    if not np.isfinite(y).all():
                        continue
                    rng.shuffle(y)
                    r = spearman(pos, y)
                    if r is not None:
                        rs.append(r)
                vals[b] = float(np.mean(rs)) if rs else np.nan
            vals = vals[np.isfinite(vals)]
            nm, nsd = float(vals.mean()), float(vals.std(ddof=1))
            z = (rho - nm) / nsd if nsd > 0 else None
            rec.update({"null_mean_mean": nm, "null_mean_sd": nsd,
                        "null_mean_p99_abs": float(np.percentile(np.abs(vals), 99)),
                        "z": z,
                        "margin": max(float(np.percentile(np.abs(vals), 99)), margin_min),
                        "verdict": ("CE_RISES" if (z is not None and z >= 3)
                                    else ("CE_RELAXES" if (z is not None and z <= -3)
                                          else "CE_FLAT"))})
        else:
            rec["verdict"] = "NOT_TESTABLE"
        out[str(L)] = rec
    return out
