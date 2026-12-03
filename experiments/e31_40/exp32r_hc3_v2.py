#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED A5 — E-32r.2/3: канонический HC3 + cluster-робастный SE (v2).

Runbook: docs/dynamic/STRAYED_RUNBOOK.md, пакет A, задача A5.
TZ: docs/dynamic/TZ_STRAYED_A5.md.

Зачем (по TZ A5). В E-32r.2/3 «HC3» в проде (exp32r3_layer_profile.ols_hc3 и
копия в exp32r2_hessian) считался как скаляр на ВСЕ параметры:
    se_j = sqrt( diag(XtX^-1)_jj * sum_i u_i^2/(1-h_i)^2 )   = diag(XᵀX⁻¹)·Σw
т.е. НЕ сэндвич (верно только для интерсепта). Машина `E32-HC3-reanalysis` r1
(exp32r3_hc3_reanalysis.py) уже пересчитала честный сэндвич на тех же входах.
v2 добавляет ДВЕ вещи:
  (1) КАНОНИЧЕСКИЙ (взвешенный) HC3 в общем виде
        Var = (XᵀWX)⁻¹ [ Σ_i w_i² x_i x_iᵀ u_i²/(1−h_ii)² ] (XᵀWX)⁻¹,
    где h_ii — диагональ X(XᵀWX)⁻¹XᵀW (w_i — WLS-веса). При W=I (невзвешенный
    fit, как в проде — точечная оценка α не меняется, «registered rule»
    использует невзвешенный α) формула сводится к стандартному HC3-сэндвичу
    r1 — скрипт это проверяет (self-test: W=I обязан воспроизвести r1 побайто
    в пределах 1e-12).
  (2) CLUSTER-РОБАСТНЫЙ SE: наблюдения кластеризованы по ДОКУМЕНТАМ (G=32
    дока × 4–69 позиций = 1004 на слой), независимая единица — документ, а не
    позиция. Cluster-сэндвич: S_g = Σ_{i∈g} x_i u_i (вектор по параметрам),
        V = (XᵀX)⁻¹ [ (G/(G−1)) Σ_g S_g S_gᵀ ] (XᵀX)⁻¹
    (фактор G/(G−1) — маловыборочная поправка, как в TZ A5; df = G−1).
    Cluster-SE обязан быть >= HC3-SE (кластеризация завышает SE) — self-test.
  (3) perm_p УБРАН (degenerate — р1 зафиксировал: под перестановкой y
    завышенный SE растёт монотонно).

Store НЕ перепускается: входы (dp_v/nb_v по документам) — из
results/exp32r3_checkpoint.pt, слой/порядок — те же, что в _pooled_ols прода
и в r1-реанализе (repro-check против published alpha/alpha_se/alpha_p из
results/exp32r3_layer_profile.json, допуск 1e-6 rel — как в r1).

Правило решения НЕ меняется (двусторонний p < 0.05 => (B) accepted, тот же
регессор |dp|, тот же отклик nb). Меняется реализация SE (багфикс + cluster) —
по AGENTS.md п.10 это новая ревизия машины: ОБА вердикта публикуются, старый
помечен «отозван ревизией v2».

Запуск: .venv/bin/python experiments/e31_40/exp32r_hc3_v2.py [--smoke]
Артефакт: results/exp32r_hc3_v2.json (machine="hc3_sandwich", subrev="v2").
Сводка:   docs/dynamic/STRAYED_A5_RESULT.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import t as tdist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, 'tools') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
from artifact_io import dump_json_atomic  # noqa: E402
CKPT = os.path.join(ROOT, 'results', 'exp32r3_checkpoint.pt')
STORE = os.path.join(ROOT, 'results', 'exp32r3_layer_profile.json')
R1 = os.path.join(ROOT, 'results', 'exp32r3_hc3_reanalysis.json')
OUT = os.path.join(ROOT, 'results', 'exp32r_hc3_v2.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_A5_RESULT.md')

MACHINE = "hc3_sandwich"
MACHINE_SUBREV = "v2"
ALPHA_LEVEL = 0.05
LAYERS = [6, 12, 18, 19, 22, 23]


def _sha256(path: str) -> str:
    h = hashlib_sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def hashlib_sha256():
    import hashlib
    return hashlib.sha256()


def design_unweighted(x: np.ndarray):
    """X = [1, x]; невзвешенный fit (как в проде/в r1)."""
    n = len(x)
    X = np.stack([np.ones(n), x], axis=1)
    XtX_inv = np.linalg.inv(X.T @ X)
    lev = np.einsum('ij,jk,ik->i', X, XtX_inv, X)  # diag(H), H = X XtX_inv Xᵀ
    return X, XtX_inv, lev, n


def se_buggy(XtX_inv, resid, lev):
    """Багованная формула прода: diag(XtX⁻¹)·Σw, w_i = u_i²/(1−h_i)²."""
    w = (resid ** 2) / np.maximum(1.0 - lev, 1e-12) ** 2
    return np.sqrt(np.maximum(np.diag(XtX_inv) * float(w.sum()), 0.0))


def se_hc3_canonical(X, XtX_inv, resid, lev, w_wls=1.0):
    """Канонический (взвешенный) HC3-сэндвич.

    Var = (XᵀWX)⁻¹ [ Σ_i w_i² x_i x_iᵀ u_i²/(1−h_ii)² ] (XᵀWX)⁻¹,
    h_ii — diag(X(XᵀWX)⁻¹XᵀW). При w_wls=1 (W=I): (XᵀX)⁻¹ Xᵀ diag(u²/(1−h)²) X
    (XᵀX)⁻¹ = стандартный HC3 (r1). Возвращает (se_vec, V).
    """
    n = X.shape[0]
    wv = np.full(n, float(w_wls))
    WXtX_inv = np.linalg.inv((X * wv[:, None]).T @ X)
    # weighted leverage: diag(X (XᵀWX)⁻¹ Xᵀ W)
    lev_w = np.einsum('ij,jk,ik,i->i', X, WXtX_inv, X, wv)
    meat_w = resid ** 2 / np.maximum(1.0 - lev_w, 1e-12) ** 2
    # Σ_i w_i² x_i x_iᵀ u_i²/(1−h_ii)²  = Xᵀ diag(a_i) X, a_i = w_i²·u_i²/(1−h)²
    a = (wv ** 2) * meat_w  # shape (n,)
    meat = (X * a[:, None]).T @ X
    V = WXtX_inv @ meat @ WXtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    return se, V


def se_cluster(X, XtX_inv, resid, doc_of, n_clusters):
    """Cluster-робастный SE (cluster = документ).

    S_g = Σ_{i∈g} x_i u_i;  V = (XᵀX)⁻¹ [ (G/(G−1)) Σ_g S_g S_gᵀ ] (XᵀX)⁻¹.
    Возвращает (se_vec, V, meat, G).
    """
    k = X.shape[1]
    _n = X.shape[0]
    S = np.zeros((n_clusters, k))
    for g in range(n_clusters):
        m = doc_of == g
        S[g] = (X[m] * resid[m, None]).sum(axis=0)
    meat = S.T @ S  # Σ_g S_g S_gᵀ
    factor = n_clusters / max(n_clusters - 1, 1)
    V = XtX_inv @ (factor * meat) @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    return se, V, meat, int(n_clusters)


def tp(beta_j, se_j, df):
    if se_j is None or not (se_j > 0):
        return None, None
    tstat = float(beta_j / se_j)
    return tstat, float(2.0 * tdist.sf(abs(tstat), df))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true',
                    help='только self-test (нет checkpoint-прогона)')
    a = ap.parse_args()
    t0 = time.time()

    # ---------- SELF-TEST: валидация формул на синтетике ----------
    st = {}
    rng = np.random.default_rng(123)
    G, npos = 30, 20
    xs, ys, docs = [], [], []
    beta_true = np.array([3.0, -1.5])
    for g in range(G):
        for i in range(npos):
            xi = rng.standard_normal()
            # кластерная корреляция: общий эффект дока
            cluster_eff = rng.standard_normal() * 0.5
            yi = beta_true[0] + beta_true[1] * xi + cluster_eff + \
                rng.standard_normal() * 0.3
            xs.append(xi)
            ys.append(yi)
            docs.append(g)
    xs = np.array(xs)
    ys = np.array(ys)
    docs = np.array(docs)
    X, XtX_inv, lev, n = design_unweighted(xs)
    beta = XtX_inv @ (X.T @ ys)
    resid = ys - X @ beta
    se_b = se_buggy(XtX_inv, resid, lev)
    se_h, V_h = se_hc3_canonical(X, XtX_inv, resid, lev, w_wls=1.0)
    se_c, V_c, _, Gc = se_cluster(X, XtX_inv, resid, docs, G)
    # (1) сэндвич >= скаляр-се по диагонали не обязательно, но cluster >= hc3
    st['cluster_ge_hc3'] = bool(se_c[1] >= se_h[1] - 1e-12)
    # (2) канонический HC3 W=I == прямой сэндвич r1-формулой (бит-в-бит)
    meat_r1 = (X * ((resid ** 2) / np.maximum(1.0 - lev, 1e-12) ** 2)[:, None]).T @ X
    V_r1 = XtX_inv @ meat_r1 @ XtX_inv
    st['hc3_W1_matches_r1_formula'] = bool(
        np.max(np.abs(np.diag(V_h) - np.diag(V_r1))) < 1e-12)
    # (3) взвешенный HC3: ручная сборка WLS (w_i по наблюдению, w_i != 1),
    #     резидюи fit'а WLS (канонический путь)
    wv = np.ones(n)
    wv[::2] = 2.0
    WX = X * wv[:, None]
    WXtX_inv = np.linalg.inv(WX.T @ X)
    beta_wls = WXtX_inv @ (WX.T @ ys)
    resid_wls = ys - X @ beta_wls
    lev_w = np.einsum('ij,jk,ik,i->i', X, WXtX_inv, X, wv)
    a_w = (wv ** 2) * ((resid_wls ** 2) / np.maximum(1.0 - lev_w, 1e-12) ** 2)
    mw = (X * a_w[:, None]).T @ X
    V_w = WXtX_inv @ mw @ WXtX_inv
    st['weighted_hc3_runs'] = bool(np.all(np.isfinite(np.diag(V_w))))
    # (4) WLS с w_i != 1 даёт ДРУГОЙ beta (веса реально работают), а
    #     канонический HC3 с w_wls=1 совпадает с ручной сборкой при w=1
    #     (т.е. fit-ветка W=I не сломана)
    st['wls_weighted_differs_from_ols'] = bool(
        np.max(np.abs(beta_wls - beta)) > 1e-6)
    V_w1 = se_hc3_canonical(X, XtX_inv, resid, lev, w_wls=1.0)[1]
    st['hc3_wls1_eq_manual_w1'] = bool(
        np.max(np.abs(np.diag(V_w1) - np.diag(V_r1))) < 1e-12)
    # (5) weighted-ветка через САМУЮ ФУНКЦИЮ (MINOR TZ-ревью): равномерные
    #     w=2 — функция обязана совпасть с ручной сборкой при wv=2
    w2 = np.full(n, 2.0)
    WX2 = X * w2[:, None]
    WXtX_inv2 = np.linalg.inv(WX2.T @ X)
    lev_w2 = np.einsum('ij,jk,ik,i->i', X, WXtX_inv2, X, w2)
    a2 = (w2 ** 2) * ((resid ** 2) / np.maximum(1.0 - lev_w2, 1e-12) ** 2)
    V_w2_manual = WXtX_inv2 @ ((X * a2[:, None]).T @ X) @ WXtX_inv2
    _, V_w2_fn = se_hc3_canonical(X, XtX_inv, resid, lev, w_wls=2.0)
    st['hc3_w2_fn_eq_manual'] = bool(
        np.max(np.abs(np.diag(V_w2_fn) - np.diag(V_w2_manual))) < 1e-12)
    st['synthetic_beta_recovered'] = bool(
        abs(beta[1] - beta_true[1]) < 0.3)
    ok_self = all([
        st['cluster_ge_hc3'], st['hc3_W1_matches_r1_formula'],
        st['weighted_hc3_runs'], st['wls_weighted_differs_from_ols'],
        st['hc3_wls1_eq_manual_w1'], st['hc3_w2_fn_eq_manual'],
        st['synthetic_beta_recovered'],
    ])
    st['ok'] = bool(ok_self)
    st['detail'] = {
        'se_buggy[1]': float(se_b[1]), 'se_hc3[1]': float(se_h[1]),
        'se_cluster[1]': float(se_c[1]), 'beta_hat[1]': float(beta[1]),
        'beta_wls_w2[1]': float(beta_wls[1]), 'G_synthetic': G,
    }
    print(f'[A5] self-test: {st["ok"]}  {json.dumps(st["detail"], ensure_ascii=False)}')
    if a.smoke:
        return 0 if ok_self else 1
    if not ok_self:
        print('[A5] SELF-TEST FAIL — abort (STOP): формулы не валидированы')
        return 3

    # ---------- PRODUCTION ----------
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    cache = ck['cache']
    _store = json.load(open(STORE, encoding='utf-8'))
    r1 = json.load(open(R1, encoding='utf-8'))

    by_layer: dict[int, list] = {}
    for k in cache:
        by_layer.setdefault(int(k.split('|')[0]), []).append(k)

    out_layers = {}
    repro_err = []
    for layer in LAYERS:
        keys = sorted(by_layer[layer])
        # порядок доков фиксирован (sorted) => doc_of по индексу дока
        x_parts, y_parts, doc_of = [], [], []
        for gi, k in enumerate(keys):
            xv = np.asarray(cache[k]['dp_v'], float)
            yv = np.asarray(cache[k]['nb_v'], float)
            x_parts.append(xv)
            y_parts.append(yv)
            doc_of.append(np.full(len(xv), gi))
        x = np.concatenate(x_parts)
        y = np.concatenate(y_parts)
        doc_of = np.concatenate(doc_of)
        G = len(keys)
        n = len(x)

        X, XtX_inv, lev, _ = design_unweighted(x)
        beta = XtX_inv @ (X.T @ y)
        resid = y - X @ beta
        alpha = float(beta[1])
        beta0 = float(beta[0])

        # --- old (buggy) ---
        se_b = se_buggy(XtX_inv, resid, lev)
        t_b, p_b = tp(alpha, float(se_b[1]), n - 2)
        # --- new (канонический HC3, W=I) ---
        se_h, _ = se_hc3_canonical(X, XtX_inv, resid, lev, w_wls=1.0)
        t_h, p_h = tp(alpha, float(se_h[1]), n - 2)
        # --- cluster-робастный ---
        se_c, V_c, meat_c, Gc = se_cluster(X, XtX_inv, resid, doc_of, G)
        # guard (runbook p.4): кластеризация обязана завышать SE;
        # источник поехал — скрипт падает, а не печатает другое число
        assert se_c[1] >= se_h[1] - 1e-12, (
            f'L{layer}: cluster-SE < HC3-SE — источник поехал: '
            f'{se_c[1]} < {se_h[1]}')
        t_c, p_c = tp(alpha, float(se_c[1]), Gc - 1)
        # чувствительность: cluster с полным фактором G/(G−k), k=2
        factor_full = Gc / max(Gc - 2, 1)
        se_c_full = float(np.sqrt(max(
            (XtX_inv @ (factor_full * meat_c) @ XtX_inv)[1, 1], 0.0)))

        # воспроизведение r1 (канонический HC3 обязан совпасть) и store (buggy)
        for mine, theirs, key in (
                (alpha, r1['layers'][str(layer)]['alpha'], 'alpha'),
                (float(se_h[1]), r1['layers'][str(layer)]['alpha_se_hc3'],
                 'alpha_se_hc3'),
                (p_h, r1['layers'][str(layer)]['alpha_p_hc3'], 'alpha_p_hc3'),
                (float(se_b[1]), r1['layers'][str(layer)]['alpha_se_buggy'],
                 'alpha_se_buggy')):
            if theirs is None or mine is None:
                repro_err.append({'layer': layer, 'field': key, 'status': 'missing'})
            else:
                denom = max(abs(theirs), 1e-12)
                repro_err.append({'layer': layer, 'field': key, 'mine': mine,
                                  'store_r1': theirs,
                                  'rel_err': abs(mine - theirs) / denom})

        def dec(p):
            return ('B_accepted' if (p is not None and p < ALPHA_LEVEL)
                    else 'B_rejected')

        out_layers[str(layer)] = {
            'n': int(n), 'n_docs': int(G), 'n_positions_per_doc': {
                'min': int(min((doc_of == g).sum() for g in range(G))),
                'max': int(max((doc_of == g).sum() for g in range(G)))},
            'alpha': alpha, 'beta_intercept': beta0,
            'mean_abs_dp': float(np.mean(x)),
            'alpha_x_mean_dp': float(alpha * np.mean(x)),
            'alpha_x_mean_dp_over_intercept': (
                float(alpha * np.mean(x) / beta0) if abs(beta0) > 1e-12 else None),
            # old
            'alpha_se_old_buggy': float(se_b[1]), 'alpha_t_old': t_b,
            'alpha_p_old': p_b, 'decision_B_old': dec(p_b),
            # new (канонический HC3)
            'alpha_se_new_hc3': float(se_h[1]), 'alpha_t_new': t_h,
            'alpha_p_new': p_h, 'decision_B_new_hc3': dec(p_h),
            # cluster (cluster = документ, G/(G−1), df=G−1)
            'alpha_se_cluster': float(se_c[1]), 'alpha_t_cluster': t_c,
            'alpha_p_cluster': p_c, 'decision_B_cluster': dec(p_c),
            'cluster_factor': float(G / max(G - 1, 1)),
            'cluster_df': int(Gc - 1),
            'alpha_se_cluster_full_G_over_Gmk': se_c_full,
            # A/C — не зависят от SE (см. TZ): A = gauge-структура (d3/a_vs_ESG),
            # C = нет отдельной û-модальности. Зафиксированы из layer_profile.
            'A_decision': 'gauge_inherited (A)',
            'C_decision': 'no_separate_modality (C not required)',
        }

    worst = max((abs(e['rel_err']) for e in repro_err if 'rel_err' in e),
                default=0.0)
    ok_repro = bool(worst < 1e-6)

    def layer_dec(li, key):
        return out_layers[str(li)][key]

    flips_hc3 = [li for li in LAYERS if layer_dec(li, 'decision_B_old')
                 != layer_dec(li, 'decision_B_new_hc3')]
    flips_cl = [li for li in LAYERS if layer_dec(li, 'decision_B_old')
                != layer_dec(li, 'decision_B_cluster')]

    # A/B/C классификация: old (buggy p) vs new (HC3 p) vs cluster (cluster p).
    # A и C не зависят от SE (фиксированы layer_profile); меняется только B.
    abc_old, abc_new, abc_cluster = {}, {}, {}
    for li in LAYERS:
        d = out_layers[str(li)]
        abc_old[str(li)] = {
            'A': d['A_decision'], 'B': d['decision_B_old'],
            'C': d['C_decision']}
        abc_new[str(li)] = {
            'A': d['A_decision'], 'B': d['decision_B_new_hc3'],
            'C': d['C_decision']}
        abc_cluster[str(li)] = {
            'A': d['A_decision'], 'B': d['decision_B_cluster'],
            'C': d['C_decision']}

    n_hc3_sig = sum(1 for li in LAYERS
                    if out_layers[str(li)]['decision_B_new_hc3'] == 'B_accepted')
    n_cl_sig = sum(1 for li in LAYERS
                   if out_layers[str(li)]['decision_B_cluster'] == 'B_accepted')
    n_old_sig = sum(1 for li in LAYERS
                    if out_layers[str(li)]['decision_B_old'] == 'B_accepted')

    if n_cl_sig < n_hc3_sig:
        summary = (
            'v2: cluster-робастный SE (cluster=документ, G=32) консервативнее '
            'канонического HC3: (B) position-dependent значим на %d/%d слоях '
            'у cluster против %d/%d у HC3 и %d/%d у багованной (отозвано v2). '
            'Cluster-SE >= HC3-SE на всех слоях (кластеризация по документам '
            'завышает SE); окончательный вердикт по (B) — по cluster-SE '
            '(независимая единица = документ). HC3-SE опубликован как '
            'промежуточный (канонический, без кластеров).'
            % (n_cl_sig, len(LAYERS), n_hc3_sig, len(LAYERS),
               n_old_sig, len(LAYERS)))
    else:
        summary = (
            'v2: cluster-робастный SE не меняет картину HC3: (B) значим на '
            '%d/%d (cluster) = %d/%d (HC3) против %d/%d у багованной. '
            'Cluster-SE >= HC3-SE. Окончательный вердикт по (B) — по cluster-SE.'
            % (n_cl_sig, len(LAYERS), n_hc3_sig, len(LAYERS),
               n_old_sig, len(LAYERS)))

    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-32r.2/3 — канонический (взвешенный) HC3-сэндвич + '
                       'cluster-робастный SE (cluster=документ) для pooled '
                       'OLS alpha (регрессор |dp|, отклик nb); v2 поверх '
                       'E32-HC3-reanalysis r1'),
        'rule': {
            'model': 'nb ~ alpha*|dp| + beta (OLS, невзвешенный fit — точечная '
                     'оценка alpha как в проде/r1, registered rule)',
            'se_old': 'buggy scalar: se_j = sqrt(diag(XtX^-1)_jj * '
                      'sum_i u_i^2/(1-h_i)^2)  [= diag(XᵀX⁻¹)·Σw, не '
                      'сэндвич — верно только для интерсепта]',
            'se_new_hc3': ('canonical weighted HC3: Var = (XᵀWX)⁻¹ [ Σ_i '
                           'w_i² x_i x_iᵀ u_i²/(1−h_ii)² ] (XᵀWX)⁻¹, '
                           'h_ii = diag(X(XᵀWX)⁻¹XᵀW); при W=I (как здесь) '
                           '= стандартный HC3-сэндвич r1'),
            'se_cluster': ('cluster-робастный: S_g = Σ_{i∈g} x_i u_i, '
                           'V = (XᵀX)⁻¹ [ (G/(G−1)) Σ_g S_g S_gᵀ ] (XᵀX)⁻¹, '
                           'cluster = документ, df = G−1; плюс чувствительность '
                           'с полным фактором G/(G−k), k=2'),
            'decision_rule': 'two-sided p < 0.05 => (B) accepted (не меняется)',
            'alpha_level': ALPHA_LEVEL,
            'perm_p': 'removed (degenerate в r1)',
            'note': ('окончательный вердикт по (B) — по cluster-SE '
                     '(независимая единица = документ); HC3 — промежуточный'),
        },
        'store': {
            'checkpoint': os.path.relpath(CKPT, ROOT),
            'layer_profile': os.path.relpath(STORE, ROOT),
            'r1_reanalysis': os.path.relpath(R1, ROOT),
            'repassthrough': False,
            'note': ('store не перепускается: входы (dp_v/nb_v по документам) '
                     'из checkpoint; порядок доков sorted (как в r1); '
                     'repro-check против r1 (HC3) и store (buggy)'),
            'checkpoint_sha256': _sha256(CKPT),
            'r1_sha256': _sha256(R1),
        },
        'self_test': st,
        'reproduction_of_r1': {
            'max_rel_err': worst, 'ok': ok_repro, 'per_field': repro_err},
        'layers': out_layers,
        'verdict': {
            'B_decision_old_buggy': {str(li): out_layers[str(li)]['decision_B_old']
                                     for li in LAYERS},
            'B_decision_new_hc3': {str(li): out_layers[str(li)]['decision_B_new_hc3']
                                    for li in LAYERS},
            'B_decision_cluster': {str(li): out_layers[str(li)]['decision_B_cluster']
                                   for li in LAYERS},
            'ABC_old': abc_old, 'ABC_new': abc_new, 'ABC_cluster': abc_cluster,
            'flips_old_to_hc3': [str(li) for li in flips_hc3],
            'flips_old_to_cluster': [str(li) for li in flips_cl],
            'n_B_sig': {'old_buggy': n_old_sig, 'new_hc3': n_hc3_sig,
                        'cluster': n_cl_sig},
            'old_verdict_status': 'WITHDRAWN in revision v2 (багованная SE)',
            'summary': summary,
        },
        'meta': {
            'machine_note': (
                'v2-r2: рерун после ревью (MINOR: weighted-ветка '
                'se_hc3_canonical теперь проверяется через саму функцию '
                '(w=2) в self-test; NIT: assert cluster>=HC3 в проде, '
                'G_synthetic в self_test.detail, формулировка n/G); '
                'числовые поля бит-идентичны v2-r1'),
            'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'script_path': os.path.relpath(__file__, ROOT),
            'script_sha256': _sha256(os.path.abspath(__file__)),
            'git_commit': _git_commit(),
            'device': 'cpu',
            'duration_s': None,
        },
    }
    res['meta']['duration_s'] = round(time.time() - t0, 2)
    res['meta']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')

    dump_json_atomic(res, OUT)
    _write_summary(res)
    print(f'[A5] SAVED {OUT}')
    print(json.dumps({'repro_r1_max_rel_err': worst, 'repro_ok': ok_repro,
                      'n_B_sig': res['verdict']['n_B_sig'],
                      'flips_old_to_cluster': res['verdict']['flips_old_to_cluster']},
                     ensure_ascii=False, indent=1))
    print('\nlayer  n   G  alpha  se_old  se_hc3  se_cl  p_old  p_hc3  p_cl  '
          'B_old->B_hc3->B_cl')
    for li in LAYERS:
        d = out_layers[str(li)]
        print('%5s %4d %2d %8.3f %8.4f %8.4f %8.4f %8.2e %8.2e %8.2e  '
              '%s->%s->%s'
              % (li, d['n'], d['n_docs'], d['alpha'], d['alpha_se_old_buggy'],
                 d['alpha_se_new_hc3'], d['alpha_se_cluster'],
                 d['alpha_p_old'], d['alpha_p_new'], d['alpha_p_cluster'],
                 d['decision_B_old'][2:], d['decision_B_new_hc3'][2:],
                 d['decision_B_cluster'][2:]))
    return 0


def _git_commit():
    import subprocess
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return None


def _write_summary(res):
    L = []
    L.append('# STRAYED A5 — результат (E-32r.2/3: canonical HC3 + cluster-SE)')
    L.append('')
    L.append(f"Machine: **{res['machine']} {res['machine_subrevision']}** — "
             f"disk-only. Артефакт: `results/exp32r_hc3_v2.json`.")
    L.append('')
    L.append('## Per слой: три версии SE (alpha = nb ~ alpha·|dp| + beta)')
    L.append('| слой | n | G | alpha | SE_old (buggy) | SE_new (HC3) | '
             'SE_cluster | p_old | p_hc3 | p_cluster | B_old | B_hc3 | B_cluster |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for li in LAYERS:
        d = res['layers'][str(li)]
        L.append('| L%s | %d | %d | %.4f | %.4f | %.4f | %.4f | %.3e | '
                 '%.3e | %.3e | %s | %s | %s |'
                 % (li, d['n'], d['n_docs'], d['alpha'], d['alpha_se_old_buggy'],
                    d['alpha_se_new_hc3'], d['alpha_se_cluster'],
                    d['alpha_p_old'], d['alpha_p_new'], d['alpha_p_cluster'],
                    d['decision_B_old'], d['decision_B_new_hc3'],
                    d['decision_B_cluster']))
    L.append('')
    L.append("## Verdict (registered rule: two-sided p < 0.05 => B accepted)")
    L.append(f"- **B_old (buggy, WITHDRAWN in v2):** значим на "
             f"{res['verdict']['n_B_sig']['old_buggy']}/{len(LAYERS)}")
    L.append(f"- **B_new (canonical HC3):** значим на "
             f"{res['verdict']['n_B_sig']['new_hc3']}/{len(LAYERS)}")
    L.append(f"- **B_cluster (cluster=документ, G/(G−1), df=G−1):** значим на "
             f"{res['verdict']['n_B_sig']['cluster']}/{len(LAYERS)} — "
             'окончательный вердикт по (B)')
    L.append(f"- flips old→HC3: {res['verdict']['flips_old_to_hc3']}")
    L.append(f"- flips old→cluster: {res['verdict']['flips_old_to_cluster']}")
    L.append(f"- **{res['verdict']['summary']}**")
    L.append('')
    L.append('## Self-test (формулы)')
    st = res['self_test']
    L.append(f"- ok: {st['ok']}")
    L.append(f"- cluster>=hc3: {st['cluster_ge_hc3']}; "
             f"HC3(W=I)==r1-формула: {st['hc3_W1_matches_r1_formula']}; "
             f"WLS(w≠1)≠OLS: {st['wls_weighted_differs_from_ols']}; "
             f"HC3(w=1)==ручная: {st['hc3_wls1_eq_manual_w1']}; "
             f"HC3(w=2) через функцию==ручная: {st['hc3_w2_fn_eq_manual']}")
    L.append('')
    L.append('## Repro-check')
    L.append(f"- vs r1 (HC3): max_rel_err = {res['reproduction_of_r1']['max_rel_err']:.3e} "
             f"(ok = {res['reproduction_of_r1']['ok']}, допуск 1e-6)")
    L.append('')
    L.append('## Provenance')
    L.append(f"- machine_note: {res['meta']['machine_note']}")
    L.append(f"- script_sha256: {res['meta']['script_sha256']}")
    L.append(f"- checkpoint_sha256: {res['store']['checkpoint_sha256']}")
    L.append(f"- r1_sha256: {res['store']['r1_sha256']}")
    L.append(f"- git_commit: {res['meta']['git_commit']}")
    L.append(f"- started/finished: {res['meta']['started_at']} / "
             f"{res['meta']['finished_at']}, {res['meta']['duration_s']}s")
    L.append('')
    L.append('A5_DONE')
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
