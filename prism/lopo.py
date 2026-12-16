"""prism.lopo — leave-one-prompt-out проекционная машина (общая математика).

Вынесено в ядро по указанию оператора (16.12): общая математика отлаживается
ОДИН раз в ядре, эксперименты только импортируют. Источник — черновик
experiments/e16/e16s_lopo_proj_floor.py (LOPO-проекция дозы Q4−FP по бандлам).

Функции:
  * lopo_direction           — LOPO-единичные направления из по-промптовых
                               векторов дозы + косинусы стабильности;
  * row_channels             — три readout-канала (mean / log-var / frac-порог)
                               по 1D-массиву значений на строках;
  * cluster_multiset_stats   — векторизованные статистики по мульти-множеству
                               выбранных промпт-кластеров (law of total variance);
  * mix_band_power           — MC-кривая мощности для вмешательства
                               «замещение доли строк» (mix) и «диффузный ремонт»
                               (diff) против фиксированной null-полосы.

Гейты с заранее известным ответом (AGENTS п.11d) — tests/test_lopo.py.
Зависимости: только numpy (без torch — модуль безопасен для лёгкого окружения).
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "lopo_direction",
    "row_channels",
    "cluster_multiset_stats",
    "mix_band_power",
    "DEFAULT_LOG_VAR_FLOOR",
]

DEFAULT_LOG_VAR_FLOOR = 1e-30


def lopo_direction(D, eps=1e-12):
    """LOPO-единичные направления из по-промптовых векторов дозы.

    D: (K, dim) float — векторы дозы K промптов.
    u_{-p} = normalize( (sum_q D[q] - D[p]) / (K-1) ) — направление строится
    СТРОГО из других K-1 промптов (нет leakage промпта p в его собственный
    «фон»).
    Возвращает (u: (K, dim), cos: (K,)), где cos[p] = cos(D[p], u[p]):
    стабильность направления дозы (cos ~ 1 = промпт согласуется с остальными,
    cos ~ -1 = направлен в противоположную сторону).
    Известный ответ (п.11d): все D[p] одинаковы => cos == 1.0 ровно.
    Вырожденный случай (фон = нулевой вектор) — ValueError, не NaN.
    """
    D = np.asarray(D, dtype=np.float64)
    K, dim = D.shape
    if K < 2:
        raise ValueError(f"LOPO требует >= 2 промптов, дано K={K}")
    total = D.sum(axis=0)
    u = np.empty_like(D)
    cos = np.empty(K)
    for p in range(K):
        v = (total - D[p]) / (K - 1)
        nrm = float(np.linalg.norm(v))
        if nrm <= eps:
            raise ValueError(f"вырожденное LOPO-направление на промпте {p}: norm={nrm}")
        u[p] = v / nrm
        dnorm = float(np.linalg.norm(D[p]))
        cos[p] = float(np.dot(D[p], u[p]) / max(dnorm, eps))
    return u, cos


def row_channels(vals, thr0, log_var_floor=DEFAULT_LOG_VAR_FLOOR):
    """Три readout-канала по 1D-массиву значений на строках.

    Возвращает (mean, log(var(ddof=1)) с floor'ом, frac(vals < thr0)).
    Floor обязателен: var = 0 (константный ряд) даёт log(0) = -inf, а
    артефакт через dump_json_atomic не принимает NaN/Inf (allow_nan=False).
    Ноль не «меньше» порога: frac при всех vals == 0 и thr0 == 0 = 0.0.
    """
    vals = np.asarray(vals, dtype=np.float64)
    m = float(vals.mean())
    v = max(float(vals.var(ddof=1)), log_var_floor)
    return m, float(np.log(v)), float((vals < thr0).mean())


def cluster_multiset_stats(idx, m_p, w_p, f_p, n_per_prompt,
                           log_var_floor=DEFAULT_LOG_VAR_FLOOR):
    """Векторизованные статистики по мульти-множеству выбранных промпт-кластеров.

    idx: (B, K) int — выборки промптов С возвращением (строка b = одна MC-реплика).
    m_p/w_p/f_p: (K,) — по-промптовое среднее / дисперсия (ddof=1) / доля строк
    ниже порога.
    n_per_prompt: число строк на промпт (константа; строки внутри промпта
    не выборочные — кластер берётся целиком).
    Pooled-дисперсия = точная pooled-дисперсия ВСЕХ ячеек реплики
    (то же статистика, что считает mix_band_power на power-стороне —
    AGENTS §1 «одинаковая статистика на обеих сторонах сравнения»):
      Total SS = (R-1)*sum_p w_p  +  R*sum_p (m_p - grand_m)^2,
      Var = Total SS / (N - 1),  N = R*K.
    (Предыдущая формула SS = R*sum_p(w_p + m_p^2) − N*grand^2 систематически
    завышала дисперсию на sum_p w_p/(N-1) — член внутри-кластеровых СС был
    R*w_p вместо (R-1)*w_p; при w_p = 0 обе формулы совпадают, поэтому
    исходный known-answer тест (w_p=0) дефект не покрывал. Найдено само-ревью
    LOPO r3, 16.12: L4 traj-lvar power(α=0) = 0.165 против номинала 0.05 —
    механизм измерен: band-сторона (эта функция) и power-сторона
    (mix_band_power, raw pooled variance) считали разные статистики.)
    Возвращает (means, log_vars, fracs) — массивы длины B.
    """
    idx = np.asarray(idx)
    K = len(m_p)
    n_p = int(n_per_prompt)
    N = n_p * K
    m_p = np.asarray(m_p, dtype=np.float64)
    w_p = np.asarray(w_p, dtype=np.float64)
    f_p = np.asarray(f_p, dtype=np.float64)
    idx_m = m_p[idx]
    idx_w = w_p[idx]
    idx_f = f_p[idx]
    means = idx_m.mean(axis=1)
    # (R-1)*w_p = точная СС внутри кластера (w_p с ddof=1);
    # R*sum_p (m_p - grand_m)^2 = Р*[(sum m_p^2) − (sum m_p)^2/K]
    sq_between = (idx_m ** 2).sum(axis=1) - (idx_m.sum(axis=1) ** 2) / K
    ss = (n_p - 1) * idx_w.sum(axis=1) + n_p * sq_between
    var = ss / (N - 1)
    return means, np.log(np.maximum(var, log_var_floor)), idx_f.mean(axis=1)


def mix_band_power(rows_by_prompt, alphas, n_mc, seed, thr0, band,
                   log_var_floor=DEFAULT_LOG_VAR_FLOOR):
    """MC-кривая мощности для вмешательства «замещение доли строк».

    rows_by_prompt: (K, R) float64 — проекции строк (K промптов, R строк на промпт).
    alphas: последовательность alpha.
    Для каждого alpha и каждой MC-реплики берётся ОДНО мульти-множество из
    K промптов (строки = все R строк каждого промпта). Режимы:
      mix : строки заменяются на 0.0 с вероятностью alpha (замещённая строка
            берётся из FP-руки, чья проекция на дозу = 0); при alpha == 0
            маски нет вообще (калибровка, не «mask с вероятностью 0»);
      diff: строки умножаются на (1 - alpha) (диффузный ремонт каждой строки).
    Оба режима делят ОДНИ MC-выборы (парные оценки мощности).
    band: {"mean": [lo, hi], "lvar": [lo, hi], "frac": [lo, hi]} — null-полоса
    (например, эмпирические 2.5/97.5 квантили под H0).
    Возвращает {str(a): {"mix": {ch: rate}, "diff": {ch: rate}}} — доля реплик
    со статистикой вне полосы (мощность на этом alpha).
    """
    rng = np.random.default_rng(seed)
    rows_by_prompt = np.asarray(rows_by_prompt, dtype=np.float64)
    K = rows_by_prompt.shape[0]
    out = {}
    for a in alphas:
        a = float(a)
        idx = rng.integers(0, K, size=(n_mc, K))
        vals = rows_by_prompt[idx]                       # (B, K, R)
        if a == 0.0:
            mixed = vals                                 # калибровка: без маски
        else:
            mask = rng.random(vals.shape, dtype=np.float32) < a
            mixed = np.where(mask, 0.0, vals)
        d_vals = (1.0 - a) * vals
        entry = {}
        for mode, mat in (("mix", mixed), ("diff", d_vals)):
            m = mat.mean(axis=(1, 2))
            lvar = np.log(np.maximum(mat.var(axis=(1, 2), ddof=1), log_var_floor))
            frac = (mat < thr0).mean(axis=(1, 2))
            entry[mode] = {
                "mean": float(((m < band["mean"][0]) | (m > band["mean"][1])).mean()),
                "lvar": float(((lvar < band["lvar"][0]) | (lvar > band["lvar"][1])).mean()),
                "frac": float(((frac < band["frac"][0]) | (frac > band["frac"][1])).mean()),
            }
        out[f"{a}"] = entry
        del vals, mixed, d_vals
    return out
