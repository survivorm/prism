"""prism.lopo — LOPO (leave-one-out) проекционная машина (общая математика).

Вынесено в ядро по указанию оператора (16.12): общая математика отлаживается
ОДИН раз в ядре, эксперименты только импортируют. Источник — черновик
experiments/e16/e16s_lopo_proj_floor.py (LOPO-проекция дозы Q4−FP по бандлам).
Название «leave-one-prompt-out» — от исходного черновика; объект
leave-one-OUT-единицы (промпт ИЛИ шаг) несёт вызывающий: машины r3/r4
используют step-LOPO (D_p = среднее дозы по траекториям на шаге p), что
честнее именовать step-LOPO (долг TZ SB11 §10.1 закрыт этой ревизией ядра).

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
    NaN/Inf на входе — ValueError (п.11d: вырожденный вход падает явно,
    не молча превращаясь в NaN-косинусы в артефакте).
    """
    D = np.asarray(D, dtype=np.float64)
    if not np.all(np.isfinite(D)):
        raise ValueError(f"lopo_direction: D несёт NaN/Inf (NaN={int(np.isnan(D).sum())}, "
                         f"Inf={int(np.isinf(D).sum())}) — вход вырожден, не молчим")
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
    Вырожденный вход (len(vals) < 2): var(ddof=1) = NaN, и Python
    max(NaN, floor) вернул бы NaN — вместо этого возвращается floor
    явно (п.11d: вырожденный вход = явная константа, не молчаливый NaN).
    """
    vals = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(vals)) or not np.isfinite(float(thr0)):
        raise ValueError(f"row_channels: NaN/Inf на входе (NaN={int(np.isnan(vals).sum())}, "
                         f"Inf={int(np.isinf(vals).sum())}, thr0={thr0}) — вход вырожден, не молчим")
    m = float(vals.mean())
    if vals.size < 2:
        v = log_var_floor
    else:
        v = max(float(vals.var(ddof=1)), log_var_floor)
    return m, float(np.log(v)), float((vals < thr0).mean())


def _replica_stats(m_bk, w_bk, f_bk, n_per_prompt, log_var_floor=DEFAULT_LOG_VAR_FLOOR):
    """ОДНА формула статистик реплики (AGENTS §1: обе стороны сравнения — один код).

    m_bk/w_bk/f_bk: (B, K) — по-репликно по-«промптам» (слотам) среднее /
    дисперсия (ddof=1) / доля строк ниже порога; каждый слот несёт n_per_prompt
    строк. Pooled-дисперсия = точная pooled-дисперсия ВСЕХ ячеек реплики
    (law of total variance):
      Total SS = (R-1)*sum_k w_k + R*sum_k (m_k - grand_m)^2,
      Var = Total SS / (N - 1),  N = R*K.
    Вырожденный случай R == 1: внутри-кластерная дисперсия НЕ определена
    (var одного элемента с ddof=1 = NaN), а в IEEE 0·NaN = NaN — тогда член
    (R-1)·Σw_k молча превращает ВСЮ формулу в NaN (ловушка найдена внешним
    ревью ядра 17.12 и воспроизведена числом: mix-режим row-iid-единицы,
    вызов r4-скрипта L271 `mix_band_power(projs.ravel()[:, None], ...)`).
    Математически при R = 1 pooled-дисперсия N ячеек = дисперсия K значений
    слотов, т.е. член (R-1)·Σw_k обязан трактоваться как 0, а не 0·NaN;
    поэтому при R == 1 w_bk заменяется нулями ДО арифметики.
    cluster_multiset_stats (band-сторона: MC-мульти-множество промптов) и
    mix_band_power (power-сторона: материализованные строки реплики) обязаны
    вызывать ЭТУ функцию, а не переписывать формулу заново (прецедент r3:
    две копии одной формулы разошлись, L4 power(α=0) = 0.165 против 0.05).
    Гейт равенства сторон до 1e-12 — tests/test_lopo.py.
    """
    m_bk = np.asarray(m_bk, dtype=np.float64)
    w_bk = np.asarray(w_bk, dtype=np.float64)
    f_bk = np.asarray(f_bk, dtype=np.float64)
    R = int(n_per_prompt)
    K = m_bk.shape[1]
    N = R * K
    means = m_bk.mean(axis=1)
    if R == 1:
        # var одного элемента (ddof=1) не определён; член (R-1)·Σw = 0 по смыслу.
        w_bk = np.zeros_like(w_bk)
    # R*m_p^2 − (R*m_sum)^2/K = R*sum_k (m_k − grand_m)^2 (алгебраически то же)
    sq_between = (m_bk ** 2).sum(axis=1) - (m_bk.sum(axis=1) ** 2) / K
    ss = (R - 1) * w_bk.sum(axis=1) + R * sq_between
    var = ss / (N - 1)
    return means, np.log(np.maximum(var, log_var_floor)), f_bk.mean(axis=1)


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
    n_p = int(n_per_prompt)
    m_p = np.asarray(m_p, dtype=np.float64)
    w_p = np.asarray(w_p, dtype=np.float64)
    f_p = np.asarray(f_p, dtype=np.float64)
    if not (np.all(np.isfinite(m_p)) and np.all(np.isfinite(w_p)) and np.all(np.isfinite(f_p))):
        raise ValueError("cluster_multiset_stats: NaN/Inf в m_p/w_p/f_p — вход вырожден, не молчим")
    # band-сторона: MC-мульти-множество промптов (слоты реплики = idx).
    return _replica_stats(m_p[idx], w_p[idx], f_p[idx], n_p, log_var_floor)


def mix_band_power(rows_by_prompt, alphas, n_mc, seed, thr0, band,
                   log_var_floor=DEFAULT_LOG_VAR_FLOOR):
    """MC-кривая мощности для вмешательства «замещение доли строк».

    rows_by_prompt: (K, R) float64 — проекции строк (K промптов, R строк на промпт).
    alphas: последовательность alpha.
    Для каждого alpha и каждой MC-реплики берётся ОДНО мульти-множество из
    K промптов (строки = все R строк каждого промпта). Режимы:
      mix : КАЖДАЯ строка (промпт, строка) заменяется на 0.0 НЕЗАВИСИМО
            с вероятностью alpha (поклеточная биномиальная маска: число
            замещённых строк в реплике ~ Binomial(K*R, alpha), а НЕ ровно
            alpha-доля строк). При alpha == 0 маски нет вообще (калибровка,
            не «mask с вероятностью 0»);
      diff: строки умножаются на (1 - alpha) (диффузный ремонт каждой строки).
    КОНТРАКТ вызывающего (внешнее ревью LOPO, точка 1): ядро
    representation-agnostic, и 0.0 осмысленно ТОЛЬКО если вызывающий
    гарантирует, что 0.0 = значение референсного (нулевого) плеча ДАННОЙ
    строки в его представлении. В dose-представлении (rows = x − x_ref,
    например LOPO r4: rows = проекции дозы Q4−FP) референсное плечо
    тождественно 0 для каждой строки, поэтому замена на 0.0 = замена на
    собственное референсное значение строки (в т.ч. при alpha = 1).
    Для НЕ-dose представлений (сырые проекции вокруг центроида) замена на
    0.0 неверна: строки референсного плеча разбросаны вокруг центроида,
    и 0.0-замена искусственно обнуляет их дисперсию (lvar-канал мерит
    обнуление, а не возврат). mix_band_power с rows сырого плеча не
    вызывать.
    Оба режима делят ОДНИ MC-выборы (парные оценки мощности внутри одного
    alpha); между разными alpha выборы НЕЗАВИСИМЫ (не парные по alpha).
    band: {"mean": [lo, hi], "lvar": [lo, hi], "frac": [lo, hi]} — null-полоса
    (например, эмпирические 2.5/97.5 квантили под H0).
    Возвращает {str(a): {"mix": {ch: rate}, "diff": {ch: rate}}} — доля реплик
    со статистикой вне полосы (мощность на этом alpha).
    """
    rng = np.random.default_rng(seed)
    rows_by_prompt = np.asarray(rows_by_prompt, dtype=np.float64)
    if not np.all(np.isfinite(rows_by_prompt)):
        raise ValueError(f"mix_band_power: NaN/Inf в rows (NaN={int(np.isnan(rows_by_prompt).sum())}, "
                         f"Inf={int(np.isinf(rows_by_prompt).sum())}) — вход вырожден, не молчим")
    for ch_key, (lo, hi) in (("mean", band["mean"]), ("lvar", band["lvar"]), ("frac", band["frac"])):
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(f"mix_band_power: NaN/Inf в band['{ch_key}'] = ({lo}, {hi})")
    K = rows_by_prompt.shape[0]
    R = rows_by_prompt.shape[1]
    out = {}
    for a in alphas:
        a = float(a)
        idx = rng.integers(0, K, size=(n_mc, K))
        vals = rows_by_prompt[idx]                       # (B, K, R)
        if a == 0.0:
            mixed = vals                                 # калибровка: без маски
        else:
            # float64-маска (внешнее ревью LOPO, точка 3b): float32-граница
            # ~1.2e-7 искажает extreme-alpha (1e-8, 1-1e-8); память не вопрос.
            mask = rng.random(vals.shape) < a
            mixed = np.where(mask, 0.0, vals)
        d_vals = (1.0 - a) * vals
        entry = {}
        for mode, mat in (("mix", mixed), ("diff", d_vals)):
            # power-сторона: та же формула, что band-сторона (AGENTS §1).
            m_stat = mat.mean(axis=2)
            if R == 1:
                # Дисперсия одного элемента (ddof=1) не определена (NaN +
                # RuntimeWarning); член (R-1)·Σw трактуется как 0 по смыслу
                # (_replica_stats) — передаём нули вместо NaN-пути.
                v_stat = np.zeros_like(m_stat)
            else:
                v_stat = mat.var(axis=2, ddof=1)
            m, lvar, frac = _replica_stats(
                m_stat, v_stat,
                (mat < thr0).mean(axis=2), R, log_var_floor)
            entry[mode] = {
                "mean": float(((m < band["mean"][0]) | (m > band["mean"][1])).mean()),
                "lvar": float(((lvar < band["lvar"][0]) | (lvar > band["lvar"][1])).mean()),
                "frac": float(((frac < band["frac"][0]) | (frac > band["frac"][1])).mean()),
            }
        out[f"{a}"] = entry
        del vals, mixed, d_vals
    return out
