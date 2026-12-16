"""Гейты с заранее известным ответом (AGENTS п.11d) для prism.lopo.

Ожидаемые ответы зафиксированы ДО данных и, где возможно, вычислены
НЕЗАВИСИМО от реализации (прямой путь: конкатенация массивов, ручная формула).
"""
import math

import numpy as np
import pytest

from prism.lopo import (
    DEFAULT_LOG_VAR_FLOOR,
    cluster_multiset_stats,
    lopo_direction,
    mix_band_power,
    row_channels,
)


# --- lopo_direction ---------------------------------------------------------

def test_lopo_identical_vectors_cos_is_one():
    # Все K векторов одинаковы: u_{-p} параллелен вектору дозы, cos == 1.0 ровно.
    D = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (32, 1))
    u, cos = lopo_direction(D)
    assert float(np.abs(cos - 1.0).max()) < 1e-12
    # Направление совпадает с вектором дозы с точностью до нормировки:
    # [1,2,3,4]/||[1,2,3,4]|| = [1,2,3,4]/sqrt(30)
    expected_u = np.array([1.0, 2.0, 3.0, 4.0]) / math.sqrt(30.0)
    assert float(np.abs(u[0] - expected_u).max()) < 1e-12


def test_lopo_known_one_minus_one_geometry():
    # dim=1: три +1 и один -1. Для промпта -1: фон из трёх +1 => u = +1,
    # cos = -1.0 ровно. Для промптов +1: фон (1+1-1)/3 = 1/3 => u = +1, cos = +1.
    D = np.array([[1.0], [1.0], [1.0], [-1.0]])
    u, cos = lopo_direction(D)
    assert abs(float(cos[3]) - (-1.0)) < 1e-12
    assert float(np.abs(cos[:3] - 1.0).max()) < 1e-12
    assert abs(float(u[3, 0]) - 1.0) < 1e-12


def test_lopo_degenerate_background_raises():
    # Фон (остальные K-1 векторов) = нулевой вектор => ValueError, не NaN/молчание.
    D = np.tile(np.array([0.0, 0.0]), (4, 1))
    with pytest.raises(ValueError):
        lopo_direction(D)


def test_lopo_single_prompt_rejected():
    with pytest.raises(ValueError):
        lopo_direction(np.array([[1.0, 2.0]]))


# --- row_channels -----------------------------------------------------------

def test_row_channels_zeros():
    m, lv, fr = row_channels(np.zeros(100), thr0=0.0)
    assert m == 0.0
    assert fr == 0.0  # ноль не «меньше» порога 0
    assert lv == math.log(DEFAULT_LOG_VAR_FLOOR)  # floor, а не -inf


def test_row_channels_constant():
    c = 0.37
    m, lv, fr = row_channels(np.full(100, c), thr0=0.5 * c)
    assert abs(m - c) < 1e-15
    assert fr == 0.0  # c < c/2 = ложь
    assert lv == math.log(DEFAULT_LOG_VAR_FLOOR)


def test_row_channels_known_values():
    # var(ddof=1) для [0, 2, 4] = ((0-2)^2 + 0 + (4-2)^2)/(3-1) = (4+4)/2 = 4.0
    vals = np.array([0.0, 2.0, 4.0])
    m, lv, fr = row_channels(vals, thr0=1.0)
    assert abs(m - 2.0) < 1e-15
    assert abs(lv - math.log(4.0)) < 1e-12
    assert abs(fr - 1.0 / 3.0) < 1e-15


# --- cluster_multiset_stats -------------------------------------------------

def test_cluster_multiset_pooled_variance():
    # Известная геометрия: 31 промпт со средним 0, один со средним 2, все w_p = 0.
    # Независимый прямой путь: конкатенация 255*31 нулей + 255 двоек.
    K = 32
    n_p = 255
    m_p = np.zeros(K)
    m_p[1] = 2.0
    w_p = np.zeros(K)
    f_p = np.zeros(K)
    idx = np.arange(K).reshape(1, K)  # мульти-множество = все 32 промпта по одному
    means, lvar, fracs = cluster_multiset_stats(idx, m_p, w_p, f_p, n_per_prompt=n_p)
    truth = np.concatenate([np.zeros(n_p * (K - 1)), np.full(n_p, 2.0)])
    assert abs(float(means[0]) - float(truth.mean())) < 1e-12
    assert abs(math.exp(float(lvar[0])) - float(truth.var(ddof=1))) < 1e-9
    assert float(fracs[0]) == 0.0


def test_cluster_multiset_pooled_variance_with_within_cluster_variance():
    # Дефект LOPO r3 (16.12): прежняя формула (R*w_p вместо (R-1)*w_p) не ловилась
    # тестом выше, потому что тот берёт w_p = 0. Здесь w_p > 0: cms-статистика
    # обязана совпадать с RAW pooled variance по конкатенации всех ячеек реплики
    # ТОЧНО (это та же статистика, что считает mix_band_power на power-стороне).
    # Конструкция (детерминированная, независимый прямой путь):
    #   кластер 0: [0, 1, 2]   => m=1,  w=1
    #   кластер 1: [10,11,12]  => m=11, w=1
    #   кластер 2: [5, 5, 5]   => m=5,  w=0
    #   кластер 3: [-1,-1,-1]  => m=-1, w=0
    cells = [0, 1, 2, 10, 11, 12, 5, 5, 5, -1, -1, -1]
    m_p = np.array([1.0, 11.0, 5.0, -1.0])
    w_p = np.array([1.0, 1.0, 0.0, 0.0])
    f_p = np.zeros(4)
    idx = np.array([[0, 1, 2, 3]])            # мульти-множество = все 4 кластера по одному
    means, lvar, fracs = cluster_multiset_stats(idx, m_p, w_p, f_p, n_per_prompt=3)
    truth = np.array(cells, dtype=np.float64)
    assert abs(float(means[0]) - float(truth.mean())) < 1e-12
    assert abs(math.exp(float(lvar[0])) - float(truth.var(ddof=1))) < 1e-12, (
        f"cms var {math.exp(float(lvar[0]))} != raw pooled var {float(truth.var(ddof=1))}")
    assert float(fracs[0]) == 0.0


def test_cluster_multiset_degenerate_var_floor():
    # Все промпты идентичны (m_p = 1, w_p = 0) => pooled var = 0 => floor, не -inf.
    K = 8
    m_p = np.ones(K)
    w_p = np.zeros(K)
    f_p = np.zeros(K)
    idx = np.zeros((3, K), dtype=int)
    means, lvar, fracs = cluster_multiset_stats(idx, m_p, w_p, f_p, n_per_prompt=10)
    assert float(means[0]) == 1.0
    assert float(lvar[0]) == math.log(DEFAULT_LOG_VAR_FLOOR)


# --- mix_band_power ---------------------------------------------------------

def test_mix_band_power_known_answer():
    # Конструированная геометрия (K=2, R=3): промпт 0 — строки 0, промпт 1 — строки 2.
    # (1) Бесконечная полоса: ничто не отвергается => power == 0.0 ровно при любом alpha.
    # (2) Полоса вокруг H0-статистик (mean 1.0, logvar log(6/5), frac 0.5):
    #     alpha=1 (mix): все строки = 0 => mean = 0 < 0.5 (отвергаем),
    #     lvar = log(1e-30) = -69 < 0.1 (отвергаем), frac(<0.5) = 1.0 > 0.8 (отвергаем)
    #     => power = 1.0 ровно (детерминированно, не зависит от MC-выборов).
    #     diff при alpha=1: строки * 0 = те же нули => то же.
    # Замечание (замер): «полоса вокруг популяционных статистик» НЕ калибруется
    # при K=2 — 50% MC-мульти-множеств вырожденны ((0,0)/(1,1)) и дают крайние
    # статистики (замер power(alpha=0) = 0.55 ≈ P(вырожденного) = 0.5). При K=32
    # в эксперименте полоса строится тем же кластер-бутстрапом — калибровка согласована.
    K, R = 2, 3
    rows = np.zeros((K, R))
    rows[1] = 2.0
    dose_proj = float(rows.mean())  # = 1.0
    thr0 = 0.5 * dose_proj          # = 0.5
    band_wide = {"mean": [-1e9, 1e9], "lvar": [-1e9, 1e9], "frac": [-0.01, 1.01]}
    res_wide = mix_band_power(rows, alphas=[0.0, 1.0], n_mc=100, seed=0,
                              thr0=thr0, band=band_wide)
    for a in ("0.0", "1.0"):
        for mode in ("mix", "diff"):
            for ch in ("mean", "lvar", "frac"):
                assert res_wide[a][mode][ch] == 0.0, f"широкая полоса: {a} {mode} {ch}"
    band = {"mean": [0.5, 1.5], "lvar": [0.1, 0.3], "frac": [0.2, 0.8]}
    res = mix_band_power(rows, alphas=[1.0], n_mc=100, seed=0, thr0=thr0, band=band)
    for ch in ("mean", "lvar", "frac"):
        assert res["1.0"]["mix"][ch] == 1.0, f"полное замещение alpha=1: {ch}"
        assert res["1.0"]["diff"][ch] == 1.0, f"полный диффуз alpha=1: {ch}"


def test_mix_band_power_deterministic_for_seed():
    # Одна и та же комбинация (rows, seed) обязана давать идентичный результат;
    # результат детерминирован по seed (MC-выборы из default_rng(seed)).
    rows = np.random.default_rng(7).normal(size=(4, 5))
    band = {"mean": [-100, 100], "lvar": [-100, 100], "frac": [-0.01, 1.01]}
    r1 = mix_band_power(rows, alphas=[0.3], n_mc=50, seed=42, thr0=0.0, band=band)
    r2 = mix_band_power(rows, alphas=[0.3], n_mc=50, seed=42, thr0=0.0, band=band)
    assert r1 == r2
    # Полоса, внутрь которой всё гарантированно попадает => все ставки 0.0
    # независимо от seed (известный ответ).
    assert r1["0.3"]["mix"]["mean"] == 0.0
    assert r1["0.3"]["diff"]["lvar"] == 0.0
