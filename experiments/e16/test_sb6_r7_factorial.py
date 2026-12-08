#!/usr/bin/env python3
"""Тесты факториальной математики (SB6-R7): аксиомы Шепли и Мёбиуса, не «похожие числа».

Аксиомы — это то, что делает число осмысленным: если φ не аддитивны (Σφ ≠ v(N)) или нулевой игрок
получил неотрицательный вклад, то «вклад слоя» — выдумка, каким бы красивым оно ни выглядело.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sb6_r7_factorial as F  # noqa: E402

P3 = ("3", "11", "23")
ALL = frozenset(P3)


def _v(f):
    return {S: float(f(S)) for S in F.all_coalitions(P3)}


def test_random_v_satisfies_efficiency_and_both_implementations_agree():
    rng = np.random.default_rng(0)
    v = _v(lambda S: float(rng.normal(size=1)[0] * len(S)) if S else 0.0)
    v[frozenset()] = 0.0
    phi = F.shapley_exact(v, P3)
    assert sum(phi.values()) == pytest.approx(v[ALL], abs=1e-12)          # эффективность
    phi2 = F.shapley_via_dividends(v, P3)
    assert all(abs(phi[p] - phi2[p]) < 1e-12 for p in P3)                 # два независимых пути


def test_null_player_gets_exactly_zero():
    """Слой, который ничего не меняет при любом окружении, обязан получить φ = 0 —
    иначе «вклад» приписан тому, кто ничего не делает."""
    v = _v(lambda S: (1.0 if "3" in S else 0.0) + (2.0 if "11" in S else 0.0))
    phi = F.shapley_exact(v, P3)
    assert phi["23"] == pytest.approx(0.0, abs=1e-15)
    assert phi["3"] == pytest.approx(1.0, abs=1e-15) and phi["11"] == pytest.approx(2.0, abs=1e-15)


def test_symmetric_players_get_equal_payoff():
    v = _v(lambda S: float(len(S)) ** 2)
    phi = F.shapley_exact(v, P3)
    assert phi["3"] == phi["11"] == phi["23"]
    assert phi["3"] == pytest.approx(v[ALL] / 3.0, abs=1e-12)


def test_shapley_is_additive_in_games():
    rng = np.random.default_rng(1)
    v = _v(lambda S: float(rng.normal(size=1)[0] * len(S)))
    w = _v(lambda S: float(rng.normal(size=1)[0] * len(S)))
    v[frozenset()] = w[frozenset()] = 0.0
    pw, pv = F.shapley_exact(v, P3), F.shapley_exact(w, P3)
    psum = F.shapley_exact({S: v[S] + w[S] for S in v}, P3)
    assert all(abs(psum[p] - (pv[p] + pw[p])) < 1e-12 for p in P3)


def test_additive_game_has_only_singleton_dividends():
    c = {"3": 0.7, "11": -0.2, "23": 1.3}
    v = _v(lambda S: sum(c[p] for p in S))
    div = F.harsanyi_dividends(v)
    assert all(abs(div[S]) < 1e-12 for S in div if len(S) >= 2)     # взаимодействий нет
    assert all(abs(div[frozenset({p})] - c[p]) < 1e-12 for p in P3)


def test_dividends_sum_to_grand_coalition():
    rng = np.random.default_rng(2)
    v = _v(lambda S: float(rng.normal(size=1)[0] * len(S)))
    v[frozenset()] = 0.0
    div = F.harsanyi_dividends(v)
    assert sum(div.values()) == pytest.approx(v[ALL], abs=1e-12)


def test_pure_interaction_game_gives_zero_main_effects():
    """v(S)=1 только если в S есть и 3, и 23: по отдельности слои бесполезны — вся величина
    обязана лежать в дивиденде пары, а главные эффекты быть нулём."""
    v = _v(lambda S: 1.0 if {"3", "23"} <= S else 0.0)
    con = F.contrasts(v, P3)
    assert con["main_3"] == pytest.approx(0.0, abs=1e-15)
    assert con["main_23"] == pytest.approx(0.0, abs=1e-15)
    assert con["x_3&23"] == pytest.approx(1.0, abs=1e-15)
    phi = F.shapley_via_dividends(v, P3)
    assert phi["3"] == phi["23"] == pytest.approx(0.5, abs=1e-15) and phi["11"] == pytest.approx(0.0)


def test_weights_form_is_a_probability_distribution_over_coalitions_of_one_player():
    """Σ_S w(|S|) = Σ_s C(n−1,s)·s!(n−s−1)!/n! обязан быть 1 (иначе φ не эффективность, а масштаб).
    Тест на «Σ w(s) = 1» был бы неверен: веса надо суммировать по всем коалициям, а не по размерам."""
    from math import comb
    for n in (1, 2, 3, 5):
        w = F.weights_for_shapley_formula(n)
        assert sum(comb(n - 1, s) * w[s] for s in range(n)) == pytest.approx(1.0, abs=1e-12)


def test_requires_empty_coalition_value_zero():
    v = _v(lambda S: 1.0)
    v[frozenset()] = 0.5
    with pytest.raises(AssertionError, match="v\\(∅\\)=0"):
        F.shapley_exact(v, P3)


# ---------------- bootstrap контрастов: совпадение с оценщиком линии ----------------

def _toy():
    """2 документы разной длины: ratio-of-totals и среднее по документам ОБЯЗАНЫ различаться,
    иначе тест ничего не проверяет."""
    counts = np.array([1.0, 99.0])
    numer = {frozenset(): np.zeros(2),
             frozenset({"3"}): np.array([10.0, 0.0]),       # короткий документ «весь эффект»
             frozenset({"23"}): np.array([0.0, 99.0])}
    return numer, counts


def test_boot_point_is_ratio_of_totals_not_doc_mean():
    numer, counts = _toy()
    res = F.boot_contrast_ci(numer, counts, {frozenset({"3"}): 1.0}, nboot=200, seed=0)
    assert res["point"] == pytest.approx(10.0 / 100.0, abs=1e-12)      # ratio-of-totals = 0.10
    assert res["point"] != pytest.approx(np.mean([10.0, 0.0]))          # doc-mean = 5.0 — не то


def test_boot_contrast_is_linear_and_zero_contrast_is_degenerate():
    numer, counts = _toy()
    z = F.boot_contrast_ci(numer, counts, {S: 0.0 for S in numer}, nboot=500, seed=1)
    assert z["point"] == 0.0 and z["ci"] == [0.0, 0.0] and z["distinguishable"] is False
    a = F.boot_contrast_ci(numer, counts, {frozenset({"3"}): 1.0, frozenset({"23"}): -1.0},
                           nboot=500, seed=1)
    b = F.boot_contrast_ci(numer, counts, {frozenset({"3"}): 1.0}, nboot=500, seed=1)
    c = F.boot_contrast_ci(numer, counts, {frozenset({"23"}): 1.0}, nboot=500, seed=1)
    assert a["point"] == pytest.approx(b["point"] - c["point"], abs=1e-12)


def test_boot_rejects_mismatched_geometry():
    numer, counts = _toy()
    bad = dict(numer)
    bad[frozenset({"11"})] = np.zeros(3)
    with pytest.raises(AssertionError, match="документ"):
        F.boot_contrast_ci(bad, counts, {frozenset({"11"}): 1.0})
    with pytest.raises(AssertionError):
        F.boot_contrast_ci(numer, np.array([1.0]), {frozenset({"3"}): 1.0})   # одна документа
    with pytest.raises(AssertionError):
        F.boot_contrast_ci(numer, np.array([0.0, 0.0]), {frozenset({"3"}): 1.0})
