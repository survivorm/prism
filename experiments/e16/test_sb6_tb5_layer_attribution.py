#!/usr/bin/env python3
"""Тесты геометрии TB5 (документы ↔ позиции).

Класс дефекта, под который пишутся эти тесты: «офсетный баг» — разрез по позициям, съехавший на
один (analyze r5 уже падал на этом). Здесь цена ошибки та же: молча сравниваются разные наборы
токенов, а CI выглядит отлично.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sb6_tb5_layer_attribution as TB  # noqa: E402


def test_doc_sums_cuts_are_exactly_at_doc_boundaries():
    kl = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    sums, counts = TB.doc_sums(kl, [2, 1, 3])
    assert list(counts) == [2, 1, 3]
    assert list(sums) == [3.0, 3.0, 15.0]          # [1+2], [3], [4+5+6]
    assert sums.sum() == pytest.approx(sum(kl))    # ни одна позиция не потеряна и не задвоена


def test_doc_sums_rejects_geometry_mismatch_instead_of_truncating():
    with pytest.raises(AssertionError, match="геометрия"):
        TB.doc_sums([1.0, 2.0, 3.0], [2, 2])       # doc_pos обещает 4 позиции, есть 3


def test_est_is_ratio_of_totals_not_mean_of_doc_ratios():
    """Длинная документа обязана весить больше короткой — иначе смещение, за которое r4 уже ругали."""
    base = [10.0, 0.0, 0.0, 0.0, 0.0]              # ущерб только в первой (короткой) документе
    other = [0.0, 0.0, 0.0, 0.0, 0.0]
    counts = np.array([1.0, 4.0])
    d = TB.est_from_sums(np.array(base), np.array(other), counts)
    assert d == pytest.approx(10.0 / 5.0)          # ratio-of-totals: 2.0
    assert d != pytest.approx(np.mean([10.0 / 1, 0.0 / 4]))   # среднее по документам = 5.0 (не то)


def test_est_zero_positions_returns_zero_not_crash():
    assert TB.est_from_sums(np.array([]), np.array([]), np.array([])) == 0.0


def test_common_random_numbers_are_shared_across_statistics():
    """CI разности двух слоёв обязана строиться на ОДНИХ ресемплах: на разных выборках она
    ловит шум бутстрапа, а не разность эффектов (заведомо завышенная ширина)."""
    rng = np.random.default_rng(1)
    k, nb = 20, 500
    a = rng.normal(size=k)
    b = a.copy()                                    # идентичные «слои» → разность тождественно 0
    # обе статистики строятся на одном и том же наборе ресемплов (common random numbers)
    sv = TB.boot_docs(lambda p: a[p].mean() - b[p].mean(), k, nb, 0)
    lo, hi = TB.ci_of(sv, nb)
    assert lo == hi == pytest.approx(0.0, abs=1e-15)


def test_ci_indices_match_machine_convention():
    """int(0.025·nboot)/int(0.975·nboot) — как в boot_ci_cluster; смена конвенции молча
    передвигает все CI линии."""
    v = np.arange(1000, dtype=float)
    lo, hi = TB.ci_of(v, 1000)
    assert lo == v[25] and hi == v[975]
