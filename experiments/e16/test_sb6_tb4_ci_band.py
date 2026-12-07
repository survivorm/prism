#!/usr/bin/env python3
"""Тесты правила разрешения TB4 (`sb6_tb4_ci_band`).

Проверяется ПРАВИЛО, а не данные: порог k≥8, фактор 0.5 и «нет k — нет вердикта» обязаны быть
видны как код. Если кто-то захочет «чуть ослабить порог после того, как увидели числа», это
станет правкой этих тестов, а не интерпретацией таблицы (TZ §8, правило 10).
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sb6_tb4_ci_band as TB  # noqa: E402


def _curve(pairs):
    """pairs = [(k, mde80), ...] -> строки кривой в формате TB4."""
    return [{"k": k, "mde80": m} for k, m in pairs]


def test_se_and_mde_are_consistent_with_ci_width():
    se = TB.se_from_ci(-0.05, 0.05)
    assert abs(se - 0.10 / (2 * TB.Z95)) < 1e-12
    assert abs(TB.mde80(se) - 2.8 * se) < 1e-12
    assert TB.mde80(0.0) == 0.0


def test_inverted_ci_gives_zero_se_not_negative():
    assert TB.se_from_ci(0.05, -0.05) == 0.0


def test_min_k_respects_the_k8_floor():
    """Полоса идеальная (mde80→0) уже при k=3 — вердикта всё равно нет: квантиль непредставим."""
    c = _curve([(3, 0.0001), (4, 0.0001)])
    assert TB.min_k_for_effect(c, 0.039) is None


def test_min_k_is_the_smallest_qualifying_k():
    c = _curve([(8, 0.030), (12, 0.015), (16, 0.005)])
    assert TB.min_k_for_effect(c, 0.039) == 12          # 0.5·0.039 = 0.0195
    assert TB.min_k_for_effect(c, 0.20) == 8            # 0.5·0.20 = 0.100


def test_no_qualifying_k_returns_none_not_the_last_k():
    c = _curve([(8, 0.40), (16, 0.30), (64, 0.25)])
    assert TB.min_k_for_effect(c, 0.039) is None


def test_missing_mde80_is_skipped_not_treated_as_zero():
    c = [{"k": 8, "mde80": None}, {"k": 16, "mde80": 0.01}]
    assert TB.min_k_for_effect(c, 0.039) == 16


def test_boundary_equal_to_threshold_does_not_pass():
    """Строго `<`: ровно 0.5·эффект — это не «лучше полосы», а «на границе» → MDE_BOUND."""
    assert TB.min_k_for_effect(_curve([(16, 0.0195)]), 0.039) is None


def test_boot_support_formula_is_the_documented_one():
    from math import comb
    assert comb(2 * 3 - 1, 3) == 10 and comb(2 * 4 - 1, 4) == 35
    assert TB.MIN_K_RULE == 8 and TB.TARGETS["D_chord"] == 0.039
