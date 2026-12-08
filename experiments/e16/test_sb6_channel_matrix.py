#!/usr/bin/env python3
"""Property-тесты статистик матрицы избыточности (TZ §9).

CCC/Bland–Altman в окружении нет (`statsmodels`/`pingouin` — ModuleNotFoundError, замерено),
значит формула моя, а своя арифметика без проверки в этой линии уже стоила вердиктов. Тестируются
СВОЙСТВА, а не «похожее число»: CCC(x,x)=1, штраф за сдвиг, CCC=ρ_P при равных моментах.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sb6_channel_matrix as CM  # noqa: E402

rng = np.random.default_rng(0)


def _z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def test_ccc_identity_is_one():
    x = rng.normal(size=40)
    assert CM.ccc(x, x) == pytest.approx(1.0, abs=1e-12)


def test_ccc_penalises_bias_that_rho_ignores():
    """Главная причина, по которой взята CCC: сдвиг при идентичной форме — НЕ согласие."""
    x = rng.normal(size=60)
    y = x + 1.0
    assert CM.ccc(x, y) < 0.9
    assert CM.ccc(x, x + 0.1) > CM.ccc(x, x + 1.0)      # штраф растёт со сдвигом
    assert abs(CM.ccc(x, x + 1.0) - CM.ccc(x, x - 1.0)) < 1e-12   # знак сдвига не важен


def test_ccc_equals_pearson_when_moments_match():
    from scipy import stats
    a, b = rng.normal(size=200), rng.normal(size=200)
    a, b = _z(a), _z(b)                                  # равные средние (0) и дисперсии (1)
    r = stats.pearsonr(a, b).statistic
    assert CM.ccc(a, b) == pytest.approx(r, abs=1e-9)


def test_ccc_short_and_nan_inputs_do_not_become_perfect():
    assert np.isnan(CM.ccc([1.0, 2.0], [1.0, 2.0]))
    x = rng.normal(size=10)
    x[3] = np.nan
    assert np.isfinite(CM.ccc(x, x))                     # NaN-пары просто выбрасываются
    assert CM.ccc([np.nan] * 5, [np.nan] * 5) != 1.0


def test_bland_altman_zero_shift_is_symmetric_and_detects_shift():
    x = rng.normal(size=50)
    m, lo, hi = CM.bland_altman(x, x)
    assert m == pytest.approx(0.0, abs=1e-12) and lo == -hi == pytest.approx(0.0, abs=1e-12)
    m2, lo2, hi2 = CM.bland_altman(x + 0.7, x)
    assert m2 == pytest.approx(0.7, abs=1e-9) and lo2 < 0.7 < hi2


def test_unmeasurable_n_is_never_reported_as_independent():
    """n<24 с идеальным согласием — UNMEASURED. Иначе «мало данных» прочтут как «каналы разные»."""
    klass, why = CM.classify(20, 1.0, 1.0, 0.0)
    assert klass == "UNMEASURED" and "24" in why


def test_duplicate_rule_boundaries_are_strict_as_documented():
    assert CM.classify(30, 0.99, 0.90, 0.0)[0] == "DUPLICATE"          # CCC >= 0.90 включительно
    assert CM.classify(30, 0.99, 0.899, 0.0)[0] != "DUPLICATE"
    assert CM.classify(30, 0.99, 0.95, 1.0)[0] != "DUPLICATE"          # |BA| < 1.0 строго
    assert CM.classify(30, 0.99, 0.95, 0.999)[0] == "DUPLICATE"


def test_high_rank_correlation_with_bias_is_not_a_duplicate():
    klass, why = CM.classify(40, 0.98, 0.60, 2.0)
    assert klass == "CORRELATED_NOT_DUP" and "CCC" in why


def test_nan_statistics_are_unmeasured_not_zero():
    assert CM.classify(40, float("nan"), 0.9, 0.0)[0] == "UNMEASURED"


def test_zscale_refuses_zero_se():
    with pytest.raises(AssertionError):
        CM.zscale([1.0, 2.0], 0.0)
    with pytest.raises(AssertionError):
        CM.zscale([1.0, 2.0], float("nan"))


def test_ccc_matches_independent_algebraic_path():
    """Два равносильных, но НЕЗАВИСИМО вычисленных пути: 2σxy/den и 1 − MSD/den.
    Расхождение означает алгебраическую ошибку в одном из них (обычно в знаменателе)."""
    rng2 = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng2.integers(3, 60))
        x = rng2.normal(scale=float(rng2.uniform(0.1, 5)), size=n)
        y = float(rng2.uniform(-2, 2)) * x + rng2.normal(scale=float(rng2.uniform(0.05, 3)), size=n)
        den = x.var() + y.var() + (x.mean() - y.mean()) ** 2
        other = 1 - ((x - y) ** 2).mean() / den
        assert CM.ccc(x, y) == pytest.approx(other, abs=1e-12)


def test_ccc_normalization_convention_is_pinned_to_lins_1_over_N():
    """CCC, в отличие от Пирсона, ЧУВСТВУЕТ 1/N против 1/(N−1): для x=[1,2,3], y=[1,3,5]
    Лин (1/N) даёт 8/13 = 0.615385, Никерсон (1/(N−1)) — 2/3. Тест не даёт молча сменить
    конвенцию: вместе с ней поедут все пороги 0.90 в §9 (замерено: до 0.022 при n=12)."""
    assert CM.ccc([1.0, 2.0, 3.0], [1.0, 3.0, 5.0]) == pytest.approx(8 / 13, abs=1e-12)


def test_matrix_end_to_end_finds_the_planted_duplicate(tmp_path):
    """Самопроверка машины: a и a+малый шум — дубли, b независим; json обязан писаться (без NaN)."""
    n = 40
    base = rng.normal(size=n)
    ch = {
        "kld|chord|23": {"z": CM.zscale(base, 0.01)},
        "ppl|chord|23": {"z": CM.zscale(base + rng.normal(scale=0.05, size=n), 0.01)},
        "agree|chord|3": {"z": CM.zscale(rng.normal(size=n), 0.01)},
    }
    out = CM.build_matrix(ch, str(tmp_path / "m.json"), {"why": "тест"})
    assert json.load(open(tmp_path / "m.json"))["rule"]["min_n_docs"] == CM.MIN_N_DOCS
    dup = out["summary"]["duplicates"]
    assert dup == ["kld|chord|23||ppl|chord|23"], dup
    assert out["summary"]["max_independent_set_hint"] == ["agree|chord|3", "kld|chord|23"]


def test_matrix_rejects_channel_with_nan_instead_of_silently_dropping_docs(tmp_path):
    ch = {"a": {"z": np.array([1.0, 2.0, np.nan, 4.0])}, "b": {"z": np.array([1.0, 2.0, 3.0, 4.0])}}
    with pytest.raises(AssertionError, match="NaN"):
        CM.build_matrix(ch, str(tmp_path / "m.json"), {})


def test_matrix_requires_at_least_two_channels_shape(tmp_path):
    with pytest.raises(AssertionError):
        CM.build_matrix({"a": {"z": np.array([1.0])}}, str(tmp_path / "m.json"), {})
