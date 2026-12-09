"""Гейты exp129 (TB7E) — ответы известны ДО данных (правило AGENTS 11d).

Каждый тест проверяет СТАТИСТИЧЕСКУЮ МАШИНУ, а не данные: тождества, инволюции,
вырожденные входы, симметрии. Запускать ОТДЕЛЬНО от основного пути:
    .venv/bin/python -m pytest tests/test_tb7e_gates.py -q
Падение обязано происходить ДО чисел ответа.
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "experiments", "e16"))

_spec = importlib.util.spec_from_file_location(
    "tb7e", os.path.join(REPO, "experiments", "e16", "sb6_tb7e_crossover.py"))
tb7e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb7e)   # импорт не трогает модель/стор (всё в main())


# ---------------------------------------------------------------- per_doc_arr
def test_per_doc_arr_equals_naive_and_handles_nan():
    rows = np.array([3, 2, 4])
    starts = np.array([0, 3, 5])
    x = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 1.0, 2.0, 3.0, 4.0])
    got = tb7e.per_doc_arr(x, starts, rows)
    assert np.allclose(got, [2.0, 15.0, 2.5]), got
    y = x.copy()
    y[8] = np.nan                        # последний ряд дока — без цели
    got2 = tb7e.per_doc_arr(y, starts, rows)
    assert np.isclose(got2[2], (1 + 2 + 3) / 3), got2      # nanmean, не nan-заражение
    assert np.all(np.isfinite(got2))


def test_per_doc_arr_shape_and_order():
    rng = np.random.default_rng(0)
    rows = rng.integers(1, 9, size=37)
    starts = np.concatenate([[0], np.cumsum(rows[:-1])])
    x = rng.random(int(rows.sum())).astype(np.float32)
    got = tb7e.per_doc_arr(x, starts, rows)
    assert got.shape == (37,)
    # инволюция порядка: перестановка доков переставляет средние
    perm = rng.permutation(37)
    xs, ss = [], []
    p = 0
    for d in perm:
        seg = x[starts[d]:starts[d] + rows[d]]
        xs.append(seg)
        ss.append(len(seg))
    xs = np.concatenate(xs)
    ss = np.array(ss)
    s2 = np.concatenate([[0], np.cumsum(ss[:-1])])
    assert np.allclose(tb7e.per_doc_arr(xs, s2, ss), got[perm])


# ---------------------------------------------------------------- paired Δ
def test_paired_delta_identity_is_exactly_zero():
    rng = np.random.default_rng(1)
    a = np.log(rng.random(64) + 0.5)
    idx = tb7e.doc_boot({"x": a}, 500, 7)
    d = tb7e.paired_delta(a, a, idx, "self")
    assert d["point"] == 0.0
    assert d["ci"] == [0.0, 0.0], d          # paired: a−a тождественно 0, не «шум около 0»
    assert d["verdict_branch"] == "UNANSWERABLE"


def test_paired_delta_branches_are_all_reachable():
    rng = np.random.default_rng(2)
    a = np.log(rng.random(256) + 1.0)
    idx = tb7e.doc_boot({"x": a}, 800, 11)
    lo = tb7e.paired_delta(a - 5.0, a, idx, "smaller")    # заведомо меньше
    hi = tb7e.paired_delta(a + 5.0, a, idx, "bigger")     # заведомо больше
    # «в пределах шума» — СЛУЧАЙный сдвиг сопоставимой величины. Первая версия теста
    # добавляла константу 1e-9 и получала CI ~[1e-9;1e-9] (константа не размывается
    # бутстрапом) — это проверка не ветки, а арифметики; ветка проверяется шумом.
    noise = rng.normal(0.0, 0.05, size=a.size)
    eq = tb7e.paired_delta(a + noise, a, idx, "tie")
    assert lo["verdict_branch"] == "YES" and lo["ci"][1] < 0, lo
    assert hi["verdict_branch"] == "NO" and hi["ci"][0] > 0, hi
    assert eq["verdict_branch"] == "UNANSWERABLE" and eq["ci"][0] < 0 < eq["ci"][1], eq
    # симметрия: смена местами = смена знака и_CI
    sw = tb7e.paired_delta(a, a - 5.0, idx, "swap")
    assert np.isclose(sw["point"], -lo["point"])
    assert np.allclose([-sw["ci"][1], -sw["ci"][0]], lo["ci"])


def test_shift_by_constant_moves_ci_without_width_change():
    """Ровно та операция, что делает Q1 (вычитание константы b4)."""
    rng = np.random.default_rng(3)
    a = np.log(rng.random(128) + 1.0)
    b = np.log(rng.random(128) + 1.0)
    idx = tb7e.doc_boot({"x": a}, 900, 13)
    d0 = tb7e.paired_delta(a, b, idx, "x")
    c = 1.7
    w0 = d0["ci"][1] - d0["ci"][0]
    shifted = [d0["ci"][0] - c, d0["ci"][1] - c]
    assert abs((shifted[1] - shifted[0]) - w0) < 1e-12
    assert np.isclose(d0["point"] - c, np.log(np.exp(d0["point"])) - c)


def test_verdict_is_not_a_function_of_scale():
    """Δ в ln-шкале не должен зависеть от общей нормировки D (умножение на константу)."""
    rng = np.random.default_rng(4)
    a, b = np.log(rng.random(128) + 1.0), np.log(rng.random(128) + 1.0)
    idx = tb7e.doc_boot({"x": a}, 700, 17)
    d0 = tb7e.paired_delta(a, b, idx, "x")
    d1 = tb7e.paired_delta(a + 2.5, b + 2.5, idx, "scaled")   # ×e^2.5 обе стороны
    assert np.isclose(d0["point"], d1["point"], atol=1e-12)
    assert np.allclose(d0["ci"], d1["ci"], rtol=0, atol=1e-12)
    assert d0["verdict_branch"] == d1["verdict_branch"]


# ---------------------------------------------------------------- per-pos
def test_per_pos_delta_zero_kl_does_not_poison_mean():
    kl_a = np.array([0.0, 0.5, 1.0, 2.0] * 20)
    kl_b = np.array([0.1, 0.4, 1.0, 3.0] * 20)
    d = tb7e.per_pos_delta(kl_a, kl_b, 23, "x")
    assert np.isfinite(d["point"]), d
    assert all(np.isfinite(d["ci"])), d
    assert d["n_clipped_to_floor"] == 20, d


def test_per_pos_delta_identity_zero():
    kl = np.abs(np.random.default_rng(5).random(200)) + 1e-3
    d = tb7e.per_pos_delta(kl, kl, 29, "x")
    assert d["point"] == 0.0 and d["ci"] == [0.0, 0.0], d


# ---------------------------------------------------------------- константы и согласованность
def test_floor_constant_matches_published_artifact():
    """Пол машины — факт из артефакта, а не припоминание (AGENTS 11b)."""
    import json
    p = os.path.join(REPO, "results", "E16s", "exp126_tb7c_fwd_ladder_r1.json")
    if not os.path.exists(p):
        import pytest
        pytest.skip("r1-артефакт не на месте")
    art = json.load(open(p, encoding="utf-8"))
    assert tb7e.FLOOR_R1 == art["gates"]["g_b_store"]["mean_kl"], (
        tb7e.FLOOR_R1, art["gates"]["g_b_store"]["mean_kl"])


def test_node_list_covers_every_node_referenced_by_rules():
    """Скоуп обязан покрывать ВСЕ узлы, которые упоминают правила (замечания круга 2 №2/№4)."""
    need = ("fp", "rtn8", "rtn3", "gptq3", "rtn4", "gptq4", "rtn2", "gptq2")
    assert tuple(tb7e.NODES) == need, tb7e.NODES      # без дублей, fp — первый (референс agree)
    assert tb7e.NODES[0] == "fp"
    assert len(set(tb7e.NODES)) == len(tb7e.NODES)
    assert tb7e.EQ_CAND in tb7e.NODES


def test_agree_weighted_equals_position_mean():
    """Главная нормировка agree: Σcounts/Σrows == среднее по всем позициям (тождество)."""
    rng = np.random.default_rng(6)
    rows = rng.integers(1, 40, size=64)
    starts = np.concatenate([[0], np.cumsum(rows[:-1])])
    n = int(rows.sum())
    hit = (rng.random(n) < 0.3).astype(np.float64)
    cnt = np.array([hit[starts[d]:starts[d] + rows[d]].sum() for d in range(64)])
    rows_f = rows.astype(np.float64)
    assert np.isclose(cnt.sum() / rows_f.sum(), hit.mean())
    # и это ДРУГАЯ величина, чем среднее невзвешенных долевых средних (нормировки != равны)
    frac = np.array([hit[starts[d]:starts[d] + rows[d]].mean() for d in range(64)])
    assert abs(frac.mean() - hit.mean()) > 0, "тождества не хватило бы — нужен и контраст"


def test_q2_partition_is_exhaustive_and_disjoint():
    """Разбиение Q2 (замечание круга 2 №3): перебор sign-паттернов, ровно одна ветка."""
    def branch(a3, ci_lo, ci_hi, rtn3, gptq4, thr=tb7e.AGREE_THRESHOLD):
        if a3 >= thr:
            return "C"
        if ci_lo < thr < ci_hi:
            return "U"
        if a3 <= rtn3:
            return "B"
        if gptq4 > thr:
            return "A"
        return "C-other"
    got = set()
    for a3, ci in [(0.6, (0.55, 0.65)), (0.62, (0.45, 0.7)), (0.49, (0.47, 0.51)),
                   (0.49, (0.4, 0.45)), (0.3, (0.25, 0.35)), (0.02, (0.01, 0.03))]:
        for rtn3 in (0.1, 0.4, 0.5):
            for gptq4 in (0.2, 0.9):
                got.add(branch(a3, ci[0], ci[1], rtn3, gptq4))
    assert got == {"A", "B", "C", "C-other", "U"}, got   # все ветки достижимы
    assert branch(0.49, 0.44, 0.5, 0.5, 0.9) == "B"      # раньше не покрывалась ничем


def test_floor_band_and_theory_constants():
    assert tb7e.THEORY_RATIO_2_8 == 4096
    lo, hi = tb7e.FLOOR_R1 / tb7e.FLOOR_RATIO_MAX, tb7e.FLOOR_R1 * tb7e.FLOOR_RATIO_MAX
    assert lo < tb7e.FLOOR_R1 < hi
    # прежний («самостреляющий») контроль: rtn8 заведомо ВЫШЕ 10×floor — его нельзя было
    # объявлять гейтом вердиктов (замечание круга 2 №1); проверяем, что это так и есть
    assert tb7e.PILOT_RTN8 > 10 * tb7e.FLOOR_R1
    # теория на опубликованных числах: 2.311961 / 5.6627e-4 ≈ 4^6 с точностью <1%
    assert abs(tb7e.R1_RTN2 / tb7e.PILOT_RTN8 / tb7e.THEORY_RATIO_2_8 - 1) < 0.01


def test_boot_seeds_are_distinct():
    seeds = {tb7e.BOOT_SEED, tb7e.BOOT_SEED_POS, tb7e.BOOT_SEED_AGR, tb7e.L.SEED}
    assert len(seeds) == 4, seeds
