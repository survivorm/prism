#!/usr/bin/env python3
"""Тесты TB6 (геометрия каналов). Проверяют машину, а не вывод: ответы известны аналитически.

Запуск: .venv/bin/python -m pytest experiments/e16/test_sb6_tb6_geometry.py -q
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import sb6_tb6_channel_geometry as G  # noqa: E402

CKPT = os.path.join(REPO, "results/E16s/sb5_ckpt_r6_1c90466e6b821aab.json")


@pytest.fixture
def rng():
    return np.random.default_rng(20261208)


def test_pearson_identities():
    x = np.array([1.0, 4.0, 9.0, 2.0, 7.0, 3.0, 8.0])
    assert G.pearson(x, x) == 1.0
    assert G.pearson(x, -x) == -1.0
    for a in (7.0, -3.0, 0.25):
        assert abs(G.pearson(x, a * x + 5.0) - (1.0 if a > 0 else -1.0)) < 1e-12
    y = np.array([2.0, 1.0, 6.0, 5.0, 3.0, 9.0, 4.0])
    assert G.pearson(x, y) == G.pearson(y, x)
    assert np.isnan(G.pearson(x, np.full(7, 3.0)))          # константа ⇒ NaN, не 0
    assert np.isnan(G.pearson(x, np.zeros(7)))
    with pytest.raises(G.ShapeError):
        G.pearson(x, np.zeros(6))                            # несовпадение форм


def test_guard_shape_catches_transpose_and_truncation():
    M = np.random.default_rng(1).normal(size=(35, 3))
    npos = np.full(35, 57, dtype=int)                        # 35·57 = 1995
    assert G.guard_shape(M, 35, 1995, npos).shape == (35, 3)
    with pytest.raises(G.ShapeError):                        # транспонирование: 3 строки вместо 35
        G.guard_shape(M.T, 35, 1995, npos)
    for kk in (34, 10):
        with pytest.raises(G.ShapeError):                    # тихое усечение до k−1 док
            G.guard_shape(M[:kk], 35, 1995, npos)
    with pytest.raises(G.ShapeError):                        # суммы длин не сходятся с n_pos
        G.guard_shape(M, 35, 1994, npos)
    with pytest.raises(G.ShapeError):                        # NaN обязан кричать, а не «схлопнуться»
        G.guard_shape(np.vstack([M, [[np.nan, 0.0, 0.0]]]), 36, 36 * 57, np.full(36, 57))


def test_shares_known_answers():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    ident = np.column_stack([x, x, x])
    n = np.full(4, 10)
    v = G.norm_vectors(ident, n)["B"]
    assert np.allclose(G.shares(v), 1 / 3, atol=0, rtol=1e-12)
    # r2 (TZ §10 п.3, m5): знаменатель NET, со знаком. Инвариантность — к положительному
    # масштабу; при net ≤ 0 и при смешанных знаках доля НЕ определена (NaN), а не |v|/Σ|v|.
    pos = np.array([1.0, 2.0, 3.0])
    assert np.allclose(G.shares(7.0 * pos), G.shares(pos), atol=1e-15)
    assert abs(float(G.shares(pos).sum()) - 1.0) < 1e-15
    assert np.all(np.isnan(G.shares(-pos))), "net ≤ 0 ⇒ доля не определена"
    assert np.all(np.isnan(G.shares(np.array([1.0, -2.0, 3.0])))), "смешанные знаки ⇒ NaN"
    assert np.all(np.isnan(G.shares(np.zeros(3)))), "нулевой канал ⇒ NaN, не 0"
    # именно этот домен запрещает публиковать «85% ущерба на ℓ=23» при канальных (−,−,+)
    assert not np.any(np.isfinite(G.shares(np.array([-0.03, -0.12, 0.85]))))


def test_fisher_ci_band():
    lo, hi = G.fisher_ci(0.0, 35)
    assert lo < 0 < hi and abs(hi - 0.333) < 0.02            # ±1.96/√32 в r-шкале
    lo1, hi1 = G.fisher_ci(0.0, 100)
    assert (hi1 - lo1) < (hi - lo)                           # больше k ⇒ уже
    for bad in (G.fisher_ci(0.0, 3), G.fisher_ci(1.0, 35), G.fisher_ci(0.5, 4, n_cov=1)):
        assert all(math.isnan(v) for v in bad), bad          # df<=0 и |r|=1 ⇒ NaN


def test_resid_roundtrip(rng):
    c = rng.normal(size=40)
    X = rng.normal(size=(40, 3))
    zd = c - c.mean()
    beta = (zd @ X) / float(zd @ zd)
    rec = np.outer(zd, beta) + G.resid_on(X, c)
    assert float(np.max(np.abs(rec - X))) <= 1e-12
    R = G.resid_on(X, np.full(40, 2.0))                     # константа ⇒ degenerates в NaN
    assert np.all(np.isnan(R))
    # ортогонализация: остатки не коррелируют с ковариатой
    assert abs(G.pearson(G.resid_on(X[:, 0], c), c)) < 1e-12


def test_r_stack_matches_corrcoef(rng):
    M = rng.normal(size=(30, 3))
    S = M[None, :, :]
    assert np.allclose(G.r_stack(S)[0], np.corrcoef(M.T), atol=1e-12)
    Z = rng.normal(size=(30, 1))
    r1 = G.r_stack(S)[0][0, 1]
    r2 = G.pearson(M[:, 0], M[:, 1])
    assert abs(r1 - r2) < 1e-12
    # вырожденная реплика ⇒ NaN, не 0
    S0 = np.zeros((1, 30, 3))
    assert np.all(np.isnan(G.r_stack(S0)))


def test_perm_null_degenerate_and_bounded(rng):
    ident = np.column_stack([np.arange(9.0)] * 3)
    out = G.perm_share_p(ident, n_perm=500, rng=rng)
    assert out["degenerate"] is True and out["p"] is None    # O7: не 0.000 и не 1.000
    assert abs(out["obs"] - 1 / 3) < 1e-12
    Q = rng.normal(size=(35, 3))
    o2 = G.perm_share_p(Q, n_perm=2000, rng=rng)
    assert o2["degenerate"] is False and 0.0 < o2["p"] <= 1.0
    assert abs(o2["null_mean"] - o2["obs"]) < 0.5            # осмысленная null-выборка
    with pytest.raises(G.ShapeError):
        G.perm_share_p(rng.normal(size=(10, 2)), 50, rng)    # не 3 среза ⇒ крик


def test_op_gates_all_pass(rng):
    g = G.op_gates(np.random.default_rng(5))
    bad = {k: v for k, v in g.items() if not v["ok"]}
    assert not bad, {k: v["detail"] for k, v in bad.items()}
    assert len(g) == 12, f"ожидалось O1…O12, есть {sorted(g)}"


def test_sim_gates():
    out = G.sim_gates(35, np.random.default_rng(11))
    assert out["K2_positive"]["ok"], out["K2_positive"]
    assert out["K3_null"]["ok"], out["K3_null"]
    # K3 обязан проверять СРЕДНЮЮ долю против 1/3, а не «каждую реализацию близко к 1/3»
    assert len(out["K3_null"]["share_mean"]) == 3
    assert all(abs(v - 1 / 3) <= b + 1e-9 for v, b in
               zip(out["K3_null"]["share_mean"], out["K3_null"]["share_mc_band"]))


def test_geom_verdict_three_way():
    assert G.geom_verdict(0.1, 0.4) == "GEOM_OK"
    assert G.geom_verdict(0.1, 0.61) == "NOT_ESTABLISHED"    # узкий сигнал, широкая CI
    assert G.geom_verdict(0.8, 0.95) == "COLLINEAR"
    assert G.geom_verdict(0.0, G.T_GEOM) == "GEOM_OK"        # граница порога включительно


@pytest.mark.skipif(not os.path.exists(CKPT), reason="r6-чекпойнт не в репо")
def test_load_aligned_real_checkpoint():
    S, P, cvec, npos, meta = G.load_aligned(CKPT, G.ARMS, G.LS)
    assert meta["k"] == 35 and meta["n_pos"] == 2000
    assert meta["scope_hash"] == "1c90466e6b821aab"
    for arm in G.ARMS:
        assert S[arm].shape == (35, 3) and P[arm].shape == (35, 3)
        assert np.isfinite(S[arm]).all()
        # A-нормировка = Σ ущерба по позициям / Σ позиций — сверка двух способов сойтись
        assert np.allclose(G.norm_vectors(S[arm], npos)["A"], S[arm].sum(0) / npos.sum())
    assert cvec.shape == (35,) and np.all(cvec > 0)


def test_analyse_arm_smoke_real_path():
    """m3 (ревью R6GEO): 11 зелёных тестов сосуществовали с гарантированным крашем,
    потому что НИ ОДИН тест не зовёт analyse_arm. Этот зовёт — на синтетике той же формы."""
    k = 12
    rng = np.random.default_rng(3)
    S = {"smoke": np.abs(rng.normal(size=(k, 3))) + 0.5}
    npos = rng.integers(5, 12, size=k)
    P = {"smoke": S["smoke"] / npos[:, None]}      # контракт load_aligned: словари по плечам
    cvec = np.abs(rng.normal(size=k)) + 1.0
    out = G.analyse_arm("smoke", S, P, cvec, npos, nboot=300, seed=11)
    assert set(out["r_matrix"]) == {f"{G.LS[a]}_{G.LS[b]}" for a, b in G.PAIRS}
    for rec in out["r_matrix"].values():
        # вердикт — по 6 нормировкам (2 сырые × {raw, |c, |logn}): суперсет обещанных 4 (TZ §10 р2)
        assert len(rec["normings"]) == 6, rec["normings"]
        assert {"sum", "pp"} <= set(rec["normings"])
        assert rec["verdict_by_norming"]                            # публикуется, не только худшая
        assert rec["verdict"] in ("GEOM_OK", "COLLINEAR", "NOT_ESTABLISHED")
        assert rec["min_abs_ci"] <= rec["worst_abs_ci"]
    assert set(out["shares"]) == {"A", "B", "C"}
    assert isinstance(out["norm_stable"], bool)
    assert out["leader_perm"]["verdict"].startswith("SLICE_SCALE") or \
        out["leader_perm"]["verdict"] == "degenerate"
    assert "p" in out["leader_perm_zstd"]


def test_geom_verdict_is_conservative_across_normings():
    """MA-1: OK требует (i) CI ≤ 0.50 во всех нормировках и (ii) точку ≤ 0.25.
    Проверяется прямо на правиле: та же точка, но разная худшая граница / точка."""
    assert G.geom_verdict(0.10, 0.49) == "GEOM_OK"
    assert G.geom_verdict(0.30, 0.49) == "NOT_ESTABLISHED"   # точка ближе к порогу, чем к 0
    assert G.geom_verdict(0.10, 0.51) == "NOT_ESTABLISHED"   # CI не влез, точка маленькая
    assert G.geom_verdict(0.62, 0.70) == "COLLINEAR"
    assert G.geom_verdict(float("nan"), 0.10) == "NOT_ESTABLISHED"


def test_perm_share_p_obs_and_null_use_one_statistic():
    """obs и null обязаны считаться ОДНОЙ статистикой: на знаковых каналах obs был NaN,
    а null-распределение — нет (тогда p считается против другой величины)."""
    rng = np.random.default_rng(7)
    out = G.perm_share_p(rng.normal(size=(35, 3)), n_perm=500, rng=rng)
    assert np.isfinite(out["obs"]), "obs на знаковых каналах не обязан быть NaN"
    assert 0.0 < out["p"] <= 1.0
    assert 1.0 / 3 <= out["obs"] <= 1.0


def test_perm_scale_free_known_answer_and_trap_stays_closed():
    """11d: у новой статистики (mean/RMS) ответ известен заранее, а ловушка «центрирование
    убивает среднее» задокументирована исполняемо — иначе она вернётся."""
    rng = np.random.default_rng(21)
    k = 60
    # (а) один канал реально вносит больше (сдвиг + 2·rms при той же шкале) ⇒ тест обязан словить
    base = rng.normal(size=(k, 3))
    base[:, 2] += 2.0 * base[:, 2].std()
    hit = G.perm_scale_free_p(base, n_perm=2000, rng=rng)
    assert hit["p"] is not None and hit["p"] < 0.05, hit
    # (б) чистый шум РАЗНОЙ шкалы ⇒ значимости быть не должно (иначе тест про шкалу, MA-2)
    ps = []
    for _ in range(30):
        Qs = rng.normal(size=(k, 3)) * np.array([1.0, 3.0, 9.0])
        out = G.perm_scale_free_p(Qs, n_perm=300, rng=rng)
        if out["p"] is not None:
            ps.append(out["p"])
    med = float(np.median(ps))
    frac = float(np.mean([p < 0.05 for p in ps]))
    assert med > 0.05 and frac < 0.30, f"median p={med:.3f}, frac<0.05={frac:.2f}"
    # (в) ловушка: после центрирования среднее каждого канала = 0 ⇒ share-статистика мертва
    Zc = (Qs - Qs.mean(0)) / Qs.std(0)
    assert np.allclose(Zc.mean(0), 0.0, atol=1e-12)
