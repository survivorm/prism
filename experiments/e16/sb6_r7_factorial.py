#!/usr/bin/env python3
"""Математика факториала по подмножествам слоёв (SB6-R7): вклад = Shapley, взаимодействие = Мёбиус.

Почему не «доля от суммы», как в TB5: доля зависит от того, что договорились считать базой, и при
наличии взаимодействий просто не существует честного «вклада по слоям». Teoria кооперативных игр
(Shapley 1953; Harsanyi dividends / Мёбиус-преобразование) даёт единственный набор чисел, который
одновременно аддитивен (Σφ = v(N)) и симметричен, а взаимодействия — это дивиденды, и они
складываются в те же φ. Обе величины считаем независимо и сверяем (кросс-чек реализаций).

Порядок слоёв здесь — НЕ «последовательность лечения» (подстановки одновременны), а порядок
*учёта* в аксиоматике: Shapley усредняет по всем порядкам именно для того, чтобы не выбирать базу.
"""
from __future__ import annotations

from itertools import combinations, permutations
from math import factorial

import numpy as np


def all_coalitions(players: tuple[str, ...]) -> list[frozenset]:
    out: list[frozenset] = []
    for r in range(len(players) + 1):
        out += [frozenset(c) for c in combinations(players, r)]
    return out


def harsanyi_dividends(v: dict[frozenset, float]) -> dict[frozenset, float]:
    """Дивиденды Харсани = Мёбиус-преобразование характеристической функции:
    Δ(S) = Σ_{T⊆S} (−1)^|S|−|T| v(T). Δ({i}) — собственный эффект, Δ({i,j}) — чистое
    взаимодействие (не «остаток после главных эффектов», а ровно он)."""
    div = {}
    for S, vS in v.items():
        acc = 0.0
        for T in v:
            if T <= S:
                acc += (-1) ** (len(S) - len(T)) * v[T]
        div[S] = acc
    return div


def shapley_exact(v: dict[frozenset, float], players: tuple[str, ...]) -> dict[str, float]:
    """Точный Shapley перебором перестановок (n! для n≤7 — у нас n=3, т.е. 6 перестановок).
    Требуется v(∅)=0 (иначе вклад «коалиции пустоты» некуда положить) — проверяем assert'ом."""
    assert frozenset() in v and abs(v[frozenset()]) < 1e-12, \
        f"требуется v(∅)=0, получено {v.get(frozenset())!r}"
    phi = {p: 0.0 for p in players}
    n = len(players)
    for order in permutations(players):
        cur = frozenset()
        for p in order:
            nxt = cur | {p}
            phi[p] += v[nxt] - v[cur]
            cur = nxt
    for p in phi:
        phi[p] /= factorial(n)
    return phi


def shapley_via_dividends(v: dict[frozenset, float], players: tuple[str, ...]) -> dict[str, float]:
    """Независимый путь: φ_i = Σ_{S∋i} Δ(S)/|S| (свойство дивидендов Харсани).
    Совпадение с `shapley_exact` — проверка обеих реализаций одновременно."""
    div = harsanyi_dividends(v)
    phi = {p: 0.0 for p in players}
    for S, d in div.items():
        if S:
            for p in S:
                phi[p] += d / len(S)
    return phi


def contrasts(v: dict[frozenset, float], players: tuple[str, ...]) -> dict[str, float]:
    """Главный эффект = дивиденд синглтона; взаимодействия — дивиденды размеров 2..n."""
    div = harsanyi_dividends(v)
    main = {f"main_{p}": div[frozenset({p})] for p in players}
    inter = {}
    for r in range(2, len(players) + 1):
        for c in combinations(players, r):
            inter["x_" + "&".join(c)] = div[frozenset(c)]
    return {**main, **inter}


def weights_for_shapley_formula(n: int) -> list[float]:
    """Эквивалентная весовая форма Шепли: w(s) = s!(n−s−1)!/n! — отдельная реализация для теста."""
    f = factorial(n)
    return [factorial(s) * factorial(n - s - 1) / f for s in range(n)]


def boot_contrast_ci(numer: dict[frozenset, np.ndarray], counts: np.ndarray,
                     contrast: dict[frozenset, float], nboot: int = 2000, seed: int = 0,
                     z95: float = 1.96, z80: float = 0.84) -> dict:
    """CI линейного контраста по состояниям, НА ОДНИХ ресемплах документов.

    numer[S][d] = Σ_{позиции документы d} (kl_base − kl_S), counts[d] = число позиций в документе.
    v(S) внутри каждого ресемпла = Σ numer / Σ counts — ТОТ ЖЕ ratio-of-totals, что в машине
    (`boot_ci_cluster`): арифметическое среднее по документам было бы со смещением (короткая документа
    весала бы столько же, как двухтысячепозиционная) — тот класс ошибки, за который r4 уже ругали.

    contrast = {S: coef} задаёт всё разом: главный эффект, попарное/тройное взаимодействие и любой
    Shapley-контраст линейны по v(S), значит меряются одним механизмом (общие случайные числа).
    """
    counts = np.asarray(counts, dtype=float)
    k = counts.size
    assert k >= 2, f"документов всего {k} — cluster-CI при таком n не представляет квантиль (TB4)"
    assert counts.sum() > 0 and (counts > 0).all(), f"counts неприличные: {counts!r}"
    for S, arr in numer.items():
        assert np.asarray(arr).size == k, f"состояние {sorted(S)}: {np.asarray(arr).size} документов != {k}"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(nboot, k))
    den = counts[idx].sum(axis=1)
    stats = np.zeros(nboot)
    point = 0.0
    for S, c in contrast.items():
        if not c:
            continue
        arr = np.asarray(numer[S], dtype=float)
        stats += c * arr[idx].sum(axis=1) / den
        point += c * float(arr.sum() / counts.sum())
    lo = float(np.quantile(stats, 0.025))
    hi = float(np.quantile(stats, 0.975))
    se = max(hi - lo, 0.0) / (2 * z95)
    return {"point": point, "ci": [lo, hi], "zero_inside": bool(lo <= 0 <= hi),
            "mde80": (z95 + z80) * se, "n_docs": int(k),
            "distinguishable": bool((not (lo <= 0 <= hi)) and abs(point) >= (z95 + z80) * se)}
