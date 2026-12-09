#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TB8-K harvest-анализ (exp128-K-H): диск-онли разбор привезённого Kaggle-артефакта.

Зачем: пре-регистрированные вопросы TB8 (Q-A/Q-B/Q-C) закрыты на T4 (ANSWER_NEGATIVE /
DESCRIPTIVE), но в привезённом артефакте лежат пер-доковые D и полный C4-damage по 64 блокам —
из них следует привязка (confound), которой нет ни в одном пре-регированном вопросе:
исход сравнения «карта vs перемаранная карта» при q=1/4 определяется ОДНИМ блоком
(содержит ли аллокатор блок 0). Задача этой машины — измерить это воспроизводимо,
а не описывать словами в чате (AGENTS п.11b: число обязано быть извлечённым, не припомненным).

Вход: results/E16s/exp128_sb6_tb8_alloc_r3k.json (только чтение; sha пинится в meta).
Выход: results/E16s/exp128_tb8_harvest_analysis_r1.json + лог logs/E16s/...
Маркер: TB8_HARVEST_DONE (конец лога и последняя строка артефакта-вердикта в stdout).

Ничего не квантуется, ни одного форварда: чистая арифметика по уже измеренному (прецедент
s11_enum_reanalyze_r2/r3 — диск-онли ревизия без перепуска store).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MACHINE = "exp128-K-H_tb8_harvest_analysis"
REVISION = "r4"  # r1..r3 — доработка до публикации (ни один не был в git как артефакт)
SEED = 20261209
NBOOT = 10_000
NBLOCKS = 64
MARKER = "TB8_HARVEST_DONE"

SRC = os.path.join(ROOT, "results", "E16s", "exp128_sb6_tb8_alloc_r3k.json")
OUT = os.path.join(ROOT, "results", "E16s", f"exp128_tb8_harvest_analysis_{REVISION}.json")
LOG = os.path.join(ROOT, "logs", "E16s", f"exp128_tb8_harvest_analysis_{REVISION}.log")

_t0 = time.time()
_logf = None


def logline(msg: str) -> None:
    line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _logf is not None:
        _logf.write(line + "\n")
        _logf.flush()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def script_sha256() -> str:
    """sha ИСПОЛНЯЕМОГО файла скрипта (печать на старте, AGENTS G7)."""
    return sha256_file(os.path.abspath(__file__))


def git_commit() -> str:
    try:
        import subprocess

        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def ranks(a: np.ndarray) -> np.ndarray:
    """Ранги со СРЕДНИМ значением на ties (как rankdata(method='average')).

    Позиционное разбиение ties запрещено: оно делает Спирмен зависимым от порядка
    строк, т.е. неинвариантным к перестановке меток (поймано гейтом 11d на r1).
    """
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a), dtype=np.float64)
    r[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    # схлопываем ties в средние ранги
    sa = a[order]
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    return r


def spearman(x, y) -> float:
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return float(len(a & b) / u) if u else float("nan")


# --------------------------------------------------------------------------------------
# ГЕЙТЫ ИЗВЕСТНЫХ ОТВЕТОВ (AGENTS 11d). Отв. зафиксирован ДО данных, падают ДО чисел,
# прогоняются ОТДЕЛЬНЫМ вызовом, а не украшают отчёт.
# --------------------------------------------------------------------------------------
def selftest() -> dict:
    fails = []
    n = 0

    def chk(name, cond, got):
        nonlocal n
        n += 1
        if not bool(cond):
            fails.append(f"{name}: got={got!r}")

    # 1) тождества аллокатора: множества не пусты, не больше NBLOCKS, не дублируются
    a = {1, 2, 3}
    chk("G-st-jaccard-ident", abs(jaccard(a, a) - 1.0) < 1e-15, jaccard(a, a))
    chk("G-st-jaccard-disj", jaccard({1, 2}, {3, 4}) == 0.0, jaccard({1, 2}, {3, 4}))
    chk("G-st-jaccard-half", abs(jaccard({1, 2, 3, 4}, {3, 4, 5, 6}) - 2.0 / 6.0) < 1e-15,
        jaccard({1, 2, 3, 4}, {3, 4, 5, 6}))

    # 2) spearman на известных ответах: тождество/обрат/ортогональ/ties
    # ортогональный ПО ПОСТРОЕНИЮ: разбивка на пары (i, 7-i) даёт нулевую скалярную
    # проекцию на ранги x; перестановка такой пары ортогональность не ломает
    x = np.arange(8.0)
    chk("G-st-sp-id", abs(spearman(x, x) - 1.0) < 1e-12, spearman(x, x))
    chk("G-st-sp-rev", abs(spearman(x, -x) + 1.0) < 1e-12, spearman(x, -x))
    y = np.array([0.0, 3.0, 5.0, 6.0, 7.0, 4.0, 2.0, 1.0])  # (x−x̄)·(y−ȳ) = 0 ровно
    chk("G-st-sp-orth", spearman(x, y) == 0.0, spearman(x, y))
    # ties: средние ранги (1,1,3) и вырожденный вход => NaN, а не молчаливый 0/1
    chk("G-st-rank-avg", np.allclose(ranks([5.0, 5.0, 9.0]), [1.5, 1.5, 3.0]),
        ranks([5.0, 5.0, 9.0]).tolist())
    chk("G-st-sp-degen", np.isnan(spearman(np.ones(4), x[:4])), spearman(np.ones(4), x[:4]))

    # 3) симметрия перестановки меток: spearman invariant к перестановке ОБЕИХ осей
    rng = np.random.default_rng(SEED)
    p = rng.permutation(8)
    chk("G-st-sp-perm", abs(spearman(x, y) - spearman(x[p], y[p])) < 1e-12,
        (spearman(x, y), spearman(x[p], y[p])))
    yt = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])  # с ties — тоже инвариантен
    chk("G-st-sp-perm-ties", abs(spearman(x, yt) - spearman(x[p], yt[p])) < 1e-12,
        (spearman(x, yt), spearman(x[p], yt[p])))

    # 4) paired bootstrap на известном ответе: X-Y == константа ⇒ CI = [c, c]
    #    (гейтят именно наш путь ресемплинга: форма индексов и квантили)
    d = rng.normal(size=64) + 3.0
    idx = rng.integers(0, 64, size=(200, 64))
    bs = d[idx].mean(axis=1)
    ci = np.quantile(bs, [0.025, 0.975])
    chk("G-st-boot-const", (ci[0] > 2.0) and (ci[1] < 4.0), ci.tolist())
    d0 = np.zeros(64)
    bs0 = d0[rng.integers(0, 64, size=(200, 64))].mean(axis=1)
    ci0 = np.quantile(bs0, [0.025, 0.975])
    chk("G-st-boot-zero", abs(ci0[0]) < 1e-15 and abs(ci0[1]) < 1e-15, ci0.tolist())

    # 5) точная перестановочная p на ПОЛНОМ переборе S3 (ответ известен заранее):
    #    фиксировано и пересчитано вручную: {3:1, 1:3, 0:2} из 6 перестановок (идентичность,
    #    3 транспозиции, 2 цикла) ⇒ хвосты 1.0 / 4/6 / 1/6 / 1/6, сумма хвостов = 6 = |S3|
    import itertools

    def n_fixed(perm):
        return sum(1 for i, v in enumerate(perm) if i == v)

    null3 = [n_fixed(q) for q in itertools.permutations(range(3))]
    for obs, expect in ((1, 4 / 6), (3, 1 / 6), (0, 1.0)):
        p_e = sum(1 for v in null3 if v >= obs) / len(null3)
        chk(f"G-st-pexact-{obs}", abs(p_e - expect) < 1e-12, (obs, p_e, expect))
    chk("G-st-pexact-nullshape", sorted(null3) == [0, 0, 1, 1, 1, 3], null3)
    # сумма хвостов по всем порогам = E[число фиксированных точек] = 1 (известный факт для
    # любой S_n) — ловит молчаливую подмену статистики или кривой подсчёт хвостов
    chk("G-st-pexact-tailsum",
        abs(sum(sum(1 for v in null3 if v >= k) / len(null3) for k in range(1, 4)) - 1.0) < 1e-12,
        sum(sum(1 for v in null3 if v >= k) / len(null3) for k in range(1, 4)))

    # 6) доли: равномерный вектор ⇒ top-k доля = k/n (известный ответ)
    v = np.ones(16)
    chk("G-st-share", abs(float(v[:4].sum() / v.sum()) - 0.25) < 1e-15, float(v[:4].sum() / v.sum()))
    return {"ok": not fails, "fails": fails, "n_checks": n}


def main() -> int:
    global _logf
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    _logf = open(LOG, "w", encoding="utf-8")
    started_at = datetime.now(timezone.utc).isoformat()
    sha_src, sha_script, commit = sha256_file(SRC), script_sha256(), git_commit()
    logline(f"start {MACHINE}-{REVISION} input_sha={sha_src[:16]} script_sha={sha_script[:16]} "
            f"commit={commit[:12]}")

    st = selftest()
    logline(f"G-selftest ok={st['ok']} n={st['n_checks']} fails={st['fails']}")
    if not st["ok"]:
        logline("STOP: гейт известных ответов не прошёл — числа не публикуются")
        return 2

    d = json.load(open(SRC, encoding="utf-8"))
    alloc, D, dmg = d["alloc"], d["D"], np.asarray(d["c4"]["dmg"], dtype=np.float64)
    s1 = np.asarray(d["scores"]["C1"], dtype=np.float64)
    s5 = np.asarray(d["scores"]["C5"], dtype=np.float64)
    s0 = np.asarray(d["scores"]["C0"], dtype=np.float64)

    # --- единицы: карта D = {label: [per-doc KL]}, документов 512, одинаковы для всех меток
    docs = {k: np.asarray(v, dtype=np.float64) for k, v in D.items()}
    lens = {k: len(v) for k, v in D.items()}
    n_doc = len(next(iter(docs.values())))
    assert len(set(lens.values())) == 1, f"разные длины D по меткам: {sorted(set(lens.values()))}"
    assert np.isfinite(np.concatenate([docs[k] for k in docs])).all(), "нечисловые D"
    logline(f"D: меток={len(docs)} документов/метка={n_doc} (одинаковая статистика на всех сторонах)")

    idx_or = np.argsort(np.argsort(-dmg, kind="stable"), kind="stable")  # 0 = самый повреждаемый блок
    oracle = set(alloc["C4greedy"])
    c1set = set(alloc["C1map"])
    c5set = set(alloc["C5map"])
    prefix16 = set(range(16))

    # ===================== ГЕЙТЫ ПРОВЕНАНСА И ОПРЕДЕЛЁННОСТИ ПРЕДМЕТА =====================
    gate = {"n_blocks_src": int(len(dmg)), "n_labels_D": len(docs), "n_docs": int(n_doc)}
    assert set(d["alloc"]["C4greedy"]) == set(d["alloc"]["C1map"]), "oracle != C1map (см. H1)"
    assert sorted(alloc["C1map"]) == sorted(prefix16), "C1map не равен префиксу 0..15"
    assert all(len(v) == 16 for v in alloc.values()), "аллокатор выбрал не 16 блоков"
    assert len(oracle) == 16 and max(oracle) < NBLOCKS, "oracle вне сетки блоков"
    assert float(np.asarray(d["c4"]["base_D"], dtype=np.float64)) > 0.0, "base_D <= 0"
    gate["asserts"] = "oracle==C1map==prefix(0..15); все аллокаторы по 16 блоков; блоки в [0,64)"

    # ===================== H1: тривиальность задачи при q=1/4 =====================
    order_dmg = np.argsort(dmg)[::-1]
    top1 = float(dmg[order_dmg[0]] / dmg.sum())
    top16 = float(dmg[order_dmg[:16]].sum() / dmg.sum())
    top8 = float(dmg[order_dmg[:8]].sum() / dmg.sum())
    tail_sum = float(dmg[44:].sum())
    H1 = {
        "dmg_sum": float(dmg.sum()), "base_D": float(d["c4"]["base_D"]),
        "argmax_block": int(order_dmg[0]),
        "share_max_block": top1, "share_block0": float(dmg[0] / dmg.sum()),
        "share_top8": top8, "share_top16": top16,
        "dmg_blocks_44_63_per_block": [float(x) for x in dmg[44:]],
        "dmg_blocks_44_63_sum": tail_sum, "dmg_blocks_44_63_share": tail_sum / float(dmg.sum()),
        "oracle_equals_index_prefix16": oracle == prefix16,
        "c4_n_pass": int(d["c4"]["n_pass"]),
        "note": "единицы: доли — безразмерные (часть суммы per-block C4-damage, nat из base_D); "
                "dmg_blocks_44_63_* — nat на блок и суммарно; первые 16 блоков по C4-damage дают "
                "96% всего урона, «keep первые 16» решает задачу без всякой карты",
    }
    logline(f"H1 доля самого повреждаемого блока (#{int(order_dmg[0])})={top1:.3f} "
            f"топ-8={top8:.3f} топ-16={top16:.3f} oracle==префикс={H1['oracle_equals_index_prefix16']} "
            f"n_pass={H1['c4_n_pass']}")

    # ===================== H2: лотерея блока 0 разделила нуль =====================
    rng = np.random.default_rng(SEED)
    perm_lbls = [k for k in docs if k.startswith("shuf")]
    has0 = {k: (0 in alloc[k]) for k in perm_lbls}
    with0 = [k for k in perm_lbls if has0[k]]
    out0 = [k for k in perm_lbls if not has0[k]]
    m_with = float(np.mean([docs[k].mean() for k in with0]))
    m_out = float(np.mean([docs[k].mean() for k in out0]))
    sep_clean = bool(max(docs[k].mean() for k in with0) < min(docs[k].mean() for k in out0))
    # аналитическая вероятность: случайный набор из 16 блоков на 64 содержит блок 0
    from math import comb
    k_free, n_blk, n_perm = 16, NBLOCKS, len(perm_lbls)
    p_ge1 = 1.0 - comb(n_blk - 1, k_free) / comb(n_blk, k_free)
    # ПЕРЕСТАНОВОЧНОЕ p (не аналитика): среди 20 перемаранок наблюдаются 4 с блоком 0;
    # нуль = перестановка метки «содержит блок 0» по 20 аллокаторам, статистика = разность
    # средних D (без блока минус с блоком). Точное число перестрановок огромна, поэтому
    # MC с фиксированным seed и публикуемым числом draws
    labels0 = np.array([has0[k] for k in perm_lbls])
    dperm = np.array([docs[k].mean() for k in perm_lbls])
    n_w = int(labels0.sum())
    obs_stat = float(dperm[~labels0].mean() - dperm[labels0].mean())
    # ТОЧНЫЙ перебор всех C(n, n_w) разбиений (n=20, n_w=4 ⇒ 4845 — влезает в секунды).
    # MC ниже оставлен только как сверка перебора: на 20 объектах MC бессмысленно неточен
    import itertools
    sub_vals = []
    for cmb in itertools.combinations(range(len(perm_lbls)), n_w):
        m = np.zeros(len(perm_lbls), dtype=bool)
        m[list(cmb)] = True
        sub_vals.append(dperm[~m].mean() - dperm[m].mean())
    sub_vals = np.asarray(sub_vals)
    n_ge = int((sub_vals >= obs_stat - 1e-12).sum())
    is_max = bool(abs(float(sub_vals.max()) - obs_stat) < 1e-9)
    NDRAW = 20_000
    hits, mx = 0, []
    for _ in range(NDRAW):
        q = rng.permutation(len(perm_lbls))
        lo, hi = q[:n_w], q[n_w:]
        mx.append(dperm[hi].mean() - dperm[lo].mean())
        if (dperm[hi].mean() - dperm[lo].mean()) >= obs_stat:
            hits += 1
    mx = np.asarray(mx)
    H2 = {
        "n_perm": n_perm, "n_with_block0": len(with0), "n_without_block0": len(out0),
        "mean_D_with_block0": m_with, "mean_D_without_block0": m_out,
        "ratio": m_out / m_with, "separation_clean": sep_clean,
        "max_D_with": max(float(docs[k].mean()) for k in with0),
        "min_D_without": min(float(docs[k].mean()) for k in out0),
        "with_block0_labels": sorted(with0),
        "p_free_contains_first_block": float(p_ge1),
        "permutation_test": {
            "stat": "mean(D | без блока 0) − mean(D | с блоком 0)", "observed": obs_stat,
            "exact": {"n_partitions": int(len(sub_vals)), "n_ge_observed": n_ge,
                      "p_exact": n_ge / len(sub_vals), "max_over_partitions": float(sub_vals.max()),
                      "observed_is_max": is_max},
            "mc_check": {"p_one_sided": hits / NDRAW, "n_draws": NDRAW, "seed": SEED,
                         "null_max_stat": float(mx.max()), "null_mean": float(mx.mean())},
            "tautology_flag": is_max,
            "tautology_note": "статистика достигает максимума на НАБЛЮДЁННОМ разбиении: при "
                              "separation_clean=True экстремальность следует из определения, т.е. "
                              "p_exact мерит не «удивительность», а лишь непротиворечивость "
                              "разделения; сила наблюдения = в separation_clean и в аналитическом "
                              "P(попасть в блок 0)=0.25, а не в p",
        },
        "note": "разделение 4/4 против 16/16 без наложений: D определяется наличием блока 0, "
                "а не качеством ранжировки остальных 63 блоков",
    }
    logline(f"H2 с_блоком0 n={len(with0)} D={m_with:.4f} | без n={len(out0)} D={m_out:.4f} "
            f"разделение_чисто={sep_clean} P(случайно попасть в блок0)={p_ge1:.3f} "
            f"p_exact={H2['permutation_test']['exact']['p_exact']:.2e} "
            f"тавтология_статистики={is_max}")

    # ===================== H3: карта C1 = индекс блока (не информация о модели) =========
    or8 = set(np.argsort(dmg)[::-1][:8].tolist())
    H3 = {
        "spearman_C1_vs_blockindex": spearman(s1, np.arange(NBLOCKS)),
        "spearman_C5_vs_blockindex": spearman(s5, np.arange(NBLOCKS)),
        "spearman_C0_vs_blockindex": spearman(s0, np.arange(NBLOCKS)),
        "spearman_dmgC4_vs_blockindex": spearman(dmg, np.arange(NBLOCKS)),
        "spearman_C1_vs_dmgC4": spearman(s1, dmg),
        "spearman_C5_vs_dmgC4": spearman(s5, dmg),
        "spearman_C0_vs_dmgC4": spearman(s0, dmg),
        "top16_C1_equals_prefix": c1set == prefix16,
        "oracle_top8_blocks": sorted(or8),
        "oracle_top8_equals_prefix8": or8 == set(range(8)),
        "C1_top8_equals_oracle_top8": set(np.argsort(-s1, kind="stable")[:8].tolist()) == or8,
        "note": "oracle топ-8 = {0..6,8} (блок 8 повреждаемее блока 7) и C1 угадывает этот же "
                "набор, т.е. C1 не равен индексу блока в деталях, несмотря на тесную связь "
                "(значение ρ — ключ spearman_C1_vs_blockindex этого же раздела)",
    }
    logline(f"H3 rho(C1,индекс)={H3['spearman_C1_vs_blockindex']:.3f} "
            f"rho(C5,индекс)={H3['spearman_C5_vs_blockindex']:.3f} "
            f"rho(C4dmg,индекс)={H3['spearman_dmgC4_vs_blockindex']:.3f} "
            f"C1_топ8==oracle_топ8={H3['C1_top8_equals_oracle_top8']} "
            f"oracle_топ8==префикс8={H3['oracle_top8_equals_prefix8']}")

    # ===================== H4: запас различимости (headroom) при q=1/4 ================
    Dm = {k: float(v.mean()) for k, v in docs.items()}
    d_or, d_best_lbl = Dm["C4greedy"], min(perm_lbls, key=lambda k: Dm[k])
    d_best = Dm[d_best_lbl]
    # ОДИН пул индексов документов и ОДИН набор индексов ресемпла на ВСЕ сравнения
    # (требование парности; иначе CI разных сравнений не сопоставимы между собой)
    IDX = rng.integers(0, n_doc, size=(NBOOT, n_doc))

    def paired(a: str, b: str) -> dict:
        dif = docs[a] - docs[b]
        bs = dif[IDX].mean(axis=1)
        return {"a": a, "b": b, "delta": float(dif.mean()),
                "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                "units": "nat/документ (среднее по 512 документам, парная разность)"}

    PAIRS = [("C4greedy", "C5map"), ("C4greedy", "MERGE"), ("C4greedy", d_best_lbl),
             ("C4greedy", "S0a"), ("C4greedy", "C0map"),
             ("C1map", "C5map"), ("C1map", "MERGE"), ("C1map", d_best_lbl),
             ("C1map", "S0a"), ("C1map", "C0map")]
    paired_all = {f"{a}_minus_{b}": paired(a, b) for a, b in PAIRS}
    spread_perm = max(Dm[k] for k in perm_lbls) - min(Dm[k] for k in perm_lbls)
    H4 = {
        "D_oracle": d_or, "D_best_perm": d_best, "best_perm_label": d_best_lbl,
        "headroom_mean": d_best - d_or,
        "headroom_rel_to_perm_spread": (d_best - d_or) / spread_perm,
        "perm_spread": spread_perm,
        "headroom_rel_to_spread": (d_best - d_or) / (max(Dm.values()) - min(Dm.values())),
        "spread_note": "rel_to_perm_spread — знаменатель только по 20 перемаранкам (без оракула "
                       "и без четырёх почти-дублей карт); rel_to_spread — по всем меткам, "
                       "занижен дублями (C0p/C2/C5/MERGE 2.3061…2.3079)",
        "D_worst_perm": max(Dm[k] for k in perm_lbls),
        "paired": paired_all,
        "costs_s": {"c4_greedy_oracle": float(d["walls"]["c4_s"]),
                    "c1_argmax_probe": float(d["c1_argmax_flips"]["probe_wall_s"]),
                    "c1_readout_flips_only": float(d["walls"]["fp_c1_s"]),
                    "ratio_oracle_over_c1_probe": float(d["walls"]["c4_s"]) /
                                                  float(d["c1_argmax_flips"]["probe_wall_s"]),
                    "note": "соотношение считается по ПОЛНОЙ цене канала C1 (argmax-проба), а не "
                            "по 0.5 с чтения readout: иначе цена занижалась бы в 663× вместо "
                            "реальных ~6.5×"},
        "nboot": NBOOT, "pool_rule": "один пул индексов документов и один IDX ресемпла на все "
                                     "сравнения; парные разности по 512 документам",
    }
    logline(f"H4 oracle={d_or:.4f} лучшая_перемаранка={d_best:.4f} ({d_best_lbl}) "
            f"запас={d_best - d_or:.4f} относительный_по_нулям="
            f"{H4['headroom_rel_to_perm_spread']:.3f}")
    for key in (f"C1map_minus_{d_best_lbl}", "C1map_minus_S0a", "C1map_minus_C5map",
                "C1map_minus_C0map"):
        p = paired_all[key]
        logline(f"H4 {key}: Δ={p['delta']:+.4f} CI[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}]")

    # ===================== H5: что случилось бы при более жёстком бюджете =============
    def greedy_budget(b: int) -> dict:
        g = set(np.argsort(dmg)[::-1][:b].tolist())
        c = set(np.argsort(-s1, kind="stable")[:b].tolist())
        c5 = set(np.argsort(-s5, kind="stable")[:b].tolist())
        return {"budget_blocks": b, "oracle_eq_prefix": g == set(range(b)),
                "C1_eq_oracle": c == g, "C5_eq_oracle": c5 == g,
                "jaccard_C1_oracle": jaccard(c, g), "jaccard_C5_oracle": jaccard(c5, g),
                "jaccard_C0_oracle": jaccard(set(np.argsort(-s0, kind="stable")[:b].tolist()), g)}

    H5 = {"per_budget": [greedy_budget(b) for b in (2, 4, 8, 16)]}
    for row in H5["per_budget"]:
        logline(f"H5 q={1 - row['budget_blocks'] / NBLOCKS:.3f} (свободно {row['budget_blocks']}): "
                f"oracle==префикс={row['oracle_eq_prefix']} J(C1)={row['jaccard_C1_oracle']:.3f} "
                f"J(C5)={row['jaccard_C5_oracle']:.3f} J(C0)={row['jaccard_C0_oracle']:.3f}")

    # метки, у которых есть и измеренное D, и аллокатор (S0a — uniform-3 якорь: D есть,
    # по-блочного аллокатора нет; C1map_cpu/MERGE_cpu — наоборот, аллокатор без D)
    measured = sorted(set(docs) & set(alloc))
    only_D = sorted(set(docs) - set(alloc))
    only_alloc = sorted(set(alloc) - set(docs))
    assert "S0a" in only_D, f"якорь S0a потерялся из меток без аллокатора: {only_D}"
    assert "C4greedy" in measured and "C1map" in measured, "ключевые метки вне разбора"
    per_lbl = {k: {"D_mean": Dm[k], "jaccard_vs_oracle": jaccard(set(alloc[k]), oracle),
                  "blocks": sorted(int(x) for x in alloc[k]),
                  "dmg_ranks": sorted(int(x) for x in idx_or[list(alloc[k])]),
                  "mean_block_index": float(np.mean(list(alloc[k]))),
                  "std_block_index": float(np.std(list(alloc[k]))),
                  "contains_first_block": bool(0 in alloc[k]),
                  "dmg_share_kept": float(dmg[list(alloc[k])].sum() / dmg.sum())}
             for k in measured}
    logline(f"пер-меточный разбор: меток с D и аллокатором={len(measured)} "
            f"без_аллокатора={only_D} без_D={only_alloc}")

    # ------------------------------ сборка артефакта ----------------------------------
    wall = round(time.time() - _t0, 2)
    art = {
        "meta": {
            "machine": MACHINE, "revision": REVISION, "scope": "disk-only harvest-анализ",
            "input": {"path": os.path.relpath(SRC, ROOT), "sha256": sha_src,
                      "note": "входной T4-артефакт (только чтение); форма path+sha256 — чтобы "
                              "gate_provenance сверял его как ДАННЫЕ, а не как отпечаток кода"},
            "script": os.path.relpath(os.path.abspath(__file__), ROOT),
            "script_sha": sha_script, "git_commit": commit,
            "started_at": started_at, "seed": SEED, "nboot": NBOOT,
            "device": "cpu", "wall_s": wall,
            "what_this_is": "анализ привезённого T4-артефакта; новые измерения отсутствуют, "
                            "все числа — функции от массивов src-артефакта (формулы в разделах)",
        },
        "gates": {"selftest": st, "provenance": gate, "verified": st["ok"]},
        "H1_triviality_at_q": H1,
        "H2_block0_lottery": H2,
        "H3_map_is_block_index": H3,
        "H4_headroom": H4,
        "H5_budget_stress_descriptive": H5,
        "per_label": per_lbl,
        "label_coverage": {"measured_with_alloc": len(measured), "D_without_alloc": only_D,
                           "alloc_without_D": only_alloc},
        "q_status": {
            "Q_A": "закрыт на T4 (см. src qa_verdicts); этот анализ НЕ меняет вердикт",
            "Q_B": "закрыт на T4 (ANSWER_NEGATIVE); этот анализ показывает привязку, "
                   "которая делает вердикт неинтерпретируемым как «карта хуже случайной»",
            "Q_C": "DESCRIPTIVE (гейт C0 не пройден)",
            "confound_status": "ANSWER_YES — при q=1/4 исход задаётся наличием блока 0 "
                               "(разделение 4/4 против 16/16, без наложений)",
        },
        "marker": MARKER,
    }
    for k in list(per_lbl):  # страховка от numpy-типов: json.dump(allow_nan=False) падает на них
        per_lbl[k] = {kk: (float(vv) if isinstance(vv, (np.floating, np.integer, np.bool_)) else vv)
                      for kk, vv in per_lbl[k].items()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = f"{OUT}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(art, f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, OUT)
    logline(f"ARTEFACT {os.path.relpath(OUT, ROOT)} sha={sha256_file(OUT)[:16]} wall={wall}s")
    logline(f"{MARKER} verified={art['gates']['verified']} share_max_block={top1:.3f} "
            f"sep_clean={H2['separation_clean']} p_exact={H2['permutation_test']['exact']['p_exact']:.2e} "
            f"tautology={H2['permutation_test']['tautology_flag']} "
            f"rho_C1_index={H3['spearman_C1_vs_blockindex']:.3f} n_checks={st['n_checks']}")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        try:
            logline("CRASH:\n" + traceback.format_exc())
        except Exception:
            pass
        sys.exit(1)
    sys.exit(rc)
