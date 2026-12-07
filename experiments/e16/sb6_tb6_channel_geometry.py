#!/usr/bin/env python3
"""TB6 — ГЕОМЕТРИЯ КАНАЛОВ: прежде чем называть срезы ортогональными (спека TZ §10, §10.1).

Что проверяется. НЕ модель, а моя конструкция. TB5 (`exp118`…r1) опубликовал доли ущерба по срезам
ℓ∈{3,11,23} = 0.291/0.225/0.484 (плечо chord) и r7 строит точный Shapley по подмножествам слоёв.
И «доля», и «Shapley-вклад» читаются как АТРИБУЦИЯ только если доковые векторы ущерба разных
срезов несут не одно и то же. Ортогональность нигде не измерялась — предполагалась. Здесь она
измеряется, причём двумя независимыми путями и поверх гейта операций с заранее известным ответом.

Данные: r6-чекпойнт (disk-only, модель не грузится, квант не пересчитывается), k=35 док,
2000 позиций, плечи base/chord/oracle/null_rand/null_wrong, срезы {3,11,23}.
Δ_{a,ℓ}[d] = (Σ_pos KL(a‖F) − Σ_pos KL(base‖F))_d / n_d  [nat/позиция];
c[d]      = Σ_pos KL(base‖F)_d / n_d — «сложность документы» (кандидат в общие факторы).

Пути оценки (требование избыточности, `METHODOLOGY_REDUNDANCY`):
  (A) cluster-бустрап по документам (paired), B реплик, percentile CI, два независимых seed'а;
  (B) аналитика — Фишер–z с df=k−3 (r) и df=k−4 (частная r), без ресемплирования вообще.

Правило (зафиксировано в TZ §10 ДО публикации; exploratory-взгляд по этому чекпойнту был,
пороги ставятся до того, как числа станут утверждениями — это зафиксировано в артефакте):
  GEOM_OK(пара)  iff max|границы CI| ≤ 0.50 по обоим путям И по всем 4 нормировкам
                 И точечная |r| ≤ 0.25; иначе COLLINEAR (точка >0.50) / NOT_ESTABLISHED
  PROXY(срез)    iff нижняя граница CI для R²(Δ~c) ≥ 0.50 ⇒ share этого среза атрибуцией НЕ является
  NORM_STABLE    iff argmax share совпадает в A/B/C и max|share_A − share_C| ≤ 5 pp
  SLICE_SCALE_SIGNIF iff перестановочный p < 0.05 (H0: метки срезов exchangeable внутри
                 документы). Это про ШКАЛУ срезов, не про атрибуцию: H0 отвергается и на
                 null-плечах (MA-2), поэтому публикуется рядом с p null_rand/null_wrong.
Плюс K0–K3 (санитария/нуль/синтетика) и O1–O12 (операции с заранее известным ответом: тождества
Пирсона, инвариантность к масштабу-сдвигу, симметрия, общая перестановка, транспонирование,
нулевая и вырожденная матрицы, круговая проверка частной корреляции).

Любой провал O- или K-гейта ⇒ status=gate_fail, геометрия НЕ публикуется (не «с оговоркой»).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import itertools
import json
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))
from sb6_track import Trackio, provenance, write_artifact  # noqa: E402

REV = "r1"
RUN_NAME = "exp120_sb6_tb6_channel_geometry_" + REV
ARTEFACT = "results/E16s/exp120_sb6_tb6_channel_geometry_r1.json"
TB5_ARTEFACT = "results/E16s/exp118_sb6_tb5_layer_attribution_r1.json"
TB4_ARTEFACT = "results/E16s/exp117_sb6_tb4_ci_band_r1.json"

ARMS = ["chord", "oracle", "null_rand", "null_wrong"]   # base = нулевой контроль (Δ ≡ 0)
LS = ["3", "11", "23"]
CALIBRATION = ("O10", "O11", "K2", "K3")   # статистические строки: публикуются, не валят (MA-3)
T_GEOM = 0.50        # |r|-порог коллинеарности (нижняя |граница| CI)
T_POINT = 0.25       # точечный |r| для GEOM_OK (MA-1/M7.1: «CI влез в ±0.50» покрывает r≈0.4)
T_PROXY_R2 = 0.50    # нижняя граница CI R²(Δ~c)
T_NORM_PP = 0.05     # 5 pp на расхождение нормировок
T_PERM_P = 0.05
T_SEED_DRIFT = 0.02  # O11: расхождение концов CI r между seed'ами, в единицах r
T_ROUNDTRIP = 1e-12  # O12
KS_P_MIN = 0.01      # K3: равномерность перестановочного p
PAIRS = [(0, 1), (0, 2), (1, 2)]


class ShapeError(RuntimeError):
    """Матрица не той формы (транспонирование, усечение, NaN) — см. O9."""


# ────────────────────────────────── примитивы ──────────────────────────────────
def guard_shape(M, k, n_pos, doc_pos):
    """Матрица «документа × канал» обязана иметь ровно k строк и конечные значения.

    Ловит ровно то, что молча портит число: транспонирование (3×k вместо k×3), тихое усечение
    до k−1 док, NaN в колонке. Ответ заранее известен — обязано кинуть ShapeError.
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ShapeError(f"ndim={M.ndim}, ожидалось 2 (документа×канал)")
    if M.shape[0] != k:
        raise ShapeError(f"строк {M.shape[0]} != k={k}: транспонирование или усечение")
    if int(np.sum(doc_pos)) != n_pos:
        raise ShapeError(f"Σ doc_pos={int(np.sum(doc_pos))} != n_pos={n_pos}")
    if not np.isfinite(M).all():
        raise ShapeError(f"нечисла в матрице: {int((~np.isfinite(M)).sum())} ячеек")
    return M


def pearson(x, y):
    """r Пирсона; NaN при вырожденной колонке (константа/нуль). Не 0 — иначе нуль = «нет связи»."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.shape != y.shape:
        raise ShapeError(f"формы {x.shape} != {y.shape}")
    xd = x - x.mean(); yd = y - y.mean()
    sx = math.sqrt(float(xd @ xd)); sy = math.sqrt(float(yd @ yd))
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(max(-1.0, min(1.0, float(xd @ yd) / (sx * sy))))


def resid_on(x, z):
    """Остатки регрессии на [1, z] (own code, без statsmodels). 1-D вход ⇒ 1-D выход."""
    arr = np.asarray(x, float)
    one_d = (arr.ndim == 1)
    x = np.atleast_2d(arr)
    if x.shape[0] == 1:
        x = x.T
    z = np.asarray(z, float)
    zd = z - z.mean()
    zz = float(zd @ zd)
    if zz == 0.0:
        out = np.full_like(x, float("nan"))
    else:
        beta = (zd @ x) / zz
        out = x - np.outer(zd, beta)
    return out[:, 0] if one_d else out


def r_stack(S):
    """S: (B,k,C) → (B,C,C) попарные r вдоль оси 1 (векторизовано, для бустрапа)."""
    X = S - S.mean(1, keepdims=True)
    sd = np.sqrt(np.einsum("bkc,bkc->bc", X, X))
    g = np.einsum("bkc,bkd->bcd", X, X)
    ok = (sd > 0)
    den = np.where(ok[:, None, :] & ok[:, :, None], sd[:, None, :] * sd[:, :, None], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return g / den


def r_vs_z(S, Z):
    """S: (B,k,C), Z: (B,k,1) → (B,C) corr(канал, ковариата) внутри реплики."""
    X = S - S.mean(1, keepdims=True)
    Zd = Z - Z.mean(1, keepdims=True)
    sx = np.sqrt(np.einsum("bkc,bkc->bc", X, X))
    sz = np.sqrt(np.einsum("bkc,bkc->b", Zd, Zd))
    num = np.einsum("bkc,bkc->bc", X, Zd)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / np.where((sx > 0) & (sz[:, None] > 0), sx * sz[:, None], np.nan)
    return r


def resid_stack(S, Z):
    """Остатки всех каналов на [1,cov] внутри каждой реплики (бустрап частной r)."""
    X = S - S.mean(1, keepdims=True)
    Zd = Z - Z.mean(1, keepdims=True)
    zz = np.einsum("bkc,bkc->b", Zd, Zd)
    num = np.einsum("bkc,bkc->bc", X, Zd)
    beta = np.where(zz[:, None] > 0, num / np.where(zz[:, None] > 0, zz[:, None], 1.0), np.nan)
    # F1 (внешнее ревью R6GEO): beta имеет форму (B,C), Zd — (B,k,1); правильный
    # broadcast — (B,1,C), иначе 3 против 35 по оси 1 => ValueError на первых же данных.
    return X - beta[:, None, :] * Zd


def fisher_ci(r, k, n_cov=0):
    """Аналитический CI Фишера–z; df=k−3 для r, df=k−4 для частной с одним ковариатой."""
    df = k - 3 - n_cov
    if not np.isfinite(r) or abs(r) >= 1.0 or df <= 0:
        return (float("nan"), float("nan"))
    se = 1.0 / math.sqrt(df)
    z = math.atanh(r)
    return (math.tanh(z - 1.959964 * se), math.tanh(z + 1.959964 * se))


def shares(v):
    """Доля вклада: v_i / Σ v_i — ЗНАМЕНАТОР NET (как в TB5, где D > 0), не |v|/Σ|v|.

    Область определения (ревью R6GEO, m5/M7.3): доля физически не определена, если каналы не
    однородны по знаку или net-сумма ≤ 0 — при смешанных знаках |v|-версия публикует «85% ущерба
    на ℓ=23» там, где каналы почти взаимно компенсируются. В этом случае NaN (не 0 и не краш).
    Сохранённые свойства: инвариантность к общему положительному масштабу И к общему знаку
    (shares(−v) = shares(v)), сумма долей = 1 там, где они определены.
    """
    v = np.asarray(v, float)
    tot = float(v.sum())
    if not np.isfinite(tot) or tot <= 0.0:
        return np.full(v.shape, float("nan"))
    if np.any(v < 0.0):
        return np.full(v.shape, float("nan"))
    return v / tot


def norm_vectors(S, npos):
    """Три нормировки одного и того же ущерба. S: (k,C) nat/документа, npos: (k,) длины."""
    per_pos = S / npos[:, None]
    return {"A": S.sum(0) / float(npos.sum()), "B": per_pos.mean(0), "C": np.median(per_pos, axis=0)}


def load_aligned(ckpt_path, arms, ls):
    """Читает чекпойнт, выравнивает по документам, возвращает (S_sum, P_pos, c, npos, meta).

    S_sum[arm]: (k,C) — nat/документа; P_pos[arm]: (k,C) — nat/позиция; c: (k,) — сложность документы.
    Побитовое равенство doc_pos по всем (плечо, срез) — assert, а не вера (в TB5 его не было).
    """
    ck = json.loads(open(ckpt_path).read())
    acc = ck["acc"]
    ref = list(acc["base"][ls[0]]["doc_pos"])
    for a in ["base"] + arms:
        for l in ls:
            got = list(acc[a][l]["doc_pos"])
            if got != ref:
                raise ShapeError(f"doc_pos расходится: плечо {a} срез {l}")
    npos = np.asarray(ref, dtype=int)
    k = len(ref)
    bounds = np.r_[0, np.cumsum(npos)[:-1]]

    def dsum(v):
        return np.add.reduceat(np.asarray(v, float), bounds)

    base_pos = dsum(acc["base"][ls[0]]["kl_pos"])
    b0 = dsum(acc["base"][ls[0]]["kl_pos"]) / npos
    if any(not np.array_equal(dsum(acc["base"][l]["kl_pos"]), base_pos) for l in ls):
        raise ShapeError("base различается по срезам — каналы не сравнимы (ожидался один и тот же base)")
    for a in ["base"] + arms:            # m1: конечность сырых значений (NaN спасался только K0)
        for l in ls:
            raw = np.asarray(acc[a][l]["kl_pos"], float)
            if not np.isfinite(raw).all():
                raise ShapeError(f"нечисловые KL в плече {a} срез {l}")
    S, P = {}, {}
    for a in arms:
        # ЗНАК по канону SB5 (decide: D = mean(base) − mean(chord)) = «сколько KL снято».
        # Прежняя запись (arm − base) давала Σ_ℓ < 0 у лечащих плеч => доля не определена.
        d = np.column_stack([base_pos - dsum(acc[a][l]["kl_pos"]) for l in ls])
        guard_shape(d, k, int(npos.sum()), ref)     # m1: guard вызывается на РЕАЛЬНОМ пути
        S[a] = d
        P[a] = d / npos[:, None]
    meta = {"k": k, "n_pos": int(npos.sum()), "scope_hash": ck.get("scope_hash"),
            "ckpt_sha": hashlib.sha256(open(ckpt_path, "rb").read()).hexdigest()[:16],
            "lens_min": int(npos.min()), "lens_med": float(np.median(npos)), "lens_max": int(npos.max())}
    return S, P, b0, npos, meta


def dsum_of(v, npos):
    """Сумма по позициям внутри документа (те же границы, что у load_aligned)."""
    return np.add.reduceat(np.asarray(v, float), np.r_[0, np.cumsum(np.asarray(npos, int))[:-1]])


def fmt(x, nd=4):
    """Печать None/NaN без TypeError (None в f-строке с :.3f падает)."""
    if x is None:
        return "None"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "None" if not np.isfinite(xf) else f"{xf:.{nd}f}"


def json_safe(o):
    """NaN/Inf -> None, numpy -> python: артефакт пишется с allow_nan=False (AGENTS п.4)."""
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if not math.isfinite(f) else f
    return o


# ─────────────────── гейт операций с заранее известным ответом (O1…O12) ───────────────────
def op_gates(rng):
    """Возвращает {код: {ok, detail}}. Ответ каждой строки известен аналитически (TZ §10.1)."""
    g = {}
    x = np.asarray([1.0, 4.0, 9.0, 2.0, 7.0, 3.0, 8.0])
    y = np.asarray([2.0, 1.0, 6.0, 5.0, 3.0, 9.0, 4.0])
    # O1: r(x,x)=+1, r(x,−x)=−1
    a, b = pearson(x, x), pearson(x, -x)
    g["O1_self"] = {"ok": a == 1.0 and b == -1.0, "detail": f"r(x,x)={a} r(x,-x)={b} (ровно ±1)"}
    # O2: инвариантность к масштабу/сдвигу, знак = sign(a)
    got = [(aa, bb, pearson(x, aa * x + bb)) for aa in (7.0, -3.0) for bb in (0.0, 5.0)]
    ok = all(abs(rr - (1.0 if aa > 0 else -1.0)) < 1e-12 for aa, bb, rr in got)
    g["O2_scale_shift"] = {"ok": ok, "detail": ";".join(f"a={aa},b={bb}->r={rr:+.12f}" for aa, bb, rr in got)}
    # O3: симметрия
    r1, r2 = pearson(x, y), pearson(y, x)
    g["O3_symmetry"] = {"ok": r1 == r2, "detail": f"{r1!r} vs {r2!r}"}
    # O4/O5: общая перестановка не меняет r-матрицу; перестановка одного канала меняет
    M = np.column_stack([x, y, 0.5 * x - 0.3 * y])
    perm = rng.permutation(M.shape[0])
    full = np.corrcoef(M.T)
    same = np.corrcoef(M[perm].T)
    one = np.corrcoef(np.column_stack([M[:, 0], M[:, 1], M[perm, 2]]).T)
    g["O4_common_perm"] = {"ok": bool(np.allclose(full, same, atol=0, rtol=1e-12)),
                           "detail": f"max|Δ|={np.nanmax(np.abs(full - same)):.2e} (ожидалось 0)"}
    g["O5_single_perm"] = {"ok": bool(np.nanmax(np.abs(full - one)) > 1e-6),
                           "detail": f"max|Δ|={np.nanmax(np.abs(full - one)):.3f} (ожидалось ≫0)"}
    # O6: константа/нуль → NaN, не 0 и не краш
    z = np.zeros(7)
    rc, rz, sh = pearson(x, np.full(7, 3.0)), pearson(x, z), shares(np.array([2.0, 0.0, 0.0]) * 0.0)
    g["O6_degenerate_nan"] = {"ok": bool(np.isnan(rc) and np.isnan(rz) and np.all(np.isnan(sh))),
                              "detail": f"const->{rc}, zero->{rz}, shares(zero)->{sh.tolist()}"}
    # O7: три одинаковых канала ⇒ share=1/3 ровно, перестановочный null вырожден
    ident = np.column_stack([x, x, x])
    sh3 = shares(norm_vectors(ident, np.full(7, 3))["B"])
    pinfo = perm_share_p(ident, n_perm=200, rng=np.random.default_rng(1))
    g["O7_identical_channels"] = {"ok": bool(np.allclose(sh3, 1 / 3, atol=0, rtol=1e-12)
                                            and pinfo["degenerate"]),
                                  "detail": f"share={sh3.tolist()} p={pinfo['p']} degenerate={pinfo['degenerate']}"}
    # O8 (r2): share инвариантен к положительному масштабу и СУММИРУЕТСЯ в 1; при общем знаке −1
    # (net ≤ 0) и при смешанных знаках — НЕ определён (NaN), а не «доля модулей» (TZ §10 п.3, m5).
    v = norm_vectors(np.column_stack([x, y, M[:, 2]]), np.full(7, 3))["B"]
    s0, s_m1, s_7 = shares(v), shares(-v), shares(7.0 * v)
    mixed = shares(np.array([1.0, -0.5, 2.0]))
    g["O8_share_scale"] = {"ok": bool(np.allclose(s0, s_7, atol=1e-15)
                                      and abs(float(s0.sum()) - 1.0) < 1e-12
                                      and np.all(np.isnan(s_m1)) and np.all(np.isnan(mixed))),
                           "detail": (f"v={np.round(s0, 6).tolist()} Σ={float(s0.sum()):.12f}; "
                                      f"7v совпал; −1·v и смешанные знаки -> NaN "
                                      f"(−1:[{np.all(np.isnan(s_m1))}], mixed:[{np.all(np.isnan(mixed))}])")}
    # O9: транспонирование и тихое усечение обязаны быть перехвачены формой
    npos = np.full(7, 3, dtype=int)
    traps = {}
    for tag, Mx, k in [("transposed", M.T, 7), ("truncated", M[:6], 7), ("ok", M, 7)]:
        try:
            guard_shape(Mx, k, int(npos.sum()), npos)
            traps[tag] = "passed"
        except ShapeError as e:
            traps[tag] = f"raised:{str(e)[:38]}"
    g["O9_shape_guard"] = {"ok": traps["transposed"].startswith("raised")
                           and traps["truncated"].startswith("raised") and traps["ok"] == "passed",
                           "detail": str(traps)}
    # O10: независимые гауссовы векторы (k=35) — |r| в 95%-полосе ±1.96/√34
    k, band, hit, cov, nsim = 35, 1.959964 / math.sqrt(35 - 3), 0, 0, 400
    for _ in range(nsim):
        a1, b1 = rng.normal(size=k), rng.normal(size=k)
        rr = pearson(a1, b1)
        hit += abs(rr) <= band
        lo, hi = fisher_ci(rr, k)
        cov += lo <= 0.0 <= hi
    g["O10_random_null"] = {"ok": hit / nsim >= 0.93 and cov / nsim >= 0.93,
                            "detail": f"полоса |r|<={band:.3f}: {hit}/{nsim}; CI накрывает 0: {cov}/{nsim}"}
    # O11: два seed'а бустрапа ⇒ концы CI расходятся не более чем на T_SEED_DRIFT
    M3 = np.column_stack([rng.normal(size=40), rng.normal(size=40)])
    idx1 = rng.integers(0, 40, size=(4000, 40)); idx2 = rng.integers(0, 40, size=(4000, 40))
    c1 = np.nanpercentile(r_stack(M3[idx1]), [2.5, 97.5], axis=0)[:, 0, 1]
    c2 = np.nanpercentile(r_stack(M3[idx2]), [2.5, 97.5], axis=0)[:, 0, 1]
    drift = float(np.max(np.abs(c1 - c2)))
    g["O11_seed_stability"] = {"ok": drift <= T_SEED_DRIFT,
                               "detail": f"seed1={np.round(c1, 4).tolist()} seed2={np.round(c2, 4).tolist()} drift={drift:.4f}"}
    # O12: круговая проверка частной корреляции — x = proj + resid, потери нет
    cc = rng.normal(size=40)
    Xc = rng.normal(size=(40, 2))
    Zd = cc - cc.mean()
    beta = (Zd @ Xc) / float(Zd @ Zd)
    proj = np.outer(Zd, beta)
    rec = proj + resid_on(Xc, cc)
    err = float(np.max(np.abs(rec - Xc)))
    g["O12_roundtrip"] = {"ok": err <= T_ROUNDTRIP, "detail": f"max|Δ|={err:.2e} (порог {T_ROUNDTRIP})"}
    return g


# ───────────────────────── перестановочный null долей ─────────────────────────
_PERMS3 = np.array(list(itertools.permutations(range(3))))      # 6 перестановок меток срезов


def perm_share_p(P_pos, n_perm, rng):
    """H0: метки срезов exchangeable внутри документа. Статистика — доля лидера (нормировка B).

    Каждая документа получает одну из 6 перестановок равномерно; перестановки собираются целиком
    векторно (B × k × C), без python-цикла по документам.
    При одинаковых каналах статистика вырождена (1/3 всегда) — это помечается degenerate,
    а не публикуется как p=0.000/1.000 (O7).
    """
    P = np.asarray(P_pos, float)
    k, C = P.shape
    if C != 3:
        raise ShapeError(f"perm_share_p написана под 3 среза, пришло C={C}")
    def leader_share(M):
        v = np.abs(np.mean(M, axis=0))
        t = float(v.sum())
        return float(v.max() / t) if t > 0 else float("nan")
    # ВНИМАНИЕ (MA-2): статистика — доля самого крупного по модулю среза, т.е. про ШКАЛУ,
    # а не про атрибуцию (attributed share — это shares(), со своим знаком и доменом).
    obs = leader_share(P)
    pi = _PERMS3[rng.integers(0, 6, size=(n_perm, k))]                     # (B,k,3)
    Q = np.take_along_axis(P[None, :, :], pi, axis=2)                      # (B,k,3)
    v = np.abs(Q.mean(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(v.sum(1) > 0, v.max(1) / v.sum(1), np.nan)
    ge = int(np.count_nonzero(t >= obs - 1e-15))
    degen = bool(float(t.std()) < 1e-15)
    p = None if degen else float((1 + ge) / (1 + t.size))
    return {"p": p, "degenerate": degen, "n_used": int(t.size), "obs": obs,
            "null_max": float(t.max()), "null_mean": float(t.mean())}


# ───────────────────────── симуляционные контроли ─────────────────────────
def perm_scale_free_p(P_pos, n_perm, rng):
    """Перестановочный тест ПОСЛЕ снятия шкалы среза (MA-2 (ii)), статистика — доля лидера
    по СРЕДНИМ, нормированным на нецентрованный масштаб (RMS) своего же среза.

    Две неудачные попытки зафиксированы замером, чтобы они не вернулись:
      (1) та же share-статистика на z-каналах: obs = NaN (средние знаковых каналов ±, net ≤ 0);
      (2) z-канализация (P − mean)/std и статистика max_ℓ mean z_ℓ: после центрирования среднее
          каждого канала ровно 0 ⇒ obs = 0.000 и p = 1.000 на ВСЕХ плечах (замер 08.12), т.е.
          тест становится тавтологией — ровно тот класс дефекта, от которого он защищает.
    RMS (нецентрованный) сохраняет отношение среднего к шкале, поэтому доля лидера остаётся
    осмысленным межсрезным сравнением, а разницы шкал ℓ (из-за которых тест значим и на null_rand)
    сокращаются.
    """
    P = np.asarray(P_pos, float)
    k, C = P.shape
    if C != 3:
        raise ShapeError(f"perm_scale_free_p написана под 3 среза, пришло C={C}")
    rms = np.sqrt((P ** 2).mean(0))
    if np.any(rms <= 0) or not np.isfinite(rms).all():
        return {"p": None, "degenerate": True, "n_used": 0, "obs": None, "null_mean": None,
                "why": f"вырожденный масштаб канала: {np.round(rms, 6).tolist()}"}
    Z = P / rms
    mu = Z.mean(0)

    def share_of(m):
        v = np.abs(m)
        tot = float(v.sum())
        return float(v.max() / tot) if tot > 0 else float("nan")

    obs = share_of(mu)
    pi = _PERMS3[rng.integers(0, 6, size=(n_perm, k))]
    Q = np.take_along_axis(Z[None, :, :], pi, axis=2)
    M = np.abs(Q.mean(1))                                   # (B,C) — |средние| в единицах шкалы
    tot = M.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(tot > 0, M.max(1, keepdims=True) / tot, np.nan).ravel()
    ge = int(np.count_nonzero(t >= obs - 1e-15))
    degen = bool(float(np.nanstd(t)) < 1e-15)
    return {"p": None if degen else float((1 + ge) / (1 + t.size)), "degenerate": degen,
            "n_used": int(t.size), "obs": obs, "null_mean": float(np.nanmean(t)),
            "mu_scaled": [None if not np.isfinite(x) else round(float(x), 6) for x in mu]}


def sim_gates(k, rng):
    """K2 (ловится ли r=0.9 и R²=0.9) и K3 (ортогональная синтетика не врёт)."""
    out = {}
    # K2: канал с r≈0.9 и канал, на 90% состоящий из сложности
    x = rng.normal(size=k); noise = rng.normal(size=k)
    r_t, r2_t = 0.9, 0.9
    y = r_t * x + math.sqrt(1 - r_t ** 2) * noise
    r_obs = pearson(x, y)
    c = rng.normal(size=k)
    d = math.sqrt(r2_t) * c + math.sqrt(1 - r2_t) * rng.normal(size=k)
    r2_obs = pearson(d, c) ** 2
    out["K2_positive"] = {"r": r_obs, "r2": r2_obs,
                          "ok": bool(abs(r_obs) > T_GEOM and r2_obs >= 0.85),
                          "detail": f"r={r_obs:.3f} (цель {r_t}), R²={r2_obs:.3f} (цель {r2_t})"}
    # K3: ортогональные каналы ⇒ GEOM_OK, частная CI накрывает 0, перестановочное p равномерен,
    # и СРЕДНЕЕ по симуляциям равно 1/3 (не «каждая доля близка к 1/3»: разброс одной реализации
    # ≠ семплируемое распределение статистики — тот самый подменённый объект, TZ §10 п.4)
    nsim, ok_geom, ok_cov, ps = 200, 0, 0, []
    share_rows = []
    for _ in range(nsim):
        Q = rng.normal(size=(k, 3))
        rs = [pearson(Q[:, a], Q[:, b]) for a, b in PAIRS]
        ok_geom += all(abs(rr) <= T_GEOM for rr in rs)
        for rr in rs:
            lo, hi = fisher_ci(rr, k)
            ok_cov += lo <= 0.0 <= hi
        # доля определена только при однородных неотрицательных каналах (r2, m5), поэтому
        # калибровка «доли ≈ 1/3» идёт на том же ортогональном генераторе, взятом по модулю + сдвиг
        share_rows.append(shares(np.abs(Q.mean(0)) + 0.5))
        ps.append(perm_share_p(Q, n_perm=40, rng=rng)["p"])
    SH = np.asarray(share_rows, float)
    m, sd = SH.mean(0), SH.std(0, ddof=1)
    mc = 3.0 * sd / math.sqrt(nsim)
    on_third = bool(np.all(np.abs(m - 1 / 3) <= mc + 1e-12))
    ps = np.asarray([p for p in ps if p is not None], float)
    ks_p = None
    if ps.size >= 20:
        try:
            from scipy.stats import kstest
            ks_p = float(kstest(ps, "uniform").pvalue)
        except Exception:      # scipy обязана быть, но падать из-за неё нечем
            ks_p = None
    ok_ks = (ks_p is None) or (ks_p >= KS_P_MIN)
    out["K3_null"] = {"ok": bool(ok_geom >= nsim * 0.93 and ok_cov >= 3 * nsim * 0.93
                                 and on_third and ok_ks),
                      "share_mean": [round(float(z), 4) for z in m],
                      "share_mc_band": [round(float(z), 4) for z in mc],
                      "detail": (f"geom_ok {ok_geom}/{nsim}; CI∋0 {ok_cov}/{3*nsim}; share_mean="
                                 f"{np.round(m, 4).tolist()} ±MC {np.round(mc, 4).tolist()} "
                                 f"(цель 1/3) on_third={on_third}; KS p={None if ks_p is None else round(ks_p, 4)}")}
    return out


# ───────────────────────── основной анализ ─────────────────────────
def geom_verdict(r, worst_abs_ci):
    """Три значения, порог один (TZ §10 rev2 — имена уточнены, числовой порог не менялся).

    NOT_ESTABLISHED — это НЕ «коллинеарно»: при k=35 even r=0 даёт CI до ±0.33, поэтому «не
    доказано, что ортогональны» обязано называться своим именем, а не молча считаться коллинеарностью.
    """
    if worst_abs_ci <= T_GEOM and np.isfinite(r) and abs(r) <= T_POINT:
        return "GEOM_OK"          # (i) CI влез в порог И (ii) точка не ближе к 0.5, чем к 0
    return "COLLINEAR" if abs(r) > T_GEOM else "NOT_ESTABLISHED"


def analyse_arm(arm, S, P, cvec, npos, nboot, seed):
    """r-матрица (4 нормировки × 2 пути), R²(Δ~c), доли (3 нормировки), перестановочный p."""
    k = int(S[arm].shape[0])
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 101)
    idx1 = rng.integers(0, k, size=(nboot, k))
    idx2 = rng2.integers(0, k, size=(nboot, k))
    Ss, Pp = S[arm], P[arm]
    covs = {"c": cvec, "logn": np.log(npos.astype(float))}
    rmat = {}
    for tag, M in [("sum", Ss), ("pp", Pp)]:
        full = np.corrcoef(M.T)
        # стеки считаются ОДИН раз на (tag, seed, ковариата) и только потом индексируются пары
        st = {"raw": (r_stack(M[idx1]), r_stack(M[idx2])), "fisher": {}}
        for cname, cov in covs.items():
            st["p_" + cname] = (r_stack(resid_stack(M[idx1], cov[idx1][:, :, None])),
                                r_stack(resid_stack(M[idx2], cov[idx2][:, :, None])))
        for (a, b) in PAIRS:
            r_raw = float(full[a, b])
            q1 = np.nanpercentile(st["raw"][0][:, a, b], [2.5, 97.5])
            q2 = np.nanpercentile(st["raw"][1][:, a, b], [2.5, 97.5])
            pr = {}
            for cname in covs:
                R1, R2 = st["p_" + cname]
                rpar = pearson(resid_on(M[:, a], covs[cname]), resid_on(M[:, b], covs[cname]))
                lo_f, hi_f = fisher_ci(rpar, k, n_cov=1)
                bq = [float(np.nanpercentile(R1[:, a, b], 2.5)), float(np.nanpercentile(R1[:, a, b], 97.5))]
                pr[cname] = {"r": rpar, "boot": bq,
                             "boot2": [float(np.nanpercentile(R2[:, a, b], 2.5)),
                                       float(np.nanpercentile(R2[:, a, b], 97.5))],
                             "fisher": [lo_f, hi_f],
                             "worst_abs_ci": float(max(abs(bq[0]), abs(bq[1]),
                                                       abs(np.nanpercentile(R2[:, a, b], 2.5)),
                                                       abs(np.nanpercentile(R2[:, a, b], 97.5)),
                                                       abs(lo_f), abs(hi_f)))}
            f_lo, f_hi = fisher_ci(r_raw, k)
            worst = float(max(abs(q1[0]), abs(q1[1]), abs(q2[0]), abs(q2[1]), abs(f_lo), abs(f_hi)))
            seed_drift = float(max(abs(q1[0] - q2[0]), abs(q1[1] - q2[1])))
            rec = rmat.setdefault(f"{LS[a]}_{LS[b]}", {"paths_by_norming": {}, "r_by_norming": {}})
            rec["paths_by_norming"][f"{tag}"] = {"boot": [q1[0], q1[1]], "boot2": [q2[0], q2[1]],
                                                 "fisher": [f_lo, f_hi], "worst_abs_ci": worst}
            rec["r_by_norming"][f"{tag}"] = r_raw
            for cname, d in pr.items():
                rec["paths_by_norming"][f"{tag}|{cname}"] = {"boot": d["boot"], "boot2": d["boot2"],
                                                             "fisher": d["fisher"],
                                                             "worst_abs_ci": d["worst_abs_ci"]}
                rec["r_by_norming"][f"{tag}|{cname}"] = d["r"]
            rec["partial"] = pr
            rec["seed_drift"] = max(float(rec.get("seed_drift", 0.0)), seed_drift)
    # MA-1 (ревью R6GEO): вердикт — по ХУДШЕЙ из четырёх нормировок, а не по сырым. GEOM_OK
    # требует (i) worst |граница| CI ≤ T_GEOM во всех четырёх и (ii) точечную |r| ≤ T_POINT во всех
    # четырёх; иначе два имени при одном пороге. Публикуется и нижняя |граница| — без неё «OK»
    # необъясним (M7.1).
    for rec in rmat.values():
        pn, rn = rec["paths_by_norming"], rec["r_by_norming"]        # сырые значения, до округления
        rec["verdict_by_norming"] = {nm: geom_verdict(rn[nm], d["worst_abs_ci"])
                                     for nm, d in pn.items()}
        pts = [abs(v) for v in rn.values() if np.isfinite(v)]
        rec["verdict"] = geom_verdict(max(pts) if pts else float("nan"),
                                      max(d["worst_abs_ci"] for d in pn.values()))
        rec["worst_abs_ci"] = float(max(d["worst_abs_ci"] for d in pn.values()))
        rec["min_abs_ci"] = float(min(min(abs(d["boot"][0]), abs(d["boot2"][0]), abs(d["fisher"][0]))
                                      for d in pn.values()))
        rec["normings"] = sorted(pn)
        rec["r_by_norming"] = {kk: (None if not np.isfinite(vv) else round(float(vv), 6))
                               for kk, vv in rn.items()}
        for d in pn.values():
            for key2 in ("boot", "boot2", "fisher"):
                d[key2] = [None if not np.isfinite(z) else round(float(z), 6) for z in d[key2]]
        rec["partial"] = {cn: {k3: (None if not np.isfinite(cv) else round(float(cv), 6))
                               for k3, cv in cd.items() if k3 == "r"}
                          for cn, cd in rec["partial"].items()}

    # R² сложности по срезам
    r2 = {}
    for j, l in enumerate(LS):
        r_obs = pearson(Pp[:, j], cvec)
        R1 = r_vs_z(Pp[idx1], cvec[idx1][:, :, None])[:, j]
        R2 = r_vs_z(Pp[idx2], cvec[idx2][:, :, None])[:, j]
        q1 = np.nanpercentile(R1 ** 2, [2.5, 97.5]); q2 = np.nanpercentile(R2 ** 2, [2.5, 97.5])
        lo, hi = float(min(q1[0], q2[0])), float(max(q1[1], q2[1]))
        r2[l] = {"r_to_difficulty": r_obs, "r2": r_obs ** 2, "boot": [float(q1[0]), float(q1[1])],
                 "boot2": [float(q2[0]), float(q2[1])],
                 "ci_low": lo, "ci_high": hi,
                 "verdict": "PROXY" if lo >= T_PROXY_R2 else "not_proxy"}
    # доли в трёх нормировках + CI на долю лидера (нормировка A, как в TB5)
    nv = norm_vectors(Ss, npos)
    sh = {t: shares(nv[t]) for t in ("A", "B", "C")}
    Sb = Ss[idx1]; nb = npos[idx1]
    VB = Sb.sum(1) / nb.sum(1)[:, None]          # net, со знаком (m5);rep-доля NaN там,
    tot = VB.sum(1, keepdims=True)              # где каналы не однородны по знаку
    with np.errstate(invalid="ignore", divide="ignore"):
        SB = np.where((tot > 0) & (VB >= 0).all(1, keepdims=True), VB / tot, np.nan)
    with warnings.catch_warnings():
        # доля реплики может быть не определена целиком (смешанные знаки) — nanpercentile
        # штатно даёт All-NaN slice; это ожидаемый домен, а не дефект (r2, m5)
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanpercentile(SB, [2.5, 97.5], axis=0)
    # доля может быть не определена (смешанные знаки / net ≤ 0) — тогда argmax не «0-й канал»,
    # а None, и norm_stable обязан быть False (молча брать argmax по NaN = выдуманный лидер)
    argmax = {t: (None if np.all(np.isnan(sh[t])) else LS[int(np.nanargmax(sh[t]))])
              for t in ("A", "B", "C")}
    dif = [abs(sh["A"][j] - sh["C"][j]) for j in range(len(LS))]
    spread = float(max(dif)) if all(np.isfinite(d) for d in dif) else float("nan")
    perm = perm_share_p(Pp, n_perm=20000, rng=np.random.default_rng(seed + 7))
    # MA-2 (исправлено после smoke): «та же доля на z-каналах» не определена (средние = 0),
    # поэтому вторая статистика — величина лидера в единицах своей шкалы (perm_zscore_p).
    perm_z = perm_scale_free_p(Pp, n_perm=20000, rng=np.random.default_rng(seed + 13))
    return {"r_matrix": rmat, "difficulty": r2,
            "shares": {t: [None if not np.isfinite(z) else round(float(z), 6) for z in sh[t]]
                       for t in ("A", "B", "C")},
            "share_ci_A": {"lo": [None if not np.isfinite(z) else round(float(z), 6) for z in q[0]],
                           "hi": [None if not np.isfinite(z) else round(float(z), 6) for z in q[1]]},
            "argmax": argmax, "norm_spread_pp": spread,
            "norm_stable": bool(len(set(argmax.values())) == 1 and spread <= T_NORM_PP),
            # MA-2: вердикт переименован — он про ШКАЛУ срезов, а не про атрибуцию
            "leader_perm": {"p": perm["p"], "degenerate": perm["degenerate"],
                            "obs_share_max": perm["obs"], "n_used": perm["n_used"],
                            "null_mean": perm["null_mean"], "verdict": perm_verdict(perm["p"], perm["degenerate"])},
            "leader_perm_zstd": {"p": perm_z["p"], "degenerate": perm_z["degenerate"],
                                 "obs_leader_share": perm_z["obs"], "null_mean": perm_z["null_mean"],
                                 "mu_scaled": perm_z["mu_scaled"],
                                 "statistic": "share of leader by mean/RMS-normalised slices",
                                 "verdict": perm_verdict(perm_z["p"], perm_z["degenerate"])}}


def perm_verdict(p, degen):
    """SLICE_SCALE_* — отвержение «срезам всё равно, кто». НЕ атрибуция (MA-2): H0 слабее
    публикуемого раньше утверждения, и на null-плечах она тоже отвергается."""
    if degen or p is None:
        return "degenerate"
    return "SLICE_SCALE_SIGNIF" if p < T_PERM_P else "SLICE_SCALE_NS"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nboot", type=int, default=20000)
    ap.add_argument("--nsim", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--gates-only", action="store_true", help="только O/K-гейты (само-аудит кода)")
    a = ap.parse_args()
    t0 = time.time()
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN_NAME, {"device": "cpu", "model": "disk-only", "revision": REV,
                            "artefact": ARTEFACT, "nboot": a.nboot, "nsim": a.nsim,
                            "script_sha": prov["script_sha"], "seed": a.seed,
                            "git_commit": prov["git_commit"]})
    status = "crash"
    try:
        tk.stage("op_gates")
        rng = np.random.default_rng(a.seed)
        gates = op_gates(rng)
        for k_, v in gates.items():
            print(f"[{k_}] ok={v['ok']} {v['detail']}", flush=True)
        # MA-3 (ревью R6GEO): жёсткий гейт — только строки с аналитически известным ответом.
        # O10/O11 (и K2/K3 ниже) — статистические: они публикуются числом и НЕ валят прогон
        # (замер ревьюера: 20.0% ложных gate_fail на 300 сидах корректного кода).
        o_fail = [k_ for k_, v in gates.items() if not v["ok"] and not k_.startswith(CALIBRATION)]
        o_cal = {k_: v for k_, v in gates.items() if k_.startswith(CALIBRATION)}
        for k_, v in o_cal.items():
            print(f"[calibration {k_}] ok={v['ok']} {v['detail']} (не блокирует)", flush=True)

        tk.stage("sim_controls")
        ck_paths = sorted(glob.glob(os.path.join(REPO, "results/E16s", "sb5_ckpt_r6_1c90466e6b821aab.json")))
        assert ck_paths, "чекпойнт r6 не найден"
        ck_meta = json.loads(open(ck_paths[0]).read())
        k_docs = len(ck_meta["acc"]["base"]["3"]["doc_pos"])
        sim = sim_gates(k_docs, np.random.default_rng(a.seed + 1))
        for k_, v in sim.items():
            print(f"[{k_}] ok={v['ok']} {v['detail']}", flush=True)
        k_fail = [k_ for k_, v in sim.items() if not v["ok"] and k_ not in CALIBRATION]
        k_cal = {k_: v for k_, v in sim.items() if k_ in CALIBRATION}
        if a.gates_only:
            print(f"[gates-only] hard_fail={o_fail + k_fail} calibrations="
                  f"{ {k_: bool(v['ok']) for k_, v in list(o_cal.items()) + list(k_cal.items())} }",
                  flush=True)
            tk.finish({"o_fail": len(o_fail), "k_fail": len(k_fail)},
                      status="ok" if not (o_fail or k_fail) else "gate_fail")
            return 0 if not (o_fail or k_fail) else 2

        tk.stage("load")
        tb5 = json.load(open(os.path.join(REPO, TB5_ARTEFACT)))["result"]["inputs"]
        S, P, cvec, npos, meta = load_aligned(ck_paths[0], ARMS, LS)
        assert meta["scope_hash"] == tb5["scope_hash"], "чекпойнт не тот, что у TB5"
        assert meta["k"] == tb5["n_docs"] and meta["n_pos"] == tb5["n_pos"], "k/позиции не совпадают с TB5"
        print(f"[ck] sha={meta['ckpt_sha']} k={meta['k']} pos={meta['n_pos']} "
              f"длины {meta['lens_min']}/{meta['lens_med']}/{meta['lens_max']}", flush=True)

        # K0 санитария: нули, вырожденные плечи, диапазоны
        tk.stage("K0")
        acc = ck_meta["acc"]
        kl = {f"{a_}/{l}": np.asarray(acc[a_][l]["kl_pos"], float)
              for a_ in ["base"] + ARMS for l in LS}
        k0 = {"n_cells": int(sum(v.size for v in kl.values())),
              "min_kl": float(min(float(v.min()) for v in kl.values())),
              "max_kl": float(max(float(v.max()) for v in kl.values())),
              "frac_zero": float(sum(float((v == 0).sum()) for v in kl.values()) / sum(v.size for v in kl.values())),
              "n_degenerate_arms": int(sum(1 for v in kl.values() if float(v.max()) <= 1e-12))}
        k0["ok"] = bool(k0["min_kl"] > 0 and k0["frac_zero"] == 0.0 and k0["n_degenerate_arms"] == 0)
        print(f"[K0] ok={k0['ok']} min={k0['min_kl']:.3e} frac0={k0['frac_zero']} "
              f"degenerate={k0['n_degenerate_arms']}", flush=True)
        # K1 zero: base против base. m2: Δ строится ИЗ ДАННЫХ (dsum(base_ℓ) − dsum(base_0)),
        # а не берётся как np.zeros — иначе контроль тестирует примитив pearson, а не машину.
        b0sum = dsum_of(acc["base"][LS[0]]["kl_pos"], npos)
        base_delta = np.column_stack([dsum_of(acc["base"][l]["kl_pos"], npos) - b0sum for l in LS])
        r_zero = pearson(base_delta[:, 0], base_delta[:, 1])
        k1 = {"r_zero": None if np.isnan(r_zero) else r_zero,
              "share_zero": None if np.all(np.isnan(shares(base_delta.mean(0)))) else shares(base_delta.mean(0)).tolist(),
              "ok": bool(np.isnan(r_zero) and np.all(np.isnan(shares(base_delta.mean(0))))),
              "detail": (f"base-vs-base из данных (k={base_delta.shape[0]}, "
                         f"max|Δ|={float(np.max(np.abs(base_delta))):.1e}): r и share обязаны NaN")}
        print(f"[K1 zero] ok={k1['ok']} {k1['detail']}", flush=True)
        k0_fail = [] if (k0["ok"] and k1["ok"]) else ["K0" if not k0["ok"] else "K1"]

        # диапазоны: видимое против полосы
        tk.stage("ranges")
        tb4 = json.load(open(os.path.join(REPO, TB4_ARTEFACT)))["result"]
        mde = {}
        for key, val in tb4["curves"].items():
            l = key.split("|")[0]
            last = [p for p in val if p.get("k") == max(q["k"] for q in val)]
            if last and last[0].get("mde80") is not None:
                mde[l] = float(last[0]["mde80"])
        ranges = {kk: {"min": float(v.min()), "p50": float(np.median(v)),
                       "p95": float(np.percentile(v, 95)), "max": float(v.max()),
                       "mean": float(v.mean())} for kk, v in sorted(kl.items())}
        print(f"[MDE80] {mde}", flush=True)

        tk.stage("geometry")
        res = {"arms": {}}
        for arm in ARMS:
            r_ = analyse_arm(arm, S, P, cvec, npos, a.nboot, a.seed)
            res["arms"][arm] = r_
            col = [k2 for k2, v in r_["r_matrix"].items() if v["verdict"] != "GEOM_OK"]
            proxy = [l for l, v in r_["difficulty"].items() if v["verdict"] == "PROXY"]
            print(f"[{arm}] COLLINEAR={col or 'нет'} PROXY={proxy or 'нет'} "
                  f"argmax={r_['argmax']} norm_stable={r_['norm_stable']} "
                  f"share_ℓ23(A)={fmt(r_['shares']['A'][2])} "
                  f"p={fmt(r_['leader_perm']['p'])} p_z={fmt(r_['leader_perm_zstd']['p'])}", flush=True)
            tk.point({"arm_proxy_n": len(proxy), "arm_collinear_n": len(col)})

        gate_fail = o_fail + k_fail + k0_fail
        bad = lambda v: (any(q["verdict"] != "GEOM_OK" for q in v["r_matrix"].values())
                         or any(q["verdict"] == "PROXY" for q in v["difficulty"].values()))
        verdict = ("GATE_FAIL" if gate_fail else
                   ("GEOMETRY_DIRTY" if any(bad(v) for v in res["arms"].values()) else "GEOMETRY_CLEAN"))
        out = {"result": {
            "inputs": {"ckpt": os.path.basename(ck_paths[0]), "ckpt_sha16": meta["ckpt_sha"],
                       "scope_hash": meta["scope_hash"], "k": meta["k"], "n_pos": meta["n_pos"],
                       "lens": [meta["lens_min"], meta["lens_med"], meta["lens_max"]],
                       "arms": ARMS, "layers": LS, "nboot": a.nboot, "nsim": a.nsim, "seed": a.seed,
                       "tb5": TB5_ARTEFACT, "tb4": TB4_ARTEFACT},
            "thresholds": {"T_GEOM": T_GEOM, "T_PROXY_R2": T_PROXY_R2, "T_NORM_PP": T_NORM_PP,
                           "T_PERM_P": T_PERM_P, "T_SEED_DRIFT": T_SEED_DRIFT,
                           "set_before_publication": True,
                           "exploration_note": (" exploratory-взгляд по этому чекпойнту до фиксации "
                                                "порогов был (TZ §10); пороги ставились до публикации")},
            "op_gates": gates, "sim_controls": sim, "K0": k0, "K1_zero_control": k1,
            "gate_classes": {"hard": sorted(k_ for k_ in list(gates) + list(sim)
                                            if not k_.startswith(CALIBRATION)),
                             "calibration_not_blocking": sorted(k_ for k_ in list(gates) + list(sim)
                                                                if k_.startswith(CALIBRATION)),
                             "why": ("O10/O11/K2/K3 — статистические пороги: при жёстком правиле "
                                     "20.0% ложных gate_fail на 300 сидах (ревью R6GEO MA-3)")},
            "slice_scale_table": {ar: {"p": (None if r["leader_perm"]["p"] is None else r["leader_perm"]["p"]),
                                       "p_z": (None if r["leader_perm_zstd"]["p"] is None
                                               else r["leader_perm_zstd"]["p"]),
                                       "verdict": r["leader_perm"]["verdict"]}
                                  for ar, r in res["arms"].items()},
            "ranges_visible": ranges, "mde80_from_tb4": mde,
            "arms": res["arms"],
            "verdict": verdict, "gate_fail": gate_fail,
            "implications_for_r7": {
                "collinear_pairs": {ar: sorted(k2 for k2, v in r["r_matrix"].items() if v["verdict"] != "GEOM_OK")
                                    for ar, r in res["arms"].items()},
                "proxy_slices": {ar: [l for l, v in r["difficulty"].items() if v["verdict"] == "PROXY"]
                                 for ar, r in res["arms"].items()},
                "norm_stable": {ar: r["norm_stable"] for ar, r in res["arms"].items()},
                "rule": ("joint cluster-bootstrap для Shapley-контрастов; доли в двух вариантах "
                         "(raw / partial-by-c); плечо-PROXY не участвует в аргументе "
                         "«независимые подтверждения»")},
            "duration_s": round(time.time() - t0, 2)}}
        tk.stage("artifact")
        write_artifact(json_safe(out), ARTEFACT, meta=prov)
        status = "ok" if not gate_fail else "gate_fail"
        print(f"[verdict] {verdict} gate_fail={gate_fail or 'нет'} ({out['result']['duration_s']}с)", flush=True)
        tk.finish({"verdict_GATE_FAIL": int(bool(gate_fail))}, status=status)
        return 0 if not gate_fail else 2
    except BaseException as e:
        import traceback
        traceback.print_exc()
        tk.finish({"err": str(e)[:200]}, status="crash")
        raise
    finally:
        if status == "crash":
            try:
                tk.finish(status="crash")
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
