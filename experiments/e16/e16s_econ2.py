#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ECON-2 (SB8): СЛАБЫЕ КАНАЛЫ × ТИПЫ СЛОЁВ — что сколько стоит и что складывается.

Модель Qwen3.5-0.8B гибридная: 18 слоёв linear_attention (GDN, рекуррентная дельта-правило)
и 6 слоёв full_attention (каждый 4-й: 3,7,11,15,19,23). Поэтому поправка имеет РАЗНЫЙ
СМЫСЛ по слоям, и разные механизмы по разным слоям — норма, а не дефект.

Механизмы (все линейные, все фитятся на fit-документах, отбираются по val, публикуются
по holdout; отбор по holdout запрещён и отделён явной меткой oracle_*):
  bias      e ~= b                       D          бесплатно, сворачивается в веса
  diag      e ~= d*x + c                 2D         бесплатно, сворачивается
  dense     e ~= W x + c                 D^2+D      5.7% слоя по параметрам (замер), не сворачивается
  rankK     e ~= P A P^T x + c           подпространство энергии состояния
  s+time    e_t ~= W x_t + V x_{t-1} + c история СОСТОЯНИЯ (своей ошибки рантайм не знает)
  tied_type один (W,c) на все слои ТИПА  — «механизм на тип»
  tied_all  одна (W,c) на все 25 слоёв   — «один закон на траекторию»
  prev_type (W,c) с предыдущего слоя того же типа — «не хранить свою матрицу»

Замеры: capture = 1 - SSE_hold/SSE0_hold (SSE урона; НЕ KL), маргинал времени,
цена ограничения (dense минус tied), косинусы направления урона между слоями с
раскраской по типу ПАРЫ (линейка «общ ли урон внутри GDN-пробега и рвётся ли на
границе типа»), а так же оракульный верх «выбор механизма по holdout» — чтобы видеть,
сколько стоит честный отбор.

Дисциплина: срез только по физическому слою + гейт оси (правило 16); 0/0 -> null (17);
один и тот же набор строк у всех механизмов, первый токен документа выброшен, чтобы
у каждой строки был предыдущий в том же документе, n сверяется assert'ом (18);
батарея краёв с выведенными ответами (20); отпечатки оси в артефакт (16).
Маркер: ECON2_DONE.
"""
import argparse
import hashlib
import json
import ast
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

CFG = "/data/Qwen/Qwen3.5-0.8B/config.json"
STORE = "/data/e16s_sb3a/sb3a_layers.pt"
LAYER_PARAMS_MEASURED = 18_350_000     # GEMM-параметры одного слоя, замер см. лог сессии

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--docs", type=int, default=512)
ap.add_argument("--layers", default="", help="пусто = все слои стора")
ap.add_argument("--kmax", type=int, default=256)
ap.add_argument("--out", default="")
A = ap.parse_args()
LAMS_DENSE = [1e-3, 1e-1, 1.0, 10.0, 100.0]
LAMS_TIME = [1e-1, 1.0, 10.0, 100.0]
OUT = Path(A.out or ("/tmp/econ2_r1_SMOKE.json" if A.smoke else "/tmp/econ2_r1.json"))
t0 = time.time()


def _log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def peak_rss_gb():
    try:
        return round(int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1048576.0, 2)
    except Exception:
        return -1.0


def solve_spd(G, rhs):
    """Быстрое решение симметричной положительно определённой системы (Cholesky).
    На 2049x2049 это ~1 с против ~10 с у eigh-обращения."""
    L = torch.linalg.cholesky(G)
    return torch.cholesky_solve(rhs, L)


def inv_psd(M, eps=1e-10):
    """Симметричное ОБРАЩЕНИЕ (псевдо по порогу eps): M^-1 = U diag(1/w) U^T."""
    M = 0.5 * (M + M.T)
    w, U = torch.linalg.eigh(M)
    return (U * w.clamp_min(eps).reciprocal()) @ U.T


class Affine:
    """e ~= x @ B + c, фит по суммарным граммам; lam — относительный ridge."""

    def __init__(self, lam=0.0):
        self.lam, self.B, self.c = lam, None, None

    def fit(self, x, u):
        n, d = x.shape
        G = torch.empty(d + 1, d + 1, dtype=torch.float64)
        G[0, 0] = float(n)
        G[0, 1:] = x.sum(0)
        G[1:, 0] = x.sum(0)
        G[1:, 1:] = x.T @ x
        rhs = torch.cat([u.sum(0).unsqueeze(0), x.T @ u], 0)
        if self.lam > 0:
            G[1:, 1:] += (self.lam * float(G.diagonal()[1:].mean())) * torch.eye(d, dtype=torch.float64)
        G[0, 0] += 1e-12 * float(n)
        # дизайн [1, x] => u ~= x @ w[1:] + w[0]: транспонировать НЕЛЬЗЯ
        w = solve_spd(G, rhs)
        self.B, self.c = w[1:].contiguous(), w[0]
        return self

    def __call__(self, x):
        return x @ self.B + self.c


class Diag:
    def fit(self, x, u):
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.d = (xc * (u - mu)).sum(0) / (xc * xc).sum(0).clamp_min(1e-30)
        self.c = mu - self.d * mx
        return self

    def __call__(self, x):
        return x * self.d + self.c


class Bias:
    def fit(self, x, u):
        self.c = u.mean(0)
        return self

    def __call__(self, x):
        return self.c.expand_as(x)


class RankK:
    """Поправка, ограниченная top-K собственными направлениями состояния."""

    def __init__(self, kmax=256, ridge=1e-6):
        self.kmax, self.ridge = kmax, ridge

    def fit(self, x, u):
        n = x.shape[0]
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.mx = mx
        Cxx = xc.T @ xc / n
        _, V = torch.linalg.eigh(Cxx)
        K = max(16, min(self.kmax, x.shape[1], n // 8))
        P = V[:, -K:]
        Cpp = P.T @ Cxx @ P
        self.P = P
        self.A = torch.linalg.solve(Cpp + self.ridge * torch.eye(K, dtype=torch.float64), P.T @ (xc.T @ (u - mu) / n))
        self.c = mu
        self.K = K
        return self

    def __call__(self, x):
        return ((x - self.mx) @ self.P) @ self.A + self.c


def capture(u_true, pred):
    sse0 = float((u_true * u_true).sum())
    if not sse0 > 0:
        return None
    return round(1.0 - float(((u_true - pred) ** 2).sum()) / sse0, 4)


# ------------------------------------------------------------------------------
def edge():
    """Известные ответы ДО данных."""
    g = torch.Generator().manual_seed(11)
    bad = []
    D, n = 24, 800
    def rn(*shape, gen=None):
        return torch.randn(*shape, generator=gen).double()
    x = rn(n, D, gen=g)
    # E1 точный линейный закон восстанавливается
    M = rn(D, D, gen=g) / D ** 0.5
    u = x @ M
    m = Affine().fit(x, u)
    rel = float((m.B - M).norm() / M.norm())
    print(f"  E1 точный закон: ||B-M||/||M||={rel:.2e} capture={capture(u, m(x))} (ожид 0 / ~1)")
    if rel > 1e-6 or capture(u, m(x)) < 0.9999:
        bad.append("E1")
    # E2 вложенность: span(bias) ⊂ span(diag) ⊂ span(dense) на in-sample
    uu = (0.4 * x[:, 0] + 0.05 * x[:, 1]).unsqueeze(1) + 0.01 * rn(n, D, gen=g)
    caps = {}
    caps["bias"] = capture(uu, Bias().fit(x, uu)(x))
    caps["diag"] = capture(uu, Diag().fit(x, uu)(x))
    caps["dense"] = capture(uu, Affine().fit(x, uu)(x))
    mono = all(caps[a] <= caps[b] + 1e-9 for a, b in (("bias", "diag"), ("diag", "dense")))
    print(f"  E2 вложенность capture: {caps} (ожид монотонно неубыв.)")
    if not mono:
        bad.append("E2")
    # E3 нулевой урон -> None, не 1.0
    z = torch.zeros(n, D)
    print(f"  E3 нулевой урон: capture={capture(z, Bias().fit(x, z)(x))} (ожид None)")
    if capture(z, Bias().fit(x, z)(x)) is not None:
        bad.append("E3")
    # E4 двухсторонний тест на маргинал времени:
    #    (а) бесполезный признак не должен ничего добавлять (инвариантность);
    #    (б) настоящий лаг обязан добавлять (чувствительность).
    gg = torch.Generator().manual_seed(12)

    def seq(m, dd, gen):
        X = rn(m + 1, dd, gen=gen)
        return X[1:], X[:-1]
    dirv = rn(1, D, gen=g)
    dirv = dirv / dirv.norm()
    xt, xtp = seq(800, D, g)
    ut = (0.3 * xt[:, 0:1] + 0.6 * xtp[:, 1:2] + 0.01 * rn(800, 1, gen=g)) * dirv
    xs, xsp = seq(400, D, gg)
    us = (0.3 * xs[:, 0:1] + 0.6 * xsp[:, 1:2] + 0.01 * rn(400, 1, gen=gg)) * dirv
    xs_noise = rn(400, D, gen=gg)
    cA = capture(us, Affine(1e-4).fit(xt, ut)(xs))
    cB = capture(us, Affine(1e-4).fit(torch.cat([xt, xtp], 1), ut)(torch.cat([xs, xsp], 1)))
    cC = capture(us, Affine(1e-4).fit(torch.cat([xt, rn(800, D, gen=g)], 1), ut)(torch.cat([xs, xs_noise], 1)))
    print(f"  E4 маргинал времени: только x={cA}, x+настоящий_лаг={cB}, x+шум-лаг={cC} "
          f"(ожид cB-cA>0.2, |cC-cA|<0.05)")
    if not (cB - cA > 0.2 and abs(cC - cA) < 0.05):
        bad.append("E4")
    # E5 чистый шум: ни один канал не даёт заметного capture вне выборки
    un = rn(n, D, gen=g)
    xs2, un2 = rn(400, D, gen=gg), rn(400, D, gen=gg)
    out = {"bias": capture(un2, Bias().fit(x, un)(xs2))}
    out["dense"] = capture(un2, Affine(1e-3).fit(x, un)(xs2))
    out["diag"] = capture(un2, Diag().fit(x, un)(xs2))
    print(f"  E5 чистый шум вне выборки: {out} (ожид |c|<0.05)")
    if any(v is None or abs(v) > 0.05 for v in out.values()):
        bad.append("E5")
    # E6 ранг-K на законе внутри top-K снимается, в хвосте — нет
    vals = torch.tensor([float(D - i) for i in range(D)])
    Cx = torch.diag(vals)
    xh = rn(n, D, gen=g) * vals.sqrt()
    V = torch.eye(D, dtype=torch.float64)
    u_in = xh[:, 0:3] @ rn(3, D, gen=g)
    rk = RankK(kmax=6, ridge=1e-10)
    rk.P, rk.K, rk.mx = V[:, :6], 6, xh.mean(0)
    xcm = xh - xh.mean(0)
    rk.A = torch.linalg.solve((rk.P.T @ (xcm.T @ xcm / n) @ rk.P) + 1e-12 * torch.eye(6), rk.P.T @ (xcm.T @ u_in / n))
    rk.c = torch.zeros(D, dtype=torch.float64)
    c_in = capture(u_in, rk(xh))
    u_tail = xh[:, -3:] @ rn(3, D, gen=g)
    c_tail = capture(u_tail, rk(xh))
    print(f"  E6 слепота ранга: внутри top-K capture={c_in}, в хвосте={c_tail} (ожид >0.9 против ~0)")
    if not (c_in > 0.9 and c_tail < 0.5):
        bad.append("E6")
    # E7 два решателя обязаны совпадать (иначе вся машина вранья не заметит)
    Aq = torch.eye(D, dtype=torch.float64) * 2.0 + 0.05
    rhsq = rn(D, 3, gen=g)
    d1 = torch.linalg.solve(Aq, rhsq)
    d2 = solve_spd(Aq, rhsq)
    d3 = inv_psd(Aq) @ rhsq
    d4 = torch.cat([torch.ones(D, 1, dtype=torch.float64), Aq], 1)
    rel = max(float((d1 - d2).norm() / d1.norm()), float((d1 - d3).norm() / d1.norm()))
    print(f"  E7 решатели (solve/cholesky/inv_psd): max rel расхождение={rel:.2e} (ожид <1e-10)")
    if rel > 1e-10:
        bad.append("E7")
    _log(f"EDGE: {'ALL OK' if not bad else 'FAILED ' + ','.join(bad)}")
    return bad


# ------------------------------------------------------------------------------
def dup_defs(path):
    tree = ast.parse(Path(path).read_text())
    seen, dup = set(), []
    for nd in tree.body:
        nm = getattr(nd, "name", None)
        if isinstance(nd, (ast.FunctionDef, ast.ClassDef)):
            if nm in seen:
                dup.append(nm)
            seen.add(nm)
    return dup


def main():
    dups = dup_defs(__file__)
    if dups:
        _log(f"FATAL: дубли определений {dups}")
        raise SystemExit(2)
    if edge():
        raise SystemExit(2)
    types = json.load(open(CFG))["text_config"]["layer_types"]
    types = [t.split("_")[0] for t in types]          # 'linear' | 'full'
    s3 = torch.load(STORE, map_location="cpu", weights_only=False)
    hf, hq = s3["h_F"], s3["h_Q"]
    lay = [int(v) for v in s3["layers"]]
    Td = [int(v) for v in s3["T_d"]]
    assert lay == list(range(len(lay))), "ось слоёв не физическая (правило 16)"
    # СМЫСЛ ОСИ: сторов 25, трансформерных слоёв 24 => индекс 24 = состояние ПОСЛЕ
    # финальной нормы ( feeds lm_head ), а не 25-й слой. Тип ему назначаем явно.
    assert len(types) + 1 >= len(lay), f"ось слоёв длиннее типа+postnorm: {len(lay)} vs {len(types)}"
    while len(types) < len(lay):
        types.append("postnorm")
    D = int(hf.shape[2])
    if A.layers:
        want = [int(z) for z in A.layers.split(",")]
        lay = [L for L in lay if L in want]
        assert len(lay) == len(want), f"запрошенных слоёв нет в сторе: {set(want) - set(lay)}"
    nd = 24 if A.smoke else min(A.docs, len(Td))
    # СТОР ОБРЕЗАН: sum(T_d)=31772 > n_pos=30748, последние документы физически отсутствуют.
    # Смещения обязаны клипаться по фактическому числу позиций, иначе IndexError в случайном месте.
    n_pos = int(hf.shape[1])
    off, o = [], 0
    for t in Td[:nd]:
        if o >= n_pos:
            break
        off.append((o, min(o + t, n_pos)))
        o += t
    nd = len(off)
    assert off[-1][1] <= n_pos, "клип не применён"
    # fit/val/hold по ДОКУМЕНТАМ; первый токен документа выбрасывается (нужен prev)
    split = {i: ("fit" if i % 4 < 2 else "val" if i % 4 == 2 else "hold") for i in range(nd)}

    def rows(which):
        out = []
        for i, (a, b) in enumerate(off):
            if split[i] == which and b - a > 1:
                out.append(torch.arange(a + 1, b))
        return torch.cat(out)

    R = {w: rows(w) for w in ("fit", "val", "hold")}
    PR = {w: R[w] - 1 for w in ("fit", "val", "hold")}      # предыдущий токен того же документа
    for w in R:
        assert len(R[w]) == len(PR[w]) and len(R[w]) > 0, f"пустая выборка {w}"
    res_note = None
    _log(f"support: n_fit={len(R['fit'])} n_val={len(R['val'])} n_hold={len(R['hold'])} D={D} "
         f"docs={ {w: sum(1 for i in range(nd) if split[i] == w) for w in ('fit', 'val', 'hold')} }")
    prev_same = {}
    for L in lay:
        pr = [m for m in lay if m < L and types[m] == types[L]]
        prev_same[L] = pr[-1] if pr else None
    _log(f"prev_same_type: {prev_same}")

    res = {"run": OUT.stem, "revision": "r1", "started_at": datetime.now(timezone.utc).isoformat(),
           "d": D, "layers": lay, "layer_types": {str(L): types[L] for L in lay},
           "prev_same_type": {str(k): v for k, v in prev_same.items()},
           "n": {w: int(len(v)) for w, v in R.items()},
           "axis_fingerprints_mean_hF2": {str(L): round(float((hf[L, R['fit'][:512]] ** 2).mean()), 6) for L in lay},
           "cost": {"params": {"bias": D, "diag": 2 * D, "dense": D * D + D, "dense_time": 2 * D * D + D},
                    "share_of_one_layer": {k: round(v / float(LAYER_PARAMS_MEASURED), 4)
                                           for k, v in {"bias": D, "diag": 2 * D, "dense": D * D + D,
                                                        "dense_time": 2 * D * D + D}.items()},
                    "foldable_into_weights": {"bias": True, "diag": True, "dense": False, "dense_time": False},
                    "layer_params_measured": LAYER_PARAMS_MEASURED,
                    "n_layers_by_type": {t: sum(1 for L in lay if types[L] == t)
                                           for t in sorted(set(types))},
                    "axis_note": "индекс 24 = post-final-norm (layer_types кончается на 23)"},
           "per_layer": {}}

    # --- pass 1: привязанные фиты (по fit-документам), чтобы затем оценить честно
    pooled = {}
    for L in lay:
        x = hq[L, R["fit"]].double()
        u = (hq[L, R["fit"]] - hf[L, R["fit"]]).double()
        t = types[L]
        s = pooled.setdefault(t, [0.0, torch.zeros(D + 1, D + 1, dtype=torch.float64),
                                  torch.zeros(D + 1, D, dtype=torch.float64)])
        n = x.shape[0]
        Fa = torch.cat([x, torch.ones(n, 1, dtype=torch.float64)], 1)
        s[0] += n
        s[1] += Fa.T @ Fa
        s[2] += Fa.T @ u
    tied = {}
    for t, (n, G0, rhs) in pooled.items():
        sc = float((G0 / n).diagonal()[1:].mean())
        for lam in LAMS_DENSE:
            G = G0 / n + lam * sc * torch.eye(D + 1, dtype=torch.float64)
            G[0, 0] += 1e-12
            w = solve_spd(G, rhs / n)
            tied[(t, lam)] = (w[1:].contiguous(), w[0])
    allG = sum(pooled[t][1] for t in pooled)
    allR = sum(pooled[t][2] for t in pooled)
    allN = sum(pooled[t][0] for t in pooled)
    allG = allG / allN
    sc = float(allG.diagonal()[1:].mean())
    tied_all = {}
    for lam in LAMS_DENSE:
        M = allG + lam * sc * torch.eye(D + 1, dtype=torch.float64)
        M[0, 0] += 1e-12
        w = solve_spd(M, allR / allN)
        tied_all[lam] = (w[1:].contiguous(), w[0])
    _log("tied-фиты готовы")

    # --- pass 2: по слоям
    for L in lay:
        rf, rv, rh = R["fit"], R["val"], R["hold"]
        xf, uf = hq[L, rf].double(), (hq[L, rf] - hf[L, rf]).double()
        xv, uv = hq[L, rv].double(), (hq[L, rv] - hf[L, rv]).double()
        xh, uh = hq[L, rh].double(), (hq[L, rh] - hf[L, rh]).double()
        mech = {}
        mech["bias"] = (Bias().fit(xf, uf), "bias", D)
        mech["diag"] = (Diag().fit(xf, uf), "diag", 2 * D)
        # λ — ЧАСТЬ МЕХАНИЗМА: сетка, отбор по val (по holdout отбор запрещён)
        for lam in LAMS_DENSE:
            mech[f"dense@{lam:g}"] = (Affine(lam).fit(xf, uf), "dense", D * D + D)
        rk = RankK(A.kmax).fit(xf, uf)
        mech["rankK"] = (rk, "rankK", D * rk.K + rk.K * rk.K)
        Ffit = torch.cat([xf, hq[L, PR['fit']].double()], 1)
        for lam in LAMS_TIME:
            mech[f"s+time@{lam:g}"] = (Affine(lam).fit(Ffit, uf), "s+time", 2 * D * D + D)
        n_same = max(1, sum(1 for m in lay if types[m] == types[L]))
        for lam in LAMS_DENSE:
            Bt, ct = tied[(types[L], lam)]
            mech[f"tied_type@{lam:g}"] = ((Bt, ct), "tied_type", (D * D + D) / n_same)
            Ba, ca = tied_all[lam]
            mech[f"tied_all@{lam:g}"] = ((Ba, ca), "tied_all", (D * D + D) / len(lay))
        ps = prev_same[L]
        if ps is not None:
            xp1, up1 = hq[ps, rf].double(), (hq[ps, rf] - hf[ps, rf]).double()
            for lam in LAMS_DENSE:
                mech[f"prev_type@{lam:g}"] = (Affine(lam).fit(xp1, up1), "prev_type", 0.0)

        def apply(m, x, xprev):
            obj = m[0]
            if isinstance(obj, tuple):
                return x @ obj[0] + obj[1]
            if m[1] == "s+time":
                return obj(torch.cat([x, xprev], 1))
            return obj(x)

        ev, ho = {}, {}
        for name, m in mech.items():
            ev[name] = capture(uv, apply(m, xv, hq[L, PR['val']].double()))
            ho[name] = capture(uh, apply(m, xh, hq[L, PR['hold']].double()))
        val_ok = {k: v for k, v in ev.items() if v is not None}
        sel = max(val_ok, key=val_ok.get) if val_ok else None
        orc = max({k: v for k, v in ho.items() if v is not None}, key=lambda k: ho[k]) if ho else None
        row = {"type": types[L], "damage_rms": round(float((uf ** 2).sum().sqrt()), 3),
               "val": ev, "holdout": ho, "selected_by_val": sel,
               "holdout_of_val_selected": ho.get(sel), "oracle_holdout_best": orc,
               "oracle_holdout_capture": ho.get(orc),
               "params_per_layer": {k: round(m[2], 1) for k, m in mech.items()}}
        res["per_layer"][str(L)] = row
        best = {m: max(((float(v), nm) for nm, v in ho.items()
                        if v is not None and nm.startswith(m)), default=(float("nan"), None))[1]
                for m in ("dense@", "s+time@", "tied_type@", "tied_all@", "prev_type@")}
        _log(f"L{L:>2} [{types[L]:>6}]: bias={ho.get('bias')} diag={ho.get('diag')} rankK={ho.get('rankK')} "
             f"| лучшие по λ (holdout-максимум, ЛОГ): dense={best['dense@']} "
             f"s+time={best['s+time@']} tied_type={best['tied_type@']} tied_all={best['tied_all@']} "
             f"| val-> {sel}: holdout={row['holdout_of_val_selected']} "
             f"(oracle {orc}={ho.get(orc)})")

    # --- косинусы направления урона между слоями, раскраска по типу пары
    cos_mat, by_pair = {}, {}
    Uhold = {L: (hq[L, R['hold']] - hf[L, R['hold']]).double() for L in lay}
    for i, Li in enumerate(lay):
        for Lj in lay[i + 1:]:
            a, b = Uhold[Li], Uhold[Lj]
            num = (a * b).sum(1)
            den = a.norm(dim=1) * b.norm(dim=1)
            c = float((num / den.clamp_min(1e-30)).median())
            cos_mat[f"{Li}:{Lj}"] = round(c, 4)
            key = "/".join(sorted((types[Li], types[Lj])))
            by_pair.setdefault(key, []).append(c)
    res["cos_damage_layers"] = cos_mat
    res["cos_by_type_pair"] = {k: {"n": len(v), "median": round(float(torch.tensor(v).median()), 4),
                                   "q25": round(float(torch.quantile(torch.tensor(v), 0.25)), 4),
                                   "q75": round(float(torch.quantile(torch.tensor(v), 0.75)), 4)}
                               for k, v in by_pair.items()}
    _log(f"cos урона по типам пар: {res['cos_by_type_pair']}")
    adj = {f"{Li}:{Li+1}": cos_mat.get(f"{Li}:{Li+1}") for Li in lay[:-1]}
    res["cos_adjacent_with_types"] = {k: {"cos": v, "types": f"{types[int(k.split(':')[0])]}->{types[int(k.split(':')[1])]}"}
                                      for k, v in adj.items()}

    # --- сводка по типам
    def std_med(vals):
        """Стандартная медиана: при чётном n — среднее средних двух (torch.median даёт
        нижнее — систематически занижает; ревью SB8_ECON2 R1, Q3)."""
        v = sorted(vals)
        m = len(v) // 2
        return (v[m - 1] + v[m]) / 2 if len(v) % 2 == 0 else v[m]

    summ = {}
    for t in ("linear", "full", "postnorm"):
        rows_t = {k: v for k, v in res["per_layer"].items() if v["type"] == t}
        # union ключей по ВСЕМ слоям типа (первый слой группы не несёт prev_type@* — ревью Q4)
        names = sorted(set(km for r in rows_t.values() for km in r["holdout"]))
        summ[t] = {"n_layers": len(rows_t),
                   "median_holdout": {nm: (round(float(std_med([r["holdout"][nm] for r in rows_t.values()
                                                              if r["holdout"][nm] is not None])), 4)
                                          if any(r["holdout"][nm] is not None for r in rows_t.values()) else None)
                                      for nm in names},
                   "selected_by_val": {k: v["selected_by_val"] for k, v in rows_t.items()}}
    res["summary_by_type"] = summ
    _log(f"СВОДКА linear: {summ['linear']['median_holdout']}")
    _log(f"СВОДКА full   : {summ['full']['median_holdout']}")
    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["wall_s"] = round(time.time() - t0, 1)
    res["peak_rss_gb"] = peak_rss_gb()
    res["script"] = str(Path(__file__).resolve())
    res["script_sha"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=str, allow_nan=False)
    _log(f"WROTE {OUT} peak_rss_gb={res['peak_rss_gb']}")


if __name__ == "__main__":
    main()
    print("ECON2_DONE")
