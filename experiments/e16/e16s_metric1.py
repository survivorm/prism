#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""METRIC-1 (SB8): ПОИСК НОСИТЕЛЯ — чем измерять «стало ближе к FP», если темп разъезжается.

Постановка оператора: правки малы, а надёжного математического носителя «стало лучше»
нет. Ближайший кандидат — близость ТРАЕКТОРИЙ. Но траекторий у нас нет, есть снимки;
темп (частота продвижения по эмбеддинг-пространству) обязан не совпадать, поэтому
сравнивать i-й снимок с i-m нельзя — надо сравнивать ПОЛОЖЕНИЕ в readout-пространстве.

Что делает скрипт:
  1) строит по документам две кривые: A = FP-траектория, B = квантованная;
  2) считает НОСИТЕЛИ разного класса (индексный и четыре перемоточно-инвариантных);
  3) валидирует их на известных ответах (тождество, ЧИСТАЯ ПЕРЕМОТКА, монотонность,
     специфичность к структуре против изотропного шума, дальний контроль);
  4) главное: РАЗДЕЛИТЕЛЬНАЯ СИЛА — частичное удаление урона B_lam = A + lam*(B-A),
     lam = 1..0.02, и t-статистика попарной разницы по документам. Это и есть ответ
     на «есть ли носитель»: носитель годится, если видит удаление 5% урона.
  5) реально ли перемотка: путь DTW против диагонали + во что превращается индексная
     метрика при синтетической перемотке (сколько МЫ БЫ потеряли, темпи различались).
  6) отдельная дешёвая величина, прямо про «быстрее/медленнее»: отношение длины шага
     квантованной траектории к FP-шагу по тем же позициям.

Оговорка (в артефакт): стори — teacher forcing, обе модели идут по ОДНИМ токенам,
поэтому индексное выравнивание в них определено; генеративная рассинхронизация числа
шагов здесь не измерима и требует прогонов. Насколько индексная метрика хрупка —
меряется синтетической перемоткой (M2), а не верой.

Данные: /data/e16s_sb2/sb2_store_b4.pt (h_F,h_Q поcт-норма; z_F_rows + E_F[rows]).
Маркер: METRIC1_DONE.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
ap = argparse.ArgumentParser()
ap.add_argument("--docs", type=int, default=512)
ap.add_argument("--space", default="state", choices=["state", "logit"])
ap.add_argument("--resample", type=int, default=32)
ap.add_argument("--band", type=int, default=10)
ap.add_argument("--out", default="")
A = ap.parse_args()
OUT = Path(A.out or f"/tmp/metric1_{A.space}_r1{'_SMOKE' if A.docs < 100 else ''}.json")
t0 = time.time()
# МУ = доля УДАЛЁННОГО урона: состояние = B - mu*(B-A); mu=0 не правим, mu=1 = полный FP
MUS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0]


def _log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def peak_rss_gb():
    try:
        return round(int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1048576.0, 2)
    except Exception:
        return -1.0


# ----------------------------------------------------------------------------
# носители: вход — две матрицы (m,d) и (n,d); выход — число (меньше = ближе)
# ----------------------------------------------------------------------------
def _cosmat(X, Y):
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Y = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return 1.0 - X @ Y.T            # стоимость = косинусное расстояние


def m_index(X, Y):
    m = min(X.shape[0], Y.shape[0])
    return float(_cosmat(X[:m], Y[:m]).diagonal().mean())


def m_chamfer(X, Y):
    C = _cosmat(X, Y)
    return float(C.min(dim=1).values.mean() + C.min(dim=0).values.mean())


def _arclen_resample(X, S):
    """Перепараметризация по ДЛИНЕ ДУГИ: точка «где я в пространстве», а не «когда»."""
    step = (X[1:] - X[:-1]).norm(dim=1) if X.shape[0] > 1 else torch.zeros(0)
    s = torch.cat([torch.zeros(1, dtype=step.dtype), step.cumsum(0)])
    if float(s[-1]) <= 0:
        idx = torch.zeros(S, dtype=torch.long)
    else:
        tgt = torch.linspace(0, float(s[-1]), S, dtype=s.dtype)
        idx = torch.searchsorted(s.contiguous(), tgt.contiguous()).clamp(max=X.shape[0] - 1)
    return X[idx]


def m_arclen(X, Y, S=None):
    S = S or A.resample
    a = _arclen_resample(X, S)
    b = _arclen_resample(Y, S)
    return float(_cosmat(a, b).diagonal().mean())


def _lin_resample(X, S):
    """Перепараметризация пути: S равнораспределённых по ИНДЕКСУ точек, линейная интерполяция.
    Геометрия пути та же, кадент другой — это и есть «темп не совпал»."""
    m = X.shape[0]
    if S == m:
        return X
    pos = torch.linspace(0, m - 1, S, dtype=X.dtype)
    lo = pos.floor().long().clamp(0, m - 1)
    hi = (lo + 1).clamp(max=m - 1)
    w = (pos - lo.to(X.dtype)).unsqueeze(1)
    return X[lo] * (1 - w) + X[hi] * w


def _refine(X, k):
    """Точное сгущение: между соседними снимками вставляются (k-1) точных середин.
    Все исходные вершины сохраняются и новые точки коллинеарны => длина ломаной
    НЕ ИЗМЕНЯЕТСЯ. Только такая операция и есть «тот же путь, другой темп»."""
    if k <= 1:
        return X
    parts = [X[:-1] * (1.0 - j / k) + X[1:] * (j / k) for j in range(k)]
    out = torch.stack(parts, dim=1).reshape(-1, X.shape[1])
    return torch.cat([out, X[-1:]])


def _arclen_idx(X, S):
    """Индексы исходных снимков, соответствующие равным долям длины дуги.
    Это «положение в эмбеддинг-пространстве» в единицах номера токена."""
    S = S or A.resample
    step = (X[1:] - X[:-1]).norm(dim=1)
    s = torch.cat([torch.zeros(1, dtype=step.dtype), step.cumsum(0)])
    if float(s[-1]) <= 0:
        return torch.zeros(S, dtype=torch.long)
    tgt = torch.linspace(0, float(s[-1]), S, dtype=s.dtype)
    return torch.searchsorted(s.contiguous(), tgt.contiguous()).clamp(max=X.shape[0] - 1)


def _arc_pos_frac(X, S):
    """Дробный номер кадра для равных долей длины дуги (интерполяция по кумулятивной дуге).
    ДИСКРЕТНАЯ версия (searchsorted) имеет мёртвую зону: малый темп в ней не виден вовсе,
    а сдвиг на 1 кадр и реальный дрейф дают одно и то же число (проверено)."""
    S = S or A.resample
    step = (X[1:] - X[:-1]).norm(dim=1)
    cum = torch.cat([torch.zeros(1, dtype=step.dtype), step.cumsum(0)])
    if float(cum[-1]) <= 0:
        return torch.zeros(S, dtype=step.dtype)
    tgt = torch.linspace(0, float(cum[-1]), S, dtype=step.dtype)
    hi = torch.searchsorted(cum.contiguous(), tgt.contiguous().clamp(max=float(cum[-1]))).clamp(1, X.shape[0])
    c0, c1 = cum[hi - 1], cum[hi]
    w = ((tgt - c0) / (c1 - c0).clamp_min(1e-30)).clamp(0, 1)
    return (hi - 1).to(step.dtype) + w


def _warp_same_len(X, a):
    """НЕРАВНОМЕРНЫЙ ТЕМП ПРИ ТОМ ЖЕ ЧИСЛЕ СНИМКОВ: скорость 1 + a*sin(2*pi*u)
    (средняя скорость = 1, концы закреплены). Это и есть «i-й снимок не тот же самый
    момент пути», при равной длине последовательности — единственный честный способ
    проверить запрет на сравнение по номеру."""
    import math
    m = X.shape[0]
    u = torch.linspace(0, 1, m + 1, dtype=X.dtype)
    speed = 1.0 + a * torch.sin(2 * math.pi * u)
    assert float(speed.min()) > 0, "темп обязан быть положительным (a < 1)"
    cum = torch.zeros(m + 1, dtype=X.dtype)
    cum[1:] = torch.cumsum((speed[1:] + speed[:-1]) / 2, 0)
    w = cum / cum[-1] * (m - 1)
    lo = w.floor().long().clamp(0, m - 1)
    hi = (lo + 1).clamp(max=m - 1)
    ww = (w - lo.to(X.dtype)).unsqueeze(1)
    return X[lo] * (1 - ww) + X[hi] * ww


def m_dtw(X, Y, band=10):
    """DTW с ПОЛОСОЙ, ЗАДАННОЙ В ДОЛЕ ОТ ДИАГОНАЛИ (не в индексах): иначе для пар
    разной длины конец матрицы недостижим и путь уходит в отрицательные индексы.
    Возвращает (расстояние/длину пути, среднее отклонение пути от диагонали в позициях);
    (None, None) если конец недостижим при данной полосе."""
    C = _cosmat(X, Y).numpy()
    m, n = C.shape
    INF = 1e18
    D = np.full((m + 1, n + 1), INF, dtype=np.float64)
    D[0, 0] = 0.0
    for i in range(1, m + 1):
        ctr = (i - 1) * n / m
        j0, j1 = max(1, int(ctr - band) + 1), min(n, int(ctr + band)) + 1
        for j in range(j0, j1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    if not np.isfinite(D[m, n]):
        return None, None
    i, j, dev, plen = m, n, 0.0, 0
    while (i, j) != (0, 0):
        dev += abs((i - 1) / max(1, m - 1) - (j - 1) / max(1, n - 1)) * m
        plen += 1
        cands = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        ok = [c for c in cands if i > 0 and j > 0 and np.isfinite(D[c[1], c[2]])]
        if not ok:
            break
        _, i, j = min(ok)
    return float(D[m, n] / max(1, plen)), float(dev / max(1, plen))


def m_gram(X, Y):
    """Порядок и геометрия без привязки к номеру: сравнение матриц попарной близости."""
    def g(Z):
        C = _cosmat(Z, Z)
        iu = torch.triu_indices(Z.shape[0], Z.shape[0], offset=1)
        v = C[iu[0], iu[1]]
        return v / v.norm().clamp_min(1e-12)
    k = min(X.shape[0], Y.shape[0])
    X, Y = _lin_resample(X, k), _lin_resample(Y, k)
    return float((g(X) - g(Y)).norm())


def m_turn(X, Y, q=8):
    """Распределение углов поворота — форма пути, независимая от темпа."""
    def ang(Z):
        if Z.shape[0] < 3:
            return torch.zeros(q, dtype=Z.dtype)
        d = Z[1:] - Z[:-1]
        d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-12)
        c = (d[1:] * d[:-1]).sum(1).clamp(-1, 1)
        return torch.quantile(c.double(), torch.linspace(0, 1, q, dtype=torch.float64))
    return float((ang(X) - ang(Y)).abs().mean())


def _fp_step(X):
    """Медианный шаг FP-траектории — единица измерения для калиброванных носителей.
    Без неё носитель «как далеко» смешивает урон с частотой съёмки."""
    if X.shape[0] < 2:
        return 1.0
    return float((X[1:] - X[:-1]).norm(dim=1).median()) if X.shape[1] > 1 else 1.0


def _cdist_exact(X, Y):
    """Точные L2 через явные разности построчно. torch.cdist считает через
    x.x + y.y - 2xy, и на тождестве оставляет остаток ~4e-6 (проверено) — для носителя,
    у которого «0 = идентичность» является гейтом, это неприемлемо."""
    out = torch.empty(X.shape[0], Y.shape[0], dtype=X.dtype)
    for i in range(X.shape[0]):
        out[i] = (Y - X[i]).norm(dim=1)
    return out


def m_l2scale(X, Y):
    """Симметричное среднее расстояние до ближайшего снимка (в единицах состояния)."""
    C = _cdist_exact(X, Y)
    return float((C.min(dim=1).values.mean() + C.min(dim=0).values.mean()) / 2.0)


def m_chamfer_l2(X, Y):
    return round(m_l2scale(X, Y), 5)


def m_chamfer_cal(X, Y):
    """Тот же chamfer, но в ЕДИНИЦАХ ШАГА FP (шаг от урона не зависит; соседнее расстояние — зависит).
    Интерпретация: 0.5 = «расхождение равно половине токена пути»."""
    return round(m_l2scale(X, Y) / max(1e-12, _fp_step(X)), 5)


def m_dec_agree(X, Y):
    """1 - доля совпавших решений (argmax по подпространству частотного словаря)."""
    return round(1.0 - float((X.argmax(1) == Y.argmax(1)).double().mean()), 5)


def m_dec_nll(X, Y):
    """Сколько натов потеряно на СОБСТВЕНном выборе FP: NLL_Y(argmax X) - NLL_X(argmax X)."""
    def ls(Z):
        return torch.log_softmax(Z.double(), 1)
    lab = X.argmax(1)
    return round(float((ls(Y).gather(1, lab[:, None]).squeeze(1) - ls(X).gather(1, lab[:, None]).squeeze(1)).mean()), 5)


CARRIERS = {"index": m_index, "chamfer": m_chamfer, "chamfer_l2": m_chamfer_l2,
            "chamfer_cal": m_chamfer_cal, "arclen": m_arclen, "gram": m_gram, "turn": m_turn}
# решенческие носители имеют смысл только в readout-пространстве (там есть argmax)
DEC_CARRIERS = {"dec_agree": m_dec_agree, "dec_nll": m_dec_nll}


# ----------------------------------------------------------------------------
def curves():
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    Td = [int(v) for v in st["T_d"]]
    hf, hq = st["h_F"], st["h_Q"]
    n_pos = int(hf.shape[0])
    nd = min(A.docs, len(Td))
    off, o = [], 0
    for t in Td[:nd]:          # стор обрезан: sum(T_d)=31772 > n_pos=30748
        if o >= n_pos:
            break
        off.append((o, min(o + t, n_pos)))
        o += t
    out = []
    if A.space == "logit":
        rows = st["rows"]
        Er = st["E_F"][rows].float()
    _log(f"документов в сторе после клипа: {len(off)} из {len(Td)} (n_pos={n_pos})")
    for i in range(len(off)):      # НЕ по nd: стор обрезан, off короче
        a, b = off[i]
        if b - a < 4:
            continue
        if A.space == "logit":
            X = (hf[a:b] @ Er.T)
            Y = (hq[a:b] @ Er.T)
        else:
            X, Y = hf[a:b], hq[a:b]
        out.append((i, X.double(), Y.double()))
    return out


def eval_all(C, pairs, is_logit=None):
    """ВНИМАНИЕ: прошлая версия отключала решенческие носители по размеру признака
    (<4096) и тем самым отключала их ровно в readout-пространстве (2609 коловер). Теперь
    пространство передаётся явно; при несовпадении — FATAL, а не тихий пропуск."""
    vals = {}
    if is_logit is None:
        is_logit = (A.space == "logit")
    for nm, f in C.items():
        if nm.startswith("dec_") and not is_logit:
            continue        # решенческие носители имеют смысл только в readout-пространстве
        vals[nm] = []
        for X, Y in pairs:
            v = f(X, Y)
            vals[nm].append(v[0] if isinstance(v, tuple) else v)
    return {nm: torch.tensor(v, dtype=torch.float64) for nm, v in vals.items()}


def tstat(d):
    """Попарная t-статистика среднего по документам (d — вектор разниц)."""
    if d.numel() < 2:
        return None
    sd = float(d.std(unbiased=True))
    if not sd > 0:
        return None
    return round(float(d.mean()) / (sd / (d.numel() ** 0.5)), 1)


def main():
    pairs = curves()
    nd = len(pairs)
    _log(f"документов с кривой: {nd} space={A.space} len(doc0)={pairs[0][1].shape[0]}")
    global CARRIERS
    if A.space == "logit":
        CARRIERS = dict(CARRIERS, **DEC_CARRIERS)
        print(f"  включены решенческие носители: {[k for k in CARRIERS if k.startswith('dec_')]}")
    res = {"run": OUT.stem, "space": A.space, "started_at": datetime.now(timezone.utc).isoformat(),
           "n_docs": nd, "resample_S": A.resample, "dtw_band": A.band,
           "carriers": list(CARRIERS) + ["dtw"], "mu_removed_damage": MUS}

    # ---------------- M1 тождество
    bad = []
    X = pairs[0][1]
    ident = eval_all(CARRIERS, [(X, X)])
    ident["dtw"] = torch.tensor([m_dtw(X, X, A.band)[0]])
    ident = {k: float(v[0]) for k, v in ident.items()}
    # Допуск обязан быть МАСШТАБНЫМ: L2-носители измеряются в единицах нормы состояния
    # (у ~64x1024 double это ~2.6e2), поэтому абсолютный 1e-6 для них — это допуск 4e-9 отсчётно.
    tol_id = 1e-9 * max(1.0, float(X.norm()))
    print(f"  M1 тождество (ожид 0, допуск {tol_id:.2e}): { {k: round(v, 8) for k, v in ident.items()} }")
    if any(v > tol_id for v in ident.values()):
        bad.append("M1")

    # ---------------- M2 ТЕМП: сначала замерим «береговую линию» (длина зависит от частоты съёмки)
    def _len(Z):
        return float((Z[1:] - Z[:-1]).norm(dim=1).sum())
    coast = {"len_at_1x": round(_len(X), 3),
             "len_refine_2x": round(_len(_refine(X, 2)), 3),
             "len_refine_4x": round(_len(_refine(X, 4)), 3),
             "len_decim_half": round(_len(_lin_resample(X, max(4, X.shape[0] // 2))), 3),
             "len_decim_third": round(_len(_lin_resample(X, max(4, X.shape[0] // 3))), 3),
             "lin_resample_2x_SHIFTED": round(_len(_lin_resample(X, 2 * X.shape[0])), 3)}
    coast["refine_length_rel_error"] = round(abs(coast["len_refine_2x"] / coast["len_at_1x"] - 1.0), 6)
    res["coastline_length_vs_cadence"] = coast
    _log(f"M2a береговая линия: длина пути падает при сгущении съёмки: {coast}")

    dup = _refine(X, 2)                                 # тот же путь, снимков чаще (точно)
    dec = _lin_resample(X, max(4, X.shape[0] // 2))     # реже — УЖЕ не тот же путь: хорды срезают углы
    warp = eval_all(CARRIERS, [(X, dup), (X, dec)])
    warp["dtw"] = torch.tensor([m_dtw(X, dup, A.band)[0], m_dtw(X, dec, A.band)[0]], dtype=torch.float64)
    warp = {k: [round(float(v[0]), 5), round(float(v[1]), 5)] for k, v in warp.items()}
    res["warp_sensitivity"] = warp
    # реальные значения носителей на паре FP<->Q нужны для нормировки — считаем их до гейта
    real = eval_all(CARRIERS, [(X, Y) for _, X, Y in pairs])
    dtw_all = [m_dtw(X, Y, A.band) for _, X, Y in pairs]
    real["dtw"] = torch.tensor([z[0] for z in dtw_all], dtype=torch.float64)
    dtw_dev = torch.tensor([z[1] for z in dtw_all], dtype=torch.float64)
    # нормировка: во сколько раз «шум темпа» больше сигнала урона
    res["warp_over_real"] = {k: {"x2": round(abs(warp[k][0]) / max(1e-12, float(real[k].mean())), 3),
                                 "half": round(abs(warp[k][1]) / max(1e-12, float(real[k].mean())), 3)}
                             for k in warp}
    _log(f"M2b чувствительность к темпу (в единицах сигнала FP<->Q): {res['warp_over_real']}")
    idx_w = max(abs(warp["index"][0]), abs(warp["index"][1]))
    # гейтим только то, что обязано быть инвариантным: точечное множество и DTW при СГУЩЕНИИ съёмки
    inv_w = max(abs(warp["chamfer"][0]), abs(warp["dtw"][0]), abs(warp["arclen"][0]))
    if coast["refine_length_rel_error"] > 1e-9:
        bad.append("M2a-рефайн меняет длину")
    print(f"  M2 (индексный {idx_w:.4f} против chamfer/dtw при сгущении {inv_w:.5f})")
    if not (idx_w > 0.01 and inv_w < 0.2 * idx_w):
        bad.append("M2")

    # ---------------- контроль РАЗРЕШАЮЩЕЙ СПОСОБНОСТИ самой меры дрейфа (правило 19):
    # посаженный дефект известного размера обязан измеряться
    S_ = A.resample
    Xg = pairs[0][1]
    d_same = float((_arc_pos_frac(Xg, S_) - _arc_pos_frac(Xg, S_)).abs().mean())
    d_1f = float((_arc_pos_frac(Xg, S_) - _arc_pos_frac(Xg[1:], S_)).abs().mean())
    gnoise = torch.Generator().manual_seed(31)
    d_noise = float((_arc_pos_frac(Xg, S_) - _arc_pos_frac(
        Xg + 0.001 * float((Xg[1:] - Xg[:-1]).norm(dim=1).median()) * torch.randn(Xg.shape, generator=gnoise, dtype=Xg.dtype), S_)).abs().mean())
    print(f"  контроль меры дрейфа: идентичность={d_same:.5f} (ожид 0), сдвиг на 1 кадр={d_1f:.3f} "
          f"(ожид ~1), 0.1%шума={d_noise:.4f} (ожид >0, мера НЕПРЕРЫВНА)")
    if not (d_same < 1e-9 and 0.3 < d_1f < 3.0 and d_noise > 0):
        bad.append("контроль-дрейф")

    # ---------------- M2c НАБЛЮДАЕМЫЙ дрейф положения: по дуге, непрерывной мерой
    dr_mean, dr_max, dr_disc = [], [], []
    for _, Xc, Yc in pairs:
        ia, ib = _arc_pos_frac(Xc, A.resample), _arc_pos_frac(Yc, A.resample)
        d = (ia - ib).abs()
        dr_mean.append(float(d.mean()))
        dr_max.append(float(d.max()))
        dr_disc.append(float((ia.floor() != ib.floor()).double().mean()))
    dr_mean = torch.tensor(dr_mean, dtype=torch.float64)
    res["observed_position_drift_frames"] = {
        "mean": round(float(dr_mean.mean()), 4), "median": round(float(dr_mean.median()), 4),
        "max_over_docs": round(float(max(dr_max)), 3), "t_vs_zero": tstat(dr_mean),
        "share_quantiles_other_frame": round(float(torch.tensor(dr_disc).mean()), 3),
        "SCOPE": ("teacher forcing: Y есть малое возмущение X на тех же токенах, поэтому величина "
                  "ОГРАНИЧЕНА СВЕРХУ допуском и НЕ оценивает дрейф генерации; генеративный дрейф "
                  "измеряется только прогонами обеих моделей")}
    _log(f"M2c дрейф положения (кадры, непрерывн. мера): mean={res['observed_position_drift_frames']['mean']} "
         f"t={res['observed_position_drift_frames']['t_vs_zero']} "
         f"доля квантилей с другим кадром={res['observed_position_drift_frames']['share_quantiles_other_frame']}")

    # ---------------- M2d артефакт НЕРАВНОМЕРНОГО ТЕМПА при равном числе снимков,
    #              и его перевод в «эквивалентную долю урона»
    warp_grid = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.9]
    tab = {}
    for a_ in warp_grid:
        wp = [(X, _warp_same_len(X, a_)) for _, X, _ in pairs]
        ev = eval_all(CARRIERS, wp)
        ev["dtw"] = torch.tensor([m_dtw(P, Q, A.band)[0] for P, Q in wp], dtype=torch.float64)
        drift = float(torch.tensor([float((_arc_pos_frac(P, A.resample) - _arc_pos_frac(Q, A.resample)).abs().mean())
                                    for P, Q in wp], dtype=torch.float64).mean())
        row = {"drift_tokens": round(drift, 3)}
        for nm, v in ev.items():
            gain = real[nm] - v                       # артефакт УМЕНЬШАЕТ расстояние к FP? знак важен
            row[nm] = {"artifact": round(float(v.mean()), 5),
                       "x_real": round(float(v.mean()) / max(1e-12, float(real[nm].mean())), 3)}
        tab[str(a_)] = row
        _log(f"M2d темп a={a_}: дрейф={row['drift_tokens']} ток. "
             + " ".join(f"{nm}={row[nm]['x_real']}x_урона" for nm in row if nm != "drift_tokens"))
    res["tempo_artifact_table"] = tab
    res["tempo_artifact_note"] = ("x_real = артефакт темпа в единицах измеренного урона FP<->Q; "
                                 "значения >=1 означают, что данный темп маскирует урон целиком. "
                                 "НЕЛИНЕЙНОСТЬ: артефакт растёт не с амплитудой темпа, а с тем, "
                                 "скольким КАДРАМ он равен, а кадры неравномерны по дуге")

    # ---------------- M2e самый прямой замер: СДВИГ НА s КАДРОВ (то же число снимков,
    #              только положение в пути не совпало). Наблюдаемый дрейф 0.25 кадра,
    #              поэтому цена одного кадра — это и есть цена перемотки.
    # torch.roll НЕЛЬЗЯ: он переносит последний кадр в начало (разрыв 1.4 медианного шага),
    # из-за чего точечные носители давали ровно 1.000 при любом сдвиге. Сравниваем окно
    # одинаковой длины и нормируем на ПАРУ БЕЗ СДВИГА с тем же обрезком.
    shift_tab = {}
    for sh in (1, 2, 4):
        sp = [(X[:-sh], Y[sh:]) for _, X, Y in pairs]
        base = eval_all(CARRIERS, [(X[:-sh], Y[:len(Y) - sh]) for _, X, Y in pairs])
        ev = eval_all(CARRIERS, sp)
        ev["dtw"] = torch.tensor([m_dtw(P, Q, A.band)[0] for P, Q in sp], dtype=torch.float64)
        bd = torch.zeros_like(ev["dtw"])
        for k, (P, Q) in enumerate([(X[:-sh], Y[:len(Y) - sh]) for _, X, Y in pairs]):
            bd[k] = m_dtw(P, Q, A.band)[0]
        shift_tab[str(sh)] = {nm: round((float(ev[nm].mean()) - float(base[nm].mean()))
                                        / max(1e-12, float(real[nm].mean())), 3) for nm in base}
        shift_tab[str(sh)]["dtw"] = round((float(ev["dtw"].mean()) - float(bd.mean()))
                                          / max(1e-12, float(real["dtw"].mean())), 3)
        _log(f"M2e сдвиг на {sh} кадр(а), в единицах урона: {shift_tab[str(sh)]}")
    res["shift_artifact_in_damage_units"] = shift_tab
    res["artifact_at_observed_drift"] = {
        nm: round(shift_tab["1"][nm] * res["observed_position_drift_frames"]["mean"], 4)
        for nm in shift_tab["1"] if nm != "drift_tokens"}
    res["artifact_at_observed_drift_note"] = ("линейная экстраполяция от 1-кадрового сдвига; малые "
                                              "дрейфы могут быть нелинейны, а сам дрейф измерен на "
                                              "teacher forcing — в генерации он другой")
    _log(f"артефакт на наблюдаемом дрейфе ({res['observed_position_drift_frames']['mean']} кадра), "
         f"в единицах урона: {res['artifact_at_observed_drift']}")

    # ---------------- M3/M7 частичное удаление урона + разделительная сила
    res["real_fp_vs_q"] = {k: {"mean": round(float(v.mean()), 5), "median": round(float(v.median()), 5),
                              "sd": round(float(v.std(unbiased=True)), 5)} for k, v in real.items()}
    res["dtw_path_deviation_mean"] = round(float(dtw_dev.mean()), 3)
    _log(f"M6 реальная пара FP↔Q: { {k: res['real_fp_vs_q'][k]['mean'] for k in real} }")
    _log(f"    отклонение пути DTW от диагонали (в позициях): {res['dtw_path_deviation_mean']}")

    sep = {}
    for mu in MUS:
        part = [(X, Y - mu * (Y - X)) for _, X, Y in pairs]     # удалили mu доли урона
        ev = eval_all(CARRIERS, part)
        ev["dtw"] = torch.tensor([z if (z := m_dtw(P, Q, A.band)[0]) is not None else float("nan")
                                  for P, Q in part], dtype=torch.float64)
        row = {}
        for nm, v in ev.items():
            d0 = real[nm] - v                       # уменьшение расстояния = выигрыш
            row[nm] = {"mean_gain": round(float(d0.nanmean()), 6), "t": tstat(d0[torch.isfinite(d0)])}
        sep[str(mu)] = row
        _log(f"M7 удалено {mu*100:5.1f}% урона: " + " ".join(f"{nm}: t={row[nm]['t']}" for nm in row))
    res["separation_note"] = ("mu-интерполяция = ORACLE-правка (направление к своему FP известно); "
                              "таблица измеряет ПОЛ ШУМА носителя, а не его годность: годность "
                              "доказывается только совпадением с решенческим/задачным каналом")
    res["separation_by_mu_removed"] = sep
    res["min_mu_with_t3"] = {nm: next((float(m) for m in MUS
                                       if m > 0 and (sep[str(m)][nm]["t"] or 0) > 3.0), None) for nm in CARRIERS}
    # M3: выигрыш обязан не убывать по mu
    for nm in CARRIERS:
        seq = [sep[str(m)][nm]["mean_gain"] for m in MUS]
        if not all(seq[i] <= seq[i + 1] + 1e-9 for i in range(len(seq) - 1)):
            bad.append(f"M3:{nm}")

    # ---------------- M4 специфичность: структура против изотропного шума равной энергии
    g = torch.Generator().manual_seed(7)
    noise_pairs = []
    for _, X, Y in pairs:
        e = Y - X
        rms = float((e ** 2).sum()) ** 0.5
        nz = torch.randn(X.shape, generator=g, dtype=X.dtype)
        nz = nz * (rms / float((nz ** 2).sum()) ** 0.5)
        noise_pairs.append((X, X + nz))
    ev_n = eval_all(CARRIERS, noise_pairs)
    spec = {}
    for nm in CARRIERS:
            spec[nm] = {"struct_mean": round(float(real[nm].mean()), 5),
                    "noise_mean": round(float(ev_n[nm].mean()), 5),
                    "ratio": round(float(real[nm].mean() / ev_n[nm].mean().clamp_min(1e-12)), 3)}
    res["specificity_struct_vs_noise"] = spec
    _log(f"M4 структура/шум равной энергии: { {k: v['ratio'] for k, v in spec.items()} }")

    # ---------------- M5 дальний контроль: FP этого документа против FP соседнего
    far = eval_all(CARRIERS, [(pairs[i][1], pairs[(i + 1) % nd][2]) for i in range(nd)])
    res["far_control_fp_vs_otherq"] = {k: round(float(v.mean()), 5) for k, v in far.items()}
    for nm in CARRIERS:
        if not float(far[nm].mean()) > float(real[nm].mean()):
            bad.append(f"M5:{nm}")

    # ---------------- «быстрее/медленнее»: длина шага
    r = []
    for _, X, Y in pairs:
        sx = float((X[1:] - X[:-1]).norm(dim=1).mean())
        sy = float((Y[1:] - Y[:-1]).norm(dim=1).mean())
        r.append(sy / max(sx, 1e-12))
    r = torch.tensor(r, dtype=torch.float64)
    res["step_len_ratio_q_over_fp"] = {"mean": round(float(r.mean()), 4), "median": round(float(r.median()), 4),
                                       "q10": round(float(torch.quantile(r, 0.1)), 4),
                                       "q90": round(float(torch.quantile(r, 0.9)), 4),
                                       "t_vs_1": tstat(r - 1.0)}
    _log(f"шаг Q/FP: {res['step_len_ratio_q_over_fp']}")

    # ---------------- M8 ориентация: движение СВОИМ направлением к FP против равновеликого чужого
    g8 = torch.Generator().manual_seed(21)
    right, wrong_r = [], []
    for i, (idx, X, Y) in enumerate(pairs):
        e = Y - X
        nrm = float((e ** 2).sum()) ** 0.5
        mu = 0.5
        right.append((X, Y - mu * e))
        u = torch.randn(X.shape, generator=g8, dtype=X.dtype)
        u = u * (mu * nrm / float((u ** 2).sum()) ** 0.5)
        wrong_r.append((X, Y + u))                                   # равновеликий случайный сдвиг

    ev_r, ev_wr = eval_all(CARRIERS, right), eval_all(CARRIERS, wrong_r)
    res["orientation_right_vs_random"] = {
        nm: {"right_mean": round(float(ev_r[nm].mean()), 5), "random_mean": round(float(ev_wr[nm].mean()), 5),
             "t_pair": tstat(ev_wr[nm] - ev_r[nm])} for nm in ev_r}
    _log(f"M8 своё направление против равновеликого случайного: "
         f"{ {k: v['t_pair'] for k, v in res['orientation_right_vs_random'].items()} }")
    for nm in ev_r:
        if not (float(ev_r[nm].mean()) < float(ev_wr[nm].mean())):
            bad.append(f"M8:{nm}")

    # ---------------- M10 расщепление: сколько расстояния даёт ОБЩИЙ сдвиг, а сколько форма пути
    cen = [(X - X.mean(0), Y - Y.mean(0)) for _, X, Y in pairs]      # центры вычтены у обеих
    ev_c = eval_all(CARRIERS, cen)
    res["centered_vs_raw"] = {nm: {"raw": round(float(real[nm].mean()), 5),
                                   "centered": round(float(ev_c[nm].mean()), 5),
                                   "share_of_mean_shift": round(1.0 - float(ev_c[nm].mean())
                                                                / max(1e-12, float(real[nm].mean())), 3)}
                              for nm in ev_c}
    _log(f"M10 доля, снимаемая ВЫЧИТАНИЕМ ЦЕНТРА: { {k: v['share_of_mean_shift'] for k, v in res['centered_vs_raw'].items()} }")

    res["gates_failed"] = bad
    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["wall_s"] = round(time.time() - t0, 1)
    res["peak_rss_gb"] = peak_rss_gb()
    res["script"] = str(Path(__file__).resolve())
    res["script_sha"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=str, allow_nan=False)
    _log(f"минимальная доля УДАЛЁННОГО урона, видимая при t>3: {res['min_mu_with_t3']}")
    _log(f"WROTE {OUT} gates_failed={bad} peak_rss_gb={res['peak_rss_gb']}")


if __name__ == "__main__":
    main()
    print("METRIC1_DONE")
