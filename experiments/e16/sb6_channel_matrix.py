#!/usr/bin/env python3
"""Матрица избыточности каналов (TZ_E16S_SB6 §9): дубли это каналы или разные оси отказа.

Почему не «посчитаю Пирсон»: Пирсон измеряет «идут вместе» и НЕ видит систематический сдвиг,
а сдвиг одного порядка с эффектом — именно тот случай, который линия собирается ловить (пока
ГИПОТЕЗА: прежняя ссылка «ρ=0.99 по Δ» отозвана 07.12 как не-замер, см. TZ §9 «ОТЗЫВ числа»;
закрывать её обязан negative control torch-CPU vs SYCL). Для «это одно и то же или нет» нужна
concordance (Lin 1989), а не association.

Статистики пары каналов (по Δ-против-base на документ, в z-единицах собственных каналов):
  rho_s  — Спирмен (scipy, не своя реализация): ранг, потому что Δ по документам скошены
           (длины документов 18–61, замер r6; скошенность печатается в артефакте r7 числом);
  CCC    — 2ρσxσy / (σx²+σy²+(μx−μy)²): штрафует и разброс, и сдвиг;
  BA     — Bland–Altman mean(Δx−Δy) ± 1.96·SD в z-единицах.
Правило слияния зафиксировано в §9 ДО чисел: дубли ⇔ n≥24 И CCC≥0.90 И |BA mean|<1.0 z.

Конвенция оценки — Лина, 1/N (population). Это не придирка: CCC (в отличие от Пирсона)
чувствует конвенцию 1/N против 1/(N−1) (отмечено в обзоре Википедии по CCC). Замеры против
независимой реализации `pingouin.intraclass_corr` (ICC(A,1), доставка библиотек разрешена хозяином):
без систематического сдвига |моя − ICC| спадает как 1/n (медиана 0.019 при n=12 → 0.0011 при
n=200, max 0.022 за 300 наборов) — т.е. это конвенция, а не разная алгебра; при наличии сдвига
расхождение доходит до 0.178. Второй вывод и есть причина, почему взята CCC: ICC(A,1) не является
безопасной заменой именно на тех данных, где важна систематическая поправка (а у нас приборы
расходятся по абсолютным значениям на величину эффекта — рабочий случай).
Алгебра самой реализации сверена независным путём: 2σxy/den тождественно равно 1 − MSD/den
(тест test_ccc_matches_independent_algebraic_path, максимум отличий 1e-15 за 2000 проб).
"""
from __future__ import annotations

import json
import os
import sys
from itertools import combinations

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MIN_N_DOCS = 24            # §9: ниже — UNMEASURED, а не «ортогональны»
CCC_DUP = 0.90             # §9
BA_DUP_Z = 1.0             # §9
Z95 = 1.96


def ccc(x, y) -> float:
    """Concordance correlation (Lin 1989). 1 = совпадают ровно; сдвиг при равных формах < 1."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3:
        return float("nan")
    vx, vy = x.var(), y.var()
    den = vx + vy + (x.mean() - y.mean()) ** 2
    if den <= 0:                       # обе постоянные и равные → полное согласие
        return 1.0
    return float(2 * np.cov(x, y, bias=True)[0, 1] / den)


def bland_altman(x, y) -> tuple[float, float, float]:
    """(среднее разностей, нижняя, верхняя) границы согласованности в тех же единицах, что и вход."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    d = x[m] - y[m]
    if d.size < 3:
        return (float("nan"),) * 3
    sd = float(d.std(ddof=1))
    mean = float(d.mean())
    return mean, mean - Z95 * sd, mean + Z95 * sd


def zscale(delta, se):
    """Безразмерная величина канала: Δ в собственных полосах. Без этого сравнивать KLD и PPL
    некорректно — у них разные единицы, а «разность меньше полосы» иначе не определено."""
    delta = np.asarray(delta, dtype=float)
    se = float(se)
    assert se > 0 and np.isfinite(se), f"SE канала обязан быть > 0, получено {se!r}"
    return delta / se


def classify(n: int, rho_s: float, ccc_v: float, ba_mean: float) -> tuple[str, str]:
    """Вердикт пары по правилу §9. Возвращает (класс, причина) — причина обязательна, чтобы
    «UNMEASURED» нельзя было прочитать как «ортогональны»."""
    if n < MIN_N_DOCS:
        return "UNMEASURED", f"n={n} < {MIN_N_DOCS} (§9): пустота ≠ независимость"
    if not all(map(np.isfinite, (rho_s, ccc_v, ba_mean))):
        return "UNMEASURED", "статистика не посчитана (NaN)"
    if ccc_v >= CCC_DUP and abs(ba_mean) < BA_DUP_Z:
        return "DUPLICATE", f"CCC={ccc_v:.3f}≥{CCC_DUP} и |BA|={abs(ba_mean):.3f}<{BA_DUP_Z}"
    if rho_s >= 0.90:
        return "CORRELATED_NOT_DUP", f"rho_s={rho_s:.3f}≥0.90, но CCC={ccc_v:.3f}<{CCC_DUP} или сдвиг"
    return "INDEPENDENT", f"CCC={ccc_v:.3f}, rho_s={rho_s:.3f}"


def channel_pair(x: np.ndarray, y: np.ndarray) -> dict:
    """Пара z-векторов по одним и тем же документам → все три статистики + класс."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[m], y[m]
    n = int(xs.size)
    rho_s = float(stats.spearmanr(xs, ys).statistic) if n >= 3 else float("nan")
    c = ccc(xs, ys)
    ba = bland_altman(xs, ys)
    klass, why = classify(n, rho_s, c, ba[0])
    return {"n_docs": n, "rho_spearman": round(rho_s, 4) if np.isfinite(rho_s) else None,
            "ccc": round(c, 4) if np.isfinite(c) else None,
            "ba_mean_z": round(ba[0], 4) if np.isfinite(ba[0]) else None,
            "ba_ci_z": [round(ba[1], 4), round(ba[2], 4)] if np.isfinite(ba[0]) else None,
            "class": klass, "why": why}


def build_matrix(channels: dict[str, dict], out_path: str, meta: dict) -> dict:
    """channels: {имя: {"z": np.ndarray (по документам), "est": float, "se": float}}.
    Пары — все сочетания; результат годится и как публикуемая матрица, и как вход для
    «сколько Настоящих каналов у вопроса»."""
    names = sorted(channels)
    for nm in names:                       # гейт перед матрицей: кривой канал = кривой вывод
        z = np.asarray(channels[nm]["z"], dtype=float)
        assert z.ndim == 1 and z.size >= 2, f"канал {nm}: z-вектор неприличной формы {z.shape}"
        assert np.isfinite(z).all(), f"канал {nm}: NaN в z (SE=0 или пропущенная документа)"
    pairs = {}
    for a, b in combinations(names, 2):
        pairs[f"{a}||{b}"] = channel_pair(channels[a]["z"], channels[b]["z"])
    dups = sorted(k for k, v in pairs.items() if v["class"] == "DUPLICATE")
    out = {"rule": {"min_n_docs": MIN_N_DOCS, "ccc_dup": CCC_DUP, "ba_dup_z": BA_DUP_Z},
           "n_channels": len(names), "channels": names,
           "pairs": pairs,
           "summary": {"n_pairs": len(pairs), "n_duplicate_pairs": len(dups),
                       "duplicates": dups,
                       "max_independent_set_hint": _greedy_independent(names, pairs)},
           "meta": meta}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)
    return out


def _greedy_independent(names: list[str], pairs: dict) -> list[str]:
    """Жадный набор не-дублей (порядок лексикографический ⇒ детерминированно). Это НЕ «число
    независимых каналов» (жадность не оптимальна), а нижняя оценка — чтобы «сколько каналов у
    вопроса» в §2 считалось по матрице, а не по пальцам.
    Ключи пар строит `combinations(sorted(names))`, поэтому для k<nm ключ всегда f"{k}||{nm}"."""
    keep: list[str] = []
    for nm in names:
        dup = any(pairs.get(f"{k}||{nm}", {}).get("class") == "DUPLICATE" for k in keep)
        if not dup:
            keep.append(nm)
    return keep
