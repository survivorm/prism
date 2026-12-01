#!/usr/bin/env python3
"""AT8_5_AUDIT (T8.3-audit): перепроверка машины CE-локализации — disk-only.

ТЗ: docs/dynamic/TZ_AT8_5_AUDIT.md (r2, exploratory, вердикт не выдаёт).
Машина: at8_5_audit-r2. Форвардов: 0; оба стора read-only.

Матрицы берутся из build() самих машин (AT8_5, AT8_5b), чтобы аудит мерил РОВНО те
величины, что и вердиктные прогоны, а не их пересказ.

Выход: results/AT8/AT8_5_audit.json + AT8_5_audit_manifest.json
Лог:   logs/AT8/AT8_5_audit_run.log (маркер AT8_5_AUDIT_DONE)

* §4/§5 — `log_md5`, `peak_rss_mb`, sha claim'ов/кода/ТЗ обеих машин +
  `claim_tz_matches_committed`, `G_claim_script`, `G_order`, `G_zero`, `G_repro`
  в ДОЧЕРНЕМ процессе (`subprocess`), собственный `init_trackio` с присваиванием.

Гигиена кода (по AGENTS.md п.1/п.9):
* вся нуль-статистика (§2B/§2C/§2E/§2F) считается на нуль-матрице ТОЙ ЖЕ свёрткой,
  ТОЙ ЖЕ зоной, ТОЙ ЖЕ дозой и ПОДМНОЖЕСТВОМ ДОКОВ той же стороны — см. `stat_block`
  (shape-ассерт) и смоук `theta_parity` (проверка числами, не глазами);
* ни одного мёртвого параметра/вычисления; все ветки (silhouette при k=2..4 и
  вырожденном кластере, fcluster на идентичных профилях, spearmanr на константе,
  dip/BC при нулевой дисперсии) исполнимы и покрыты смоуком;
* артефакт — только JSON-типы (см. `find_non_json` + явные None-guard'ы).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "at8"))
from artifact_io import dump_json_atomic  # noqa: E402
import AT8_5 as A5  # noqa: E402
import AT8_5b as B5  # noqa: E402

MACHINE = "at8_5_audit-r2"
SUBREV = "r3"
SEED = 0
# ТЗ §2E (r2): нуль-калибровка E2/E5 идёт на ОТДЕЛЬНОМ seed, не на SEED перестановок
# блоков B/C/F (иначе «нулевой ансамбль» и «нуль клетки» не независимы).
NULL_SEED = 12345

# --- правила, зафиксированные ДО счёта (ТЗ §3) -------------------------------
REPRO_B = 4          # срез зоны для G_repro (обязан входить в B_EDGES — блок B его пишет)
B_EDGES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 31, 32)   # ТЗ §2B.1 + 31/32 (уточ. 1)
DEGENERATE_B = (1,)      # ТЗ §2B.1: θ на одной позиции — клетка помечена degenerate=true
C_GRID = (24, 28, 32, 36, 48)   # ТЗ §2B.2: свип ХВОСТОВОЙ границы, окно [c, 96]
assert REPRO_B in B_EDGES, "G_repro пересчитывает срез b=4 — он обязан быть в списке границ"
THRESHOLD_SEEDS = tuple(range(10))
ALPHA = 0.05
BOOT_CI_SEED = 0         # ТЗ §2C.4: bootstrap-CI для mean/median (B=N_BOOT, seed 0)
# --- нуль-калибровка E2/E5 (ТЗ §2E, r2) -------------------------------------
# СТОП-правило: 200 ансамблей; если замер на машине даёт > 90 с на блок E2-нуль,
# число снижается ДО прогона и фиксируется здесь + в артефакте (n_null_ensembles).
# Замер (2026-12-03, этот файл, 32 дока × 65 позиций, bootstrap+linkage+силуэт):
# 200 ансамблей = 3.9 с ⇒ 200 оставлено (см. docs/dynamic/AT8_5_AUDIT_CODE_REPORT.md).
N_NULL_ENSEMBLES = 200
E5_NULL_BOOT = 2000      # к-во bootstrap-нулей для BC/centre (коэффициент — дёшево)
# --- правило H1–H6 (ТЗ §2E, дословно; пороги — только константами) -----------
H1_ALPHA = 0.05          # «p<0.05 хотя бы в одном обратном домене»
H3_RHO_MAX = 0.20        # H3: |ρ(ΔT,ΔS)| < 0.2
H4_RHO_MAX = 0.20        # H4: |ρ(Z1,Z3)| < 0.2
H5_BC_MIN = 0.555        # H5: BC > 0.555 (порог Сарле 5/9)
H5_CENTRE_MAX = 0.25     # H5: frac_center < 0.25
H6_ALL_NEG_MAX = 0.80    # H6: доля «все 4 отрицательны» < 0.8
H6_FEW_NEG_MIN = 0.20    # H6: доля «≤1/4 отрицательных» ≥ 0.2
SUM_H_MIXED_MIN = 3      # ΣH ≥ 3 → MIXED
SUM_H_SINGLE_MAX = 1     # ΣH ≤ 1 → SINGLE_PHENOMENON, иначе INCONCLUSIVE
# E2: длина окна профиля. 65 = первые 65 позиций d (d ∈ [0,64]): (a) минимальный
# d_com по пулу = 96, т.е. ВСЕ 32 дока несут все 65 позиций (проверяется assert'ом
# в block_E, а не «на глаз»); (b) окно накрывает Z1∪Z2 (0..31) и первую треть
# Z3 (32..64), не доходя до правого края носителя, где индекс d у доков разного
# T выравнивается по-разному. Числа публикуются в артефакте (E2_dose, E2_profile_len),
# чтобы срез не был «магическим».
E2_DOSE = 16
E2_PROFILE_LEN = 65
C_WINDOW_HI = 96           # ТЗ §2B.2: окно хвоста [c, 96] (d_com обеих машин = 96)
SHAPE_PERM = 200           # перестановок на референс «форма кластеров = шум»
#

OUT = os.path.join(ROOT, "results", "AT8", "AT8_5_audit.json")
MANIFEST = os.path.join(ROOT, "results", "AT8", "AT8_5_audit_manifest.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_5_audit_run.log")
TZ = os.path.join(ROOT, "docs", "dynamic", "TZ_AT8_5_AUDIT.md")
STORE3 = A5.STORE
STORE4 = B5.STORE
CLAIM5 = os.path.join(ROOT, "results", "AT8", "AT8_5_CE_LOCALIZATION.json")
CLAIM5B = os.path.join(ROOT, "results", "AT8", "AT8_5b_CE_LOCALIZATION.json")

_t0 = time.time()
_LOG_PATH = LOG          # подменяется в main() для dev/смоук-прогонов
HARD_GATES = ("G_sha", "G_units", "G_units_struct", "G_claim_script", "G_repro",
              "G_order", "G_zero", "G_nan")


def logline(msg):
    line = f"[{time.time() - _t0:7.1f}s] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
    with open(_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------- trackio ------------------------------------
RUN_NAME = f"expAT8_5_audit_{SUBREV}"


def init_trackio():
    """ТЗ §4 (r2): собственный init — `tr = trackio.init(...)` с ПРИСВАИВАНИЕМ.

    В машинах (AT8_5/AT8_5b) результат trackio.init не присваивается ⇒ трекер —
    тихий no-op (RM9 предыдущего ревью); сюда копия из машин не переносится.
    Возвращает объект Run (или None, если trackio недоступен — прогон не падает).
    """
    try:
        import trackio
        try:
            with open(_LOG_PATH, "rb") as f:
                md5 = hashlib.md5(f.read()).hexdigest()
        except OSError:
            md5 = None
        cfg0 = {"started_at": datetime.now(timezone.utc).isoformat(),
                "device": "cpu", "model": "at8_3+at8_4 stores (reanalysis)",
                "log": os.path.relpath(_LOG_PATH, ROOT), "md5": md5,
                "revision": SUBREV, "script_sha": sha256_file(__file__),
                "seed": SEED, "null_seed": NULL_SEED}
        tr = trackio.init(project="prism", name=RUN_NAME, config=cfg0)
        tr.log(cfg0, step=0)
        return tr
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: init недоступен ({e}) — продолжаю без trackio")
        return None


def tstage(tr, name):
    """Крупный этап A–G: step = wall-секунды от старта (AGENTS, трекинг времени)."""
    if tr is not None:
        try:
            tr.log({"stage": name, "stage_s": round(time.time() - _t0, 1)},
                   step=round(time.time() - _t0, 1))
        except Exception:  # noqa: BLE001
            pass


def finish_trackio(tr, status):
    """Финальная точка со статусом (ok|crash|gate_fail) — вызывается из finally."""
    if tr is not None:
        try:
            tr.log({"finished_at": datetime.now(timezone.utc).isoformat(),
                    "status": status,
                    "duration_s": round(time.time() - _t0, 1)},
                   step=round(time.time() - _t0, 1))
            tr.finish()
        except Exception:  # noqa: BLE001
            pass


# --------------------------- конфигураций прибора ----------------------------
def cfg_from_import():
    """Все числовые константы — импортом из AT8_5/AT8_5b (не из текста ТЗ)."""
    assert int(A5.N_PERM) == int(B5.N_PERM), (A5.N_PERM, B5.N_PERM)
    return SimpleNamespace(
        doses=tuple(A5.DOSES),
        zones_5={k: tuple(v) for k, v in A5.ZONES.items()},
        zones_b={k: tuple(v) for k, v in B5.ZONES.items()},
        min_cons_5=int(A5.MIN_CONS), min_cons_b=int(B5.MIN_CONS),
        min_doses_5=int(A5.MIN_DOSES), min_doses_b=int(B5.MIN_DOSES),
        n_perm=int(A5.N_PERM), seed=SEED, null_seed=NULL_SEED,
        b_edges=tuple(B_EDGES), degenerate_b=tuple(DEGENERATE_B),
        c_grid=tuple(C_GRID), threshold_seeds=tuple(THRESHOLD_SEEDS),
        repro_b=int(REPRO_B), boot_ci_seed=BOOT_CI_SEED,
        e2_dose=int(E2_DOSE), e2_profile_len=int(E2_PROFILE_LEN),
        c_window_hi=int(C_WINDOW_HI),
        alpha=float(ALPHA), shape_perm=int(SHAPE_PERM),
        n_null_ensembles=int(N_NULL_ENSEMBLES), e5_null_boot=int(E5_NULL_BOOT),
        h1_alpha=float(H1_ALPHA), h3_rho_max=float(H3_RHO_MAX),
        h4_rho_max=float(H4_RHO_MAX), h5_bc_min=float(H5_BC_MIN),
        h5_centre_max=float(H5_CENTRE_MAX), h6_all_neg_max=float(H6_ALL_NEG_MAX),
        h6_few_neg_min=float(H6_FEW_NEG_MIN),
        sum_h_mixed_min=int(SUM_H_MIXED_MIN), sum_h_single_max=int(SUM_H_SINGLE_MAX),
    )


CFG = cfg_from_import()


# ------------------------------ JSON-безопасность ---------------------------
def jnum(x):
    """numpy/float → JSON float; не-конечное/не-число → None."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def find_non_json(obj, path="$"):
    """Пути объектов, которые json.dump(allow_nan=False) не примет (проверка ДО дампа)."""
    bad = []
    if obj is None or isinstance(obj, (str, bool, int)):
        return bad
    if isinstance(obj, np.bool_) or isinstance(obj, np.integer):
        return [f"{path}: не-JSON тип {type(obj).__name__}"]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return [] if math.isfinite(v) else [f"{path}: не-конечный float {v!r}"]
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                bad.append(f"{path}: не-JSON ключ {k!r} ({type(k).__name__})")
            bad.extend(find_non_json(v, f"{path}.{k}"))
        return bad
    if isinstance(obj, (list, tuple)):
        if isinstance(obj, tuple):
            bad.append(f"{path}: tuple вместо list ({type(obj).__name__})")
        for i, v in enumerate(obj):
            bad.extend(find_non_json(v, f"{path}[{i}]"))
        return bad
    if isinstance(obj, np.ndarray):
        return [f"{path}: ndarray вместо list"]
    bad.append(f"{path}: не-JSON тип {type(obj).__name__}")
    return bad


def deep_diff(a, b, path="$"):
    """Бит-сравнение двух вложенных структур (для G_repro): список расхождений."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: ключ есть только в одной копии")
            else:
                out.extend(deep_diff(a[k], b[k], f"{path}.{k}"))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: длина {len(a)} != {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(deep_diff(x, y, f"{path}[{i}]"))
        return out
    if isinstance(a, float) and isinstance(b, float):
        if a != b or (a == 0.0 and math.copysign(1, a) != math.copysign(1, b)):
            return [f"{path}: {a!r} != {b!r}"]
        return out
    if a != b:
        return [f"{path}: {a!r} != {b!r}"]
    return out


# --------------------------- свёртки по d внутри зоны ------------------------
def _trimmed(x, frac=0.10):
    x = np.sort(np.asarray(x, dtype="float64"))
    k = int(np.floor(len(x) * frac))
    core = x[k:len(x) - k] if len(x) - 2 * k > 0 else x
    return float(core.mean())


def _winsor(x, frac=0.05):
    x = np.asarray(x, dtype="float64")
    lo, hi = np.percentile(x, [100 * frac, 100 * (1 - frac)])
    return float(np.clip(x, lo, hi).mean())


def _decay_w(x):
    x = np.asarray(x, dtype="float64")
    w = 1.0 / (1.0 + np.arange(x.size, dtype="float64"))
    return float(np.sum(x * w) / np.sum(w))


AGGS = {
    "mean": lambda x: float(np.mean(x)),
    "median": lambda x: float(np.median(x)),
    "trimmed10": _trimmed,
    "winsor5": _winsor,
    # w_decay: веса w_d ∝ 1/(1+d), НОРМИРОВАННЫЕ, d — от границы зоны (ТЗ §2C.1,
    # операционализация ревью B3: это именно взвешенное среднее, а не среднее по log-осям).
    "w_decay": _decay_w,
    # mean_abs знак не сохраняет → знаковый тест на нём вырожден (k=n). По ТЗ §2C.2 (r2)
    # это magnitude-канал: mean|Δ| против p95(mean|N|) БЕЗ знакового теста (AGGS_MAGNITUDE).
    "mean_abs": lambda x: float(np.mean(np.abs(x))),
}
# знаковый канал (входит в выводы/метки) и magnitude-канал (в вывод НЕ входит) — ТЗ §2C
SIGN_AGGS = ("mean", "median", "trimmed10", "winsor5", "w_decay")
AGGS_MAGNITUDE = ("mean_abs",)
assert set(SIGN_AGGS) | set(AGGS_MAGNITUDE) == set(AGGS), "все свёртки разложены по каналам"


def per_rows(rows, lo, hi, agg="mean"):
    """Свёртка по позициям [lo, hi] для произвольного списка строк-доков (rz/pos-ряды)."""
    X = np.asarray(rows, dtype="float64")
    f = AGGS[agg]
    if X.ndim != 2:
        raise ValueError(f"per_rows: не матрица: {X.shape}")
    if not (0 <= lo <= hi < X.shape[1]):
        raise ValueError(f"per_rows: окно [{lo},{hi}] вне носителя 0..{X.shape[1] - 1}")
    return np.asarray([f(X[i, lo:hi + 1]) for i in range(X.shape[0])], dtype="float64")


def per_doc(mats, n, lo, hi, agg="mean"):
    """Свёртка по позициям зоны [lo, hi] внутри каждого дока → вектор по докам.

    mats[n] — строки в порядке a["docs"]; тот же вектор вызывается и для нуль-матрицы
    (одна и та же свёртка/зона/доза — требование AGENTS п.1).
    """
    rows = mats[n] if isinstance(mats, dict) else mats
    return per_rows(rows, lo, hi, agg)


def theta_of(vals, cfg, seed=None):
    """θ = p95 |mean_i(π_i·v_i)| на нуль-векторе ТОЙ ЖЕ свёртки (A5.flip_null_p95)."""
    return A5.flip_null_p95(np.asarray(vals, dtype="float64"),
                            n_perm=cfg.n_perm,
                            seed=cfg.seed if seed is None else int(seed))


def stat_block(vals, null_vals=None, cfg=CFG, seed=None):
    """k/n/p знакового теста + mean/sd/median (+ θ и pass_abs на нуль-векторе).

    Ассерт формы: нуль-вектор обязан быть попарно сопоставлен основному (те же доки,
    та же доза, та же зона, та же свёртка) — иначе θ смещает сравнение (AGENTS п.1).
    """
    v = np.asarray(vals, dtype="float64")
    st = A5.sign_test(v)
    out = dict(k=int(st["k"]), n=int(st["n"]), p=float(st["p"]),
               n_docs=int(v.size),
               mean=jnum(v.mean() if v.size else None),
               sd=jnum(np.std(v, ddof=1)) if v.size >= 2 else None,
               median=jnum(np.median(v)) if v.size else None)
    if null_vals is not None:
        nv = np.asarray(null_vals, dtype="float64")
        if nv.shape != v.shape:
            raise ValueError(f"stat_block: форма нуль-вектора {nv.shape} != {v.shape}")
        th = theta_of(nv, cfg, seed=seed)
        out["theta"] = jnum(th)
        out["pass_abs"] = bool(abs(out["mean"]) >= th) if out["mean"] is not None else None
    return out


def rho_safe(x, y):
    """Спирмен с guard'ами: константный вектор/короткий/NaN → None (ТЗ §2E)."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if x.size < 3 or x.size != y.size:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None
    r = stats.spearmanr(x, y).statistic
    return jnum(r)


def spearman_profile_matrix(P):
    """Матрица попарного Спирмена строк P (векторизованно: ранги → Пирсон).

    Тот же результат, что `rho_safe` по всем парам (проверка — в смоуке), но за один
    проход: нуль-ансамбли E2 требуют 200 матриц 32×32, поштучный spearmanr дал бы
    ~0.5 с на ансамбль (≈100 с на блок). Константная строка (ранг-дисперсия 0) →
    0.0 вне диагонали, как и rho_safe→None→0.0 в block_E.
    """
    P = np.asarray(P, dtype="float64")
    n = P.shape[0]
    R = stats.rankdata(P, axis=1)
    ok = np.isfinite(R).all(axis=1) & (R.std(axis=1) > 0)
    Rc = R - R.mean(axis=1, keepdims=True)
    den = np.linalg.norm(Rc, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = np.where(den > 0, Rc / np.maximum(den, 1e-300), 0.0)
    S = Z @ Z.T
    S = np.where(np.isfinite(S), S, 0.0)
    bad = ~ok
    S[bad, :] = 0.0
    S[:, bad] = 0.0
    np.fill_diagonal(S, 1.0)
    return np.clip(S, -1.0, 1.0)[:n, :n]


# ------------------------------- силуэт / кластеры ---------------------------
def cos_dist_profiles(P):
    """P: [n, d] центрированные профили → косинусные расстояния [n, n] (ТЗ §3)."""
    P = np.asarray(P, dtype="float64")
    N = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    D = 1.0 - N @ N.T
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, 2.0)


def silhouette(D, labels):
    """Средний силуэт; None — если k<2 или кластеров меньше двух (ветка покрыта смоуком)."""
    labels = np.asarray(labels)
    labs = np.unique(labels)
    if labels.size != D.shape[0] or len(labs) < 2 or len(labs) >= D.shape[0]:
        return None
    s = []
    for i in range(D.shape[0]):
        own = labels == labels[i]
        own[i] = False
        if not own.any():                      # кластер из 1 документа: a не определён
            s.append(0.0)
            continue
        a = float(D[i, own].mean())
        b = min(float(D[i, labels == lab].mean()) for lab in labs if lab != labels[i])
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return jnum(np.mean(s))


def cluster_pipeline(P, ks=(2, 3, 4)):
    """Один пайплайн профиля: Спирмен → linkage (average) на косинусной метрике → силуэт.

    ТЗ §2E2 (r2): `k_best` — по максимуму силуэта среди k∈{2,3,4} при условии
    `sil > sil_null95`; иначе `k_best = 1`. Поэтому здесь публикуется `best_k_raw`
    (сырой аргмакс, 1 если силуэт не определён ни при каком k) и `sil_max`, а
    приёмку по нулю делает `block_E` (`structure_accepted`). Порог-константа
    r1 (SI_MIN_SILHOUETTE=0.10) из правила убран: r2 калибрует шкалу по нулю.
    Идентичные профили → все расстояния 0 → один кластер → silhouette None.
    """
    P = np.asarray(P, dtype="float64")
    S = spearman_profile_matrix(P)              # шаг «Спирмен» того же пайплайна
    Pc = P - P.mean(axis=1, keepdims=True)
    D = cos_dist_profiles(Pc)
    Z = linkage(squareform(D, checks=False), method="average")
    sil, labs = {}, {}
    for k in ks:
        lab = fcluster(Z, k, criterion="maxclust")
        labs[k] = lab
        sil[k] = silhouette(D, lab)
    scored = {k: (sil[k] if sil[k] is not None else -np.inf) for k in ks}
    best_k = max(scored, key=lambda k: scored[k])
    if not np.isfinite(scored[best_k]):          # силуэт не определён ни при каком k
        best_k = 1
    sil_max = None if best_k == 1 else scored[best_k]
    return dict(silhouette={str(k): sil[k] for k in ks},
                best_k_raw=int(best_k),
                sil_max=jnum(sil_max),
                spearman_abs_median=jnum(float(np.median(np.abs(
                    S[np.triu_indices(S.shape[0], 1)])))) if S.shape[0] >= 2 else None,
                labels=None if best_k == 1 else [int(x) for x in labs[best_k]],
                si_rule=(f"max силуэта по k∈{ks} (best_k_raw); приёмка — только если "
                         "sil_max > sil_null95 (нулевой ансамбль, ТЗ §2E2), иначе k_best=1"))


def bimodality_coef(x):
    """SAR-коэффициент бимодальности (Sarle): BC = (g² + 1) / (b₂ + 3(n−1)²/((n−2)(n−3))),
    где b₂ — ИЗБЫТОЧНЫЙ (Fisher) коэффициент. Конвенция важна: uniform даёт BC≈0.4286,
    порог 0.555 — на этой шкале. None — n<4, нулевая дисперсия, не-число."""
    x = np.asarray(x, dtype="float64")
    if x.size < 4 or not np.all(np.isfinite(x)):
        return None
    if np.all(x == x[0]):
        return None
    g = jnum(stats.skew(x))
    k = jnum(stats.kurtosis(x, fisher=True))   # избыточная, не «сырая»
    if g is None or k is None:
        return None
    denom = k + 3.0 * (x.size - 1) ** 2 / ((x.size - 2) * (x.size - 3))
    if not math.isfinite(denom) or denom <= 0.0:
        return None
    return jnum((g ** 2 + 1.0) / denom)


def shape_moments(vec, frac_sd=0.3):
    """Один и тот же код для эффекта и для нуля (ТЗ §2E5): BC + «доля в центре».

    frac_center = доля |x| < frac_sd·sd (по ТЗ — «доля в центре (|x| < 0.3·sd)»).
    """
    v = np.asarray(vec, dtype="float64")
    sd = jnum(np.std(v, ddof=1)) if v.size >= 2 else None
    return dict(bc=bimodality_coef(v),
                frac_center=(jnum(float(np.mean(np.abs(v) < frac_sd * sd)))
                             if (sd is not None and sd > 0) else None),
                frac_sd=float(frac_sd), sd=sd,
                n=int(v.size),
                n_pos=int(np.sum(v > 0)), n_neg=int(np.sum(v < 0)),
                n_zero=int(np.sum(v == 0)),
                hist10=[int(x) for x in np.histogram(v, bins=10)[0]])


def null_ensemble_calibration(PN, n_ens, ks=(2, 3, 4), seed=NULL_SEED):
    """E2, нуль-калибровка (ТЗ §2E2 r2): `n_ens` ансамблей нуль-профилей тем ЖЕ пайплайном.

    Ансамбль = bootstrap с возвращением из строк N-матрицы (той же дозы, того же
    размера и той же длины профиля, что и ряд эффекта) → `cluster_pipeline` (Спирмен →
    average-linkage на косинусной метрике → силуэт) → статистика ансамбля = max силуэта
    по k∈{2,3,4}. `sil_null95` = 95-й перцентиль этой статистики (макс-статистика
    удерживает и мультипликативность по k). Публikuется и по-k вариант (95-й перцентиль
    силуэта при фиксированном k) — как вторая, более слабая колонка.
    """
    PN = np.asarray(PN, dtype="float64")
    n_docs = PN.shape[0]
    rng = np.random.default_rng(int(seed))
    maxs, per_k, dups = [], {str(k): [] for k in ks}, []
    for _ in range(int(n_ens)):
        idx = rng.integers(0, n_docs, size=n_docs)
        cl = cluster_pipeline(PN[idx], ks=ks)
        vals = [cl["silhouette"][str(k)] for k in ks if cl["silhouette"][str(k)] is not None]
        if vals:
            maxs.append(max(vals))
        for k in ks:
            if cl["silhouette"][str(k)] is not None:
                per_k[str(k)].append(cl["silhouette"][str(k)])
        dups.append(int(n_docs - len(set(idx.tolist()))))
    p95 = lambda a: jnum(float(np.percentile(a, 95))) if a else None   # noqa: E731
    return dict(n_null_ensembles=int(n_ens),
                null_seed=int(seed),
                sil_null95=p95(maxs),
                sil_null95_by_k={k: p95(v) for k, v in per_k.items()},
                sil_null_median=p95(maxs) if not maxs else jnum(float(np.median(maxs))),
                sil_null_max=p95(maxs) if not maxs else jnum(float(np.max(maxs))),
                n_ensembles_defined=int(len(maxs)),
                n_ensembles_no_silhouette=int(int(n_ens) - len(maxs)),
                # r3: сырая нуль-выборка публикуется ЦЕЛИКОМ, чтобы p95 пересчитывался
                # из артефакта (дефект r2: sil_null95 был непроверяем — ревью R2a п.1)
                sil_null_sample=[jnum(float(x)) for x in maxs],
                sil_null_sample_rule="max силуэта по k на ансамбль; p95 от этого вектора "
                                     "= sil_null95 (пересчёт numpy.percentile(sample,95))",
                mean_duplicate_rows=jnum(float(np.mean(dups))) if dups else None,
                ensemble_rule=(f"bootstrap с возвращением {n_docs} строк из {n_docs} строк "
                               "N-матрицы той же дозы/длины профиля; пайплайн идентичен "
                               "наблюдаемому (cluster_pipeline); статистика ансамбля — "
                               "max силуэта по k; повторные строки внутри ансамбля "
                               "(mean_duplicate_rows) задирают sil_null95 вверх, т.е. "
                               "калибровка консервативна"),
                )


def e5_null_calibration(vec, n_boot, seed=NULL_SEED, frac_sd=0.3):
    """E5, нуль-калибровка (ТЗ §2E5 r2): bootstrap того же нуль-вектора по докам.

    Вход — per-doc вектор НУЛЯ той же дозы/зоны/свёртки; выход — `bc_null95` и
    `centre_null` (95-е перцентили BC и «доли в центре»), т.е. те же величины, что
    публикуются для эффекта, но с нулевым масштабом (без них BC=0.9 ничего не значит).
    """
    v = np.asarray(vec, dtype="float64")
    rng = np.random.default_rng(int(seed))
    bcs, cents = [], []
    for _ in range(int(n_boot)):
        m = shape_moments(v[rng.integers(0, v.size, size=v.size)], frac_sd=frac_sd)
        if m["bc"] is not None:
            bcs.append(m["bc"])
        if m["frac_center"] is not None:
            cents.append(m["frac_center"])
    p95 = lambda a: jnum(float(np.percentile(a, 95))) if a else None   # noqa: E731
    return dict(n_boot=int(n_boot), null_seed=int(seed),
                bc_null95=p95(bcs), centre_null=p95(cents),
                bc_null_median=jnum(float(np.median(bcs))) if bcs else None,
                centre_null_median=jnum(float(np.median(cents))) if cents else None,
                n_defined=int(len(bcs)),
                # r3: сырые bootstrap-выборки — p95 обеих величин пересчитывается
                # из артефакта, а не принимается на веру (ревью R2a п.2)
                bc_null_sample=[jnum(float(x)) for x in bcs],
                centre_null_sample=[jnum(float(x)) for x in cents],
                bc_null_sample_rule="numpy.percentile(bc_null_sample, 95) = bc_null95",
                rule=(f"bootstrap с возвращением {v.size} значений нуль-вектора "
                      f"(per-doc свёртка нуля той же дозы/зоны), {n_boot} повторов, "
                      "seed отдельный (NULL_SEED)"))


def magnitude_block(vals, null_vals):
    """Magnitude-канал (ТЗ §2C.2 r2): mean|Δ| против p95(mean|N|) БЕЗ знакового теста.

    per-doc свёртка mean|Δ| ≥ 0 ⇒ знаковый тест против 0 тривиален (k=n) и θ от
    знаковой перестановки положительных величин теряет смысл — поэтому здесь нет ни
    k/n, ни p, ни θ: только сравнение величины с верхним перцентилем того же нуля.
    В summary/метки этот канал не входит (гейт G_zero).
    """
    v = np.asarray(vals, dtype="float64")
    nv = np.asarray(null_vals, dtype="float64")
    if nv.shape != v.shape:
        raise ValueError(f"magnitude_block: форма нуля {nv.shape} != {v.shape}")
    p95 = jnum(float(np.percentile(nv, 95))) if nv.size else None
    m = jnum(v.mean()) if v.size else None
    return dict(channel="magnitude", sign_blind=True, sign_test_applied=False,
                theta_applied=False,
                mean_abs=m, n_docs=int(v.size),
                null_mean_abs_p95=p95,
                exceed_null_p95=(bool(m >= p95) if (m is not None and p95 is not None)
                                 else None),
                null_mean_abs_median=jnum(float(np.median(nv))) if nv.size else None,
                note=("пер-док свёртка |Δ| неотрицательна ⇒ sign-test тривиален; "
                      "публикуется только величина против p95 того же нуля (ТЗ §2C.2)"))


def d_star_of(profile, theta, min_cons, d_com):
    """d* = определения AT8_5b.compute: первое d, где MIN_CONS подряд |Δ̄(d)| < θ."""
    below = np.abs(np.asarray(profile, dtype="float64")) < float(theta)
    for d in range(int(d_com) + 1):
        win = below[d:min(d + int(min_cons), int(d_com) + 1)]
        if win.size == int(min_cons) and bool(win.all()):
            return int(d)
    return None


def group_shape_test(P, labels, lab_a, lab_b, cfg, seed=None):
    """Отличается ли СРЕДНЯЯ ФОРМА двух групп сильнее, чем у случайного разбиения
    того же размера (перестановочный референс — «в пределах шума», ТЗ §2E2)."""
    P = np.asarray(P, dtype="float64")
    labels = np.asarray(labels)
    ia, ib = np.where(labels == lab_a)[0], np.where(labels == lab_b)[0]
    if ia.size < 2 or ib.size < 2:
        return dict(n_a=int(ia.size), n_b=int(ib.size), observed=None,
                    perm_p95=None, p_value=None,
                    note="группа < 2 документов — сравнение формы невозможно")

    def rel_diff(ga, gb):
        a, b = P[ga].mean(axis=0), P[gb].mean(axis=0)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return None
        return float(np.linalg.norm(a / na - b / nb))

    obs = rel_diff(ia, ib)
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    pool = np.concatenate([ia, ib])
    perms = []
    for _ in range(cfg.shape_perm):
        sh = rng.permutation(pool)
        v = rel_diff(sh[:ia.size], sh[ia.size:])
        if v is not None:
            perms.append(v)
    if obs is None or not perms:
        return dict(n_a=int(ia.size), n_b=int(ib.size), observed=jnum(obs),
                    perm_p95=None, p_value=None, n_perm=0,
                    note="нулевая форма — перестановочный референс не определён")
    perms = np.asarray(perms)
    return dict(n_a=int(ia.size), n_b=int(ib.size), observed=jnum(obs),
                perm_p95=jnum(np.percentile(perms, 95)),
                p_value=jnum((1 + sum(1 for v in perms if v >= obs)) /
                             (len(perms) + 1)),
                n_perm=int(len(perms)))


# --------------------------------- данные -----------------------------------
def _reorder(mats, order_from, docs, doses):
    """Переставить строки матриц из порядка стора в порядок `docs` (sorted).

    Нужно потому, что порядок `config.pool` в AT8_4 НЕ совпадает с sorted(geo)
    (проверено: wiki_0..chat_7 против лексикографического), а блоки E/F индексируют
    строки по имени документа.
    """
    perm = [order_from.index(d) for d in docs]
    return {n: np.asarray(mats[n], dtype="float64")[perm] for n in doses}


def _order_info(geo_native, docs, side):
    """ТЗ §2A3/§5 (r2): порядок обхода доков фиксируется ассертом и публикуется.

    Знаковый тест и sign-flip привязывают знаки к ИНДЕКСУ дока, поэтому аудит
    обязан знать, в каком порядке строки пришли из стора и в каком порядке они лежат
    в матрицах. Матрицы после `_reorder` идут в `sorted(geo)` — на это и ставится
    ассерт (порядок нативный ≠ sorted — это факт стора, он публикуется числом).
    """
    native = list(geo_native)
    assert list(docs) == sorted(docs), f"{side}: docs не отсортированы: {docs[:4]}"
    assert sorted(native) == sorted(docs), f"{side}: reorder потерял/добавил документы"
    return dict(side=side,
                geo_native_order=native,
                geo_sorted_order=list(docs),
                native_equals_sorted=bool(native == sorted(native)),
                n_rows=int(len(docs)),
                n_out_of_place=int(sum(1 for a, b in zip(native, sorted(native))
                                        if a != b)),
                row_order_equals_sorted=True,
                note=("матрицы аудита после _reorder идут в sorted(geo); нативный порядок "
                      "стора публикуется, потому что sign-flip привязан к индексу строки"))


def collect_at8_3(cfg=CFG):
    store = json.load(open(STORE3))
    geo, d_com = A5.doc_geometry(store)
    probs = []
    dz, _dzB, nz, rz, _ralt, _rcf, _long = A5.build(store, geo, d_com, probs)
    if probs:
        raise ValueError(f"S2 AT8_3: {probs}")
    docs = sorted(geo)
    order = list(geo.keys())
    # TЗ §2D.4: в AT8_5 своей весовки s_i нет — считаем ту же формулу 5b по стору AT8_3
    si = {}
    for doc, g in geo.items():
        ctrl = np.asarray(store[doc]["series"]["ctrl"]["ce"], dtype="float64")
        ce_c = ctrl[g["cut"] + np.arange(d_com + 1) - 1]
        si[doc] = dict(s_8=float(max(np.mean(ce_c[8:]), 0.05)),
                       s_raw_8=float(np.mean(ce_c[8:])),
                       base_len=int(ce_c[8:].size))
    out = dict(geo=geo, docs=docs, d_com=int(d_com), si=si, rz=np.asarray(rz),
               order=_order_info(geo, docs, "AT8_5_abs"),
               dz=_reorder(dz, order, docs, cfg.doses),
               nz=_reorder(nz, order, docs, cfg.doses))
    for n in cfg.doses:
        assert out["dz"][n].shape == out["nz"][n].shape == (len(docs), d_com + 1)
    return out


def collect_at8_4(cfg=CFG):
    store = json.load(open(STORE4))
    geo, d_com, probs = B5.load_pool(store)
    if probs:
        raise ValueError(f"S2 AT8_4: {probs}")
    dT, dS, nN, rz = B5.build(store, geo, d_com, probs)
    docs = sorted(geo)
    order = list(geo.keys())
    cc = store["conds_ce"]
    si = {}
    for doc, g in geo.items():
        ctrl = np.asarray(cc[B5.key(doc, "ctrl", 0)], dtype="float64")
        ic = g["cut"] + np.arange(d_com + 1) - 1
        ce_c = ctrl[ic]
        si[doc] = dict(s_8=float(max(np.mean(ce_c[8:]), 0.05)),
                       s_32=float(max(np.mean(ce_c[32:]), 0.05)),
                       s_all=float(max(np.mean(ce_c), 0.05)),
                       s_rms=float(max(np.sqrt(np.mean(ce_c ** 2)), 0.05)),
                       s_raw_8=float(np.mean(ce_c[8:])),
                       base_len=int(ce_c[8:].size))
    return dict(store=store, geo=geo, docs=docs, d_com=int(d_com), si=si,
                rz=np.asarray(rz),
                order=_order_info(geo, docs, "AT8_5b_norm"),
                dT=_reorder(dT, order, docs, cfg.doses),
                dS=_reorder(dS, order, docs, cfg.doses),
                nN=_reorder(nN, order, docs, cfg.doses))


# ------------------------------- блок A -------------------------------------
UNITS_NUM_FIELDS = ("zones", "min_cons", "min_doses", "doses", "n_perm")

# ТЗ §2A2 (r2, B1): структурные различия — НЕ импортируемые константы, поэтому
# публикуются строкой «различие → сниппет исходника → script_sha256 файла», а гейт
# G_units_struct проверяет наличие (или отсутствие) сниппета regex-совпадением.
# snippet — ЛИТЕРАЛ исходника (is_regex=false → re.escape); expect="absent" означает,
# что сниппета в этом файле быть не должно (например деления на s_i в AT8_5).
MACHINE_FILES = {"AT8_5": "experiments/at8/AT8_5.py", "AT8_5b": "experiments/at8/AT8_5b.py"}

STRUCTURAL_DIFFS = (
    dict(id="observable",
         claim="наблюдаемая: Δ = loop − fillerA (абс. CE) vs ΔT = (loop − text)/s_i, "
               "ΔS = (loop − shuf)/s_i",
         at8_5=dict(expect="present",
                    snippet='dz[n].append(arr["loop"][idx] - arr["fillerA"][idx])'),
         at8_5b=dict(expect="present",
                     snippet='dT[n].append((arrs["loop"][idx] - arrs["text"][idx]) / s_i)'),
         note="единицы несравнимы: абсолютный CE против нормированного на s_i"),
    dict(id="normalization",
         claim="нормировка s_i = max(mean(ctrl[d∈8..d_com]), 0.05) — в 5b входит во ВСЕ "
               "ряды (ΔT, ΔS, нуль N, позитивный контроль P), в AT8_5 отсутствует",
         at8_5=dict(expect="absent", snippet="/ s_i"),
         at8_5b=dict(expect="present",
                     snippet="s_i = max(float(np.mean(ce_c[8:])), 0.05)"),
         note="s_i считается по ctrl-ряду в той же d-оси (ctrl[cut+d−1]), а не сырым "
              "срезом файла (уточнение ревью B1.3)"),
    dict(id="normalization_null_and_control",
         claim="делением на s_i охвачены нулевой ряд N и позитивный контроль P (5b); в "
               "AT8_5 ни один ряд не делится",
         at8_5=dict(expect="present",   # нормировки НЕТ: ноль = разность без знаменателя
                    snippet='nz[n].append(arr["fillerA"][idx] - arr["fillerB"][idx])'),
         at8_5b=dict(expect="present",
                     snippet='nN[n].append((arrs["text"][idx] - arrs["textB"][idx]) / s_i)'),
         note="отсутствие «/ s_i» в AT8_5 проверяется строкой normalization (expect=absent); "
              "в 5b на s_i делится и позитивный контроль: rz.append((ra[idx16] − ce_c) / s_i)"),
    dict(id="reference",
         claim="референс: fillerA (чужой текст) vs text (знакомый текст); отдельный нуль: "
               "fillerA − fillerB vs text − textB",
         at8_5=dict(expect="present",
                    snippet='nz[n].append(arr["fillerA"][idx] - arr["fillerB"][idx])'),
         at8_5b=dict(expect="present",
                     snippet='rz.append((ra[idx16] - ce_c) / s_i)'),
         note="разные нули ⇒ разные θ: численное сравнение сторон безразмерно запрещено"),
    dict(id="zones",
         claim="зоны: Z1=[0,3], Z2=[4,31] vs Z1=[0,7], Z2=[8,31]",
         at8_5=dict(expect="present",
                    snippet='ZONES = {"Z1": (0, 3), "Z2": (4, 31), "Z3": (32, 96)}'),
         at8_5b=dict(expect="present",
                     snippet='ZONES = {"Z1": (0, 7), "Z2": (8, 31), "Z3": (32, 96)}'),
         note="зоны — одновременно импортируемые константы (G_units) и структурная строка"),
    dict(id="flat_windows_min_cons",
         claim="окна плоскости/затухания: MIN_CONS = 9 (AT8_5) vs 8 (5b), т.е. "
               "flat/down/rel_tail считаются на разных окнах",
         at8_5=dict(expect="present",
                    snippet="a0 = float(np.mean(np.abs(dbar[n][z3lo:z3lo + MIN_CONS])))"),
         at8_5b=dict(expect="present",
                     snippet="a0 = float(np.mean(np.abs(v[z3lo:z3lo + MIN_CONS])))"),
         note="числа MIN_CONS 9/8 проверяются гейтом G_units (импорт)"),
    dict(id="d_star_window_vs_tz",
         claim="d*: код берёт ПОЛНОЕ окно MIN_CONS, а ТЗ формулирует «пересечение "
               "[d,d+8]∩[0,d_com]» — расхождение фиксируется в отчёте",
         at8_5=dict(expect="present", snippet="win = below[d:min(d + MIN_CONS, d_com + 1)]"),
         at8_5b=dict(expect="present", snippet="win = below[d:min(d + MIN_CONS, d_com + 1)]"),
         note="в обеих машинах окно обязано быть полным (win.size == MIN_CONS); блок F "
              "аудита считает d* именно так и сверяет с claim"),
    dict(id="holm_families",
         claim="Holm-семьи: 12 (4 дозы × 3 зоны) vs 24 (2 эстиманда × 4 дозы × 3 зоны) ⇒ "
               "z1/z2/z3 машин, через которые входит ¬z3 в CE_LOCALIZED_FINITE, "
               "machine-dependent",
         at8_5=dict(expect="present", snippet='pvals[f"n{n}|{z}"] = st["p"]'),
         at8_5b=dict(expect="present",
                     snippet='pvals[f"{est_name}|n{n}|{z}"] = st["p"]'),
         note="размер семьи считается из импорта и публикуется в units_diffs_data"),
    dict(id="seam_decay_p_rule",
         claim="seam_decay: в AT8_5 p — знаковая перестановка по парам доков на агрегате "
               "(D1 = |mean a| − |mean b|); в 5b p — sign_test(|per-doc mean Z1| − "
               "|per-doc mean Z2|) при том, что решение берётся по агрегату m1 − m2",
         at8_5=dict(expect="present", snippet="perm = np.abs(pa) - np.abs(pb)"),
         at8_5b=dict(expect="present",
                     snippet="per1 = np.abs([float(np.mean(x[0:8])) for x in dT[n]])"),
         note="обе версии публикуются в блоке B рядом: p_D1 (агрегат, правило AT8_5 r2.2) "
              "и p_D1_persign (модули per-doc), в вывод входит только p_D1 (ТЗ §2B.4)"),
    dict(id="estimands",
         claim="эстиманды: ΔB (fillerB) только в AT8_5; ΔS/ось B только в 5b",
         at8_5=dict(expect="present", snippet='dzB[n].append(arr["loop"][idx] - '
                                             'arr["fillerB"][idx])'),
         at8_5b=dict(expect="present",
                     snippet='dS[n].append((arrs["loop"][idx] - arrs["shuf"][idx]) / s_i)'),
         note="в сторе AT8_3 нет shuf, в сторе AT8_4 нет fillerB — общего эстиманда у "
              "сторон нет"),
    dict(id="report_channels",
         claim="отчётные каналы: report_long (d∈[97,126]) только в AT8_5; "
               "independent_corners (Q5) и two_part — по одному на сторону",
         at8_5=dict(expect="present", snippet="report_long"),
         at8_5b=dict(expect="present", snippet="independent_corners"),
         note="two_part есть только в AT8_5 (проверяется строкой ниже)"),
    dict(id="two_part_only",
         claim="two_part (exploratory/confirmatory метки) — только в AT8_5",
         at8_5=dict(expect="present", snippet="def two_part(res):"),
         at8_5b=dict(expect="absent", snippet="def two_part(res):"),
         note=""),
)


def _snippets_of(file_rel):
    with open(os.path.join(ROOT, file_rel), encoding="utf-8") as f:
        return f.read()


def build_structural_diffs(script_sha=None):
    """Строки A2 + привязка к script_sha256 файла (из claim'а соответствующей машины)."""
    script_sha = script_sha or {}
    rows = []
    for r in STRUCTURAL_DIFFS:
        checks = []
        for key, mach in (("at8_5", "AT8_5"), ("at8_5b", "AT8_5b")):
            c = r[key]
            checks.append(dict(machine=mach, file=MACHINE_FILES[mach],
                               snippet=c["snippet"], is_regex=bool(c.get("is_regex", False)),
                               expect=c["expect"],
                               script_sha256_expected=script_sha.get(mach)))
        rows.append(dict(id=r["id"], claim=r["claim"], note=r.get("note", ""),
                         checks=checks))
    return rows


def units_data_diffs(a3, a4, claims=None, cfg=CFG):
    """Строки A2, которые считаются числами (не сниппетом): доки/домены/sha, Holm-семьи,
    мощность. Всё — из импорта/сторoв/claim'ов, ничего из текста ТЗ."""
    claims = claims or {}
    fam5 = len(cfg.doses) * len(cfg.zones_5)
    famb = 2 * len(cfg.doses) * len(cfg.zones_b)
    dom5 = sorted({g["domain"] for g in a3["geo"].values()})
    domb = sorted({g["domain"] for g in a4["geo"].values()})
    s3c = (claims.get("AT8_5b") or {}).get("s3_common_docs") or {}
    power = {}
    for mach, n in (("AT8_5", len(a3["docs"])), ("AT8_5b", len(a4["docs"]))):
        # k_min — НАИМЕНЬШЕЕ число однонаправленных доков с p<α (двусторонний exact binomial)
        k_min = min(kk for kk in range(n // 2 + 1, n + 1)
                    if stats.binomtest(kk, n, 0.5).pvalue < cfg.alpha)
        power[mach] = dict(n_docs=int(n), min_k_p_lt_alpha=int(k_min),
                           p_at_min_k=jnum(float(stats.binomtest(k_min, n, 0.5).pvalue)),
                           note="знаковый тест по всем документам: минимальный «значимый» "
                                "счёт (мощность порога α)")
    return [
        dict(id="docs_domains",
             claim="доки/домены: 16 (4×4) vs 32 (4×8); общих имён 16, sha совпало 14/16 "
                   "(code_2, code_3)",
             at8_5=dict(n_docs=int(len(a3["docs"])), n_domains=len(dom5), domains=dom5),
             at8_5b=dict(n_docs=int(len(a4["docs"])), n_domains=len(domb), domains=domb,
                         s3_common_docs=s3c),
             source="сторы + claim AT8_5b (s3_common_docs)"),
        dict(id="holm_family_size",
             claim="размер Holm-семьи verdict-ветки (z1/z2/z3 машины)",
             at8_5=dict(family_size=int(fam5)),
             at8_5b=dict(family_size=int(famb)),
             source="import: len(DOSES)×len(ZONES) vs 2×len(DOSES)×len(ZONES)"),
        dict(id="power",
             claim="порог мощности: 15/16 при p=5.19e-4 (AT8_5) vs 29/32 при p=2.56e-6 (5b)",
             at8_5=power["AT8_5"], at8_5b=power["AT8_5b"],
             source="exact binomial (двусторонний) по числу документов стороны"),
    ]


def build_units(a3, a4, cfg=CFG):
    """Таблица «машина → стор → наблюдаемая → единицы → зоны → статистика → порог».

    Всё числовое — строго из импорта (A5.*/B5.*), а не из текста ТЗ: G_units сверяет
    опубликованное обратно с импортом.
    """
    return {
        "AT8_5": dict(
            script=os.path.relpath(A5.__file__, ROOT),
            store=os.path.relpath(STORE3, ROOT),
            machine=f"{A5.MACHINE}/{A5.SUBREV}",
            observable="Δ = ce(loop) − ce(fillerA), абсолютные единицы CE",
            reference="fillerA (чужой текст той же длины)",
            normalization=None, norm_applied_to="нет (единицы — нативный CE)",
            zones={k: [int(x) for x in v] for k, v in cfg.zones_5.items()},
            stat_within="mean по d в зоне",
            agg_across="mean по докам + знаковый тест (exact binomial, двусторонний)",
            null="fillerA − fillerB на тех же позициях; θ = p95 |mean(π·v)| (sign-flip)",
            channel="ce_next_token",
            doses=[int(n) for n in cfg.doses],
            min_cons=int(cfg.min_cons_5), min_doses=int(cfg.min_doses_5),
            n_perm=int(cfg.n_perm), alpha=float(cfg.alpha),
            n_docs=int(len(a3["docs"])), d_com=int(a3["d_com"]),
            d_index="ce[cut_i + 9n + d - 1]"),
        "AT8_5b": dict(
            script=os.path.relpath(B5.__file__, ROOT),
            store=os.path.relpath(STORE4, ROOT),
            machine=f"{B5.MACHINE}/{B5.SUBREV}",
            observable="ΔT = (ce(loop) − ce(text))/s_i; ΔS = (ce(loop) − ce(shuf))/s_i",
            reference="text (знакомый текст)",
            normalization="s_i = max(mean(ctrl[d ∈ 8..d_com]), 0.05)",
            norm_applied_to="ΔT, ΔS, нуль text−textB и позитивный контроль",
            zones={k: [int(x) for x in v] for k, v in cfg.zones_b.items()},
            stat_within="mean по d в зоне",
            agg_across="mean по докам + знаковый тест (exact binomial, двусторонний)",
            null="text − textB на тех же позициях (÷ s_i); θ = p95 |mean(π·v)|",
            channel="ce_next_token",
            doses=[int(n) for n in cfg.doses],
            min_cons=int(cfg.min_cons_b), min_doses=int(cfg.min_doses_b),
            n_perm=int(cfg.n_perm), alpha=float(cfg.alpha),
            n_docs=int(len(a4["docs"])), d_com=int(a4["d_com"]),
            d_index="ce[cut_i + 9n + d - 1]"),
    }


def diff_units(units):
    """Различия двух машин — вычисляются из записей units (не прозой из ТЗ):
    сравниваются ВСЕ поля записей, поэтому новое поле не «забудут» внести в список."""
    a, b = units["AT8_5"], units["AT8_5b"]
    diffs = []
    for f in sorted(set(a) | set(b)):
        va, vb = a.get(f, "<MISSING>"), b.get(f, "<MISSING>")
        if va != vb:
            diffs.append(dict(field=f, at8_5=va, at8_5b=vb,
                              source="import" if f in UNITS_NUM_FIELDS else "code"))
    return diffs


def block_A(a3, a4, cfg=CFG, claims=None, script_sha=None):
    units = build_units(a3, a4, cfg)
    diffs = diff_units(units)
    structural = build_structural_diffs(script_sha)
    data_rows = units_data_diffs(a3, a4, claims, cfg)
    note = ("общая часть приборов — только «mean по d в зоне + знаковый тест по "
            "докам»; наблюдаемая, референс, нормировка, зоны, окна плоскости, правило "
            "seam_decay, Holm-семья и мощность различаются (см. differences, "
            "structural_diffs, units_diffs_data); поэтому численное сравнение AT8_5 и "
            "AT8_5b в аудите не выполняется, сравниваются только знаки/значимости "
            "(ТЗ §2B.5)")
    return dict(units=units, differences=diffs,
                n_differences=int(len(diffs)),
                structural_diffs=structural,
                n_structural_differences=int(len(structural)),
                units_diffs_data=data_rows,
                same_stats_both_sides=bool(
                    units["AT8_5"]["stat_within"] == units["AT8_5b"]["stat_within"]
                    and units["AT8_5"]["agg_across"] == units["AT8_5b"]["agg_across"]),
                note=note)


# ------------------------------- блок B -------------------------------------
def _side(tag, label, mats, null_mats, zones, docs):
    return dict(tag=tag, label=label, mats=mats, null=null_mats, zones=zones,
                docs=docs)


def _d1_pair(lo_w, hi_w, cfg, seed=None):
    """D1 и ДВЕ p-версии рядом (ТЗ §2B.4, лечит класс B1).

    p_D1 — агрегатная знаковая перестановка по парам доков (`seam_decay_test`, правило
    AT8_5 r2.2) — единственная, входящая в вывод; p_D1_persign — знаковый тест по
    модулям per-doc средних (правило AT8_5b) публикуется рядом, но в вывод НЕ входит.
    """
    sdt = A5.seam_decay_test(lo_w, hi_w, n_perm=cfg.n_perm,
                             seed=cfg.seed if seed is None else int(seed))
    persign = A5.sign_test(np.abs(lo_w) - np.abs(hi_w))
    return dict(D1=jnum(sdt["D1"]), D1_p=jnum(sdt["p"]),
                D1_k=int(sdt["k"]), D1_n=int(sdt["n"]),
                D1_rule="p_D1: sign-flip по парам доков на агрегате (AT8_5 r2.2)",
                p_D1_persign=jnum(persign["p"]),
                persign_k=int(persign["k"]), persign_n=int(persign["n"]),
                p_D1_persign_rule=("p_D1_persign: exact-binomial sign_test по "
                                   "|per-doc mean| ближнего окна минус |per-doc mean| "
                                   "дальнего (правило AT8_5b); в вывод не входит"))


def block_B(a3, a4, cfg=CFG, b_edges=None, c_grid=None):
    """Чувствительность к ГРАНИЦАМ зон (ТЗ §2B, r2): свип шва b и свип хвоста c.

    * seam=[0,b−1], far=[b, Z2.hi] — сетка `b_edges` (плюс 31/32), клетка b=1 помечена
      `degenerate=true` (θ на одной позиции — перестановочный шум точечной оценки);
    * tail_sweep — вторая граница, `c_grid` (окно [c, 96]), на которой висит ¬z3;
    * вывод — ВЕКТОР (сторона, b, c): стороны несравнимы по шкале, их согласованность
      публикуется отдельно как Спирмен между рядами D1(b) (`rho_D1_sides`).
    """
    edges_in = tuple(cfg.b_edges if b_edges is None else b_edges)
    c_in = tuple(cfg.c_grid if c_grid is None else c_grid)
    sides = (_side("AT8_5_abs", "AT8_5 (абсолютная CE, loop−fillerA)",
                   a3["dz"], a3["nz"], cfg.zones_5, a3["docs"]),
             _side("AT8_5b_norm", "AT8_5b (ΔT = (loop−text)/s_i)",
                   a4["dT"], a4["nN"], cfg.zones_b, a4["docs"]))
    out = {}
    tail_hi = int(cfg.c_window_hi)
    for s in sides:
        far_hi = int(s["zones"]["Z2"][1])
        z_lo = int(min(v[0] for v in s["zones"].values()))
        if tail_hi > a4["d_com"] or tail_hi > a3["d_com"]:
            raise ValueError(f"B: хвостовое окно [{tail_hi - 72},{tail_hi}] вне носителя "
                             f"(d_com={min(a3['d_com'], a4['d_com'])})")
        edges = {}
        for b in edges_in:
            degenerate = bool(b in tuple(cfg.degenerate_b))
            doses = {}
            for n in cfg.doses:
                lo_w = per_doc(s["mats"], n, 0, b - 1)
                n_lo = per_doc(s["null"], n, 0, b - 1)
                if b > far_hi:
                    doses[str(n)] = dict(seam=stat_block(lo_w, n_lo, cfg), far=None,
                                         D1=None,
                                         note=f"b={b} > Z2.hi={far_hi}: дальнее окно пусто")
                    continue
                hi_w = per_doc(s["mats"], n, b, far_hi)
                n_hi = per_doc(s["null"], n, b, far_hi)
                cell = dict(seam=stat_block(lo_w, n_lo, cfg),
                            far=stat_block(hi_w, n_hi, cfg),
                            window_far=[int(b), far_hi],
                            **_d1_pair(lo_w, hi_w, cfg))
                doses[str(n)] = cell
            edges[str(b)] = dict(
                b=int(b), degenerate=degenerate,
                degenerate_reason=("θ на 1 позиции — перестановочный шум точечной оценки "
                                   "(ТЗ §2B.1)" if degenerate else None),
                seam_window=[z_lo, int(b) - 1],
                n_positions_seam=int(b - z_lo),
                n_positions_far=int(max(far_hi - b + 1, 0)),
                doses=doses)
        tails = {}
        for c in c_in:
            doses = {}
            for n in cfg.doses:
                t_w = per_doc(s["mats"], n, c, tail_hi)
                t_n = per_doc(s["null"], n, c, tail_hi)
                h_w = per_doc(s["mats"], n, 0, c - 1)
                h_n = per_doc(s["null"], n, 0, c - 1)
                doses[str(n)] = dict(
                    tail=stat_block(t_w, t_n, cfg), head=stat_block(h_w, h_n, cfg),
                    window_tail=[int(c), tail_hi], window_head=[0, int(c) - 1],
                    **_d1_pair(h_w, t_w, cfg))
            tails[str(c)] = dict(c=int(c), n_positions_tail=int(tail_hi - c + 1),
                                 doses=doses)
        out[s["tag"]] = dict(label=s["label"], far_window_hi=far_hi,
                             tail_window_hi=tail_hi, n_docs=int(len(s["docs"])),
                             edges=edges, tails=tails)
    # ТЗ §2B.5: согласованность сторон — Спирмен между рядами D1(b) по b (по каждой дозе
    # и по всем дозам сразу). Ряды размерно несопоставимы, поэтому ранговый коэффициент.
    cons = {}
    for n in cfg.doses:
        ra, rb = [], []
        for b in edges_in:
            x = out["AT8_5_abs"]["edges"][str(b)]["doses"][str(n)].get("D1")
            y = out["AT8_5b_norm"]["edges"][str(b)]["doses"][str(n)].get("D1")
            if x is not None and y is not None:
                ra.append(float(x))
                rb.append(float(y))
        cons[str(n)] = dict(rho_D1_sides=rho_safe(ra, rb), n_b_used=int(len(ra)),
                            n_b_total=int(len(edges_in)),
                            b_grid=[int(b) for b in edges_in],
                            D1_row_AT8_5_abs=[jnum(x) for x in ra],
                            D1_row_AT8_5b_norm=[jnum(x) for x in rb])
    ta = [out["AT8_5_abs"]["tails"][str(c)]["doses"][str(cfg.doses[-1])].get("D1")
          for c in c_in]
    tb = [out["AT8_5b_norm"]["tails"][str(c)]["doses"][str(cfg.doses[-1])].get("D1")
          for c in c_in]
    return dict(sides=out,
                tail_sweep=dict(c_grid=[int(c) for c in c_in],
                                tail_window_hi=tail_hi,
                                dose_for_cross_side_rho=int(cfg.doses[-1]),
                                rho_D1_sides_tail=rho_safe(ta, tb),
                                note=("окно хвоста [c, 96] — вторая граница, на которой "
                                      "висит ¬z3 (ТЗ §2B.2); head = [0, c−1]")),
                sides_consistency=dict(
                    rule=("Спирмен между рядами D1(b) двух сторон по сетке b (ранги, т.к. "
                          "шкалы несопоставимы); низкий ρ ≠ «разные явления»: стороны "
                          "меряют разные величины (ТЗ §2B.5)"),
                    per_dose=cons,
                    rho_D1_sides_tail=rho_safe(ta, tb),
                    c_grid=[int(c) for c in c_in]))


# ------------------------------- блок C -------------------------------------
def block_C(a3, a4, cfg=CFG, published=None):
    """Усреднение внутри зоны (ТЗ §2C, r2): знаковый канал + magnitude-канал.

    * знаковый канал (входит в вывод): `mean/median/trimmed10/winsor5/w_decay` — для
      каждой k/n, знаковый p, θ (нуль той же свёрткой/зоной/дозой), mean/sd/median,
      для mean/median ещё bootstrap-CI по докам (§2C.4);
    * magnitude-канал (в вывод НЕ входит): `mean_abs` — mean|Δ| против p95(mean|N|),
      БЕЗ знакового теста (§2C.2); контроль отсутствия в summary — гейт G_zero;
    * дегенераты публикуются явно: на короткой зоне trimmed10 ≡ mean, winsor5 ≡ median
      (`degenerate_aliases` считается числами, а не объявляется текстом).
    """
    sides = (_side("AT8_5_abs", "AT8_5 (абсолютная CE)", a3["dz"], a3["nz"],
                   cfg.zones_5, a3["docs"]),
             _side("AT8_5b_norm", "AT8_5b (ΔT/s_i)", a4["dT"], a4["nN"],
                   cfg.zones_b, a4["docs"]))
    out = {}
    for s in sides:
        zblk, mag, aliases = {}, {}, {}
        for zname, (lo, hi) in s["zones"].items():
            z, alias = {}, {}
            for agg in SIGN_AGGS:
                rec = {}
                for n in cfg.doses:
                    v = per_doc(s["mats"], n, lo, hi, agg)
                    nv = per_doc(s["null"], n, lo, hi, agg)
                    cell = stat_block(v, nv, cfg)
                    if agg in ("mean", "median"):     # ТЗ §2C.4
                        ci = A5.boot_ci(v, np.random.default_rng(cfg.boot_ci_seed),
                                        n_boot=int(A5.N_BOOT))
                        cell["boot_ci"] = dict(lo=jnum(ci["lo"]), hi=jnum(ci["hi"]),
                                               mean=jnum(ci["mean"]),
                                               n_boot=int(A5.N_BOOT),
                                               seed=int(cfg.boot_ci_seed),
                                               unit="bootstrap по докам (не по позициям)")
                    rec[str(n)] = cell
                z[agg] = rec
            for a, b in (("trimmed10", "mean"), ("winsor5", "median")):
                same, maxdiff = [], 0.0
                for n in cfg.doses:
                    xa = per_doc(s["mats"], n, lo, hi, a)
                    xb = per_doc(s["mats"], n, lo, hi, b)
                    dd = float(np.max(np.abs(xa - xb))) if xa.size else 0.0
                    maxdiff = max(maxdiff, dd)
                    scale = max(1.0, float(np.max(np.abs(xb))) if xb.size else 1.0)
                    if dd <= 1e-12 * scale:     # тождество с учётом порядка суммирования
                        same.append(str(n))
                if same:
                    alias[a] = dict(alias_of=b, doses=same,
                                    n_positions=int(hi - lo + 1),
                                    max_abs_diff=jnum(maxdiff),
                                    note=(f"на зоне из {hi - lo + 1} позиций {a} совпадает с "
                                          f"{b} (ТЗ §2C.1: дегенерат публикуется явно, "
                                          "варианты не раздувают знаменатель)"))
            zblk[zname] = z
            aliases[zname] = alias
            mag[zname] = {str(n): magnitude_block(
                per_doc(s["mats"], n, lo, hi, "mean_abs"),
                per_doc(s["null"], n, lo, hi, "mean_abs")) for n in cfg.doses}
        out[s["tag"]] = dict(label=s["label"], zones=zblk,
                             magnitude_channels=mag,
                             degenerate_aliases=aliases,
                             sign_aggs=list(SIGN_AGGS),
                             magnitude_aggs=list(AGGS_MAGNITUDE))
    res = dict(sides=out,
               sign_aggs=list(SIGN_AGGS),
               magnitude_aggs=list(AGGS_MAGNITUDE),
               rule=("знаковый канал — mean/median/trimmed10/winsor5/w_decay (w_d ∝ "
                     "1/(1+d), нормированные, d от границы зоны); mean_abs — "
                     "magnitude-канал без знакового теста; θ везде на нуле той же "
                     "свёртки/зоны/дозы (AGENTS п.1)"))
    res["verdict_tree"] = verdict_by_convolution(a3, a4, cfg, published)
    return res


# ------------------- вердикт-дерево по вариантам свёртки (ТЗ §2C.3) ----------
def res_b_from_mats(dT, dS, nN, rz, agg, cfg=CFG):
    """Собрать res-структуру машины AT8_5b на свёртке `agg` (для B5.decide_A/decide_B).

    Поля res соответствуют `B5.compute`: est-клетки (k/n/p/mean/theta/pass_abs), Holm по
    СВОЕЙ семье варианта (2 эстиманда × дозы × зоны), per_dose (flat/down/up/tail_nonzero/
    d_star/seam_decay) и pos_control. Позиционные величины (a0/a1/θ_pos/d*) берутся из
    агрегированного профиля Δ̄(d) — они от свёртки ВНУТРИ зоны не зависят; всё остальное
    (p, Holm, θ, seam_decay, pos_control) пересчитывается на варианте (ТЗ §2C.3, уточ. 3).
    """
    Z = cfg.zones_b
    est, pvals = {}, {}
    for est_name, mats in (("dT", dT), ("dS", dS)):
        for n in cfg.doses:
            for z, (lo, hi) in Z.items():
                v = per_doc(mats, n, lo, hi, agg)
                nv = per_doc(nN, n, lo, hi, agg)
                st = A5.sign_test(v)
                th = jnum(theta_of(nv, cfg))
                mean = jnum(v.mean())
                est[f"{est_name}|n{n}|{z}"] = dict(
                    k=int(st["k"]), n=int(st["n"]), p=float(st["p"]), mean=mean,
                    agg=str(agg), theta=th,
                    pass_abs=bool(mean is not None and th is not None
                                  and abs(mean) >= th))
                pvals[f"{est_name}|n{n}|{z}"] = float(st["p"])
    holm = {k: float(v) for k, v in A5.holm(pvals).items()}
    per_dose, theta_pos = {}, {}
    for n in cfg.doses:
        rows = np.asarray(dT[n], dtype="float64")
        v = rows.mean(axis=0)                       # позиционный Δ̄(d)
        th_pos = jnum(A5.flip_null_pos_p95(np.asarray(nN[n], dtype="float64"),
                                           n_perm=cfg.n_perm, seed=cfg.seed))
        theta_pos[str(n)] = th_pos
        th3 = est[f"dT|n{n}|Z3"]["theta"]
        z3lo, z3hi = Z["Z3"]
        mc = int(cfg.min_cons_b)
        a0 = float(np.mean(np.abs(v[z3lo:z3lo + mc])))
        a1 = float(np.mean(np.abs(v[z3hi - mc + 1:z3hi + 1])))
        if th3 is not None and a0 >= th3:
            rel = (a1 - a0) / a0
            flat, down, up = abs(rel) <= 0.5, rel <= -0.5, rel >= 0.5
        else:
            rel, flat, down, up = None, False, False, False
        p1 = np.abs(per_doc(dT, n, *Z["Z1"], agg))
        p2 = np.abs(per_doc(dT, n, *Z["Z2"], agg))
        sd = A5.sign_test(p1 - p2)
        m1 = abs(est[f"dT|n{n}|Z1"]["mean"] or 0.0)
        m2 = abs(est[f"dT|n{n}|Z2"]["mean"] or 0.0)
        per_dose[str(n)] = dict(
            theta_z3=th3, a0=jnum(a0), a1=jnum(a1), rel_tail=jnum(rel),
            flat=bool(flat), down=bool(down), up=bool(up),
            tail_nonzero=bool(th3 is not None and a1 >= th3),
            seam_decay=bool(sd["p"] < cfg.alpha and (m1 - m2) > 0),
            seam_decay_p=float(sd["p"]),
            seam_decay_rule="p — sign_test(|per-doc mean Z1| − |per-doc mean Z2|) "
                            "(правило машины 5b), знак — по агрегатам m1 − m2",
            d_star=d_star_of(v, th_pos, mc, int(v.size - 1)))
    pc_p, pos_control = {}, {}
    for z, (lo, hi) in Z.items():
        vv = per_rows(rz, lo, hi, agg)
        st = A5.sign_test(vv)
        pc_p[z] = float(st["p"])
        pos_control[z] = dict(k=int(st["k"]), n=int(vv.size), p=float(st["p"]),
                              mean=jnum(vv.mean()))
    pc_adj = A5.holm(pc_p)
    for z in Z:
        pos_control[z]["holm_p"] = jnum(float(pc_adj[z]))
    pc_pass = bool(any(p < cfg.alpha for p in pc_adj.values())
                   and all((pos_control[z]["mean"] or 0.0) > 0 for z in Z))
    return dict(est=est, holm=holm, per_dose=per_dose, theta_pos=theta_pos,
                pos_control=pos_control, pos_control_pass=pc_pass,
                gate_fail=None, agg=str(agg),
                holm_family_size=int(len(pvals)))


def res_5_from_mats(dz, nz, rz, agg, cfg=CFG):
    """То же для машины AT8_5 (res + A5.decide): семья Holm = дозы × зоны (12 клеток)."""
    Z = cfg.zones_5
    zones, pvals = {}, {}
    for n in cfg.doses:
        for z, (lo, hi) in Z.items():
            v = per_doc(dz, n, lo, hi, agg)
            nv = per_doc(nz, n, lo, hi, agg)
            st = A5.sign_test(v)
            th = jnum(theta_of(nv, cfg))
            mean = jnum(v.mean())
            zones[f"n{n}|{z}"] = dict(k=int(st["k"]), n=int(st["n"]), p=float(st["p"]),
                                      mean=mean, agg=str(agg), theta=th,
                                      pass_abs=bool(mean is not None and th is not None
                                                    and abs(mean) >= th))
            pvals[f"n{n}|{z}"] = float(st["p"])
    holm = {k: float(v) for k, v in A5.holm(pvals).items()}
    per_dose = {}
    for n in cfg.doses:
        v = np.asarray(dz[n], dtype="float64").mean(axis=0)
        th_pos = jnum(A5.flip_null_pos_p95(np.asarray(nz[n], dtype="float64"),
                                          n_perm=cfg.n_perm, seed=cfg.seed))
        th3 = zones[f"n{n}|Z3"]["theta"]
        z3lo, z3hi = Z["Z3"]
        mc = int(cfg.min_cons_5)
        a0 = float(np.mean(np.abs(v[z3lo:z3lo + mc])))
        a1 = float(np.mean(np.abs(v[z3hi - mc + 1:z3hi + 1])))
        if th3 is not None and a0 >= th3:
            rel = (a1 - a0) / a0
            flat, down, up = abs(rel) <= 0.5, rel <= -0.5, rel >= 0.5
        else:
            rel, flat, down, up = None, False, False, False
        pa = per_doc(dz, n, *Z["Z1"], agg)
        pb = per_doc(dz, n, *Z["Z2"], agg)
        sdt = A5.seam_decay_test(pa, pb, n_perm=cfg.n_perm, seed=cfg.seed)
        per_dose[str(n)] = dict(
            theta_z3=th3, a0=jnum(a0), a1=jnum(a1), rel_tail=jnum(rel),
            flat=bool(flat), down=bool(down), up=bool(up),
            tail_nonzero=bool(th3 is not None and a1 >= th3),
            seam_decay=bool(sdt["p"] < cfg.alpha and sdt["D1"] > 0),
            seam_decay_p=float(sdt["p"]),
            seam_decay_rule="p — sign-flip по парам доков на агрегате (правило AT8_5)",
            d_star=d_star_of(v, th_pos, mc, int(v.size - 1)))
    pc_p, pos_control = {}, {}
    for z, (lo, hi) in Z.items():
        vv = per_rows(rz, lo, hi, agg)
        st = A5.sign_test(vv)
        pc_p[z] = float(st["p"])
        pos_control[z] = dict(k=int(st["k"]), n=int(vv.size), p=float(st["p"]),
                              mean=jnum(vv.mean()))
    pc_adj = A5.holm(pc_p)
    for z in Z:
        pos_control[z]["holm_p"] = jnum(float(pc_adj[z]))
    pc_pass = bool(any(p < cfg.alpha for p in pc_adj.values())
                   and all((pos_control[z]["mean"] or 0.0) > 0 for z in Z))
    return dict(zones=zones, holm=holm, per_dose=per_dose, theta_pos={},
                pos_control=pos_control, pos_control_pass=pc_pass,
                gate_fail=None, agg=str(agg), holm_family_size=int(len(pvals)))


def decide_verdict(side, res, published=None):
    """Прогон вердиктного дерева машины на res варианта свёртки (ТЗ §2C.3).

    Если дерево не удаётся исполнить (не хватает полей / машина бросила) — публикуется
    `verdict=None` с явной причиной «не восстанавливается из зонной статистики», а НЕ
    подмена вердикта другой величиной.
    """
    try:
        if side == "AT8_5_abs":
            va, whya = A5.decide(res)
            vb, whyb = None, "у AT8_5 нет оси B (нет эстиманда ΔS)"
            full = va
        else:
            va, whya = B5.decide_A(res)
            vb, whyb = B5.decide_B(res)
            full = f"{va}·{vb}"
        return dict(decide_verdict=full, verdict_A=va, verdict_A_reason=whya,
                    verdict_B=vb, verdict_B_reason=whyb,
                    holm_family_size=int(res.get("holm_family_size", 0)),
                    pos_control_pass=bool(res.get("pos_control_pass")),
                    verdict_published=published,
                    matches_published=(None if published is None
                                       else bool(full == published)),
                    unavailable_reason=None)
    except Exception as e:  # noqa: BLE001
        fam = int(res.get("holm_family_size", 0) or 0) if isinstance(res, dict) else None
        return dict(decide_verdict=None, verdict_A=None, verdict_A_reason=None,
                    verdict_B=None, verdict_B_reason=None,
                    holm_family_size=fam,
                    pos_control_pass=None, verdict_published=published,
                    matches_published=None,
                    unavailable_reason="не восстанавливается из зонной статистики: "
                                       f"{type(e).__name__}: {e}")


def verdict_by_convolution(a3, a4, cfg=CFG, published=None):
    """Матрица «свёртка × сторона → вердикт» (ТЗ §2C.3) + метка ROBUST/CHOICE-DEPENDENT.

    Робастность считается по дереву (не по p): ROBUST — вердикт одинаков во всех
    знаковых вариантах; иначе CHOICE-DEPENDENT с перечнем, кто какой дал.
    """
    mat = {}
    for agg in SIGN_AGGS:
        row = {}
        for tag in ("AT8_5_abs", "AT8_5b_norm"):
            if tag == "AT8_5_abs":
                res = res_5_from_mats(a3["dz"], a3["nz"], a3["rz"], agg, cfg)
                pub = (published or {}).get("AT8_5")
            else:
                res = res_b_from_mats(a4["dT"], a4["dS"], a4["nN"], a4["rz"], agg, cfg)
                pub = (published or {}).get("AT8_5b")
            row[tag] = decide_verdict(tag, res, published=pub)
            row[tag]["holm_family_size"] = int(res["holm_family_size"])
            row[tag]["holm_min"] = jnum(min(res["holm"].values()))
            row[tag]["n_holm_below_alpha"] = int(sum(1 for v in res["holm"].values()
                                                     if v < cfg.alpha))
        mat[agg] = row
    lab = {}
    for tag in ("AT8_5_abs", "AT8_5b_norm"):
        vals = [mat[a][tag]["decide_verdict"] for a in SIGN_AGGS]
        uniq = sorted({str(v) for v in vals})
        lab[tag] = dict(n_variants=int(len(vals)), n_distinct=int(len(uniq)),
                        verdicts_by_agg={a: mat[a][tag]["decide_verdict"]
                                         for a in SIGN_AGGS},
                        label=("ROBUST" if len(uniq) == 1 else "CHOICE-DEPENDENT"),
                        by_verdict={})
        for a in SIGN_AGGS:
            v = str(mat[a][tag]["decide_verdict"])
            lab[tag]["by_verdict"].setdefault(v, []).append(a)
    return dict(rule=("вердикт машины (decide/decide_A+decide_B) пересчитывается для "
                      "каждой знаковой свёртки на пересчитанных с ней входах, с ЗАНОВО "
                      "посчитанной Holm-семьей варианта; mean_abs (magnitude) в матрицу "
                      "не входит; ROBUST — один вердикт во всех вариантах, иначе "
                      "CHOICE-DEPENDENT (ТЗ §2C.3, §3)"),
                matrix=mat, labels=lab)


# ------------------------------- блок D -------------------------------------
NORM_VARIANTS = (("no_norm", None), ("s_8", "s_8"), ("s_32", "s_32"),
                 ("s_all", "s_all"), ("s_rms", "s_rms"))


def raw_matrices(a4, cfg=CFG):
    """Ненормированные числители AT8_5b (loop−text, loop−shuf, text−textB, rand−ctrl)."""
    cc = a4["store"]["conds_ce"]
    geo, d_com = a4["geo"], a4["d_com"]
    raw = {f"raw_{k}": {n: [] for n in cfg.doses}
           for k in ("dT", "dS", "null")}
    pos = []
    for doc in a4["docs"]:
        g = geo[doc]
        for n in cfg.doses:
            idx = g["cut"] + 9 * n + np.arange(d_com + 1) - 1
            ln = {c: np.asarray(cc[B5.key(doc, c, n)], dtype="float64")
                  for c in ("loop", "text", "textB", "shuf")}
            raw["raw_dT"][n].append(ln["loop"][idx] - ln["text"][idx])
            raw["raw_dS"][n].append(ln["loop"][idx] - ln["shuf"][idx])
            raw["raw_null"][n].append(ln["text"][idx] - ln["textB"][idx])
        ctrl = np.asarray(cc[B5.key(doc, "ctrl", 0)], dtype="float64")
        rand = np.asarray(cc[B5.key(doc, "rand", 16)], dtype="float64")
        idx16 = g["cut"] + 144 + np.arange(d_com + 1) - 1
        ic = g["cut"] + np.arange(d_com + 1) - 1
        pos.append(rand[idx16] - ctrl[ic])
    return dict(raw_dT={n: np.asarray(v) for n, v in raw["raw_dT"].items()},
                raw_dS={n: np.asarray(v) for n, v in raw["raw_dS"].items()},
                raw_null={n: np.asarray(v) for n, v in raw["raw_null"].items()},
                raw_pos=np.asarray(pos))


def scale_vec(scales, docs, key):
    return np.ones(len(docs), dtype="float64") if key is None else \
        np.asarray([float(scales[d][key]) for d in docs], dtype="float64")


def norm_variants(raw, scales, docs, cfg=CFG):
    """Версии наблюдаемой при разном нормировании (ТЗ §2D.3): без s_i / s_8 / s_32 /
    s_all / s_rms. θ — на той же версии нуля (AGENTS п.1)."""
    Z1, Z2 = cfg.zones_b["Z1"], cfg.zones_b["Z2"]
    out = {}
    for tag, key in NORM_VARIANTS:
        sc = scale_vec(scales, docs, key)
        mats = {n: raw["raw_dT"][n] / sc[:, None] for n in cfg.doses}
        nulls = {n: raw["raw_null"][n] / sc[:, None] for n in cfg.doses}
        out[tag] = dict(
            scale=("1 (без нормировки)" if key is None else key),
            scale_min=jnum(sc.min()), scale_max=jnum(sc.max()),
            Z1={str(n): stat_block(per_doc(mats, n, *Z1, "mean"),
                                   per_doc(nulls, n, *Z1, "mean"), cfg)
                for n in cfg.doses},
            Z2={str(n): stat_block(per_doc(mats, n, *Z2, "mean"),
                                   per_doc(nulls, n, *Z2, "mean"), cfg)
                for n in cfg.doses})
    return out


def verdict_variants(raw, scales, docs, d_com, cfg=CFG):
    """Пересчёт вердикта машины A (AT8_5b.decide_A) при каждом нормировании.

    Это буквальный ответ на ТЗ §2D.3 «меняется ли CE_LOCALIZED_FINITE»: та же
    `B5.compute` + `B5.decide_A`, изменён только знаменатель.
    """
    out = {}
    for tag, key in NORM_VARIANTS:
        sc = scale_vec(scales, docs, key)
        dT = {n: raw["raw_dT"][n] / sc[:, None] for n in cfg.doses}
        dS = {n: raw["raw_dS"][n] / sc[:, None] for n in cfg.doses}
        nN = {n: raw["raw_null"][n] / sc[:, None] for n in cfg.doses}
        rz = raw["raw_pos"] / sc[:, None]
        res = B5.compute(dT, dS, nN, rz, d_com, len(docs))
        # run-level гейты машины (S2/S9) к вариациям знаменателя не относятся: они
        # проверены один раз на входе в аудит (collect_* бросает на проблемах), здесь
        # меняется только знаменатель → gate_fail = None.
        res["gate_fail"] = None
        va, whya = B5.decide_A(res)
        vb, whyb = B5.decide_B(res)
        out[tag] = dict(scale=("1 (без нормировки)" if key is None else key),
                        verdict_A=va, verdict_A_reason=whya,
                        verdict_B=vb, verdict_B_reason=whyb,
                        verdict_full=f"{va}·{vb}",
                        pos_control_pass=bool(res["pos_control_pass"]),
                        null_shift=bool(res["null_shift"]),
                        dT_Z2_mean={str(n): jnum(res["est"][f"dT|n{n}|Z2"]["mean"])
                                    for n in cfg.doses})
    return out


def block_D(a4, cfg=CFG, published_verdict=None, a3=None):
    """Весовки: распределение s_i, связь s_i с размером эффекта, версии нормировки.

    ТЗ §2D.2 (r2): корреляция считается ОТДЕЛЬНО на (а) сырых loop−text (там ρ≠0 ожидаем
    by design) и (б) на нормированных ΔT (близко к нулю частично by design деления).
    Нециркулярность: s_i строится из ctrl-ряда (вставки нет) и от treatment не зависит;
    нециркулярную проверку делает §2D.3 — вердикт без нормировки с пересчитанными θ/CI/Holm.
    ТЗ §2D.4: для стороны AT8_5 (где s_i нет) та же формула считается по стору AT8_3 и
    публикуется отдельной колонкой — справочно, в вывод не входит.
    """
    docs, si, geo = a4["docs"], a4["si"], a4["geo"]
    s8 = np.asarray([si[d]["s_raw_8"] for d in docs], dtype="float64")
    s8n = np.asarray([si[d]["s_8"] for d in docs], dtype="float64")
    doms = {}
    for d in docs:
        doms.setdefault(geo[d]["domain"], []).append(float(si[d]["s_raw_8"]))
    at_floor = int(np.sum(s8n <= 0.05 + 1e-12))
    raw = raw_matrices(a4, cfg)
    rho = {}
    for zn, zr in (("Z1", cfg.zones_b["Z1"]), ("Z2", cfg.zones_b["Z2"]),
                   ("Z3", cfg.zones_b["Z3"])):
        v_norm = per_doc(a4["dT"], cfg.e2_dose, *zr)
        v_raw = per_doc(raw["raw_dT"], cfg.e2_dose, *zr)
        assert v_norm.size == v_raw.size == s8.size, (v_norm.size, v_raw.size, s8.size)
        rho[zn] = dict(
            rho_s_vs_abs_effect_raw=jnum(stats.spearmanr(s8, np.abs(v_raw)).statistic)
            if np.ptp(np.abs(v_raw)) > 0 else None,
            rho_s_vs_abs_effect_normalized=jnum(stats.spearmanr(s8, np.abs(v_norm)).statistic)
            if np.ptp(np.abs(v_norm)) > 0 else None,
            row_raw="|mean(loop−text) по зоне| (сырой ряд, без s_i)",
            row_normalized="|mean ΔT по зоне| (тот же ряд, делённый на s_i)",
            dose=int(cfg.e2_dose), n_docs=int(s8.size),
            note="Spearman по 32 документам; None — если вектор выродился")
    variants = norm_variants(raw, si, docs, cfg)
    verdicts = verdict_variants(raw, si, docs, a4["d_com"], cfg)
    for tag in variants:
        variants[tag]["verdict"] = verdicts[tag]
        variants[tag]["matches_published"] = (
            None if published_verdict is None else
            bool(verdicts[tag]["verdict_full"] == published_verdict))
    # срез «s_8 (как есть)» обязан совпасть с матрицей машины — иначе аудит мерит не то
    sc8 = scale_vec(si, docs, "s_8")
    recon = raw["raw_dT"][cfg.e2_dose] / sc8[:, None]
    ref = np.asarray(a4["dT"][cfg.e2_dose], dtype="float64")
    s8_exact = bool(float(np.max(np.abs(recon - ref))) == 0.0)
    si5 = None
    if a3 is not None:
        s5 = np.asarray([a3["si"][d]["s_raw_8"] for d in a3["docs"]], dtype="float64")
        s5n = np.asarray([a3["si"][d]["s_8"] for d in a3["docs"]], dtype="float64")
        si5 = dict(min=jnum(s5.min()), med=jnum(np.median(s5)), max=jnum(s5.max()),
                   n=int(s5.size), n_at_floor_005=int(np.sum(s5n <= 0.05 + 1e-12)),
                   in_output=False,
                   note=("ТЗ §2D.4: та же формула s_i = max(mean(ctrl[d∈8..d_com]), 0.05), "
                         "но по стору AT8_3 (16 доков); справочно, в вывод не входит"))
    return dict(s_raw_8=dict(min=jnum(s8.min()), med=jnum(np.median(s8)),
                             max=jnum(s8.max()),
                             n=len(s8)),
                s_by_domain={k: dict(med=jnum(np.median(v)), n=int(len(v)))
                             for k, v in sorted(doms.items())},
                n_at_floor_005=at_floor,
                floor_rule="s_i = max(mean, 0.05); считаем упёршимися, если s_8 <= 0.05",
                spearman_s_vs_abs_effect=rho,
                non_circularity=("s_i считается по ctrl-ряду (вставки нет) ⇒ от treatment "
                                 "не зависит; ρ(s, |ΔT|) ≈ 0 частично по построению "
                                 "деления, поэтому нециркулярная проверка — §2D.3 "
                                 "(вердикт без нормировки, θ/CI/Holm пересчитаны)"),
                s_i_at8_5_side_reference=si5,
                normalization_variants=variants,
                s8_variant_bit_identical_to_machine=s8_exact,
                published_verdict_full=published_verdict)


# ------------------------------- блок E -------------------------------------
def _domains_of(docs, geo):
    dom = {}
    for d in docs:
        dom.setdefault(geo[d]["domain"], []).append(d)
    return dom


def _domain_counts(members, geo):
    return {dn: int(sum(1 for m in members if geo[m]["domain"] == dn))
            for dn in sorted({g["domain"] for g in geo.values()})}


def _cluster_report(P, labels, docs, geo, ci_ids):
    """Средние профили/состав кластеров (публикуется полный профиль длины P.shape[1])."""
    out = {}
    P = np.asarray(P, dtype="float64")
    gm = P.mean(axis=0)
    ncols = P.shape[1]
    for ci in ci_ids:
        mem = [docs[i] for i in np.where(np.asarray(labels) == ci)[0]]
        ii = [docs.index(m) for m in mem]
        sub = P[ii]
        mp = sub.mean(axis=0)
        out[str(int(ci))] = dict(
            n=int(len(mem)), docs=mem, domains=_domain_counts(mem, geo),
            mean_profile=[jnum(x) for x in mp],
            dist_to_global_mean=jnum(float(np.linalg.norm(
                mp / max(np.linalg.norm(mp), 1e-12)
                - gm / max(np.linalg.norm(gm), 1e-12)))),
            amp_first8=jnum(float(np.mean(np.abs(sub[:, :8])))),
            tail=(jnum(float(np.mean(np.abs(sub[:, 32:]))))
                  if ncols > 32 else None),
            tail_window=[32, int(ncols - 1)] if ncols > 32 else None)
    return out


def heterogeneity_flags(e1, e2, e34, e5, e6, cfg=CFG):
    """Признаки неоднородности H1–H6 и метка (ТЗ §2E r2 — правило зафиксировано до счёта).

    Каждый признак — True/False, либо None, если величина не определима (выродившийся
    вектор, нет нулевой калибровки); None НЕ приравнивается к False — он публикуется в
    `undefined_flags` и в текст `rule`. Пороги — только константами модуля.
    """
    flags, detail = {}, {}
    # --- H1: домены. «не все 4 домена одного знака в Z1 при p<0.05 хотя бы в одном
    #         обратном» (обратный = знак против знака пула ALL той же дозы/зоны)
    per_dose = {}
    for n, cell in (e1.get("Z1") or {}).items():
        doms = {k: v for k, v in cell.items() if k != "ALL"}
        means = {k: v.get("mean") for k, v in doms.items() if v.get("mean") is not None}
        all_mean = (cell.get("ALL") or {}).get("mean")
        if not means or all_mean is None or all_mean == 0.0:
            per_dose[str(n)] = dict(value=None,
                                    why="нет доменных средних или нулевой знак пула")
            continue
        signs = {k: int(1 if m > 0 else -1) for k, m in means.items()}
        same_sign = len(set(signs.values())) == 1
        counter = sorted(k for k, v in doms.items()
                         if v.get("mean") is not None and v.get("p") is not None
                         and v["p"] < cfg.h1_alpha
                         and int(1 if v["mean"] > 0 else -1) != int(1 if all_mean > 0 else -1))
        per_dose[str(n)] = dict(value=bool((not same_sign) and bool(counter)),
                                n_domains=int(len(signs)),
                                all_same_sign=bool(same_sign),
                                counter_domains_significant=counter,
                                pool_mean=jnum(all_mean),
                                domain_means={k: jnum(v) for k, v in means.items()},
                                domain_p={k: jnum(v.get("p")) for k, v in doms.items()})
    h1 = [v["value"] for v in per_dose.values()]
    detail["H1_domains"] = dict(
        rule=("True, если в Z1 не все домены одного знака И хотя бы один домен со знаком, "
              f"противоположным пулу, значим (p<{cfg.h1_alpha}); проверяется по каждой дозе"),
        per_dose=per_dose,
        value=(True if True in h1 else (None if h1 and all(x is None for x in h1)
                                        else False)))
    flags["H1"] = detail["H1_domains"]["value"]

    # --- H2: форма профиля принята по нулевой калибровке (k_best ≥ 2)
    kb, sb, sn = e2.get("k_best"), e2.get("sil_best"), e2.get("sil_null95")
    detail["H2_shape"] = dict(
        rule="True, если sil(k_best) > sil_null95 при k_best ≥ 2 (нулевой ансамбль, E2)",
        k_best=kb, sil_best=jnum(sb), sil_null95=jnum(sn),
        value=(None if (kb is None or sb is None or sn is None)
               else bool(kb >= 2 and sb > sn)))
    flags["H2"] = detail["H2_shape"]["value"]

    # --- H3/H4: парные ряды
    for key, rho, thr, what in (("H3_observables", e34.get("rho_dT_dS_Z1"),
                                 cfg.h3_rho_max, "|ρ(ΔT, ΔS)| в Z1"),
                                ("H4_seam_vs_tail", e34.get("rho_Z1_Z3"),
                                 cfg.h4_rho_max, "|ρ(Δ̄(Z1), Δ̄(Z3))|")):
        detail[key] = dict(rule=f"True, если {what} < {thr}",
                           rho=jnum(rho), threshold=float(thr),
                           value=(None if rho is None else bool(abs(rho) < thr)))
        flags[key.split("_")[0]] = detail[key]["value"]

    # --- H5: бимодальность против нулевой калибровки
    bc, fc, bcn = e5.get("bc_effect"), e5.get("frac_center_effect"), e5.get("bc_null95")
    detail["H5_bimodality"] = dict(
        rule=(f"True, если BC > {cfg.h5_bc_min} И frac_center < {cfg.h5_centre_max}, "
              f"при том что на нуле BC_null95 < {cfg.h5_bc_min}"),
        bc=jnum(bc), frac_center=jnum(fc), bc_null95=jnum(bcn),
        value=(None if (bc is None or fc is None or bcn is None)
               else bool(bc > cfg.h5_bc_min and fc < cfg.h5_centre_max
                         and bcn < cfg.h5_bc_min)))
    flags["H5"] = detail["H5_bimodality"]["value"]

    # --- H6: дозо-паттерны
    sa, sf = e6.get("share_all_neg"), e6.get("share_le1_neg")
    detail["H6_dose_patterns"] = dict(
        rule=(f"True, если доля «все {len(e6.get('doses') or [1, 2, 3, 4])} отрицательны» "
              f"< {cfg.h6_all_neg_max} И доля «≤1/4 отрицательных» ≥ {cfg.h6_few_neg_min}"),
        share_all_neg=jnum(sa), share_le1_neg=jnum(sf),
        value=(None if (sa is None or sf is None)
               else bool(sa < cfg.h6_all_neg_max and sf >= cfg.h6_few_neg_min)))
    flags["H6"] = detail["H6_dose_patterns"]["value"]

    sum_h = int(sum(1 for v in flags.values() if v is True))
    undefined = sorted(k for k, v in flags.items() if v is None)
    if sum_h >= cfg.sum_h_mixed_min:
        label = "MIXED"
    elif undefined:
        # r3: SINGLE_PHENOMENON — утверждение об ОТСУТСТВИИ явления (ΣH ≤ 1). При
        # неопределимых флагах оно не доказуемо: ΣH=0 из шести None — это не «признаков
        # нет», а «признаки не вычислимы» (дефект r2, найденный ревью R2b/М2).
        label = "INCONCLUSIVE"
    elif sum_h <= cfg.sum_h_single_max:
        label = "SINGLE_PHENOMENON"
    else:
        label = "INCONCLUSIVE"
    rule = (f"ΣH = число истинных признаков H1..H6; MIXED при ΣH ≥ {cfg.sum_h_mixed_min}, "
            f"SINGLE_PHENOMENON при ΣH ≤ {cfg.sum_h_single_max}, иначе INCONCLUSIVE; "
            f"r3: при непустом undefined_flags (None) SINGLE_PHENOMENON не ставится — "
            f"INCONCLUSIVE (ТЗ §2E; пороги: H1 p<{cfg.h1_alpha}, H2 sil>sil_null95, "
            f"H3 |ρ|<{cfg.h3_rho_max}, H4 |ρ|<{cfg.h4_rho_max}, "
            f"H5 BC>{cfg.h5_bc_min} и frac_center<{cfg.h5_centre_max} при "
            f"BC_null95<{cfg.h5_bc_min}, H6 доля_всех_neg<{cfg.h6_all_neg_max} и "
            f"доля_≤1/4≥{cfg.h6_few_neg_min})")
    next_step = (
        "долг (Q-CLOSURE §4): расширить пул доков (n=32 → ≥64) и добавить каналы "
        "(CE второго слоя, другой референс), диапазон доз [2..16] не менять; "
        "бюджет ≤ 2 ч" if label == "INCONCLUSIVE" else
        "при MIXED — отдельное ТЗ на разъвязку кластеров по доменам/масштабу (блок E2 "
        "не различает «смесь явлений» и «свойство дока»); при SINGLE_PHENOMENON — "
        "долг по T8 закрывать вне этого аудита")
    return dict(rule=rule, flags=flags, detail=detail, sum_h=sum_h,
                undefined_flags=undefined,
                phenomenon_label=label,
                thresholds=dict(h1_alpha=float(cfg.h1_alpha),
                                h2="sil(k_best) > sil_null95",
                                h3_rho_max=float(cfg.h3_rho_max),
                                h4_rho_max=float(cfg.h4_rho_max),
                                h5_bc_min=float(cfg.h5_bc_min),
                                h5_centre_max=float(cfg.h5_centre_max),
                                h6_all_neg_max=float(cfg.h6_all_neg_max),
                                h6_few_neg_min=float(cfg.h6_few_neg_min),
                                sum_h_mixed_min=int(cfg.sum_h_mixed_min),
                                sum_h_single_max=int(cfg.sum_h_single_max)),
                next_step=next_step,
                budget_s=(7200 if label == "INCONCLUSIVE" else None),
                note=("метрики аудита не меняют q_closure_status AT8_5/AT8_5b; MIXED до "
                      "нулевой калибровки — не ответ (TЗ §3, ревью B5)"))


def block_E(a4, cfg=CFG):
    """Одно явление или несколько (ТЗ §2E, r2).

    Все θ/референсы — на нуль-матрице той же свёртки/зоны/дозы/подмножества доков;
    шкала формы калибруется НУЛЕВЫМ АНСАБЛЕМ (E2, `null_ensembles` → `sil_null95`),
    шкала бимодальности — bootstrap-нулями (E5, `bc_null95`, `centre_null`), seed
    нуль-ансамблей отдельный (NULL_SEED). Метка — только по правилу H1–H6
    (`heterogeneity_flags`), описательные метки подблоков на неё не влияют.
    """
    geo, docs = a4["geo"], a4["docs"]
    Z = cfg.zones_b
    dom = _domains_of(docs, geo)
    idx = {d: i for i, d in enumerate(docs)}
    e2_len = int(cfg.e2_profile_len)
    if a4["d_com"] + 1 < e2_len:
        raise ValueError(f"E2: d_com+1={a4['d_com'] + 1} < окна {e2_len}")
    # --- E1: полная матрица домен × зона × доза (θ на домене = нуль на том же домене)
    e1 = {}
    for zname in ("Z1", "Z2", "Z3"):
        zr = Z[zname]
        zrec = {}
        for n in cfg.doses:
            v_all = per_doc(a4["dT"], n, *zr)
            nv_all = per_doc(a4["nN"], n, *zr)
            cell = {dn: stat_block(v_all[[idx[d] for d in ds]],
                                   nv_all[[idx[d] for d in ds]], cfg)
                    for dn, ds in sorted(dom.items())}
            cell["ALL"] = stat_block(v_all, nv_all, cfg)
            zrec[str(n)] = cell
        e1[zname] = zrec
    # --- E2: форма профиля + НУЛЕВАЯ КАЛИБРОВКА (ТЗ §2E2 r2)
    dose = int(cfg.e2_dose)
    P = np.asarray(a4["dT"][dose], dtype="float64")[:, :e2_len]
    PN = np.asarray(a4["nN"][dose], dtype="float64")[:, :e2_len]
    S = spearman_profile_matrix(P)
    cl = cluster_pipeline(P)
    cl_null = cluster_pipeline(PN)                 # та же матрица нуля целиком
    null_ens = null_ensemble_calibration(PN, cfg.n_null_ensembles, seed=cfg.null_seed)
    best_k_raw = int(cl["best_k_raw"])
    sil_best_raw = cl["sil_max"]
    sil_null95 = null_ens["sil_null95"]
    structure_accepted = bool(sil_best_raw is not None and sil_null95 is not None
                              and sil_best_raw > sil_null95)
    k_best = best_k_raw if structure_accepted else 1
    labels_eff = cl["labels"]
    if k_best == 1 or labels_eff is None:
        lab_arr = np.ones(len(docs), dtype=int)
        ci_ids = [1]
    else:
        lab_arr = np.asarray(labels_eff)
        ci_ids = [int(x) for x in np.unique(lab_arr)]
    clusters = _cluster_report(P, lab_arr, docs, geo, ci_ids)
    clusters_null = _cluster_report(PN, np.asarray(cl_null["labels"] or [1] * len(docs)),
                                    docs, geo,
                                    [1] if cl_null["labels"] is None
                                    else sorted(set(cl_null["labels"])))
    form = {}
    for a_i in range(len(ci_ids)):
        for b_i in range(a_i + 1, len(ci_ids)):
            form[f"{ci_ids[a_i]}-{ci_ids[b_i]}"] = group_shape_test(
                P, lab_arr, ci_ids[a_i], ci_ids[b_i], cfg)
    shape_beyond_noise = any(v.get("p_value") is not None and v["p_value"] < cfg.alpha
                             for v in form.values())
    if not structure_accepted:
        e2_label = "SINGLE_PHENOMENON"
        e2_why = (f"силуэт не превысил нулевой ансамбль: sil_max={jnum(sil_best_raw)} ≤ "
                  f"sil_null95={jnum(sil_null95)} ⇒ k_best=1 (ТЗ §2E2)")
    elif shape_beyond_noise:
        e2_label = "MIXED"
        e2_why = (f"k_best={k_best} принят (sil={jnum(sil_best_raw)} > sil_null95="
                  f"{jnum(sil_null95)}) и есть пара кластеров с формой дальше "
                  f"перестановочного нуля (p<{cfg.alpha})")
    else:
        e2_label = "SINGLE_PHENOMENON"
        e2_why = (f"k_best={k_best} принят, но средняя форма кластеров в пределах "
                  f"перестановочного нуля (все p ≥ {cfg.alpha})")
    # --- E3/E4: парные наблюдаемые и шов vs хвост
    tZ1 = per_doc(a4["dT"], dose, *Z["Z1"])
    tZ2 = per_doc(a4["dT"], dose, *Z["Z2"])
    tZ3 = per_doc(a4["dT"], dose, *Z["Z3"])
    sZ1 = per_doc(a4["dS"], dose, *Z["Z1"])
    sZ3 = per_doc(a4["dS"], dose, *Z["Z3"])

    def rho_label(r, thr):
        if r is None:
            return "INCONCLUSIVE"
        return "MIXED" if abs(r) < thr else "SINGLE_PHENOMENON"
    r_dS1 = rho_safe(tZ1, sZ1)
    r_dS3 = rho_safe(tZ3, sZ3)
    r13 = rho_safe(tZ1, tZ3)
    r12 = rho_safe(tZ1, tZ2)
    # baseline того же ρ на НУЛЕВЫХ рядах (text−textB): общий член ряда делает ρ≠0 и
    # при независимых эффектах — без нуля порог |ρ|<0.2 читался бы произвольно (ревью B4)
    nZ1 = per_doc(a4["nN"], dose, *Z["Z1"])
    nZ3 = per_doc(a4["nN"], dose, *Z["Z3"])
    e34 = dict(dose=dose,
               rho_dT_dS_Z1=r_dS1, rho_dT_dS_Z1_label=rho_label(r_dS1, cfg.h3_rho_max),
               rho_dT_dS_Z3=r_dS3, rho_dT_dS_Z3_label=rho_label(r_dS3, cfg.h3_rho_max),
               rho_Z1_Z3=r13, rho_Z1_Z3_label=rho_label(r13, cfg.h4_rho_max),
               rho_Z1_Z2=r12, rho_Z1_Z2_label=rho_label(r12, cfg.h4_rho_max),
               rho_null_Z1_Z3=rho_safe(nZ1, nZ3),
               rho_ci_half_width_n32=jnum(1.96 / max(math.sqrt(len(docs) - 3), 1.0)),
               n_docs=int(len(docs)),
               note=f"|rho| < порог ⇒ «разные явления» (пороги H3={cfg.h3_rho_max}, "
                    f"H4={cfg.h4_rho_max}); None — выродившийся вектор (константа/NaN); "
                    "rho_null_Z1_Z3 — тот же ρ на нулевом ряду (baseline общего члена), "
                    "rho_ci_half_width — приближённая полуширина CI Спирмена")
    # --- E5: бимодальность per-doc Δ̄(Z1) + НУЛЕВАЯ КАЛИБРОВКА (ТЗ §2E5 r2)
    null_vec = per_doc(a4["nN"], dose, *Z["Z1"])
    e5_eff_full = shape_moments(tZ1)
    e5_eff = dict(e5_eff_full, values=[jnum(x) for x in tZ1],
                  bimodality_coef=e5_eff_full["bc"])
    e5_null_full = shape_moments(null_vec)
    e5_null = dict(e5_null_full, values=[jnum(x) for x in null_vec],
                   bimodality_coef=e5_null_full["bc"])
    e5_boot = e5_null_calibration(null_vec, cfg.e5_null_boot, seed=cfg.null_seed)
    bc_eff, fc_eff = e5_eff["bc"], e5_eff["frac_center"]
    both_sides = min(e5_eff["n_pos"], e5_eff["n_neg"])
    e5_label = ("MIXED" if (bc_eff is not None and e5_boot["bc_null95"] is not None
                            and bc_eff > cfg.h5_bc_min
                            and fc_eff is not None and fc_eff < cfg.h5_centre_max
                            and e5_boot["bc_null95"] < cfg.h5_bc_min)
                else "SINGLE_PHENOMENON")
    e5 = dict(dose=dose, zone="Z1", effect=e5_eff, null_same_zone_dose_stat=e5_null,
              bc_effect=bc_eff, frac_center_effect=fc_eff,
              bc_null_single_matrix=e5_null["bc"],
              bc_null95=e5_boot["bc_null95"], centre_null=e5_boot["centre_null"],
              null_boot=e5_boot,
              bc_threshold=cfg.h5_bc_min, centre_threshold=cfg.h5_centre_max,
              bc_formula=("BC=(skew²+1)/(kurt_excess+3(n−1)²/((n−2)(n−3))), n="
                          f"{len(tZ1)}; порог 0.555≈5/9 — константа Сарля, шкала BC "
                          "зависит от n, поэтому рядом публикуется bc_null95 той же "
                          "нуль-матрицы (bootstrap, NULL_SEED)"),
              bc_null_reference_theoretical=5.0 / 9.0,
              both_sides_min=int(both_sides),
              dip_test=None,
              dip_note="NOT_IMPLEMENTED: тест Хартигана на dip в этой машине не "
                       "реализован (нет эталонной реализации, свои реализации dip-алгоритма "
                       "без сверки с литературой — источник расхождений); вместо него "
                       "публикуются BC + гистограмма 10 бинов + «доля в центре» и ВСЕ они "
                       "же — на нуле (bootstrap-нуль даёт порог без теоретической шкалы). "
                       "Пункт ТЗ не удалён, он помечен как не выполненный",
              label=e5_label)
    # --- E6: дозо-паттерны знаков по Z1
    z1_by_dose = {n: per_doc(a4["dT"], n, *Z["Z1"]) for n in cfg.doses}
    patterns, groups = {}, {}
    for d in docs:
        i = idx[d]
        patterns[d] = [int(np.sign(z1_by_dose[n][i])) for n in cfg.doses]
    grp_lab = np.asarray([sum(1 for s in patterns[d] if s < 0) for d in docs])
    for gi, d in enumerate(docs):
        groups.setdefault(f"neg{int(grp_lab[gi])}", []).append(d)
    gtable = {}
    for k, v in sorted(groups.items()):
        ii = [idx[d] for d in v]
        gtable[k] = dict(
            n=int(len(v)), docs=v, domains=_domain_counts(v, geo),
            mean_Z1={str(n): jnum(float(z1_by_dose[n][ii].mean())) for n in cfg.doses},
            amp_mean=jnum(float(np.mean([abs(z1_by_dose[n][ii]).mean()
                                         for n in cfg.doses]))))
    shape_pairs = {}
    ordered = sorted(groups, key=lambda k: (-len(groups[k]), k))
    if len(ordered) >= 2:
        named = [k for k in ("neg4", "neg0", "neg1") if k in groups]
        default = tuple(ordered[:2])
        named_pair = tuple(sorted((named[0], named[-1]))) if len(named) >= 2 else None
        for pair in {default, named_pair} - {None}:
            a_i, b_i = pair
            if a_i == b_i:
                continue
            shape_pairs[f"{a_i}~{b_i}"] = group_shape_test(
                P, grp_lab, int(a_i.replace("neg", "")), int(b_i.replace("neg", "")), cfg)
    e6_label = ("MIXED" if any(v.get("p_value") is not None and v["p_value"] < cfg.alpha
                               for v in shape_pairs.values())
                else ("SINGLE_PHENOMENON" if shape_pairs else "INCONCLUSIVE"))
    n_all = int(len(docs))
    e6 = dict(dose_pattern_signs=patterns, groups=gtable,
              shape_tests=shape_pairs,
              doses=[int(n) for n in cfg.doses],
              share_all_neg=jnum(float(np.mean(grp_lab == len(cfg.doses)))),
              share_le1_neg=jnum(float(np.mean(grp_lab <= 1))),
              n_all_neg=int(int(np.sum(grp_lab == len(cfg.doses)))),
              n_le1_neg=int(int(np.sum(grp_lab <= 1))), n_docs=n_all,
              rule_shape=("форма двух групп сравнивается с перестановкой меток при тех "
                          "же размерах групп (rel_diff нормированных средних профилей)"),
              n_groups=int(len(groups)), label=e6_label)
    het = heterogeneity_flags(e1, dict(k_best=k_best, sil_best=sil_best_raw,
                                       sil_null95=sil_null95),
                              e34, e5, e6, cfg)
    return dict(
        rule=het["rule"] + "; описательные метки подблоков (labels) публикуются рядом и "
                           "НА метку E не влияют",
        E1_domains=e1,
        E2_profile_clusters=dict(
            silhouette=cl["silhouette"], best_k=k_best, best_k_raw=best_k_raw,
            sil_best=jnum(sil_best_raw) if structure_accepted else None,
            sil_max_raw=jnum(sil_best_raw),
            structure_accepted=structure_accepted,
            si_rule=cl["si_rule"],
            spearman_abs_median_observed=cl["spearman_abs_median"],
            null_ensembles=null_ens,
            n_null_ensembles=null_ens["n_null_ensembles"],
            sil_null95=null_ens["sil_null95"],
            sil_null95_by_k=null_ens["sil_null95_by_k"],
            silhouette_null_matrix=cl_null["silhouette"],
            best_k_null_matrix=cl_null["best_k_raw"],
            null_ensemble_seed=int(cfg.null_seed),
            clusters=clusters, clusters_null_matrix=clusters_null,
            form_tests=form,
            spearman_matrix=[[round(float(x), 6) for x in row] for row in S],
            docs=docs,
            metric="связка/силуэт: 1 − косинус центрированного профиля (ТЗ §3); "
                   "публикуемая матрица попарной связи: Spearman по ΔT(d)",
            E2_dose=dose, E2_profile_len=e2_len,
            E2_d_com=int(a4["d_com"]),
            E2_len_note=("65 позиций: min d_com по пулу = "
                         f"{a4['d_com']} ≥ 64, т.е. все {len(docs)} доков несут все 65 "
                         "позиций; окно накрывает Z1∪Z2 и первую треть Z3"),
            label=e2_label, label_reason=e2_why),
        E3_E4_correlations=e34, E5_bimodality=e5, E6_dose_patterns=e6,
        labels=dict(E2=e2_label, E3_dT_vs_dS=e34["rho_dT_dS_Z1_label"],
                    E4_seam_vs_tail=e34["rho_Z1_Z3_label"], E5_bimodality=e5_label,
                    E6_dose_patterns=e6_label),
        flags=het["flags"], flags_detail=het["detail"], sum_h=het["sum_h"],
        undefined_flags=het["undefined_flags"],
        phenomenon_label=het["phenomenon_label"],
        phenomenon_rule=het["rule"], thresholds=het["thresholds"],
        next_step=het["next_step"], budget_s=het["budget_s"],
        note=het["note"])


# ------------------------------- блок F -------------------------------------
def block_F(a4, cfg=CFG, a3=None, claim_dstar=None):
    """Стабильность θ и d* по сидам 0..9 (ТЗ §2F), конвенция окна — MIN_CONS машины."""
    out = {}

    def side(mats, nulls, zones, min_cons, doses, claim):
        rec_zone, rec_pos, rec_d = {}, {}, {}
        for n in doses:
            nv_doc = per_doc(nulls, n, *zones["Z1"])
            v = np.mean(np.asarray(mats[n], dtype="float64"), axis=0)
            nv_rows = np.asarray(nulls[n], dtype="float64")
            th_z, th_p, ds = [], [], []
            for s in cfg.threshold_seeds:
                th_z.append(jnum(theta_of(nv_doc, cfg, seed=s)))
                tp = jnum(A5.flip_null_pos_p95(nv_rows, n_perm=cfg.n_perm, seed=s))
                th_p.append(tp)
                ds.append(None if tp is None
                          else d_star_of(v, tp, min_cons, int(v.size - 1)))
            ds_ok = [x for x in ds if x is not None]
            rec_zone[str(n)] = dict(theta_min=jnum(min(th_z)),
                                    theta_max=jnum(max(th_z)),
                                    theta_sd=jnum(np.std(th_z, ddof=1)),
                                    values=th_z)
            rec_pos[str(n)] = dict(theta_min=jnum(min([x for x in th_p if x is not None])),
                                   theta_max=jnum(max([x for x in th_p if x is not None])),
                                   theta_sd=jnum(np.std([x for x in th_p
                                                         if x is not None], ddof=1)),
                                   values=th_p)
            rec_d[str(n)] = dict(values=ds, n_none=int(len(ds) - len(ds_ok)),
                                 min=(int(min(ds_ok)) if ds_ok else None),
                                 max=(int(max(ds_ok)) if ds_ok else None),
                                 seed0=ds[cfg.threshold_seeds.index(cfg.seed)],
                                 claim_d_star=(claim or {}).get(str(n)),
                                 match_claim_seed0=((claim or {}).get(str(n))
                                                    == ds[cfg.threshold_seeds.index(cfg.seed)]))
        return dict(min_cons=int(min_cons), theta_zone=rec_zone,
                    theta_pos=rec_pos, d_star=rec_d)

    out["AT8_5b_norm"] = side(a4["dT"], a4["nN"], cfg.zones_b,
                              cfg.min_cons_b, cfg.doses,
                              (claim_dstar or {}).get("AT8_5b"))
    if a3 is not None:
        out["AT8_5_abs"] = side(a3["dz"], a3["nz"], cfg.zones_5,
                                cfg.min_cons_5, cfg.doses,
                                (claim_dstar or {}).get("AT8_5"))
    out["note"] = ("d* — определение AT8_5b.compute: первое d, для которого MIN_CONS "
                   "подряд позиций |Δ̄(d)| < θ_pos(d) (окно не выходит за d_com); θ_pos — "
                   "sign-flip по докам на нуль-матрице (A5.flip_null_pos_p95)")
    return out


# ------------------------------ сводка (G) ----------------------------------
def robustness_label(means, ps, alpha=0.05):
    """§3 ТЗ: ROBUST — p<α и один знак во всех вариантах; UNSTABLE — знак меняется;
    CHOICE-DEPENDENT — знак один, но значимость не во всех вариантах."""
    keep = [(m, p) for m, p in zip(means, ps)
            if m is not None and p is not None and m != 0.0]
    if not keep:
        return "INCONCLUSIVE", dict(n_variants=0, n_significant=0, signs=[])
    signs = sorted({int(1 if m > 0 else -1) for m, _ in keep})
    n_sig = int(sum(1 for _, p in keep if p < alpha))
    if len(signs) > 1:
        lab = "UNSTABLE"
    elif n_sig == len(keep):
        lab = "ROBUST"
    else:
        lab = "CHOICE-DEPENDENT"
    return lab, dict(n_variants=int(len(keep)), n_significant=n_sig,
                     signs=signs,
                     n_zero_skipped=int(len(means) - len(keep)))


def summarize(blocks, cfg=CFG):
    """Сводка меток (ТЗ §2G). magnitude-канал в метки не входит (гейт G_zero).

    Метки шва считаются дважды: по всей сетке b и по НЕвырожденным клеткам — клетка
    b=1 помечена degenerate и не должна тянуть метку за собой.
    """
    out = dict(rule=("ROBUST — p<0.05 и одно направление во ВСЕХ вариантах блока; "
                     "CHOICE-DEPENDENT — направление одно, значимость не во всех "
                     "вариантах; UNSTABLE — направление меняется (ТЗ §3); "
                     "magnitude-канал (mean_abs) в метки не входит (ТЗ §2C.2, G_zero); "
                     "вырожденные клетки сетки b (b=1) публикуются отдельно"),
               zone_sweep={}, zone_sweep_tail={}, agg_sweep={}, weights={},
               verdict_tree={}, counts={})
    used_aggs = set()
    for tag, blk in blocks["zone_sweep"]["sides"].items():
        per = {}
        for n in cfg.doses:
            cells, cells_ok = [], []
            n_deg = 0
            for b, erec in blk["edges"].items():
                c = erec["doses"][str(n)]
                cells.append(c)
                if erec["degenerate"]:
                    n_deg += 1
                else:
                    cells_ok.append(c)
            seam = robustness_label([c["seam"]["mean"] for c in cells_ok],
                                    [c["seam"]["p"] for c in cells_ok], cfg.alpha)
            d1 = robustness_label([c.get("D1") for c in cells_ok],
                                  [c.get("D1_p") for c in cells_ok], cfg.alpha)
            seam_all = robustness_label([c["seam"]["mean"] for c in cells],
                                        [c["seam"]["p"] for c in cells], cfg.alpha)
            per[str(n)] = dict(
                seam=dict(label=seam[0], **seam[1],
                          n_b_nondegenerate=int(len(cells_ok)),
                          n_b_degenerate_excluded=int(n_deg),
                          n_b_sig=int(sum(1 for c in cells_ok
                                          if c["seam"]["p"] < cfg.alpha))),
                seam_all_b=dict(label=seam_all[0], **seam_all[1]),
                D1=dict(label=d1[0], **d1[1]))
        out["zone_sweep"][tag] = per
        tails = {}
        for n in cfg.doses:
            cells = [blk["tails"][c]["doses"][str(n)] for c in blk["tails"]]
            tl = robustness_label([c["tail"]["mean"] for c in cells],
                                  [c["tail"]["p"] for c in cells], cfg.alpha)
            d1t = robustness_label([c.get("D1") for c in cells],
                                   [c.get("D1_p") for c in cells], cfg.alpha)
            tails[str(n)] = dict(tail=dict(label=tl[0], **tl[1],
                                           n_c_sig=int(sum(1 for c in cells
                                                           if c["tail"]["p"] < cfg.alpha))),
                                 D1_tail=dict(label=d1t[0], **d1t[1]),
                                 c_grid=[int(x) for x in blk["tails"]])
        out["zone_sweep_tail"][tag] = tails
    for tag, blk in blocks["agg_sweep"]["sides"].items():
        zrec = {}
        for zname, z in blk["zones"].items():
            prec = {}
            for n in cfg.doses:
                aggs = [a for a in z if a in SIGN_AGGS]
                assert not (set(aggs) & set(AGGS_MAGNITUDE)), \
                    f"G_zero: magnitude-свёртка попала в метку {tag}/{zname}/{n}"
                used_aggs |= set(aggs)
                lab = robustness_label([z[a][str(n)]["mean"] for a in aggs],
                                       [z[a][str(n)]["p"] for a in aggs], cfg.alpha)
                prec[str(n)] = dict(label=lab[0], **lab[1],
                                    aggs_used=sorted(aggs),
                                    aliases_degenerate=sorted(
                                        blk["degenerate_aliases"].get(zname, {})),
                                    p_min=jnum(min(z[a][str(n)]["p"] for a in aggs)),
                                    p_max=jnum(max(z[a][str(n)]["p"] for a in aggs)))
            zrec[zname] = prec
        out["agg_sweep"][tag] = zrec
    out["summary_aggs_used"] = sorted(used_aggs)
    vt = blocks["agg_sweep"]["verdict_tree"]
    out["verdict_tree"] = dict(labels=vt["labels"],
                               n_choice_dependent_sides=int(sum(
                                   1 for v in vt["labels"].values()
                                   if v["label"] == "CHOICE-DEPENDENT")))
    w = blocks["weights"]["normalization_variants"]
    lab = robustness_label([w[t]["Z2"][str(cfg.doses[-1])]["mean"] for t in w],
                           [w[t]["Z2"][str(cfg.doses[-1])]["p"] for t in w], cfg.alpha)
    verdicts = sorted({w[t]["verdict"]["verdict_full"] for t in w})
    out["weights"] = dict(
        Z2_last_dose=dict(dose=int(cfg.doses[-1]), label=lab[0], **lab[1]),
        verdicts_by_normalization={t: w[t]["verdict"]["verdict_full"] for t in w},
        n_distinct_verdicts=int(len(verdicts)),
        verdict_published=blocks["weights"].get("published_verdict_full"),
        verdict_unique_across_normalizations=bool(len(verdicts) == 1))
    het = blocks["heterogeneity"]
    out["heterogeneity"] = dict(
        phenomenon_label=het["phenomenon_label"], sum_h=het["sum_h"],
        flags=het["flags"], undefined_flags=het["undefined_flags"],
        descriptive_labels=het["labels"],
        next_step=het["next_step"], budget_s=het["budget_s"],
        E2=dict(best_k=het["E2_profile_clusters"]["best_k"],
                best_k_raw=het["E2_profile_clusters"]["best_k_raw"],
                sil_null95=het["E2_profile_clusters"]["sil_null95"],
                n_null_ensembles=het["E2_profile_clusters"]["n_null_ensembles"],
                best_k_null_matrix=het["E2_profile_clusters"]["best_k_null_matrix"]),
        E5=dict(bc_effect=het["E5_bimodality"]["bc_effect"],
                bc_null95=het["E5_bimodality"]["bc_null95"],
                centre_null=het["E5_bimodality"]["centre_null"],
                frac_center_effect=het["E5_bimodality"]["frac_center_effect"]))
    het["phenomenon_label_summary"] = het["phenomenon_label"]
    cnt = {}
    for zone in out["zone_sweep"].values():
        for dose in zone.values():
            for key in ("seam", "D1"):
                cnt[dose[key]["label"]] = cnt.get(dose[key]["label"], 0) + 1
    for zone in out["zone_sweep_tail"].values():
        for dose in zone.values():
            for key in ("tail", "D1_tail"):
                cnt[dose[key]["label"]] = cnt.get(dose[key]["label"], 0) + 1
    for zone in out["agg_sweep"].values():
        for dose in zone.values():
            for cell in dose.values():
                cnt[cell["label"]] = cnt.get(cell["label"], 0) + 1
    out["counts"] = cnt
    out["counts_phenomenon"] = {het["phenomenon_label"]: 1}
    return out


# --------------------------------- гейты ------------------------------------
def count_leaves(obj):
    if isinstance(obj, dict):
        return sum(count_leaves(v) for v in obj.values()) or 1
    if isinstance(obj, list):
        return sum(count_leaves(v) for v in obj) or 1
    return 1


def gate_sha(sha3, sha4):
    """G_sha: sha сторов в аудите == store_sha256 в опубл. claim AT8_5/AT8_5b."""
    det, ok = {}, True
    for tag, claim_path, store_tag, got in (
            ("AT8_5", CLAIM5, "at8_3", sha3),
            ("AT8_5b", CLAIM5B, "at8_4", sha4)):
        cl = json.load(open(claim_path))
        want = cl.get("store_sha256")
        match = bool(want == got)
        ok = ok and match
        det[tag] = dict(store=store_tag, claim=os.path.relpath(claim_path, ROOT),
                        claim_sha256=sha256_file(claim_path),
                        claim_store_sha256=want, audit_store_sha256=got,
                        match=match,
                        published_verdict=cl.get("verdict_full") or cl.get("verdict"),
                        published_subrevision=cl.get("machine_subrevision"))
    return dict(ok=bool(ok), detail=det)


REQUIRED_ART_FIELDS = (("ZONES", "zones"), ("MIN_CONS", "min_cons"),
                       ("MIN_DOSES", "min_doses"), ("DOSES", "doses"),
                       ("N_PERM", "n_perm"))


def import_units():
    """10 констант приборов НАПРЯМУЮ из импорта AT8_5/AT8_5b (источник истины)."""
    out = {}
    for mach, mod in (("AT8_5", A5), ("AT8_5b", B5)):
        out[f"{mach}.ZONES"] = {k: [int(x) for x in v] for k, v in mod.ZONES.items()}
        out[f"{mach}.MIN_CONS"] = int(mod.MIN_CONS)
        out[f"{mach}.MIN_DOSES"] = int(mod.MIN_DOSES)
        out[f"{mach}.DOSES"] = [int(x) for x in mod.DOSES]
        out[f"{mach}.N_PERM"] = int(mod.N_PERM)
    return out


def run_units(cfg=CFG):
    """Те же 10 величин из конфига прогона (в проде он собран из того же импорта)."""
    out = {}
    for mach, zk, minc, mind in (("AT8_5", cfg.zones_5, cfg.min_cons_5, cfg.min_doses_5),
                                 ("AT8_5b", cfg.zones_b, cfg.min_cons_b, cfg.min_doses_b)):
        out[f"{mach}.ZONES"] = {k: [int(x) for x in v] for k, v in zk.items()}
        out[f"{mach}.MIN_CONS"] = int(minc)
        out[f"{mach}.MIN_DOSES"] = int(mind)
        out[f"{mach}.DOSES"] = [int(x) for x in cfg.doses]
        out[f"{mach}.N_PERM"] = int(cfg.n_perm)
    return out


def published_units_index(published):
    """Те же 10 величин, как они ОПУБЛИКОВАНЫ в артефакте (после JSON round-trip)."""
    rt = json.loads(json.dumps(published, ensure_ascii=False))
    out = {}
    for mach in ("AT8_5", "AT8_5b"):
        rec = rt.get(mach) or {}
        for up_key, art_key in REQUIRED_ART_FIELDS:
            out[f"{mach}.{up_key}"] = rec.get(art_key, "<MISSING>")
    return out


def gate_units(published, a3, a4, cfg=CFG):
    """G_units (§5): опубликованное == конфиг прогона == импорт из AT8_5/AT8_5b.

    Падает при любом расхождении: артефакт не должен описывать не тот прибор.
    """
    fresh = build_units(a3, a4, cfg)
    rt = json.loads(json.dumps(published, ensure_ascii=False))
    struct = deep_diff(fresh, rt)
    imp, run, pub = import_units(), run_units(cfg), published_units_index(published)
    rows = []
    for field in sorted(imp):
        rows.append(dict(field=field, published=pub.get(field, "<MISSING>"),
                         run_config=run[field], imported=imp[field],
                         published_eq_run=bool(pub.get(field, None) == run[field]),
                         run_eq_import=bool(run[field] == imp[field])))
    part_run = bool(not struct and all(r["published_eq_run"] for r in rows))
    part_import = bool(all(r["run_eq_import"] for r in rows))
    return dict(ok=bool(part_run and part_import),
                published_matches_run_config=part_run,
                run_config_matches_import=part_import,
                n_required=int(len(rows)),
                n_published_run_failed=int(sum(1 for r in rows
                                               if not r["published_eq_run"])),
                n_run_import_failed=int(sum(1 for r in rows if not r["run_eq_import"])),
                failed_fields=[r["field"] for r in rows
                               if not (r["published_eq_run"] and r["run_eq_import"])],
                structure_mismatch=struct[:20], fields=rows)


def gate_repro(first_blocks, cfg=CFG, timeout=900):
    """G_repro (ТЗ §5, r2): пересчёт zone_sweep на b=cfg.repro_b в ДОЧЕРНЕМ ПРОЦЕССЕ.

    Внутри одного процесса с тем же seed повтор почти тривиален (уточнение ревью B6),
    поэтому пересчёт делает отдельный `python AT8_5_audit.py --repro-child …`: заново
    открывает сторы, заново собирает матрицы, пишет JSON, и только потом числа сверяются
    побитово. Дочерний процесс обязан отпечатать маркер REPRO_CHILD_DONE — RC=0 без
    маркера считается невыполнением (правило по субагентам, распространено на детей).
    """
    tmpdir = tempfile.mkdtemp(prefix="at8_5_audit_repro_")
    out_child = os.path.join(tmpdir, "repro.json")
    cmd = [sys.executable, os.path.abspath(__file__), "--repro-child", out_child,
           str(int(cfg.repro_b))]
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            timeout=timeout)
        rc, out_txt = int(pr.returncode), (pr.stdout or "") + (pr.stderr or "")
    except subprocess.TimeoutExpired:
        return dict(ok=False, b_edge=int(cfg.repro_b), command=cmd,
                    child_rc=None, child_marker=False, child_tail="",
                    note=f"дочерний процесс превысил таймаут {timeout} с")
    marker = "REPRO_CHILD_DONE" in out_txt
    if rc != 0 or not marker or not os.path.exists(out_child):
        return dict(ok=False, b_edge=int(cfg.repro_b), command=cmd, child_rc=rc,
                    child_marker=marker, child_tail=out_txt[-800:],
                    n_compared_numbers=0, n_mismatch=None, mismatches=[],
                    note="дочерний процесс не дал результата (rc/маркер/файл)")
    rep = json.load(open(out_child))
    base = {}
    for tag in rep:
        blk = first_blocks["zone_sweep"]["sides"][tag]
        base[tag] = dict(label=blk["label"], far_window_hi=blk["far_window_hi"],
                         tail_window_hi=blk["tail_window_hi"], n_docs=blk["n_docs"],
                         edges={str(cfg.repro_b): blk["edges"][str(cfg.repro_b)]})
    diffs = deep_diff(rep, base)
    n = count_leaves(rep)
    try:
        os.unlink(out_child)
        os.rmdir(tmpdir)
    except OSError as e:
        # cleanup временного каталога после сравнения — не влияет на результат G_repro,
        # но молчащее "except: pass" запрещено (AGENTS п.9): факт пишем в лог
        logline(f"G_repro: cleanup temp не удался ({type(e).__name__}: {e}) — "
                f"результат сравнения уже получен")
    return dict(ok=bool(not diffs), b_edge=int(cfg.repro_b), command=" ".join(cmd[:2]) + \
                " --repro-child <tmp>/repro.json " + str(int(cfg.repro_b)),
                child_rc=rc, child_marker=marker,
                child_elapsed_s=round(time.time() - t0, 1),
                recomputed_from=("дочерний процесс: повторный collect_at8_3()/"
                                 "collect_at8_4() (чтение сторов) + block_B(b=repro_b)"),
                n_compared_numbers=int(n), n_mismatch=int(len(diffs)),
                mismatches=diffs[:20])


def repro_child_main(out_path, repro_b):
    """Точка входа дочернего процесса G_repro (не пишет ни в results/, ни в общий лог)."""
    global _LOG_PATH, _t0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    _LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(out_path)),
                             "repro_child.log")
    _t0 = time.time()
    a3, a4 = collect_at8_3(CFG), collect_at8_4(CFG)
    rep = block_B(a3, a4, CFG, b_edges=[int(repro_b)], c_grid=())
    out = {}
    for tag, blk in rep["sides"].items():
        out[tag] = dict(label=blk["label"], far_window_hi=blk["far_window_hi"],
                        tail_window_hi=blk["tail_window_hi"], n_docs=blk["n_docs"],
                        edges={str(int(repro_b)): blk["edges"][str(int(repro_b))]})
    dump_json_atomic(out, out_path)
    print("REPRO_CHILD_DONE", flush=True)
    return 0


def gate_order(a3, a4):
    """G_order (§2A3/§5, r2): list(geo) == sorted(geo) на порядке строк матриц.

    Ассерт стоит и в `_order_info` (на нем сборка данных падает сразу), здесь тот же
    факт публикуется гейтом: порядок нативный ≠ sorted — факт стора, порядок СТРОК
    матриц обязан быть sorted, иначе знаки sign-flip привязаны не к тем документам.
    """
    det, ok = {}, True
    for tag, a in (("AT8_5_abs", a3), ("AT8_5b_norm", a4)):
        docs = list(a["docs"])
        geo = list(a["geo"])
        # Строки матриц идут в sorted-порядке КЛЮЧЕЙ геометрии; нативный порядок geo
        # (порядок доменов в сторе: wiki_0.., chat_0..) намеренно НЕ sorted — он
        # публикуется отдельно (`order.native_equals_sorted`), потому что sign-flip
        # привязан к индексу строки. Проверка «geo == sorted(geo)» здесь была бы неверна
        # (падала бы на корректных данных); тавтологичная версия r2 (geo_sorted из
        # docs) скрывала, что проверялось не то условие.
        cond = bool(docs == sorted(docs))
        cond_geo = bool(docs == sorted(geo))
        assert docs == sorted(geo), f"{tag}: строки матриц не в sorted(geo)"
        assert a["order"].get("row_order_equals_sorted") is True, \
            f"{tag}: row_order_equals_sorted != True (сборка данных)"
        assert docs == sorted(docs), f"{tag}: docs не отсортированы"
        ok = ok and cond and cond_geo
        det[tag] = dict(rows_sorted=cond, geo_sorted=cond_geo,
                        native_order_sorted=a["order"]["native_equals_sorted"],
                        n_out_of_place_native=a["order"]["n_out_of_place"],
                        n_rows=a["order"]["n_rows"],
                        first_rows=docs[:3])
    return dict(ok=bool(ok), rule="строки матриц обеих сторон идут в sorted(geo) "
                                  "(assert здесь и в _order_info); нативный порядок "
                                  "стора публикуется отдельно", detail=det)


def gate_zero(blocks):
    """G_zero (ТЗ §2A2/§2B, r2): ни один вывод не строится на magnitude-канале.

    Проверяет: (а) в summary нет ни одной клетки, помеченной magnitude-свёрткой;
    (б) каждая magnitude-клетка помечена sign_blind и не содержит знакового теста
    (ни p, ни θ); (в) матрица вердиктов знает только знаковые свёртки.
    """
    offenders = []
    summ_aggs = set()
    for tag, zrec in blocks["summary"]["agg_sweep"].items():
        for zname, prec in zrec.items():
            for n, cell in prec.items():
                used = set(cell.get("aggs_used") or [])
                summ_aggs |= used
                # offenders — с ТЕМ адресом клетки, где magnitude попал в метку:
                # собираем на месте (раньше tag/zname/n были из уже отработавшего цикла,
                # т.е. указывали не туда)
                offenders += [f"summary: magnitude-свёртка {a} вошла в метку "
                              f"{tag}/{zname}/{n}" for a in sorted(used)
                              if a in AGGS_MAGNITUDE]
    for tag, blk in blocks["agg_sweep"]["sides"].items():
        for zname, mag in blk["magnitude_channels"].items():
            for n, cell in mag.items():
                if not cell.get("sign_blind") or cell.get("sign_test_applied"):
                    offenders.append(f"{tag}/{zname}/{n}: magnitude-клетка без sign_blind")
                if "p" in cell or "theta" in cell:
                    offenders.append(f"{tag}/{zname}/{n}: в magnitude-клетке есть "
                                     "знаковый тест/θ")
                if zname not in blocks["summary"]["agg_sweep"][tag]:
                    offenders.append(f"{tag}/{zname}: зона пропала из summary")
    for agg in blocks["agg_sweep"]["verdict_tree"]["matrix"]:
        if agg in AGGS_MAGNITUDE:
            offenders.append(f"verdict_tree: magnitude-свёртка {agg} в дереве вердиктов")
    return dict(ok=bool(not offenders),
                rule=("magnitude-канал (mean_abs) не участвует ни в метках устойчивости, "
                      "ни в дереве вердиктов, ни в θ/sign-тесте (ТЗ §2C.2); знак "
                      "определяется только по знаковому каналу"),
                summary_aggs_used=sorted(summ_aggs),
                magnitude_aggs=list(AGGS_MAGNITUDE),
                n_offenders=int(len(offenders)), offenders=offenders[:20])


def gate_units_struct(published_rows, script_sha=None):
    """G_units_struct (ТЗ §5, r2): сниппеты A2 присутствуют в файлах нужной ревизии.

    Для каждой строки structural_diffs и каждой стороны: файл берётся по пути, его
    sha256 сверяется с ожидаемым (claim.script_sha256 машины), и по содержимому
    запускается regex (для литералов — re.escape). expect=absent инвертирует проверку:
    сниппета в файле быть не должно (например «/ s_i» в AT8_5).
    """
    script_sha = script_sha or {}
    rows, ok = [], True
    fresh = {r["id"]: r for r in build_structural_diffs(script_sha)}
    published = {r.get("id"): r for r in (published_rows or [])}
    if set(fresh) != set(published):
        ok = False
    for rid, row in fresh.items():
        for chk in row["checks"]:
            path = os.path.join(ROOT, chk["file"])
            sha_now = sha256_file(path)
            src = _snippets_of(chk["file"])
            pat = chk["snippet"] if chk["is_regex"] else re.escape(chk["snippet"])
            found = bool(re.search(pat, src, re.M))
            expect_present = chk["expect"] == "present"
            hit_ok = bool(found == expect_present)
            sha_ok = bool(chk["script_sha256_expected"] is None
                          or chk["script_sha256_expected"] == sha_now)
            published_ok = bool(chk in (published.get(rid) or {}).get("checks", []))
            ok = ok and hit_ok and sha_ok and published_ok
            rows.append(dict(id=rid, machine=chk["machine"], file=chk["file"],
                             snippet=chk["snippet"], expect=chk["expect"],
                             found=found, hit_ok=hit_ok,
                             script_sha256_expected=chk["script_sha256_expected"],
                             script_sha256_now=sha_now, sha_ok=sha_ok,
                             published_eq_run=published_ok))
    return dict(ok=bool(ok),
                rule="каждая строка A2: сниппет найден (или отсутствет, если expect="
                     "absent) regex-совпадением в файле с ожидаемым script_sha256",
                n_rows=int(len(rows)),
                n_hit_failed=int(sum(1 for r in rows if not r["hit_ok"])),
                n_sha_failed=int(sum(1 for r in rows if not r["sha_ok"])),
                n_published_failed=int(sum(1 for r in rows
                                           if not r["published_eq_run"])),
                failed=[f"{r['id']}/{r['machine']}"
                        for r in rows if not (r["hit_ok"] and r["sha_ok"]
                                              and r["published_eq_run"])][:20],
                rows=rows)


def gate_claim_script(claims):
    """G_claim_script (ТЗ §5, r2): claim.script_sha256 == sha256 текущего кода машины.

    Не «совпало как-нибудь», а гейт: расхождение означает, что опубликованный вердикт
    считался другим кодом — аудит обязан это показать, а не промолчать.
    """
    det, ok = {}, True
    for mach, path, claim in (("AT8_5", A5.__file__, claims.get("AT8_5") or {}),
                              ("AT8_5b", B5.__file__, claims.get("AT8_5b") or {})):
        now = sha256_file(path)
        want = claim.get("script_sha256")
        match = bool(want == now)
        ok = ok and match
        det[mach] = dict(script=os.path.relpath(path, ROOT),
                         claim_script_sha256=want, current_script_sha256=now,
                         match=match)
    return dict(ok=bool(ok), rule="claim.script_sha256 == sha256(текущего кода машины)",
                detail=det)


def claim_tz_provenance(claims):
    """Провенанс ТЗ (ТЗ §4 r2, ревью B6): claim.tz_sha256 против ТеКУЩЕГО ТЗ и против
    всех коммитированных версий файла. У опубликованных claim'ов флаг обязан быть
    виден — это документируется, а не замалчивается.

    `matches_committed` считается по содержимому файла в каждом коммите, где он менялся
    (`git log --format=%H -- <tz>` + `git show <h>:<tz>`), а не по догадке.
    """
    out = {}
    for mach, tz_rel in (("AT8_5", os.path.relpath(A5.TZ, ROOT)),
                         ("AT8_5b", os.path.relpath(B5.TZ, ROOT))):
        claim = claims.get(mach) or {}
        want = claim.get("tz_sha256")
        tz_abs = os.path.join(ROOT, tz_rel)
        now = sha256_file(tz_abs) if os.path.exists(tz_abs) else None
        commits, committed = [], []
        try:
            pr = subprocess.run(["git", "log", "--format=%H", "--", tz_rel], cwd=ROOT,
                                capture_output=True, text=True, timeout=60)
            commits = [c for c in (pr.stdout or "").split() if c][:40]
            for c in commits:
                sh = subprocess.run(["git", "show", f"{c}:{tz_rel}"], cwd=ROOT,
                                    capture_output=True, timeout=60)
                if sh.returncode == 0:
                    committed.append(hashlib.sha256(sh.stdout).hexdigest())
            git_err = None
        except Exception as e:  # noqa: BLE001
            git_err = f"{type(e).__name__}: {e}"
        committed = sorted(set(committed))
        out[mach] = dict(tz=tz_rel, claim_tz_sha256=want, current_tz_sha256=now,
                         matches_current=bool(want is not None and want == now),
                         matches_committed=bool(want is not None and want in committed),
                         n_committed_versions=int(len(committed)),
                         committed_tz_sha256=committed,
                         git_commits_checked=[c[:10] for c in commits],
                         git_error=git_err)
    all_match = bool(all(v["matches_committed"] for v in out.values()))
    return dict(claim_tz_matches_committed=all_match, per_machine=out,
                rule=("claim_tz_matches_committed = ИСТИНА только если tz_sha256 каждого "
                      "claim'а совпадает с содержимым ТЗ хотя бы в одном коммите; false "
                      "означает, что прогон шёл по ТЗ, которого нет в git (правка ТЗ "
                      "после старта прогона, AGENTS п.7) — это документируется"))


def peak_rss_mb():
    """Пик памяти процесса (ru_maxrss в КБ на Linux) + детей — ТЗ §6 требует числа."""
    self_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child_kb = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return dict(peak_rss_mb=jnum(self_kb / 1024.0),
                peak_rss_children_mb=jnum(child_kb / 1024.0),
                peak_rss_total_mb=jnum(max(self_kb, child_kb) / 1024.0),
                rule="resource.getrusage(RUSAGE_SELF/CHILDREN).ru_maxrss, КБ→МБ")


def gate_json(artifact):
    """G_nan: ни NaN/inf, ни numpy-типов, ни tuple — проверка ДО дампа."""
    bad = find_non_json(artifact)
    return dict(ok=bool(not bad), n_bad=int(len(bad)), bad_paths=bad[:40],
                rule="json.dump(allow_nan=False) + запрет numpy-скаляров/ndarray/tuple")


def _fmt(st):
    if st is None:
        return "—"
    return (f"k={st['k']}/{st['n']} p={st['p']:.4g} mean="
            f"{st['mean']:+.4f} θ={st.get('theta') if st.get('theta') is None else round(st['theta'], 4)}")


# --------------------------------- main -------------------------------------
def run_blocks(a3, a4, cfg=CFG, published=None, claim_dstar=None, claims=None, tr=None):
    """B..G + сводка, с обязательным числом в логе на каждый блок (иначе прогон
    неотличим от зависания) и stage-точкой trackio на границе каждого блока A–G."""
    published = published or {}
    blocks = {}
    blocks["units"] = block_A(a3, a4, cfg, claims=claims,
                              script_sha={m: (c or {}).get("script_sha256")
                                          for m, c in (claims or {}).items()})
    logline(f"A: units — различий приборов={blocks['units']['n_differences']}, "
            f"структурных строк A2={blocks['units']['n_structural_differences']}, "
            f"зоны Z1 5={list(cfg.zones_5['Z1'])} vs 5b={list(cfg.zones_b['Z1'])}, "
            f"MIN_CONS {cfg.min_cons_5} vs {cfg.min_cons_b}, "
            f"MIN_DOSES {cfg.min_doses_5} vs {cfg.min_doses_b}, "
            f"DOSES {list(cfg.doses)}, N_PERM {cfg.n_perm}, "
            f"общая статистика={blocks['units']['same_stats_both_sides']}")
    tstage(tr, "A_units")

    blocks["zone_sweep"] = block_B(a3, a4, cfg)
    for tag, blk in blocks["zone_sweep"]["sides"].items():
        for n in cfg.doses:
            cells = {b: blk["edges"][b]["doses"][str(n)] for b in blk["edges"]}
            ok_b = [b for b, e in blk["edges"].items() if not e["degenerate"]]
            sig = [b for b in ok_b if cells[b]["seam"]["p"] < cfg.alpha]
            neg_all = all((cells[b]["seam"]["mean"] or 0.0) < 0 for b in ok_b)
            c4 = cells[str(cfg.repro_b)]
            logline(f"B: seam {tag} n{n}: значим {len(sig)}/{len(ok_b)}nondeg границ b∈"
                    f"{[int(b) for b in blk['edges']]} (degenerate: "
                    f"{[int(e['b']) for e in blk['edges'].values() if e['degenerate']]}); "
                    f"sign_neg_all={neg_all}; b={cfg.repro_b} {_fmt(c4['seam'])} | "
                    f"D1={c4['D1']:+.4f} p_D1={c4['D1_p']:.4g} "
                    f"p_D1_persign={c4['p_D1_persign']:.4g}")
        cs = blocks["zone_sweep"]["sides_consistency"]["per_dose"][str(cfg.doses[0])]
        logline(f"B: rho_D1_sides {tag} n{cfg.doses[0]}="
                f"{cs['rho_D1_sides']} (по {cs['n_b_used']}nondeg границам)")
        for n in cfg.doses:
            tc = {c: blk["tails"][c]["doses"][str(n)] for c in blk["tails"]}
            sig = [c for c in tc if tc[c]["tail"]["p"] < cfg.alpha]
            c_last = tc[str(max(int(x) for x in tc))]
            logline(f"B: tail {tag} n{n}: значим {len(sig)}/{len(tc)} границ c∈"
                    f"{blocks['zone_sweep']['tail_sweep']['c_grid']}; c={c_last['window_tail'][0]} "
                    f"{_fmt(c_last['tail'])} | D1_tail={c_last['D1']:+.4f} "
                    f"p_D1={c_last['D1_p']:.4g} p_D1_persign={c_last['p_D1_persign']:.4g}")
    logline(f"B: согласованность сторон rho_D1_sides(n{cfg.doses[-1]})="
            f"{blocks['zone_sweep']['sides_consistency']['per_dose'][str(cfg.doses[-1])]['rho_D1_sides']}, "
            f"по хвосту rho_D1_sides_tail="
            f"{blocks['zone_sweep']['sides_consistency']['rho_D1_sides_tail']}")
    tstage(tr, "B_zone_sweep")

    blocks["agg_sweep"] = block_C(a3, a4, cfg, published=published)
    for tag, blk in blocks["agg_sweep"]["sides"].items():
        for zname, z in blk["zones"].items():
            for agg, rec in z.items():
                logline("C: agg=%s %s %s n=%s | %s" % (
                    agg, tag, zname, len(a3["docs"]) if tag == "AT8_5_abs" else len(a4["docs"]),
                    " | ".join(f"n{n} k={rec[str(n)]['k']}/{rec[str(n)]['n']} "
                               f"p={rec[str(n)]['p']:.3g} "
                               f"m={rec[str(n)]['mean']:+.4f}"
                               + ("" if rec[str(n)].get("theta") is None else
                                  f" θ={rec[str(n)]['theta']:.4f}")
                               for n in cfg.doses)))
            for agg, al in blk["degenerate_aliases"].get(zname, {}).items():
                logline(f"C: alias {tag} {zname}: {agg} ≡ {al['alias_of']} "
                        f"(дегенерат на {al['n_positions']} позициях, дозы {al['doses']})")
        for zname, mag in blk["magnitude_channels"].items():
            logline("C: magnitude(magnitude-канал, mean_abs) %s %s | %s" % (
                tag, zname,
                " | ".join(f"n{n} mean|Δ|={mag[str(n)]['mean_abs']:+.4f} vs "
                           f"p95|null|={mag[str(n)]['null_mean_abs_p95']:+.4f} "
                           f"exceed={mag[str(n)]['exceed_null_p95']}"
                           for n in cfg.doses)))
    for agg, row in blocks["agg_sweep"]["verdict_tree"]["matrix"].items():
        logline(f"C: decide_verdict agg={agg} → " + "; ".join(
            f"{tag}={row[tag]['decide_verdict']}"
            f"(holm{row[tag]['holm_family_size']}, "
            f"совпал_с_опубл={row[tag]['matches_published']})"
            for tag in ("AT8_5_abs", "AT8_5b_norm")))
    for tag, lab in blocks["agg_sweep"]["verdict_tree"]["labels"].items():
        logline(f"C: verdict-метка {tag}: {lab['label']} "
                f"(вердиктов {lab['n_distinct']}: {lab['verdicts_by_agg']})")
    tstage(tr, "C_agg_sweep")

    blocks["weights"] = block_D(a4, cfg, published_verdict=published.get("AT8_5b"),
                                a3=a3)
    w = blocks["weights"]
    logline(f"D: weights s_raw_8 min={w['s_raw_8']['min']:.4f} "
            f"med={w['s_raw_8']['med']:.4f} max={w['s_raw_8']['max']:.4f}; "
            f"у порога 0.05: {w['n_at_floor_005']}/{w['s_raw_8']['n']}; "
            + " ".join(f"rho_raw{k}={v['rho_s_vs_abs_effect_raw']} "
                       f"rho_norm{k}={v['rho_s_vs_abs_effect_normalized']}"
                       for k, v in w["spearman_s_vs_abs_effect"].items()) +
            f"; s_8==машина: {w['s8_variant_bit_identical_to_machine']}" +
            (f"; s_i(AT8_3-стор) med={w['s_i_at8_5_side_reference']['med']:.4f}"
             if w.get("s_i_at8_5_side_reference") else ""))
    for tag, var in w["normalization_variants"].items():
        logline(f"D: norm={tag}: Z2 n16 {_fmt(var['Z2']['16'])} → verdict "
                f"{var['verdict']['verdict_full']} "
                f"(published={published.get('AT8_5b')}, совпал={var['matches_published']})")
    tstage(tr, "D_weights")

    blocks["heterogeneity"] = block_E(a4, cfg)
    het = blocks["heterogeneity"]
    e2 = het["E2_profile_clusters"]
    logline("E1: доли доменов (ΔT/s_i, Z1, n%d): %s" % (
        cfg.doses[-1], " ".join(
            f"{dn}:n={het['E1_domains']['Z1'][str(cfg.doses[-1])][dn]['n']}"
            f"/m={het['E1_domains']['Z1'][str(cfg.doses[-1])][dn]['mean']:+.4f}"
            f"/p={het['E1_domains']['Z1'][str(cfg.doses[-1])][dn]['p']:.2g}"
            for dn in sorted(k for k in het["E1_domains"]["Z1"][str(cfg.doses[-1])]
                             if k != "ALL"))))
    logline(f"E2: best_k={e2['best_k']} (raw {e2['best_k_raw']}, sil_max="
            f"{e2['sil_max_raw']}), sil_null95={e2['sil_null95']} по "
            f"{e2['n_null_ensembles']} нулевым ансамблям (seed {e2['null_ensemble_seed']}, "
            f"sil_null95_by_k={e2['sil_null95_by_k']}); accepted={e2['structure_accepted']}; "
            f"длина профиля={e2['E2_profile_len']}@dose{e2['E2_dose']}; "
            f"label={e2['label']} ({e2['label_reason']})")
    e34 = het["E3_E4_correlations"]
    logline(f"E3/E4: rho(dT,dS)Z1={e34['rho_dT_dS_Z1']} [{e34['rho_dT_dS_Z1_label']}], "
            f"rho(Z1,Z3)={e34['rho_Z1_Z3']} [{e34['rho_Z1_Z3_label']}], "
            f"rho_null(Z1,Z3)={e34['rho_null_Z1_Z3']}, rho(Z1,Z2)={e34['rho_Z1_Z2']}")
    e5 = het["E5_bimodality"]
    logline(f"E5: BC={e5['bc_effect']} (bc_null95={e5['bc_null95']} по "
            f"{e5['null_boot']['n_boot']} bootstrap-нулям, порог {e5['bc_threshold']}); "
            f"frac_center={e5['frac_center_effect']} vs centre_null={e5['centre_null']} "
            f"(порог {e5['centre_threshold']}); pos/neg="
            f"{e5['effect']['n_pos']}/{e5['effect']['n_neg']}; "
            f"hist={e5['effect']['hist10']} → {e5['label']}")
    e6 = het["E6_dose_patterns"]
    logline("E6: группы " + ", ".join(f"{k}:n={v['n']}" for k, v in e6["groups"].items()) +
            f"; share_all_neg={e6['share_all_neg']} share_le1_neg={e6['share_le1_neg']}; "
            "shape-тесты " + (", ".join(f"{k}:obs={v['observed'] if v['observed'] is None else round(v['observed'], 3)}"
                                        f"p={v['p_value']}" for k, v in e6["shape_tests"].items())
                              or "нет пар size>=2") + f" → {e6['label']}")
    logline(f"E: флаги {het['flags']}, ΣH={het['sum_h']} → phenomenon_label="
            f"{het['phenomenon_label']} (undefined: {het['undefined_flags']}); "
            f"next_step={het['next_step'][:80]}…")
    tstage(tr, "E_heterogeneity")

    blocks["threshold_stability"] = block_F(a4, cfg, a3=a3, claim_dstar=claim_dstar)
    for tag, rec in blocks["threshold_stability"].items():
        if tag == "note":
            continue
        for n in cfg.doses:
            z, p, ds = rec["theta_zone"][str(n)], rec["theta_pos"][str(n)], rec["d_star"][str(n)]
            logline(f"F: {tag} n{n} (min_cons={rec['min_cons']}): θ_zone "
                    f"{z['theta_min']:.4f}..{z['theta_max']:.4f}, "
                    f"θ_pos {p['theta_min']:.4f}..{p['theta_max']:.4f}, "
                    f"d* seed0={ds['seed0']} claims={ds['claim_d_star']} "
                    f"совпал={ds['match_claim_seed0']} range={ds['min']}..{ds['max']} "
                    f"values={ds['values']}")
    tstage(tr, "F_threshold_stability")

    blocks["summary"] = summarize(blocks, cfg)
    logline("G: summary zone_sweep " + " ".join(
        f"{tag}/n{n}:{blocks['summary']['zone_sweep'][tag][str(n)]['seam']['label']}"
        for tag in blocks['summary']['zone_sweep'] for n in cfg.doses) +
        "; tail " + " ".join(
            f"{tag}/n{n}:{blocks['summary']['zone_sweep_tail'][tag][str(n)]['tail']['label']}"
            for tag in blocks['summary']['zone_sweep_tail'] for n in cfg.doses) +
        "; agg " + " ".join(f"{tag}/{z}:{blocks['summary']['agg_sweep'][tag][z][str(cfg.doses[-1])]['label']}"
                             for tag in blocks['summary']['agg_sweep']
                             for z in blocks['summary']['agg_sweep'][tag]) +
        f"; verdict_tree "
        f"{ {t: v['label'] for t, v in blocks['summary']['verdict_tree']['labels'].items()} } "
        f"; weights {blocks['summary']['weights']['Z2_last_dose']['label']} "
        f"(вердиктов {blocks['summary']['weights']['n_distinct_verdicts']}) "
        f"| гетерогенность {blocks['summary']['heterogeneity']['phenomenon_label']} "
        f"(ΣH={blocks['summary']['heterogeneity']['sum_h']}) "
        f"| счётчик меток {blocks['summary']['counts']}")
    tstage(tr, "G_summary")
    return blocks


def _log_md5(path):
    """md5 лога на момент дампа (строка DONE печатается позже — это публикуется явно)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        return dict(log_md5=hashlib.md5(data).hexdigest(),
                    log_bytes=int(len(data)),
                    log_lines=int(data.count(b"\n")),
                    md5_rule="md5 лога на момент сериализации артефакта; маркер DONE "
                             "печатается после дампа и в md5 не входит")
    except OSError as e:
        return dict(log_md5=None, log_bytes=None, log_lines=None, error=str(e))


def main(out=OUT, manifest=MANIFEST, log=LOG, use_trackio=True):
    global _LOG_PATH
    _LOG_PATH = log
    t_start = datetime.now(timezone.utc).isoformat()
    logline(f"AT8_5_AUDIT start machine={MACHINE}_{SUBREV} "
            f"log={os.path.relpath(log, ROOT)}")
    tr = init_trackio() if use_trackio else None
    status = "crash"
    rc = 1
    try:
        sha3, sha4 = sha256_file(STORE3), sha256_file(STORE4)
        logline(f"stores: AT8_3 {sha3[:16]}… ({os.path.getsize(STORE3) / 1e6:.1f} MB) "
                f"AT8_4 {sha4[:16]}… ({os.path.getsize(STORE4) / 1e6:.1f} MB)")
        a3, a4 = collect_at8_3(CFG), collect_at8_4(CFG)
        logline(f"data: AT8_3 {len(a3['docs'])} доков d_com={a3['d_com']}; "
                f"AT8_4 {len(a4['docs'])} доков d_com={a4['d_com']} "
                f"(строки матриц упорядочены по имени дока — G_order)")
        tstage(tr, "load")

        g_order = gate_order(a3, a4)
        logline(f"G_order: {'PASS' if g_order['ok'] else 'FAIL'} " +
                " ".join(f"{t}: rows_sorted={d['rows_sorted']} "
                         f"native_sorted={d['native_order_sorted']} "
                         f"(из места {d['n_out_of_place_native']} из {d['n_rows']})"
                         for t, d in g_order["detail"].items()))

        g_sha = gate_sha(sha3, sha4)
        logline(f"G_sha: {'PASS' if g_sha['ok'] else 'FAIL'} " +
                " ".join(f"{t}:{d['match']}" for t, d in g_sha["detail"].items()))
        claims = {tag: json.load(open(path))
                  for tag, path in (("AT8_5", CLAIM5), ("AT8_5b", CLAIM5B))}
        published = {"AT8_5": g_sha["detail"]["AT8_5"]["published_verdict"],
                     "AT8_5b": g_sha["detail"]["AT8_5b"]["published_verdict"]}
        claim_dstar = {tag: {str(n): v.get("d_star")
                             for n, v in (cl.get("per_dose") or {}).items()}
                       for tag, cl in claims.items()}
        g_claim_script = gate_claim_script(claims)
        logline("G_claim_script: " + ("PASS" if g_claim_script["ok"] else "FAIL") +
                " " + " ".join(f"{m}:{d['match']} ({str(d['claim_script_sha256'])[:8]}… "
                               f"vs {d['current_script_sha256'][:8]}…)"
                               for m, d in g_claim_script["detail"].items()))
        tz_prov = claim_tz_provenance(claims)
        logline(f"claim_tz_matches_committed={tz_prov['claim_tz_matches_committed']} " +
                " ".join(f"{m}: claim={str(d['claim_tz_sha256'])[:8]}… vs "
                         f"disk={str(d['current_tz_sha256'])[:8]}… "
                         f"matches_current={d['matches_current']} "
                         f"matches_committed={d['matches_committed']} "
                         f"(версий в git {d['n_committed_versions']})"
                         for m, d in tz_prov["per_machine"].items()))
        tstage(tr, "gates_inputs")

        blocks = run_blocks(a3, a4, CFG, published=published,
                            claim_dstar=claim_dstar, claims=claims, tr=tr)

        g_repro = gate_repro(blocks, CFG)
        logline(f"G_repro: {'PASS' if g_repro['ok'] else 'FAIL'} "
                f"(дочерний процесс, b={g_repro.get('b_edge')}, rc={g_repro.get('child_rc')}, "
                f"маркер={g_repro.get('child_marker')}, "
                f"{g_repro.get('child_elapsed_s')} с, чисел "
                f"{g_repro.get('n_compared_numbers')}, расхождений "
                f"{g_repro.get('n_mismatch')}) {g_repro.get('mismatches', [])[:3]} "
                f"{g_repro.get('note', '')}")
        tstage(tr, "gate_repro")

        g_units = gate_units(blocks["units"]["units"], a3, a4, CFG)
        logline(f"G_units: {'PASS' if g_units['ok'] else 'FAIL'} "
                f"(полей {g_units['n_required']}: запись≠конфиг "
                f"{g_units['n_published_run_failed']}, конфиг≠импорт "
                f"{g_units['n_run_import_failed']}, структура "
                f"{len(g_units['structure_mismatch'])}) "
                f"{g_units['failed_fields'][:5]}")
        g_struct = gate_units_struct(blocks["units"]["structural_diffs"],
                                     {m: (c or {}).get("script_sha256")
                                      for m, c in claims.items()})
        logline(f"G_units_struct: {'PASS' if g_struct['ok'] else 'FAIL'} "
                f"(строк {g_struct['n_rows']}: сниппет не найден "
                f"{g_struct['n_hit_failed']}, sha не совпал "
                f"{g_struct['n_sha_failed']}, публикация "
                f"{g_struct['n_published_failed']}) {g_struct['failed'][:5]}")
        g_zero = gate_zero(blocks)
        logline(f"G_zero: {'PASS' if g_zero['ok'] else 'FAIL'} "
                f"(свёртки в summary={g_zero['summary_aggs_used']}, "
                f"magnitude={g_zero['magnitude_aggs']}, "
                f"нарушений {g_zero['n_offenders']}) {g_zero['offenders'][:3]}")
        tstage(tr, "gates_blocks")

        mem = peak_rss_mb()
        log_md5 = _log_md5(log)
        gates = dict(G_sha=g_sha, G_units=g_units, G_units_struct=g_struct,
                     G_claim_script=g_claim_script, G_repro=g_repro,
                     G_order=g_order, G_zero=g_zero)
        art = dict(experiment="AT8_5_AUDIT", machine=MACHINE,
                   machine_subrevision=SUBREV, mode="reanalysis-disk-only",
                   kind="exploratory-audit", verdict=None,
                   verdict_note=("аудит не выдаёт вердикт T8 и не пересматривает claim "
                                 "AT8_5/AT8_5b (ТЗ §1)"),
                   q_closure_status="unchanged: OPEN (долг) — аудит готовит данные для "
                                    "финального YES/NO, вердикт не меняет",
                   tz=os.path.relpath(TZ, ROOT), tz_sha256=sha256_file(TZ),
                   script=os.path.relpath(__file__, ROOT),
                   script_sha256=sha256_file(__file__),
                   inputs=dict(
                       at8_3=dict(path=os.path.relpath(STORE3, ROOT), sha256=sha3),
                       at8_4=dict(path=os.path.relpath(STORE4, ROOT), sha256=sha4),
                       claim_at8_5=dict(path=os.path.relpath(CLAIM5, ROOT),
                                        sha256=sha256_file(CLAIM5)),
                       claim_at8_5b=dict(path=os.path.relpath(CLAIM5B, ROOT),
                                         sha256=sha256_file(CLAIM5B)),
                       code_at8_5=dict(path=os.path.relpath(A5.__file__, ROOT),
                                       sha256=sha256_file(A5.__file__)),
                       code_at8_5b=dict(path=os.path.relpath(B5.__file__, ROOT),
                                        sha256=sha256_file(B5.__file__)),
                       tz_at8_5=dict(path=os.path.relpath(A5.TZ, ROOT),
                                     sha256=sha256_file(A5.TZ)),
                       tz_at8_5b=dict(path=os.path.relpath(B5.TZ, ROOT),
                                      sha256=sha256_file(B5.TZ)),
                       tz_audit=dict(path=os.path.relpath(TZ, ROOT), sha256=None),
                       audit=dict(path=os.path.relpath(__file__, ROOT),
                                  sha256=sha256_file(__file__))),
                   claim_tz_matches_committed=tz_prov["claim_tz_matches_committed"],
                   claim_tz_provenance=tz_prov,
                   constants=dict(doses=[int(x) for x in CFG.doses],
                                  zones_5={k: [int(x) for x in v]
                                           for k, v in CFG.zones_5.items()},
                                  zones_b={k: [int(x) for x in v]
                                           for k, v in CFG.zones_b.items()},
                                  min_cons_5=int(CFG.min_cons_5),
                                  min_cons_b=int(CFG.min_cons_b),
                                  min_doses_5=int(CFG.min_doses_5),
                                  min_doses_b=int(CFG.min_doses_b),
                                  n_perm=int(CFG.n_perm),
                                  n_boot=int(A5.N_BOOT),
                                  e2_dose=int(CFG.e2_dose),
                                  e2_profile_len=int(CFG.e2_profile_len),
                                  b_edges=[int(x) for x in CFG.b_edges],
                                  degenerate_b=[int(x) for x in CFG.degenerate_b],
                                  c_grid=[int(x) for x in CFG.c_grid],
                                  c_window_hi=int(CFG.c_window_hi),
                                  threshold_seeds=[int(x) for x in CFG.threshold_seeds],
                                  sign_aggs=list(SIGN_AGGS),
                                  magnitude_aggs=list(AGGS_MAGNITUDE),
                                  n_null_ensembles=int(CFG.n_null_ensembles),
                                  e5_null_boot=int(CFG.e5_null_boot)),
                   rules=dict(heterogeneity=blocks["heterogeneity"]["phenomenon_rule"],
                              thresholds=blocks["heterogeneity"]["thresholds"],
                              robustness=blocks["summary"]["rule"],
                              agg_channel=blocks["agg_sweep"]["rule"],
                              verdict_tree=blocks["agg_sweep"]["verdict_tree"]["rule"],
                              zone_sweep=("вывод — вектор (сторона, b, c); p_D1 — "
                                          "агрегатный sign-flip, p_D1_persign публикуется "
                                          "рядом и в вывод не входит"),
                              units_struct="сниппет + script_sha256 файла, regex-совпадение"),
                   seeds=dict(main=SEED, null=CFG.null_seed,
                              n_perm=int(CFG.n_perm),
                              boot_ci_seed=int(CFG.boot_ci_seed),
                              threshold_seeds=[int(x) for x in CFG.threshold_seeds]),
                   memory=dict(mem),
                   blocks=blocks, gates=gates,
                   wall_s=round(time.time() - _t0, 1), started_at=t_start,
                   finished_at=datetime.now(timezone.utc).isoformat(),
                   log=os.path.relpath(log, ROOT), **log_md5,
                   trackio_run=RUN_NAME)
        art["inputs"]["tz_audit"]["sha256"] = art["tz_sha256"]
        g_nan = gate_json(art)
        art["gates"]["G_nan"] = g_nan
        logline(f"G_nan: {'PASS' if g_nan['ok'] else 'FAIL'} "
                f"(плохих полей {g_nan['n_bad']}) {g_nan['bad_paths'][:3]}")
        hard_ok = all(gates[k]["ok"] for k in HARD_GATES if k in gates) and g_nan["ok"]
        art["gates"]["all_hard_pass"] = bool(hard_ok)
        art["status"] = "ok" if hard_ok else "gate_fail"   # то же, что в финальной точке
        if not g_nan["ok"]:
            logline("артефакт НЕ записан: в структуре есть не-JSON поля (см. bad_paths); "
                    "дамповать их с sanitization нельзя (AGENTS п.8)")
            status = "gate_fail"
            rc = 1
            return rc
        dump_json_atomic(art, out)
        dump_json_atomic(dict(experiment="AT8_5_AUDIT", machine=MACHINE,
                              machine_subrevision=SUBREV,
                              artifact=os.path.relpath(out, ROOT),
                              artifact_sha256=sha256_file(out),
                              tz=os.path.relpath(TZ, ROOT), tz_sha256=art["tz_sha256"],
                              script=os.path.relpath(__file__, ROOT),
                              script_sha256=art["script_sha256"],
                              inputs=art["inputs"],
                              claim_tz_matches_committed=art["claim_tz_matches_committed"],
                              peak_rss_mb=mem["peak_rss_mb"],
                              phenomenon_label=blocks["heterogeneity"]["phenomenon_label"],
                              sum_h=blocks["heterogeneity"]["sum_h"],
                              gates={k: bool(art["gates"][k]["ok"])
                                     for k in HARD_GATES},
                              all_hard_gates_pass=bool(hard_ok),
                              log=os.path.relpath(log, ROOT),
                              log_md5=art["log_md5"],
                              status=art["status"],
                              wall_s=art["wall_s"], forwards=0,
                              trackio_run=RUN_NAME,
                              started_at=t_start,
                              finished_at=art["finished_at"]), manifest)
        logline(f"artifact → {os.path.relpath(out, ROOT)} (sha {sha256_file(out)[:16]}…), "
                f"manifest → {os.path.relpath(manifest, ROOT)}, "
                f"peak_rss={mem['peak_rss_mb']} MB, log_md5={art['log_md5']}")
        if not hard_ok:
            logline("ГАЙТЫ: есть FAIL — артефакт записан, но маркер DONE не печатается")
            status = "gate_fail"
            rc = 1
            return rc
        status = "ok"
        rc = 0
        logline(f"wall={art['wall_s']}s peak_rss_mb={mem['peak_rss_mb']} "
                f"AT8_5_AUDIT_DONE")
        return rc
    finally:
        if use_trackio:
            finish_trackio(tr, status)
        if status != "ok":
            logline(f"CRASH/gate_fail: status={status}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--repro-child":
        sys.exit(repro_child_main(sys.argv[2], int(sys.argv[3])))
    sys.exit(main())
