#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S11 r6 «важность против близости» — реализация ТЗ v2 (s11-v3-probe-r6, subrev 2).

ТЗ: docs/TZ_S11_R6_IMPCLOSE.md (v2.1, sha256 b2cbec62...e7460 — сверяется на старте, см. TZ_SHA256).
Фазы ровно по §3: scan -> support (§3.1b, печать чисел) -> решение S1a/S1b -> selection (+selection_sha)
-> measure (k=6) -> эскалация (§3.4, k'_max из фактического P) -> analyze (contrasts, статусы §2.3,
LODO-атрибут §2.4 п.6, closure 4x4) -> verdict + next_step (§9).

Источник чисел — ТЗ v2: FLOOR_R=0.05 (Q_A), FLOOR_D=0.20 (Q_D), s = 225 - j, k_min(n_used),
mean + t-ДИ как основная статистика, бутстрап по документам (SEED_BOOT, B=10000, percentile) — робастность.
mde_80 = coef_n(n_used)*sd_doc/sqrt(n_used) — ТОЛЬКО триггер эскалации и код причины UNKNOWN(POWER).

Переиспользование (только импорт, без копирования формул): s11_v3_probe_zoo (SEED, T_PRED, POOL,
POOL_SHA, coef_n, candidates, bucket, pick_jp, fnum, _rank, pearson, clean, sd1, sel-механика стора).

Режимы:
  --self-check          батарея на синтетике, БЕЗ модели/торча (парсер, формулы, статусы, closure);
  --reanalyze ART       disk-only реанализ contrasts+verdict только из артефакта (G6-8);
  --limit-docs N        смоук на первых N докуках (пишется в deviations, meta.status=ok_smoke);
  обычный прогон         требует модель (запускает запускающий, не исполнитель ТЗ).
Маркер прогона: S11_V3_PROBE_R6_DONE (последняя строка лога и stdout).
"""
import argparse
import ast
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib

# ── M6 / G6-10: 4 потока ДО импорта и загрузки модели (zoo.py:44, :679; run_one.sh даёт 6) ──
N_THREADS = 4
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = str(N_THREADS)

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.artifact_io import dump_json_atomic  # noqa: E402
import s11_v3_probe_zoo as Z  # noqa: E402

# ── машина и провенанс (шапка ТЗ) ────────────────────────────────────────────
MACHINE = "s11-v3-probe-r6"
MACHINE_SUBREVISION = 2
KIND = "probe"
MARKER = "S11_V3_PROBE_R6_DONE"
RUN_NAME = "expS11_probe_r6_r2"
REVISION = "r2"
TZ_PATH = os.path.join(ROOT, "docs", "TZ_S11_R6_IMPCLOSE.md")
TZ_SHA256 = "b2cbec62015cab5bb1b787fb648fdfd79aa9382876661b47fcc0126ff2457460"
STORE_16S = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_16s.json")
STORE_16S_SHA = "ca6719818e5e2128ff168d2ae0d3aeaaa8ff9c503aaa7a4767b7d3df978dadbc"
ZOO_ART = Z.CANON_ART
ZOO_ART_SHA = "d99e2c1645ace89b8132c0ad97c75770a10c5312ad849893c1ab0a5be5d7efb5"
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_r6.log")
REPORT_PATH = os.path.join(ROOT, "docs", "dynamic", "S11_R6_REPORT.md")
SELF_CHECK_ART = "/tmp/s11_r6_selfcheck_artifact.json"

# ── определения полос и расстояния (§0.1 п.5, §3.2 п.3) ──────────────────────
DOCS16 = list(range(16))
T_PRED = Z.T_PRED                          # 224 (F5)
S_OFF = T_PRED + 1                         # s = 225 - j  (единственное определение)
NEAR = (2, 4)
NEAR_WIDE = (2, 8)                         # одна объявленная деградация (§3.2 п.6)
FAR = (24, 48)
S_ANCHOR = 1                               # j = 224, приборный якорь (§3.6)
J_POP = (1, T_PRED)                        # популяция терцилей: все j в [1, 224] (§0.1 п.6)

# ── пороги эффекта (§2.3) ────────────────────────────────────────────────────
FLOOR_R = 0.05                             # Q_A
FLOOR_D = 0.20                             # Q_D
DLN_MAX = math.log(1.5)                    # допуск равенства A (Q_D)
DS_MIN_D = 20                              # Q_D: гарантировано полосами, проверяется явно
PAIRS_MAX_D = 3                            # near-полоса [2,4] = 3 позиции (§3.2 п.4)
PAIRS_MAX_A = 4                            # §3.2 п.5
DS_MAX_A = 1                               # Q_A: |ds| <= 1 внутри far

# ── support / NO_CARRIER (§2.4 S1a, S1b) ─────────────────────────────────────
SUP_MIN_PAIRS = 24
SUP_MIN_DOCS = 10
NC_RATIO = 1.5                             # min_near A / max_far A > 1.5
NC_DOCS_MIN_D = 10                         # >= 10 из 16 доков с ratio > 1.5
NC_DOCS_MIN_A = 8                          # < 8 доков с обеими терцилями (с кандидатами)

# ── k, эскалация, бюджет (§3.4, §3.8) ────────────────────────────────────────
K_START = 6
K_MAX = 24
BUDGET_FWD = 4000
RATE_S_PER_FWD = 0.86                      # F10 (оценка wall)

# ── статистика (§2.3) ────────────────────────────────────────────────────────
SEED = Z.SEED
SEED_BOOT = SEED + 1                       # ТЗ назвал константу, значение не зафиксировал;
                                           # бутстрап — робастность, в правило решения не входит
BOOT_B = 10000
BOOT_METHOD = "percentile"
ALPHA = 0.05
K_MIN_TABLE = {6: 6, 7: 7, 8: 8, 9: 8, 10: 9, 11: 10, 12: 10, 13: 11, 14: 12, 15: 12, 16: 13}
N_LAYER = 12                               # F5: среднее по 12 слоям x 12 головам
N_HEAD = 12
ANCHOR_INF_EXPECT = -3.29                  # F3: медиана inf при s=1 (ожидаемый знак R_anchor = +)

# ── запрещённые подстроки (§5, литеральный список) ───────────────────────────
FORBIDDEN = ["доказано", "доказывает", "механизм", "attention is important", "модель понимает",
             "подтверждает теорию", "закрыт окончательно", "позиция важнее важности",
             "причина веса", "вызывает внимание"]

LOG_F = None
T0 = time.time()
RUN = None
TINFO = {"init_ok": False, "stages": [], "final_status": None, "run_name": RUN_NAME,
         "revision": REVISION, "note": ""}
STATUS = {"status": "crash"}


# ── служебное: лог, хэши, числа в JSON ───────────────────────────────────────
def logline(s):
    line = f"[{time.time() - T0:8.1f}s] {s}"
    print(line, flush=True)
    if LOG_F is not None:
        LOG_F.write(line + "\n")
        LOG_F.flush()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jnum(x):
    """Число для JSON: numpy -> float, нефинитное -> None (G6-5, AGENTS п.4)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def jlist(a):
    return [jnum(x) for x in a]


def s_of(j):
    """Единственное определение расстояния (§0.1 п.5): s = t + 1 - j = 225 - j."""
    return S_OFF - j


def j_of(s):
    return S_OFF - s


def in_band_chk(s_, band):
    """Принадлежность полосы (используется в само-аудите SC-30)."""
    return bool(band[0] <= s_ <= band[1])


def band_js(band):
    """Позиции j, попадающие в полосу по s (j убывает с ростом s)."""
    return [j_of(s) for s in range(band[0], band[1] + 1)]


# ── точный знак-тест и порог k_min (§2.3) ────────────────────────────────────
def sign_p_two_sided(k_same, n):
    """Точный двусторонний биномиальный p для «k_same знаков из n» (math.comb, без scipy)."""
    if n <= 0 or k_same < 0 or k_same > n:
        return None
    tail = sum(math.comb(n, i) for i in range(k_same, n + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def k_min_exact(n):
    """Минимум одинаковых знаков при p <= 0.05 (двусторонний). Таблица ТЗ = частный случай."""
    if n < 2:
        return None
    for k in range(n, 0, -1):
        p = sign_p_two_sided(k, n)
        if p is None or p > ALPHA:
            return k + 1 if k + 1 <= n else None
    return None


def k_min_of(n):
    """Порог числа одинаковых знаков: строка таблицы ТЗ, вне таблицы — то же правило через comb."""
    if n in K_MIN_TABLE:
        return K_MIN_TABLE[n], "tz_table"
    return k_min_exact(n), "comb_exact"


# ── t-квантили (для t-ДИ) и mde-коэффициент (из zoo, m3) ────────────────────
try:
    from scipy import stats as _sps
    HAVE_SCIPY = True

    def t_crit(df):
        return float(_sps.t.ppf(1.0 - ALPHA / 2.0, df))
except Exception:                                          # noqa: BLE001
    HAVE_SCIPY = False
    _T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912,
             7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139, 11: 2.200985, 12: 2.178813,
             13: 2.160369, 14: 2.144787, 15: 2.131450, 16: 2.119905, 17: 2.109816, 18: 2.100922,
             19: 2.093024, 20: 2.085963, 21: 2.079614, 22: 2.073873, 23: 2.068658, 24: 2.063899,
             25: 2.059539, 26: 2.055529, 27: 2.051831, 28: 2.048407, 29: 2.045230, 30: 2.042272}

    def t_crit(df):
        df = int(df)
        if df in _T975:
            return _T975[df]
        return 2.042272 if df < 30 else 1.96


def coef_n(n):
    """t_{.975,n-1} + t_{.80,n-1} — коэффициент mde_80; импортирован из zoo (m3), z-фолбэк внутри."""
    return float(Z.coef_n(max(int(n), 2)))


def boot_ci_mean(vals, seed, B):
    """Перцентильный бутстрап среднего по документам (единица ресэмплинга — документ)."""
    a = np.asarray([v for v in vals if v is not None], float)
    if len(a) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(int(B), len(a)))
    means = a[idx].mean(axis=1)
    return float(np.percentile(means, 100.0 * ALPHA / 2.0)), \
        float(np.percentile(means, 100.0 * (1.0 - ALPHA / 2.0)))


def partial_r(x, y, z):
    """Частная корреляция Пирсона r(x~y|z) = (r_xy - r_xz*r_yz)/sqrt((1-r_xz^2)(1-r_yz^2))."""
    r_xy = Z.corr_pair(x, y, "pearson")
    r_xz = Z.corr_pair(x, z, "pearson")
    r_yz = Z.corr_pair(y, z, "pearson")
    if None in (r_xy, r_xz, r_yz):
        return None
    den = math.sqrt((1.0 - r_xz * r_xz) * (1.0 - r_yz * r_yz))
    if den <= 1e-12:
        return None
    return (r_xy - r_xz * r_yz) / den


def partial_sr(x, y, z):
    """То же по рангам (Спирмен): ранги берутся Z._rank (ранговые партиалы, F4/§3.7)."""
    return partial_r(Z._rank(x), Z._rank(y), Z._rank(z))


def pick_jp_k(doc, j, cand, k=None):
    """Механика pick_jp (F7, zoo.py:142) с номером розыгрыша: ключ f"{doc}|{j}|{k}" (§3.3).

    k=None -> ключ f"{doc}|{j}", т.е. дословно Z.pick_jp (само-аудит сверяет совпадение).
    """
    key = f"{doc}|{j}" if k is None else f"{doc}|{j}|{k}"
    rng = np.random.default_rng(SEED + zlib.crc32(key.encode()) % 100003)
    return int(cand[int(rng.integers(len(cand)))])


# ══════════════════════════════════════════════════════════════════════════════
# СТАТИСТИКА КОНТРАСТА (§2.3): mean по парам дока -> mean по докам, t-ДИ основная,
# бутстрап по документам и медиана — робастность; знак-тест по k_min; mde — вне правила.
# ══════════════════════════════════════════════════════════════════════════════
def contrast_from_pairs(pairs, R_by_pos, docs, floor, exclude=None,
                        seed_boot=SEED_BOOT, boot_b=BOOT_B, boot=True):
    """Контраст вопроса по принятым парам. pairs: dict(doc,kind,j_a,j_b); R_by_pos: {(doc,j): R|None}.

    Возвращает dict схемы §4 (`contrasts.Q_D`/`contrasts.Q_A` без описательных полей).
    Документ без доступных пар -> delta_doc=None (§7 п.4) и НЕ входит в n_used/бутстрап/знак-тест.
    """
    exclude = set(exclude or [])
    delta_doc, n_pairs_doc, skipped = [], [], 0
    for d in docs:
        if d in exclude:
            delta_doc.append(None)
            n_pairs_doc.append(0)
            continue
        diffs, miss = [], 0
        for pr in pairs:
            if pr["doc"] != d:
                continue
            ra, rb = R_by_pos.get((d, pr["j_a"])), R_by_pos.get((d, pr["j_b"]))
            if ra is None or rb is None:
                miss += 1
                continue
            diffs.append(float(ra) - float(rb))
        skipped += miss
        n_pairs_doc.append(len(diffs))
        delta_doc.append(float(np.mean(diffs)) if diffs else None)
    vals = [v for v in delta_doc if v is not None]
    n_used = len(vals)
    a = np.asarray(vals, float)
    mean = float(a.mean()) if n_used else None
    median = float(np.median(a)) if n_used else None
    sd = float(a.std(ddof=1)) if n_used >= 2 else None
    se = None if sd is None else sd / math.sqrt(n_used)
    tc = None if n_used < 2 else t_crit(n_used - 1)
    ci_t = None if (mean is None or se is None) else [mean - tc * se, mean + tc * se]
    ci_boot = boot_ci_mean(vals, seed_boot, boot_b) if boot else (None, None)
    n_pos = sum(1 for v in vals if v > 0)
    n_neg = sum(1 for v in vals if v < 0)
    k_same = max(n_pos, n_neg)
    p_sign = sign_p_two_sided(k_same, n_used) if n_used >= 2 else None
    kmin, kmin_src = (k_min_of(n_used) if n_used >= 2 else (None, "n_used_lt_2"))
    mde = None if (sd is None or n_used < 2) else coef_n(n_used) * sd / math.sqrt(n_used)
    sign = None if mean is None else (1 if mean > 0 else (-1 if mean < 0 else 0))
    return {"floor": floor, "pairs_used": int(sum(n_pairs_doc)), "n_used": int(n_used),
            "n_pairs_by_doc": n_pairs_doc, "delta_doc": [jnum(v) for v in delta_doc],
            "mean": jnum(mean), "median": jnum(median), "sd_doc": jnum(sd), "se_doc": jnum(se),
            "t_crit": jnum(tc), "df": (n_used - 1) if n_used >= 2 else None,
            "ci_t": [jnum(ci_t[0]), jnum(ci_t[1])] if ci_t else None,
            "ci_boot": [jnum(ci_boot[0]), jnum(ci_boot[1])] if ci_boot[0] is not None else None,
            "boot_B": boot_b, "boot_method": BOOT_METHOD, "seed_boot": seed_boot,
            "n_pos": n_pos, "n_neg": n_neg, "n_zero": n_used - n_pos - n_neg,
            "k_same": k_same, "sign_test_p": jnum(p_sign), "k_min": kmin, "k_min_source": kmin_src,
            "coef_of_n": jnum(coef_n(n_used)) if n_used >= 2 else None,
            "mde_80": jnum(mde), "sign": sign,
            "n_pairs_missing_R": skipped, "docs_excluded": sorted(exclude)}


def ci_inside(ci, floor):
    """ДИ целиком внутри (−F, +F) — строго (§2.3, правка R2 Б-1)."""
    return bool(ci is not None and ci[0] is not None and ci[1] is not None
                and ci[0] > -floor and ci[1] < floor)


def ci_excludes_zero(ci):
    return bool(ci is not None and ci[0] is not None and ci[1] is not None
                and (ci[0] > 0 or ci[1] < 0))


def ci_contains_zero(ci):
    return bool(ci is not None and ci[0] is not None and ci[1] is not None
                and ci[0] <= 0 <= ci[1])


def status_of(c, floor, support_state):
    """Статус вопроса по таблице §2.3. Приоритет: NO_CARRIER > YES/YES_NEG > NO/SUB_FLOOR > UNKNOWN.

    Правила дизъюнктны (правка R2 Б-1): NO = CI целиком в полосе И 0 ∈ CI;
    SUB_FLOOR = CI целиком в полосе И 0 ∉ CI; UNKNOWN(AMBIGUOUS) = 0 ∉ CI и CI ⊄ (−F,F).
    mde_80 в правило НЕ входит (M3): только причина UNKNOWN(POWER).
    Возвращает (status, reason).
    """
    if support_state == "NO_CARRIER":
        return "NO_CARRIER", "BAND_EMPTY"
    if support_state != "OK":
        return "UNKNOWN", "POWER_SUPPORT"
    ci, mean = c.get("ci_t"), c.get("mean")
    if ci is None or mean is None or c["n_used"] < 2:
        return "UNKNOWN", "SUPPORT"
    p, k_same, k_min = c.get("sign_test_p"), c.get("k_same"), c.get("k_min")
    sig = (p is not None and p <= ALPHA) and (k_min is not None and k_same >= k_min)
    if ci[0] is not None and ci[0] > floor and sig and c["sign"] == 1:
        return "YES", ""
    if ci[1] is not None and ci[1] < -floor and sig and c["sign"] == -1:
        return "YES_NEG", ""
    if ci_inside(ci, floor) and ci_contains_zero(ci):
        return "NO", ""
    if ci_inside(ci, floor) and ci_excludes_zero(ci):
        return "SUB_FLOOR", ""
    if c.get("mde_80") is not None and c["mde_80"] > floor:
        return "UNKNOWN", "POWER"              # разрешение хуже порога (M3: только код причины)
    return "UNKNOWN", "AMBIGUOUS"              # 0 not in CI и CI не внутри полосы, либо CI шире порога


def apply_lodo(status, reason, stability_value):
    """§2.4 п.6: SIGN_UNSTABLE переводит статус в UNKNOWN с причиной LODO ДО таблицы 4x4.

    Если статус уже UNKNOWN, причина LODO дописывается к имеющейся (next_step §9 обязан покрыть
    обе ветки); статусы YES/YES_NEG/NO/SUB_FLOOR при SIGN_UNSTABLE сбрасываются в UNKNOWN(LODO).
    """
    if stability_value != "SIGN_UNSTABLE":
        return status, reason
    if status == "UNKNOWN":
        return "UNKNOWN", ("LODO" if not reason or "LODO" in reason.split(",")
                           else f"{reason},LODO")
    return "UNKNOWN", "LODO"


# ══════════════════════════════════════════════════════════════════════════════
# S4 УСТОЙЧИВОСТЬ (LODO) — атрибут, НЕ статус (§2.4 п.6); closure 4x4 и next_step.
# ══════════════════════════════════════════════════════════════════════════════
LODO_RULE_TEXT = ("STABLE = 16/16 LODO-пересчётов сохранили и знак, и статус; "
                  "SIGN_UNSTABLE = n_sign < k_min(16) = 13 (собственная значимость машины, §2.3; "
                  "зафиксировано ТЗ v2.1, A-3); "
                  "иначе PARTIAL(m/16), m = min(n_sign, n_status). "
                  "Провенанс: ТЗ v2 порог не фиксировало — значение взято из собственной таблицы k_min "
                  "той же машины (консервативно) и зафиксировано в ТЗ v2.1 (docs/dynamic/S11_R6_EXEC_NOTES.md A-3).")

CLOSURE_TABLE = {  # строка = Q_D, столбец = Q_A, оси ∈ {YES, YES_NEG, NO, UNKNOWN} (§2.4)
    ("YES", "YES"): "BOTH", ("YES", "NO"): "CLOSE", ("YES", "UNKNOWN"): "CLOSE_PARTIAL",
    ("YES", "YES_NEG"): "SIGN_REVERSED",
    ("NO", "YES"): "IMPORTANT", ("NO", "NO"): "NEITHER", ("NO", "UNKNOWN"): "WEIGHT_UNKNOWN",
    ("NO", "YES_NEG"): "SIGN_REVERSED",
    ("UNKNOWN", "YES"): "IMPORTANT_PARTIAL", ("UNKNOWN", "NO"): "DISTANCE_UNKNOWN",
    ("UNKNOWN", "UNKNOWN"): "NOT_DECIDABLE", ("UNKNOWN", "YES_NEG"): "SIGN_REVERSED",
    ("YES_NEG", "YES"): "SIGN_REVERSED", ("YES_NEG", "NO"): "SIGN_REVERSED",
    ("YES_NEG", "UNKNOWN"): "SIGN_REVERSED", ("YES_NEG", "YES_NEG"): "SIGN_REVERSED_BOTH",
}
AXIS_STATUSES = ("YES", "YES_NEG", "NO", "UNKNOWN")


def axis_of(status):
    """Ось таблицы 4x4: SUB_FLOOR трактуется как NO (§2.3), NO_CARRIER обрабатывается до таблицы."""
    if status == "SUB_FLOOR":
        return "NO"
    if status in AXIS_STATUSES:
        return status
    if status == "NO_CARRIER":
        return "UNKNOWN"                # явная подстановка необследованной оси (§2.4, правка R3)
    raise ValueError(f"неизвестный статус вопроса: {status!r}")


def lodo_stability(full, pairs, R_by_pos, docs, floor):
    """16 leave-one-document-out пересчётов -> атрибут stability + два счётчика (§2.4 п.6)."""
    if full.get("sign") is None:
        return {"value": None, "label": "N/A (нет контраста)", "n_runs": 0,
                "n_sign_preserved": None, "n_status_preserved": None, "runs": [],
                "rule": LODO_RULE_TEXT}
    runs = []
    for d in docs:
        c = contrast_from_pairs(pairs, R_by_pos, docs, floor, exclude=[d], boot=False)
        st, rsn = status_of(c, floor, "OK")
        runs.append({"doc_excluded": d, "mean": c["mean"], "sign": c["sign"], "status": st,
                     "reason": rsn, "n_used": c["n_used"]})
    n = len(runs)
    n_sign = sum(1 for r in runs if r["sign"] is not None and r["sign"] == full["sign"])
    n_status = sum(1 for r in runs if r["status"] == full["status_raw"])
    kmin, _ = k_min_of(n)
    if n_sign == n and n_status == n:
        value = "STABLE"
    elif kmin is not None and n_sign < kmin:
        value = "SIGN_UNSTABLE"
    else:
        value = "PARTIAL"
    m = min(n_sign, n_status)
    return {"value": value, "label": ("STABLE" if value == "STABLE" else
                                      (f"{value}" if value == "SIGN_UNSTABLE" else
                                       f"PARTIAL({m}/{n})")),
            "n_runs": n, "n_sign_preserved": n_sign, "n_status_preserved": n_status,
            "k_min_ref": kmin, "runs": runs, "rule": LODO_RULE_TEXT}


def closure_label(status_d, status_a, stab_d, stab_a):
    """Метка closure: таблица 4x4, NO_CARRIER до таблицы, суффиксы после (§2.4)."""
    car_d, car_a = status_d == "NO_CARRIER", status_a == "NO_CARRIER"
    if car_d and car_a:
        base, sfx = "NO_CARRIER_BOTH", []
    else:
        base = CLOSURE_TABLE[(axis_of(status_d), axis_of(status_a))]
        sfx = ["_Q_D_UNTESTABLE"] if car_d else ([] if not car_a else ["_Q_A_UNTESTABLE"])
    for st in (stab_d, stab_a):
        if st == "SIGN_UNSTABLE":
            sfx.append("_UNSTABLE")
        elif st is not None and str(st).startswith("PARTIAL"):
            sfx.append("_PARTIAL_LODO")
    return base + "".join(sfx)


MANDATORY_S9 = ("PARTIAL", "UNKNOWN", "SIGN_REVERSED", "NOT_DECIDABLE", "UNTESTABLE", "NO_CARRIER")


def needs_section9(label):
    """§9 обязателен для меток с PARTIAL/UNKNOWN/SIGN_REVERSED/NOT_DECIDABLE/UNTESTABLE/NO_CARRIER
    и для метки с суффиксом _PARTIAL_LODO при решённых статусах (§2.4, правка R3 MINOR-3)."""
    return any(t in label for t in MANDATORY_S9) or label.endswith("_PARTIAL_LODO")


NEXT_STEP_TEXT = {
    "BAND_EMPTY": ("r7 = разведение осей построением: (а) подсаженный далёкий токен (копия tok с "
                   "высоким A в далёкую позицию, контекст фиксирован, A после вставки меряется заново, "
                   "пара по доку) либо (б) модель с относительным позиционным кодированием; выбор по "
                   "тому, даёт ли (а) >= 24 матченных пары на скане r7 (ТЗ §9, NO_CARRIER/BAND_EMPTY)."),
    "POWER_SUPPORT": ("r7 = тот же дизайн на большем носителе: доки 16 -> 48 (пул n48) либо (а) из "
                      "предыдущей ветки; пороги не меняются (ТЗ §9, UNKNOWN(POWER, SUPPORT))."),
    "POWER": ("r7 = то же измерение шире: доки 16 -> 48 и/или вторая модель; mde по той же формуле, "
              "пороги FLOOR_R/FLOOR_D не меняются (ТЗ §9, UNKNOWN(POWER))."),
    "AMBIGUOUS": ("r7 = то же измерение шире (доки и/или вторая модель) + публикация распределения "
                  "delta_doc; пороги не меняются (ТЗ §9, UNKNOWN(AMBIGUOUS))."),
    "LODO": ("r7 = k до k_max на тех же позициях (бюджет r7 считается отдельно, P фиксирован "
             "selection_sha) + публикация распределения inf_k по докам (ТЗ §9, UNKNOWN(LODO))."),
    "SUB_FLOOR": ("r7 = проверка масштабной зависимости того же контраста (док другой длины и/или "
                  "вторая модель); объявленный порог не снижается (ТЗ §9, SUB_FLOOR)."),
    "SIGN_REVERSED": ("r7 = проверка переноса знака на вторую модель (ТЗ §9, SIGN_REVERSED*)."),
    "INSTRUMENT_DEFECT": ("r7 = починить проваленный гейт и перепустить тот же дизайн с "
                          "machine_subrevision 3; публикуются оба прогона (ТЗ §9, S0)."),
    "PARTIAL_LODO": ("r7 = k до k_max на тех же позициях (ветка UNKNOWN(LODO) ТЗ §9): следующий шаг "
                     "взят из этой ветки, потому что метка обязана §9 только суффиксом _PARTIAL_LODO."),
}
CARD_NOTE = ("Карточка S11 в docs/ref-exp.md: r6 ответил на операционализацию §0 (подстановка одного "
             "токена / наты / слоево-усреднённый видимый счёт A); исходный вопрос T31/T35 в конструкции "
             "r1 не переоткрывался и закрытым не считается (ТЗ §0, §9).")


def next_step_text(label, codes):
    """next_step по кодам причины (ТЗ §9); для решённых меток §9 не наступает, но CARD_NOTE обязателен."""
    parts = []
    if not needs_section9(label):
        return ("Метка решённая, §9 не наступил; обязательная формулировка карточки: " + CARD_NOTE)
    seen = set()
    ordered = list(codes) + (["PARTIAL_LODO"] if label.endswith("_PARTIAL_LODO") else [])
    for c in ordered:
        if c in seen or c not in NEXT_STEP_TEXT:
            continue
        seen.add(c)
        parts.append(NEXT_STEP_TEXT[c])
    if not parts:
        parts.append(NEXT_STEP_TEXT["AMBIGUOUS"])
    return " || ".join(parts + [CARD_NOTE])


# ══════════════════════════════════════════════════════════════════════════════
# ОТБОР (§3.2): кандидаты, терцили, пары Q_D/Q_A — детерминированно, по числам стадии 0.
# ══════════════════════════════════════════════════════════════════════════════
LN_EPS = 1e-12                             # ln(A + 1e-12) для баланса (§7 п.2)


def lnav(a):
    return math.log(float(a) + LN_EPS)


def doc_cand_info(ids):
    """Кандидаты подстановки для j в [1, 224] — та же механика, что zoo.build_window (:259)."""
    ctx = list(ids[:T_PRED + 1])
    cnt_t = {}
    for x in ctx:
        cnt_t[x] = cnt_t.get(x, 0) + 1
    out = {}
    for j in range(J_POP[0], J_POP[1] + 1):
        tok = int(ids[j])
        cand = Z.candidates(cnt_t, ctx, tok)
        out[j] = {"tok": tok, "cnt": int(cnt_t[tok]), "bucket": Z.bucket(cnt_t[tok]),
                  "n_cand": len(cand), "cand": [int(x) for x in cand]}
    return out


def terciles(A, include_j0=False):
    """Терцили A по доку (§0.1 п.6): ВСЕ j в [1, 224], позиции без candidates НЕ исключаются.

    Метки — по средним рангам (тай-ранги, §7 п.3); пороги tercile_thr[doc][2] печатаются.
    include_j0 — только описательная сверка с F8 (см. двусмысленность A-2 в NOTES).
    """
    js = ([0] if include_j0 else []) + list(range(J_POP[0], J_POP[1] + 1))
    a = np.asarray([float(A[j]) for j in js], float)
    ranks = Z._rank(a)
    n = len(js)
    lab = {}
    for idx, j in enumerate(js):
        r = float(ranks[idx])
        lab[j] = "T1" if r <= n / 3.0 else ("T3" if r > 2.0 * n / 3.0 else "T2")
    thr = [jnum(np.quantile(a, 1.0 / 3.0)), jnum(np.quantile(a, 2.0 / 3.0))]
    return lab, thr, {"n_pop": n, "n_zero_A": int((a <= 0).sum()), "rank_rule": "midrank<=n/3 | >2n/3"}


def build_pairs_q_d(doc, A, cand, near_band):
    """Пары Q_D (§3.2 п.4): near-позиции в порядке rng.permutation, far — минимум |dln A|."""
    near_js = [j for j in band_js(near_band) if J_POP[0] <= j <= J_POP[1]]
    far_js = [j for j in band_js(FAR) if J_POP[0] <= j <= J_POP[1]]
    near_ok = [j for j in near_js if cand[j]["n_cand"] > 0]
    far_ok = [j for j in far_js if cand[j]["n_cand"] > 0]
    rng = np.random.default_rng(SEED + doc * 7919 + 101)
    order = [near_ok[i] for i in rng.permutation(len(near_ok))]
    pairs, n_acc = [], 0
    for jn in order:
        rec = {"doc": doc, "kind": "Q_D", "j_a": jn, "j_b": None, "s_a": s_of(jn), "s_b": None,
               "A_a": jnum(A[jn]), "A_b": None, "dlnA": None, "ds": None,
               "n_cand_a": cand[jn]["n_cand"], "n_cand_b": None}
        if not far_ok:
            rec.update(accepted=False, reason="far_band_empty")
            pairs.append(rec)
            continue
        best = min(far_ok, key=lambda jf: (abs(lnav(A[jn]) - lnav(A[jf])), jf))
        dlnA = abs(lnav(A[jn]) - lnav(A[best]))
        ds = abs(s_of(jn) - s_of(best))
        rec.update(j_b=best, s_b=s_of(best), A_b=jnum(A[best]), dlnA=jnum(dlnA), ds=ds,
                   n_cand_b=cand[best]["n_cand"])
        if n_acc >= PAIRS_MAX_D:
            rec.update(accepted=False, reason=f"cap_{PAIRS_MAX_D}_pairs")
        elif dlnA > DLN_MAX:
            rec.update(accepted=False, reason="dlnA_gt_ln1.5")
        elif ds < DS_MIN_D:
            rec.update(accepted=False, reason=f"ds_lt_{DS_MIN_D}")
        else:
            rec.update(accepted=True, reason="")
            n_acc += 1
        pairs.append(rec)
    return pairs, {"n_near": len(near_js), "n_far": len(far_js), "n_near_cand": len(near_ok),
                   "n_near_no_candidates": len(near_js) - len(near_ok), "n_far_cand": len(far_ok)}


def build_pairs_q_a(doc, A, cand, lab):
    """Пары Q_A (§3.2 п.5): внутри far, T3 <-> T1 при |ds| <= 1, до 4 пар, без повторов позиций."""
    far_js = [j for j in band_js(FAR) if J_POP[0] <= j <= J_POP[1]]
    t3 = [j for j in far_js if lab.get(j) == "T3" and cand[j]["n_cand"] > 0]
    t1 = [j for j in far_js if lab.get(j) == "T1" and cand[j]["n_cand"] > 0]
    rng = np.random.default_rng(SEED + doc * 7919 + 202)   # порядок T3: зафиксирован ТЗ v2.1 (A-7)
    order = [t3[i] for i in rng.permutation(len(t3))]
    used, pairs, n_acc = set(), [], 0
    for j3 in order:
        rec = {"doc": doc, "kind": "Q_A", "j_a": j3, "j_b": None, "s_a": s_of(j3), "s_b": None,
               "A_a": jnum(A[j3]), "A_b": None, "dlnA": None, "ds": None,
               "tercile_a": lab.get(j3), "tercile_b": None,
               "n_cand_a": cand[j3]["n_cand"], "n_cand_b": None}
        if j3 in used:
            rec.update(accepted=False, reason="position_reused")
            pairs.append(rec)
            continue
        if n_acc >= PAIRS_MAX_A:
            rec.update(accepted=False, reason=f"cap_{PAIRS_MAX_A}_pairs")
            pairs.append(rec)
            continue
        free = [j1 for j1 in t1 if j1 not in used and abs(s_of(j1) - s_of(j3)) <= DS_MAX_A]
        if not free:
            rec.update(accepted=False, reason=f"no_T1_within_ds{DS_MAX_A}")
            pairs.append(rec)
            continue
        best = min(free, key=lambda j1: (abs(s_of(j1) - s_of(j3)), j1))   # |ds|, при равенстве — меньший j
        rec.update(j_b=best, s_b=s_of(best), A_b=jnum(A[best]), tercile_b=lab.get(best),
                   dlnA=jnum(abs(lnav(A[j3]) - lnav(A[best]))),
                   ds=abs(s_of(j3) - s_of(best)), n_cand_b=cand[best]["n_cand"],
                   accepted=True, reason="")
        used.add(j3)
        used.add(best)
        n_acc += 1
        pairs.append(rec)
    n_far = len(far_js)
    n_t1 = sum(1 for j in far_js if lab.get(j) == "T1")
    n_t3 = sum(1 for j in far_js if lab.get(j) == "T3")
    return pairs, {"n_far": n_far, "n_T1": n_t1, "n_T3": n_t3, "n_T1_cand": len(t1),
                   "n_T3_cand": len(t3), "both_terciles_cand": bool(t1 and t3)}


# ── пред-чек носителя (§3.1b) и решение S1a/S1b (§2.4) ───────────────────────
DLNHIST_EDGES = [DLN_MAX, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0]


def _hist(vals, edges):
    out, prev = [], None
    for e in edges:
        lo = -float("inf") if prev is None else prev
        out.append({"lo": jnum(lo), "hi": jnum(e),
                    "n": int(sum(1 for v in vals if lo < v <= e))})
        prev = e
    out.append({"lo": jnum(prev), "hi": None,
                "n": int(sum(1 for v in vals if v > prev))})
    return out


def support_precheck(docs, A_by_doc, cand_by_doc, lab_by_doc, near_band):
    """Полный скан (не выборка): числа для S1a/S1b ДО первого измерения R (§3.1b)."""
    per_d, pairs = {}, []
    qd = {"near_band": list(near_band), "n_near": [], "n_far": [], "min_near_A": [], "max_far_A": [],
          "ratio": [], "ratio_cand": [], "min_near_A_cand": [], "max_far_A_cand": [],
          "n_near_no_candidates": [], "n_pairs": 0, "n_docs": 0, "n_docs_ratio_gt": 0,
          "n_docs_ratio_gt_cand": 0, "rejected_dlnA": [], "min_abs_dlnA_by_doc": []}
    qa = {"n_pairs": 0, "n_docs": 0, "n_docs_both_terciles": 0, "n_far": [], "n_T1": [], "n_T3": [],
          "n_T1_cand": [], "n_T3_cand": [], "both_terciles_cand": []}
    for d in docs:
        A, cand, lab = A_by_doc[d], cand_by_doc[d], lab_by_doc[d]
        pd, meta_d = build_pairs_q_d(d, A, cand, near_band)
        pa, meta_a = build_pairs_q_a(d, A, cand, lab)
        pairs += pd + pa
        near_js = [j for j in band_js(near_band) if J_POP[0] <= j <= J_POP[1]]
        far_js = [j for j in band_js(FAR) if J_POP[0] <= j <= J_POP[1]]
        near_c = [j for j in near_js if cand[j]["n_cand"] > 0]
        far_c = [j for j in far_js if cand[j]["n_cand"] > 0]
        mn = min((float(A[j]) for j in near_js), default=None)
        mx = max((float(A[j]) for j in far_js), default=None)
        mn_c = min((float(A[j]) for j in near_c), default=None)
        mx_c = max((float(A[j]) for j in far_c), default=None)
        ratio = None if (mn is None or not mx) else mn / mx
        ratio_c = None if (mn_c is None or not mx_c) else mn_c / mx_c
        acc = [p for p in pd if p["accepted"]]
        rej = [p["dlnA"] for p in pd if not p["accepted"] and p["dlnA"] is not None]
        qd["n_near"].append(meta_d["n_near"])
        qd["n_far"].append(meta_d["n_far"])
        qd["min_near_A"].append(jnum(mn))
        qd["max_far_A"].append(jnum(mx))
        qd["ratio"].append(jnum(ratio))
        qd["min_near_A_cand"].append(jnum(mn_c))
        qd["max_far_A_cand"].append(jnum(mx_c))
        qd["ratio_cand"].append(jnum(ratio_c))
        qd["n_near_no_candidates"].append(meta_d["n_near_no_candidates"])
        qd["n_pairs"] += len(acc)
        qd["n_docs"] += int(len(acc) > 0)
        qd["n_docs_ratio_gt"] += int(ratio is not None and ratio > NC_RATIO)
        qd["n_docs_ratio_gt_cand"] += int(ratio_c is not None and ratio_c > NC_RATIO)
        qd["rejected_dlnA"] += rej
        qd["min_abs_dlnA_by_doc"].append(jnum(min([p["dlnA"] for p in pd if p["dlnA"] is not None],
                                                  default=None)))
        acc_a = [p for p in pa if p["accepted"]]
        qa["n_pairs"] += len(acc_a)
        qa["n_docs"] += int(len(acc_a) > 0)
        qa["n_docs_both_terciles"] += int(meta_a["both_terciles_cand"])
        for k in ("n_far", "n_T1", "n_T3", "n_T1_cand", "n_T3_cand"):
            qa[k].append(meta_a[k])
        qa["both_terciles_cand"].append(meta_a["both_terciles_cand"])
        per_d[d] = {"q_d_pairs": len(pd), "q_d_accepted": len(acc), "q_a_pairs": len(pa),
                    "q_a_accepted": len(acc_a)}
    qd["rejected_dlnA_hist"] = _hist(qd["rejected_dlnA"], DLNHIST_EDGES)
    qd["support_ok"] = bool(qd["n_pairs"] >= SUP_MIN_PAIRS and qd["n_docs"] >= SUP_MIN_DOCS)
    qa["support_ok"] = bool(qa["n_pairs"] >= SUP_MIN_PAIRS and qa["n_docs"] >= SUP_MIN_DOCS)
    qd["no_carrier"] = {"code": "BAND_EMPTY", "triggered": bool(not qd["support_ok"] and
                                                                qd["n_docs_ratio_gt"] >= NC_DOCS_MIN_D),
                        "rule": f"NO_CARRIER если >= {NC_DOCS_MIN_D} из 16 документов c "
                                f"min_near A / max_far A > {NC_RATIO} (структурный отказ, §2.4 S1b)",
                        "threshold_docs": NC_DOCS_MIN_D, "ratio_threshold": NC_RATIO,
                        "n_docs_ratio_gt": qd["n_docs_ratio_gt"], "ratio": qd["ratio"],
                        "n_docs_ratio_gt_cand_variant": qd["n_docs_ratio_gt_cand"]}
    qa["no_carrier"] = {"code": "BAND_EMPTY",
                        "triggered": bool(not qa["support_ok"] and
                                          qa["n_docs_both_terciles"] < NC_DOCS_MIN_A),
                        "rule": f"NO_CARRIER если < {NC_DOCS_MIN_A} документов, у которых в far есть "
                                f"T3- и T1-позиция с непустыми candidates (вырожденные терцили, §2.4 S1b)",
                        "threshold_docs": NC_DOCS_MIN_A,
                        "n_docs_both_terciles": qa["n_docs_both_terciles"]}
    return ({"near_band": list(near_band), "docs": list(docs), "q_d": qd, "q_a": qa,
              "per_doc": per_d}, pairs)


def decide_support_q_d(sup):
    """S1a -> S1b для Q_D (§2.4 п.2, п.3): support или структурный отказ."""
    q = sup["q_d"]
    if q["support_ok"]:
        return "OK", ""
    if q["n_docs_ratio_gt"] >= NC_DOCS_MIN_D:
        return "NO_CARRIER", "BAND_EMPTY"
    return "UNKNOWN", "POWER_SUPPORT"


def decide_support_q_a(sup):
    """S1a -> S1b для Q_A: структурный отказ = меньше 8 доков с T3- и T1-позицией с candidates."""
    q = sup["q_a"]
    if q["support_ok"]:
        return "OK", ""
    if q["n_docs_both_terciles"] < NC_DOCS_MIN_A:
        return "NO_CARRIER", "BAND_EMPTY"
    return "UNKNOWN", "POWER_SUPPORT"


def decide_near_band(docs, A_by_doc, cand_by_doc, labs, logf=None):
    """§3.2 п.6: одна заранее объявленная деградация near [2,4] -> [2,8] при NO_CARRIER_D.

    Чистая функция (без модели): вызывается и в прогоне, и в --self-check (designed-сценарий
    guard'а обязан быть протестирован, AGENTS п.2).
    """
    say = logf or (lambda s: None)
    sup, pairs = support_precheck(docs, A_by_doc, cand_by_doc, labs, NEAR)
    st_d, _ = decide_support_q_d(sup)
    st_a, _ = decide_support_q_a(sup)
    band, wide = NEAR, None
    if st_d == "NO_CARRIER":
        sup_w, pairs_w = support_precheck(docs, A_by_doc, cand_by_doc, labs, NEAR_WIDE)
        st_d_w, _ = decide_support_q_d(sup_w)
        wide = {"n_pairs": sup_w["q_d"]["n_pairs"], "n_docs": sup_w["q_d"]["n_docs"],
                "n_docs_ratio_gt": sup_w["q_d"]["n_docs_ratio_gt"], "state": st_d_w,
                "ratio": sup_w["q_d"]["ratio"]}
        sup["q_d"]["wide_check"] = wide
        say(f"NO_CARRIER_D на [2,4] -> деградация §3.2 п.6 на [2,8]: n_pairs={wide['n_pairs']} "
            f"n_docs={wide['n_docs']} n_docs_ratio_gt={wide['n_docs_ratio_gt']} => {st_d_w}")
        if st_d_w != "NO_CARRIER":
            # пред-чек [2,4] (он и вызвал деградацию) сохраняется в финальном артефакте
            # (§3.1b: решение S1a/S1b фиксируется в selection.support; self-explanatory, AGENTS п.10)
            sup_w["q_d"]["narrow_precheck"] = {
                "near_band": list(NEAR), "state": "NO_CARRIER", "code": "BAND_EMPTY",
                "n_pairs": sup["q_d"]["n_pairs"], "n_docs": sup["q_d"]["n_docs"],
                "n_docs_ratio_gt": sup["q_d"]["n_docs_ratio_gt"],
                "ratio": sup["q_d"]["ratio"],
                "rule": f"NO_CARRIER если >= {NC_DOCS_MIN_D} из 16 документов c "
                        f"min_near A / max_far A > {NC_RATIO} (§2.4 S1b)",
                "note": "эти числа вызвали деградацию §3.2 п.6; Q_D выполнен на [2,8]"}
            band, sup, pairs, st_d = NEAR_WIDE, sup_w, pairs_w, st_d_w
    return {"near_band": band, "support": sup, "pairs": pairs,
            "support_state": {"Q_D": st_d, "Q_A": st_a},
            "degraded_to_wide": bool(band == NEAR_WIDE), "wide_check": wide}


def measure_positions(docs, pairs, cand_by_doc, support_state=None):
    """§3.2 п.7: уникальные (doc, j) из принятых пар + ANCHOR (j=224), каждый измеряется один раз.

    Позиции вопроса со статусом NO_CARRIER в список НЕ входят: для такой ветки измерений нет
    (§3.2 п.6), бюджет не тратится. support_state=None -> измеряются все принятые пары.
    """
    skip = {("Q_D" if k == "Q_D" else "Q_A") for k, v in (support_state or {}).items()
            if v == "NO_CARRIER"}
    pos = set()
    for p in pairs:
        if p["accepted"] and p["kind"] not in skip:
            pos.add((p["doc"], p["j_a"]))
            pos.add((p["doc"], p["j_b"]))
    anchors_skipped = []
    for d in docs:
        if cand_by_doc[d][T_PRED]["n_cand"] > 0:
            pos.add((d, T_PRED))
        else:
            anchors_skipped.append(d)
    return sorted(pos), anchors_skipped


def selection_sha(support, pairs, near_band):
    blob = json.dumps({"near_band": list(near_band), "support": support, "pairs": pairs},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# ФОРВАРДЫ (только в обычном прогоне; --self-check и --reanalyze их не вызывают)
# ══════════════════════════════════════════════════════════════════════════════
def load_model():
    """M6/G6-10: 4 потока выставлены до загрузки модели (env в шапке + set_num_threads здесь)."""
    import torch
    torch.set_num_threads(N_THREADS)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(Z.MODEL)
    model = AutoModelForCausalLM.from_pretrained(Z.MODEL, attn_implementation="eager").eval()
    got = int(torch.get_num_threads())
    assert got == N_THREADS, f"G6-10 INSTRUMENT_DEFECT: torch.get_num_threads()={got} != {N_THREADS}"
    return tk, model, torch


def make_fwd_plain(model, torch):
    """Тот же вызов, что store/zoo (batch=1, no-grad, только logits) — ради bit-exact ce0 (G6-1)."""
    def fwd(ctx):
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ctx]), use_cache=False)
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        return lp
    return fwd


def fwd_attn(ctx, model, torch):
    """Стадия 0: logits + attentions одним форвардом; A = mean по 12 слоям и 12 головам (F5)."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ctx]), use_cache=False, output_attentions=True)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        A = torch.stack(out.attentions, 0)                     # (L,B,H,T,T)
        A_lay = A[:, 0, :, T_PRED, :].float().clone()          # (L,H,225) — запрос t=224
    return lp, A_lay


def phase_scan(ids_all, docs, model, torch, nf):
    """§3.1: по одному форварду на документ (префикс ids[:225], eager, fp32, 4 потока)."""
    A_mean, A_layer, ce0, y, doc_T = [], [], [], [], []
    for d in docs:
        ids = ids_all[d]
        ctx = list(ids[:T_PRED + 1])
        lp, A_lay = fwd_attn(ctx, model, torch)
        nf["n"] += 1
        n_l, n_h = int(A_lay.shape[0]), int(A_lay.shape[1])
        assert n_l == N_LAYER and n_h == N_HEAD, \
            f"G6-2 INSTRUMENT_DEFECT: attention shape {n_l}x{n_h} != {N_LAYER}x{N_HEAD}"
        av = A_lay.mean(dim=(0, 1))                            # (225,) — F5: среднее по 12 слоям и 12 головам
        av_l = A_lay.mean(dim=1)                               # (12, 225) — слой-позиция (среднее по головам)
        yy = int(ids[T_PRED + 1])
        A_mean.append(jlist(av.tolist()))
        A_layer.append([jlist(av_l[i].tolist()) for i in range(n_l)])  # [док][слой][225] (схема §4)
        ce0.append(jnum(float(-lp[yy])))
        y.append(yy)
        doc_T.append(len(ids))
    return {"doc_T": doc_T, "A_mean": A_mean, "A_layer": A_layer, "ce0": ce0, "y": y,
            "tercile_thr": None}


def phase_identity(ids_all, docs, fwd, ce0_scan, nf):
    """G6-4: форвард без изменений даёт cej == ce0 (допуск 0.0) — заодно сверяет ce0 со скана."""
    devs = []
    for d in docs:
        ids = ids_all[d]
        lp = fwd(list(ids[:T_PRED + 1]))
        nf["n"] += 1
        devs.append(abs(float(-lp[int(ids[T_PRED + 1])]) - float(ce0_scan[d])))
    return devs


def phase_measure(ids_all, positions, cand_by_doc, ce0_by_doc, y_by_doc, recs, k_from, k_to, fwd, nf):
    """§3.3: k розыгрышей на позицию; сид f"{doc}|{j}|{k}" (§F7 + m4), те же позиции и сиды во 2 волне."""
    for (d, j) in positions:
        ids = ids_all[d]
        ctx0 = list(ids[:T_PRED + 1])
        cand = cand_by_doc[d][j]["cand"]
        ce0, yy = float(ce0_by_doc[d]), int(y_by_doc[d])
        rec = recs[(d, j)]
        for kk in range(k_from, k_to):
            jp = pick_jp_k(d, j, cand, kk)
            assert jp != int(ids[j]), f"INSTRUMENT_DEFECT: jp == tok (doc={d} j={j} k={kk})"
            ctx = list(ctx0)
            ctx[j] = jp
            lp = fwd(ctx)
            nf["n"] += 1
            cej = float(-lp[yy])
            rec["jp"].append(int(jp))
            rec["cej"].append(cej)
            rec["inf"].append(ce0 - cej)
        rec["R"] = float(np.mean([c - ce0 for c in rec["cej"]])) if rec["cej"] else None
        rec["M"] = float(np.mean([abs(v) for v in rec["inf"]])) if rec["inf"] else None
    return recs


def r_by_pos(recs):
    return {k: (None if v.get("R") is None else float(v["R"])) for k, v in recs.items()}


def R_from_half(recs, even):
    """Split-half по чётным/нечётным розыгрышам (§3.6): R только по половине розыгрышей."""
    out = {}
    for k, v in recs.items():
        ce0 = v.get("ce0")
        vals = [v["cej"][i] for i in range(len(v["cej"])) if (i % 2 == 0) == even]
        out[k] = None if (ce0 is None or not vals) else float(np.mean([c - ce0 for c in vals]))
    return out


# ── бюджет и эскалация (§3.4, §3.8) ──────────────────────────────────────────
def k_max_from_P(P, n_scan, budget=BUDGET_FWD):
    """k'_max = min(24, floor((4000 - n_scan)/P)) — из ФАКТИЧЕСКОГО числа позиций P (m5)."""
    if P <= 0:
        return K_MAX
    return int(max(0, min(K_MAX, (budget - n_scan) // P)))


def k_escalate(k, mde, floor, k_allowed):
    """k' = min(k'_max, max(k+1, ceil(k*(mde/floor)^2))) (§3.4); None — эскалация не нужна/невозможна."""
    if mde is None or floor <= 0 or mde <= floor:
        return None
    want = max(int(k) + 1, int(math.ceil(k * (mde / float(floor)) ** 2)))
    got = int(min(k_allowed, want))
    return got if got > k else None


def fwd_estimate(n_docs, P, k):
    """§3.8 + G6-6: печатается ДО измерения; identity-форварды прибора учтены явно (deviation D-1)."""
    meas = int(P) * int(k)
    total = 2 * int(n_docs) + meas                 # n_docs скана + n_docs identity + P*k
    return {"n_docs": int(n_docs), "P": int(P), "k": int(k), "fwd_scan": int(n_docs),
            "fwd_identity": int(n_docs), "fwd_measure": meas, "n_fwd_est": int(total),
            "rate_s_per_fwd_assumed": RATE_S_PER_FWD,
            "wall_est_s": jnum(total * RATE_S_PER_FWD), "budget": BUDGET_FWD}


# ══════════════════════════════════════════════════════════════════════════════
# ГЕЙТЫ G6-1…G6-10 (§3.5) и гейт формулировок (§5). Провал любого G6-1…G6-9 = S0.
# ══════════════════════════════════════════════════════════════════════════════
CJK_RE = re.compile(r"[\u3000-\u9fff\u3040-\u30ff]")
TERM_RE = re.compile(r"важност")                  # §5: «важность» только с «видимый счёт» в строке
TERM_OK = "видимый счёт"


def iter_strings(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_strings(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from iter_strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def wording_hits(obj=None, text=None):
    """Запрещённые подстроки §5 + CJK + терминальное правило «важность» (литерально, m8)."""
    strings = list(iter_strings(obj)) if obj is not None else []
    if text is not None:
        strings.append(("$report", text))
    bad = [{"path": p, "needle": sub} for p, s in strings for sub in FORBIDDEN if sub in s]
    cjk = [{"path": p} for p, s in strings if CJK_RE.search(s)]
    term = [{"path": p} for p, s in strings if TERM_RE.search(s) and TERM_OK not in s]
    return bad, cjk, term


def gate_g6_1(scan, docs, store, zoo_art, tol=1e-12):
    """ce0 скана == ce0 якорей: 16 сравнений по документам (m11), плюс якоря zoo (4 дока)."""
    ce0_scan = {d: float(scan["ce0"][i]) for i, d in enumerate(docs)}
    store_ce0 = {int(x["doc"]): float(x["ce0"]) for x in store.get("doc_info", [])}
    zoo_by_doc, zoo_spread = {}, 0.0
    for r in zoo_art.get("rows", []):
        if r.get("ce0") is None:
            continue
        d = int(r["doc"])
        zoo_by_doc.setdefault(d, []).append(float(r["ce0"]))
    for d, vals in zoo_by_doc.items():
        zoo_spread = max(zoo_spread, max(vals) - min(vals))
    zoo_ce0 = {d: vals[0] for d, vals in zoo_by_doc.items()}
    cmps = [{"doc": d, "src": src, "abs_diff": abs(ce0_scan[d] - tab[d])}
            for src, tab in (("store_16s", store_ce0), ("zoo", zoo_ce0))
            for d in docs if d in tab]
    mx = max((c["abs_diff"] for c in cmps), default=None)
    return {"ok": bool(mx is not None and mx <= tol), "tol": tol, "n_anchor": len(cmps),
            "max_abs_diff": jnum(mx), "n_docs_store": len(store_ce0), "n_docs_zoo": len(zoo_ce0),
            "zoo_ce0_spread_within_doc": jnum(zoo_spread),
            "note": "ce0 в zoo скалярен на доку (m11): сравнений 16+ по документам, не 96"}


def gate_g6_2(scan, docs, store_zoo_rows, tol=1e-6):
    """A скана == attn_mass zoo для 96 строк (доки 0..3, те же j)."""
    am = {d: scan["A_mean"][i] for i, d in enumerate(docs)}
    diffs, n = [], 0
    for r in store_zoo_rows:
        d, j, ref = int(r["doc"]), int(r["j"]), r.get("attn_mass")
        if ref is None or d not in am or am[d][j] is None:
            continue
        diffs.append(abs(float(am[d][j]) - float(ref)))
        n += 1
    mx = max(diffs, default=None)
    return {"ok": bool(mx is not None and mx <= tol), "tol": tol, "n": n,
            "max_abs_diff": jnum(mx), "n_expected": len(store_zoo_rows)}


def gate_g6_3(store_rows, ids_all, cand_by_doc):
    """candidates/pick_jp воспроизводят rows[].jp стора (0 расхождений).

    Полномасштабный прогон: все 384 строки (n == n_expected). Смоук --limit-docs (D-8):
    доки вне cand_by_doc не сканировались — сравниваются только накатанные (n публикуется)."""
    miss, n = [], 0
    for r in store_rows:
        d, j = int(r["doc"]), int(r["j"])
        if d not in cand_by_doc:
            continue
        n += 1
        info = cand_by_doc[d][j]
        tok_ids = int(ids_all[d][j])
        if int(r["tok"]) != info["tok"] or tok_ids != info["tok"]:
            miss.append({"doc": d, "j": j, "why": f"tok store={r['tok']} ids={tok_ids} "
                                                  f"scan={info['tok']}"})
            continue
        if int(r["n_cand"]) != info["n_cand"]:
            miss.append({"doc": d, "j": j, "why": f"n_cand {r['n_cand']} != {info['n_cand']}"})
            continue
        if r.get("bucket") != info["bucket"]:
            miss.append({"doc": d, "j": j, "why": f"bucket {r['bucket']} != {info['bucket']}"})
            continue
        jp = pick_jp_k(d, j, info["cand"]) if info["cand"] else None
        if jp is None or jp != int(r["jp"]):
            miss.append({"doc": d, "j": j, "why": f"jp store={r.get('jp')} != scan={jp}"})
    return {"ok": not miss, "n": n, "n_expected": len(store_rows), "n_mismatch": len(miss),
            "mismatches": miss[:10]}


def gate_g6_4(identity_devs, docs):
    mx = max(identity_devs, default=None)
    return {"ok": bool(mx is not None and mx == 0.0), "tol": 0.0, "n": len(identity_devs),
            "n_docs": len(docs),
            "max_abs_dev": jnum(mx), "note": "одновременно проверка инвариантности ce0 к "
                                             "output_attentions (G6-1, допуск 1e-12)"}


def gate_g6_5(path):
    """G6-5: записанный JSON не содержит NaN/Infinity и читается (dump шёл через dump_json_atomic)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    txt_ok = ("NaN" not in raw) and ("Infinity" not in raw)
    try:
        json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        parsed = True
    except ValueError:
        parsed = False
    probe = False
    try:
        dump_json_atomic({"x": float("nan")}, path + ".nan_probe")
    except ValueError:
        probe = True
    return {"ok": bool(txt_ok and parsed and probe), "readable_strict": parsed,
            "no_nan_literals": txt_ok, "nan_rejected_by_writer": probe}


def gate_g6_6(est, n_forwards, printed_before):
    return {"ok": bool(printed_before and n_forwards <= BUDGET_FWD), "n_fwd_est": est,
            "n_forwards": int(n_forwards), "budget": BUDGET_FWD,
            "printed_before_measurement": bool(printed_before)}


def gate_g6_7(artifact, report_path=REPORT_PATH):
    bad, cjk, term = wording_hits(obj=artifact)
    rep_exists = os.path.exists(report_path)
    if rep_exists:
        with open(report_path, "r", encoding="utf-8") as f:
            bad_r, cjk_r, term_r = wording_hits(text=f.read())
    else:
        bad_r, cjk_r, term_r = [], [], []
    hits = bad + cjk + term + [dict(h, scope="report") for h in bad_r + cjk_r + term_r]
    return {"ok": bool(rep_exists and not hits), "hits": hits, "report_exists": rep_exists,
            "report_path": report_path,
            "note": "до написания отчёта гейт фиксируется как pending (report_exists=false) и "
                    "перепроверяется --reanalyze; артефакт проверят всегда (D-2 в NOTES)"}


def gate_g6_8(base, reart, tol=1e-12):
    """disk-only реанализ воспроизводит contrasts/verdict (G6-8): числа и метка."""
    diffs = []
    for q in ("Q_D", "Q_A"):
        b, r = base["contrasts"][q], reart["contrasts"][q]
        for key in ("mean", "median", "sd_doc", "mde_80", "sign_test_p", "n_used", "k_same"):
            vb, vr = b.get(key), r.get(key)
            if vb is not None and vr is not None:
                diffs.append(abs(float(vb) - float(vr)))
        for key in ("ci_t", "ci_boot"):
            if b.get(key) and r.get(key):
                diffs += [abs(float(x) - float(y)) for x, y in zip(b[key], r[key])]
        if str(b.get("status")) != str(r.get("status")):
            diffs.append(float("nan"))
        if math.isnan(diffs[-1]):
            diffs[-1] = float("inf")            # расхождение статусов = провал гейта
    label_ok = str(base["verdict"]["closure"]) == str(reart["verdict"]["closure"])
    mx = max(diffs, default=0.0)
    return {"ok": bool(mx <= tol and label_ok), "max_abs_diff": jnum(mx), "tol": tol,
            "closure_identical": bool(label_ok), "closure_base": base["verdict"]["closure"],
            "closure_reanalyze": reart["verdict"]["closure"]}


def gate_g6_9(trackio_info):
    return dict(trackio_info, ok=bool(trackio_info.get("init_ok") and trackio_info.get("stages")
                                      and trackio_info.get("final_status")))


def gate_g6_10(meta, store, zoo_art):
    a = [store.get("n_threads"), zoo_art.get("threads")]
    ok = bool(meta.get("n_threads") == N_THREADS and all(x == N_THREADS for x in a))
    return {"ok": ok, "n_threads_meta": meta.get("n_threads"), "n_threads_store_16s": a[0],
            "threads_zoo": a[1], "torch_get_num_threads": meta.get("torch_get_num_threads")}


GATE_ORDER = [f"G6_{i}" for i in range(1, 11)]

S0_PENDING_POST_RUN = ("G6_9",)


def s0_recheck(gates):
    """S0-перепроверка после прогона: только по гейтам, завершённым в run() (ТЗ §2.4 п.1:
    «любой гейт false» — pending/ок=None — НЕ false). G6-9 завершается в __main__
    (финальная trackio-точка trackio_finish): пересчитывается и дописывается в артефакт там;
    при провале G6-9 там же — INSTRUMENT_DEFECT. G6-7: артефактная часть выполняется в run()
    (ok — реальное), отчётная часть pending до --reanalyze (D-2)."""
    return gates_s0({k: v for k, v in gates.items() if k not in S0_PENDING_POST_RUN})


def gates_s0(gates):
    """S0 (§2.4 п.1): терминальные гейты G6-1…G6-9 (G6-7 — после написания отчёта, см. D-2)."""
    keys = [k for k in GATE_ORDER if k in gates and int(k.split("_")[1]) <= 9]
    bad = [k for k in keys if not gates[k].get("ok")]
    return (not bad), keys, bad


# ══════════════════════════════════════════════════════════════════════════════
# ANALYZE (§2.4): контрасты -> статусы -> LODO-атрибут -> closure -> next_step.
# ══════════════════════════════════════════════════════════════════════════════
RULE_TEXT = (
    "S0: провал G6-1…G6-9 => INSTRUMENT_DEFECT (вердикта нет). "
    f"S1a: support вопроса = (пар >= {SUP_MIN_PAIRS} И документов с парами >= {SUP_MIN_DOCS}), иначе S1b. "
    f"S1b: NO_CARRIER(BAND_EMPTY) если для Q_D >= {NC_DOCS_MIN_D} из 16 документов "
    f"min_near A / max_far A > {NC_RATIO}, либо для Q_A документов с T3- и T1-позицией (с candidates) "
    f"< {NC_DOCS_MIN_A}; иначе UNKNOWN(POWER, SUPPORT). "
    f"S2: эскалация одна, k' = min(k'_max, max(k+1, ceil(k*(mde_80/FLOOR)^2))), "
    f"k'_max = min({K_MAX}, floor(({BUDGET_FWD} - 16)/P)) по фактическому P. "
    f"S3: YES = CI_lo > FLOOR И k_same >= k_min(n_used) И p <= 0.05; YES_NEG симметрично; "
    f"NO = CI целиком в (-FLOOR,FLOOR) И 0 в CI; SUB_FLOOR = CI целиком в полосе И 0 вне CI "
    f"(в closure трактуется как NO, публикуется отдельно); UNKNOWN = прочее, причина "
    f"POWER (mde_80 > FLOOR) / LODO / AMBIGUOUS. FLOOR_R = {FLOOR_R} (Q_A), FLOOR_D = {FLOOR_D} (Q_D). "
    "Решающая статистика: mean по парам дока, mean по докам, t-ДИ (df = n_used - 1); "
    "бутстрап по документам и медиана — робастность; mde_80 в правило статуса не входит. "
    "k_min(n_used) 6..16 = 6,7,8,8,9,10,10,11,12,12,13. "
    "S4: LODO = атрибут stability, SIGN_UNSTABLE => UNKNOWN(LODO) до таблицы 4x4; "
    "суффиксы closure: сначала _Q_{D,A}_UNTESTABLE, затем _UNSTABLE/_PARTIAL_LODO. " + LODO_RULE_TEXT)


def reason_code(status, reason):
    if status == "NO_CARRIER":
        return "BAND_EMPTY"
    if status == "SUB_FLOOR":
        return "SUB_FLOOR"
    if status == "YES_NEG":
        return "SIGN_REVERSED"
    if status == "UNKNOWN":
        return reason or "AMBIGUOUS"
    return ""


def analyze(selection, recs, docs, support_state):
    """contrasts (Q_D, Q_A) + verdict; при не-OK support контраст пустой (измерений вопроса нет)."""
    Rb = r_by_pos(recs)
    contr, stab_val = {}, {}
    for name, floor in (("Q_D", FLOOR_D), ("Q_A", FLOOR_R)):
        state = support_state[name]
        acc = [p for p in selection["pairs"] if p["kind"] == name and p["accepted"]]
        c = contrast_from_pairs(acc if state == "OK" else [], Rb, docs, floor)
        c["support_state"] = state
        c["n_pairs_selected"] = len(acc)
        c["status_raw"], c["reason_raw"] = status_of(c, floor, state)
        if state == "OK" and c.get("sign") is not None:
            stab = lodo_stability(c, acc, Rb, docs, floor)
        else:
            stab = {"value": None, "label": "N/A (измерений вопроса нет)", "n_runs": 0,
                    "n_sign_preserved": None, "n_status_preserved": None, "runs": [],
                    "rule": LODO_RULE_TEXT}
        status, reason = apply_lodo(c["status_raw"], c["reason_raw"], stab["value"])
        c.update(status=status, reason=reason, lodo=stab,
                 split_half=(split_half_block(acc, recs, docs, floor) if state == "OK" else {}),
                 label=status + (f"({reason})" if reason else ""))
        contr[name] = c
        stab_val[name] = stab["value"]
    label = closure_label(contr["Q_D"]["status"], contr["Q_A"]["status"],
                          stab_val["Q_D"], stab_val["Q_A"])
    codes = [c for raw in (reason_code(contr["Q_D"]["status"], contr["Q_D"]["reason"]),
                           reason_code(contr["Q_A"]["status"], contr["Q_A"]["reason"]))
             for c in str(raw).split(",") if c]
    verdict = {"closure": label, "q_d": contr["Q_D"]["status"], "q_a": contr["Q_A"]["status"],
               "reason_d": contr["Q_D"]["reason"], "reason_a": contr["Q_A"]["reason"],
               "stability": {"q_d": stab_val["Q_D"], "q_a": stab_val["Q_A"],
                             "detail_d": contr["Q_D"]["lodo"],
                             "detail_a": contr["Q_A"]["lodo"]},
               "rule_text": RULE_TEXT, "next_step": next_step_text(label, [c for c in codes if c]),
               "s9_mandatory": needs_section9(label)}
    return contr, verdict


def escalation_need(contr, k_used, k_allowed):
    """§3.4: одна эскалация; потребность = максимум по вопросам с пройденным support."""
    want, notes = [], []
    for name in ("Q_D", "Q_A"):
        c = contr[name]
        if c.get("support_state") != "OK":
            continue
        kp = k_escalate(k_used, c.get("mde_80"), c["floor"], k_allowed)
        if kp:
            want.append({"q": name, "k_prime": kp, "mde_80": c.get("mde_80"), "floor": c["floor"]})
        else:
            notes.append(f"{name}: mde_80={c.get('mde_80')} <= floor={c['floor']} или недоступно")
    if not want:
        return None, notes
    k_new = max(w["k_prime"] for w in want)
    return k_new, want + notes


# ══════════════════════════════════════════════════════════════════════════════
# ОПИСАТЕЛЬНЫЕ БЛОКИ (§3.6) и сверка со стором (§3.7) — в вердикт НЕ входят.
# ══════════════════════════════════════════════════════════════════════════════
LAYER_GROUPS = {"L0_3": (0, 4), "L4_7": (4, 8), "L8_11": (8, 12)}
BUCKET_GROUPS = {"B1": ("B1",), "B2_B3": ("B2", "B3")}


def split_half_block(acc, recs, docs, floor):
    """Split-half по чётным/нечётным розыгрышам (§3.6): диагностика, в метку не входит."""
    halves = {}
    for even in (True, False):
        Rh = R_from_half(recs, even)
        c = contrast_from_pairs(acc, Rh, docs, floor, boot=False)
        st, rsn = status_of(c, floor, "OK")
        n_draws = [sum(1 for i in range(len(v["cej"])) if (i % 2 == 0) == even)
                   for v in recs.values()]
        halves["even_draws" if even else "odd_draws"] = {
            "n_draws_min": min(n_draws) if n_draws else 0, "n_draws_max": max(n_draws) if n_draws else 0,
            "mean": c["mean"], "ci_t": c["ci_t"], "sd_doc": c["sd_doc"], "n_used": c["n_used"],
            "k_same": c["k_same"], "sign_test_p": c["sign_test_p"], "mde_80": c["mde_80"],
            "status": st + (f"({rsn})" if rsn else "")}
    return halves


def descriptive_blocks(selection, recs, docs, scan, store, support_state=None):
    """Описательные блоки §3.6+§3.7 — только по измеренным позициям.

    Вопрос с support_state != OK (NO_CARRIER / UNKNOWN) не измерялся (§3.2 п.6): для него
    блоков нет — публикуется пометка, а не доступ к неимеющимся recs (баг пойман смоуком)."""
    Rb = r_by_pos(recs)
    accs = {q: [p for p in selection["pairs"] if p["kind"] == q and p["accepted"]]
            for q in ("Q_D", "Q_A")}
    floors = {"Q_D": FLOOR_D, "Q_A": FLOOR_R}
    out = {"layer_thirds": {}, "buckets": {}, "anchor": {}, "metric_M": {}, "store_check": {}}
    for q, acc in accs.items():
        if support_state is not None and support_state.get(q) != "OK":
            out["layer_thirds"][q] = {"note": f"вопрос не измерялся (support_state="
                                   f"{support_state.get(q)}) — описательных блоков нет (§3.6, §3.2 п.6)"}
            out["buckets"][q] = dict(out["layer_thirds"][q])
            out["metric_M"][q] = dict(out["layer_thirds"][q])
            continue
        floor = floors[q]
        Mb = {k: v.get("M") for k, v in recs.items()}
        cm = contrast_from_pairs(acc, Mb, docs, floor, boot=False)
        main = contrast_from_pairs(acc, Rb, docs, floor, boot=False)
        out["metric_M"][q] = {"delta_M_mean": cm["mean"], "delta_M_ci_t": cm["ci_t"],
                              "delta_R_mean": main["mean"],
                              "sign_match": (None if (cm["sign"] is None or main["sign"] is None)
                                             else bool(cm["sign"] == main["sign"])),
                              "note": "расхождение знака = пометка «амплитудное чтение шумовое», "
                                      "на метку не влияет (§3.6)"}
        # слой-трети: те же позиции и те же пары (selection заморожен), публикуется качество
        # балансировки A по группам слоёв + тот же Delta (R от слоёв не зависит)
        A_layer = {d: scan["A_layer"][i] for i, d in enumerate(docs)}
        lt = {}
        for gname, (lo, hi) in LAYER_GROUPS.items():
            dl, n_used = [], 0
            for p in acc:
                ja, jb = p["j_a"], p["j_b"]
                if None in (A_layer.get(p["doc"]),):
                    continue
                va = float(np.mean([A_layer[p["doc"]][L][ja] for L in range(lo, hi)]))
                vb = float(np.mean([A_layer[p["doc"]][L][jb] for L in range(lo, hi)]))
                dl.append(abs(lnav(va) - lnav(vb)))
                n_used += 1
            lt[gname] = {"n_pairs": n_used, "mean_abs_dlnA": jnum(np.mean(dl) if dl else None),
                         "median_abs_dlnA": jnum(np.median(dl) if dl else None),
                         "max_abs_dlnA": jnum(max(dl, default=None)),
                         "delta_same_as_main": main["mean"],
                         "note": "пары заморожены selection_sha, поэтому Delta та же; "
                                 "публикуется балансировка A по группам слоёв"}
        out["layer_thirds"][q] = lt
        bk = {}
        for gname, bs in BUCKET_GROUPS.items():
            sel = [p for p in acc if {recs[(p["doc"], p["j_a"])]["bucket"],
                                      recs[(p["doc"], p["j_b"])]["bucket"]} <= set(bs)]
            c = contrast_from_pairs(sel, Rb, docs, floor, boot=False)
            bk[gname] = {"n_pairs": len(sel), "mean": c["mean"], "ci_t": c["ci_t"],
                         "n_used": c["n_used"], "k_same": c["k_same"], "sd_doc": c["sd_doc"]}
        out["buckets"][q] = bk
    anc = [{"doc": d, "R_anchor": jnum(recs[(d, T_PRED)]["R"]),
            "inf_anchor_mean": jnum(-float(recs[(d, T_PRED)]["R"])) if recs[(d, T_PRED)]["R"]
            is not None else None,
            "M_anchor": jnum(recs[(d, T_PRED)]["M"])}
           for d in docs if (d, T_PRED) in recs and recs[(d, T_PRED)].get("R") is not None]
    rs = [a["R_anchor"] for a in anc if a["R_anchor"] is not None]
    out["anchor"] = {"s": S_ANCHOR, "j": T_PRED, "n_docs_measured": len(anc), "per_doc": anc,
                     "median_R_anchor": jnum(np.median(rs) if rs else None),
                     "n_positive": int(sum(1 for v in rs if v > 0)),
                     "expectation": f"ожидание F3: медиана inf(s=1) = {ANCHOR_INF_EXPECT} => "
                                    "медиана R_anchor = +3.29 (приборная проверка знака и величины)",
                     "deviation_check": bool(rs and np.median(rs) > 0)}
    rows = [r for r in store.get("rows", []) if r.get("status") == "ok" and r.get("inf") is not None]
    amap = {d: scan["A_mean"][i] for i, d in enumerate(docs)}
    xs, As, ss = [], [], []
    for r in rows:
        d, j = int(r["doc"]), int(r["j"])
        if d not in amap or amap[d][j] is None:
            continue
        xs.append(-float(r["inf"]))               # R при k=1 (стор): R = cej - ce0 = -inf
        As.append(float(amap[d][j]))
        ss.append(s_of(j))
    out["store_check"] = {"n_rows": len(xs), "unit": "наты, k=1 (стор 16s)",
                          "R_definition": "R_store = -inf_store", "s_definition": "s = 225 - j",
                          "partial_R_A_given_s_rank": jnum(partial_sr(xs, As, ss)),
                          "partial_R_s_given_A_rank": jnum(partial_sr(xs, ss, As)),
                          "corr_s_A": jnum(Z.corr_pair(ss, As, "pearson")),
                          "corr_s_A_spearman": jnum(Z.corr_pair(ss, As, "spearman")),
                          "note": "§3.7: стор не стратифицирован по A (F6); расхождение знака — "
                                  "пометка, не смена метки"}
    return out


# ══════════════════════════════════════════════════════════════════════════════
# DISK-ONLY РЕАНАЛИЗ (G6-8): contrasts + verdict ТОЛЬКО из артефакта.
# Ни стора, ни zoo, ни модели, ни токенизатора — только переданный dict.
# ══════════════════════════════════════════════════════════════════════════════
def recs_from_artifact(art):
    recs = {}
    for p in art.get("measure", {}).get("positions", []):
        recs[(int(p["doc"]), int(p["j"]))] = {
            "doc": int(p["doc"]), "j": int(p["j"]), "ce0": p.get("ce0"), "bucket": p.get("bucket"),
            "cej": [x for x in (p.get("cej") or []) if x is not None],
            "inf": [x for x in (p.get("inf") or []) if x is not None],
            "R": p.get("R"), "M": p.get("M")}
    return recs


def support_state_from_art(art):
    """Вердикт пересчитывается по ЧИСЛАМ support из артефакта + assert на совпадение со stored."""
    sup = art["selection"]["support"]
    st = {"Q_D": decide_support_q_d(sup)[0], "Q_A": decide_support_q_a(sup)[0]}
    stored = art["selection"].get("support_state")
    assert stored is None or dict(stored) == st, \
        f"support_state в артефакте {stored} != пересчитанный из чисел {st}"
    art["selection"]["support_state_recomputed"] = st
    return st


def analyze_from_artifact(art):
    docs = [int(d) for d in art["selection"]["support"]["docs"]]
    recs = recs_from_artifact(art)
    state = support_state_from_art(art)
    return analyze({"pairs": art["selection"]["pairs"]}, recs, docs, state)


def reanalyze(artifact_path, out_path=None, quiet=False):
    """--reanalyze <artifact>: пересчёт contrasts/verdict из файла; сверка с сохранёнными числами."""
    with open(artifact_path, "r", encoding="utf-8") as f:
        art = json.load(f)
    contr, verdict = analyze_from_artifact(art)
    base = {"contrasts": art.get("contrasts", {}), "verdict": art.get("verdict", {})}
    reart = {"contrasts": contr, "verdict": verdict}
    g = gate_g6_8(base, reart) if base["contrasts"] and base["verdict"] else \
        {"ok": None, "note": "в артефакте нет contrasts/verdict — сравнивать нечего"}
    out = {"source": "s11_v3_probe_r6 --reanalyze", "machine": art.get("machine"),
           "machine_subrevision": art.get("meta", {}).get("machine_subrevision"),
           "artifact_path": artifact_path, "artifact_sha256": sha256_file(artifact_path),
           "contrasts": contr, "verdict": verdict,
           "gates_reanalyze": {"G6_8": g, "G6_7": gate_g6_7(art)},
           "marker": MARKER + " (reanalyze)"}
    path = out_path or (artifact_path + ".reanalyze.json")
    dump_json_atomic(out, path)
    if not quiet:
        for q in ("Q_D", "Q_A"):
            c = contr[q]
            logline(f"reanalyze {q}: status={c.get('label')} mean={c.get('mean')} "
                    f"ci_t={c.get('ci_t')} n_used={c.get('n_used')} k_same={c.get('k_same')} "
                    f"p={c.get('sign_test_p')} mde={c.get('mde_80')} "
                    f"stability={c.get('lodo', {}).get('label')}")
        logline(f"reanalyze closure={verdict['closure']} | G6_8 ok={g.get('ok')} "
                f"max_abs_diff={g.get('max_abs_diff')} closure_identical={g.get('closure_identical')}")
        logline(f"reanalyze G6_7 (артефакт+отчёт): ok={out['gates_reanalyze']['G6_7']['ok']} "
                f"report_exists={out['gates_reanalyze']['G6_7']['report_exists']} "
                f"hits={len(out['gates_reanalyze']['G6_7']['hits'])}")
        logline(f"reanalyze artifact -> {path}")
    return out, g


# ══════════════════════════════════════════════════════════════════════════════
# trackio (AGENTS §7): run expS11_probe_r6_r2, revision r2, t=0 config, stage-точки, финал status.
# ══════════════════════════════════════════════════════════════════════════════
def trackio_init(args, self_sha, started, pool_sha, log_md5):
    info = {"run_name": RUN_NAME, "revision": REVISION, "init_ok": False, "stages": [],
            "final_status": None, "note": ""}
    RUN = None
    if getattr(args, "no_trackio", False):
        info["note"] = "--no-trackio: точки не пишутся (G6_9 фиксируется как не исполнен)"
        return None, info
    try:
        import trackio
        RUN = trackio.init(project="prism", name=RUN_NAME, group="PROBE",
                           config={"started_at": started, "device": "cpu", "model": Z.MODEL,
                                   "log": args.log, "md5": log_md5, "revision": REVISION,
                                   "script_sha": self_sha, "seed": SEED, "seed_boot": SEED_BOOT,
                                   "pool_sha256": pool_sha, "t_pred": T_PRED,
                                   "threads": N_THREADS, "machine": MACHINE,
                                   "machine_subrevision": MACHINE_SUBREVISION,
                                   "tz_sha256": TZ_SHA256, "floor_r": FLOOR_R, "floor_d": FLOOR_D,
                                   "k_start": K_START, "budget_fwd": BUDGET_FWD})
        info["init_ok"] = True
    except Exception as e:                                          # noqa: BLE001
        info["note"] = f"trackio init FAILED: {type(e).__name__}: {e}"
    return RUN, info


def tlog(stage, info):
    if RUN is None:
        return
    info["stages"].append({"stage": stage, "stage_s": round(time.time() - T0, 1)})
    try:
        RUN.log({"stage": stage, "stage_s": round(time.time() - T0, 1)}, step=time.time() - T0)
    except Exception:                                               # noqa: BLE001
        pass


def mlog(d, info):
    info["n_points"] = int(info.get("n_points", 0)) + 1
    if RUN is None:
        return
    try:
        RUN.log(d, step=time.time() - T0)
    except Exception:                                               # noqa: BLE001
        pass


def trackio_finish(RUN, info, status):
    info["final_status"] = status
    if RUN is None:
        return
    try:
        RUN.log({"finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                 "status": status, "duration_s": round(time.time() - T0, 1)},
                step=time.time() - T0)
        RUN.finish()
    except Exception:                                               # noqa: BLE001
        pass


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="S11 r6 (s11-v3-probe-r6) — ТЗ docs/TZ_S11_R6_IMPCLOSE.md v2.1")
    ap.add_argument("--log", default=CANON_LOG)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_r6.json"))
    ap.add_argument("--reanalyze", metavar="ARTIFACT", default=None,
                    help="disk-only пересчёт contrasts/verdict из артефакта (G6-8), без стора/zoo/модели")
    ap.add_argument("--reanalyze-out", metavar="PATH", default=None)
    ap.add_argument("--self-check", action="store_true",
                    help="батарея правил на синтетике, без модели (статусы, closure, k_min, сиды)")
    ap.add_argument("--limit-docs", type=int, default=0,
                    help="смоук: только первые N документов (verdict не публикуется как результат)")
    ap.add_argument("--no-trackio", action="store_true")
    return ap.parse_args(argv)


def print_support(sup, near_band):
    """§3.1b: числа пред-чека печатаются ДО первого измерения R."""
    qd, qa = sup["q_d"], sup["q_a"]
    logline(f"пред-чек §3.1b near_band={near_band}: n_pairs_Q_D={qd['n_pairs']} "
            f"n_docs_Q_D={qd['n_docs']} support_ok={qd['support_ok']} | "
            f"n_pairs_Q_A={qa['n_pairs']} n_docs_Q_A={qa['n_docs']} support_ok={qa['support_ok']} | "
            f"n_docs(min_near/max_far>{NC_RATIO})={qd['n_docs_ratio_gt']} (порог {NC_DOCS_MIN_D}) | "
            f"n_docs_QA_obe_tercili={qa['n_docs_both_terciles']} (порог {NC_DOCS_MIN_A})")
    for i, d in enumerate(sup["docs"]):
        logline(f"  doc={d:2d} n_near={qd['n_near'][i]:2d} n_far={qd['n_far'][i]:2d} "
                f"min_nearA={qd['min_near_A'][i]} max_farA={qd['max_far_A'][i]} "
                f"ratio={qd['ratio'][i]} near_without_cand={qd['n_near_no_candidates'][i]} "
                f"min|dlnA|={qd['min_abs_dlnA_by_doc'][i]} | Q_A: n_T3={qa['n_T3'][i]} "
                f"n_T1={qa['n_T1'][i]} T3_cand={qa['n_T3_cand'][i]} T1_cand={qa['n_T1_cand'][i]} "
                f"both={qa['both_terciles_cand'][i]}")
    logline(f"  отбраковки Q_D по |dlnA| (порог {DLN_MAX:.4f}): " +
            "; ".join(f"({h['lo']},{h['hi']}]:{h['n']}" for h in qd["rejected_dlnA_hist"]))
    logline("  ожидание F11/F12: n_docs_Q_D <~ 4 => NO_CARRIER_D; n_pairs_Q_A 4-25")


def phase_prepare(args):
    """Фазы scan -> support -> решение S1a/S1b -> selection (до измерений R)."""
    global LOG_F, RUN, TINFO, T0
    started = datetime.datetime.now().isoformat(timespec="seconds")
    T0 = time.time()
    STATUS["started_at"] = started
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    LOG_F = open(args.log, "w")
    self_sha = sha256_file(__file__)
    tz_sha = sha256_file(TZ_PATH)
    store_sha = sha256_file(STORE_16S)
    zoo_sha = sha256_file(ZOO_ART)
    pool_sha = sha256_file(Z.POOL)
    assert tz_sha == TZ_SHA256, f"sha ТЗ {tz_sha} != ожидаемый {TZ_SHA256} (правила могли измениться)"
    assert store_sha == STORE_16S_SHA, f"sha стора {store_sha} != {STORE_16S_SHA}"
    assert zoo_sha == ZOO_ART_SHA, f"sha zoo-артефакта {zoo_sha} != {ZOO_ART_SHA}"
    assert pool_sha == Z.POOL_SHA, f"sha пула {pool_sha} != {Z.POOL_SHA}"
    store = json.load(open(STORE_16S))
    zoo_art = json.load(open(ZOO_ART))
    pool = json.load(open(Z.POOL))
    # md5 в config — лог на момент init (он только что создан); финальный md5 — отдельной точкой
    RUN, TINFO = trackio_init(args, self_sha, started, pool_sha,
                              md5_file(args.log) if os.path.exists(args.log) else None)
    logline(f"{MACHINE} r{MACHINE_SUBREVISION} start {started} model={Z.MODEL} t={T_PRED} "
            f"seed={SEED} seed_boot={SEED_BOOT} threads={N_THREADS} sha16={self_sha[:16]}")
    logline(f"правила: FLOOR_R={FLOOR_R} (Q_A) FLOOR_D={FLOOR_D} (Q_D) s=225-j "
            f"k_min(6..16)={','.join(str(K_MIN_TABLE[n]) for n in range(6, 17))} "
            f"coef_n(16)={coef_n(16):.4f} (scipy={HAVE_SCIPY}) t_crit(15)={t_crit(15):.6f}")
    docs = DOCS16[:args.limit_docs] if args.limit_docs else DOCS16
    deviations = [
        {"id": "D-1", "note": "в n_fwd_est явно учтены identity-форварды прибора (по 1 на документ): "
                              "формула §3.8 16+P*k их не содержит; жёсткий гейт <= 4000 соблюдается"},
        {"id": "D-2", "note": "G6-7 включает отчёт docs/dynamic/S11_R6_REPORT.md, который пишется после "
                              "прогона; в артефакте гейт фиксируется как report_exists=false (pending) и "
                              "перепроверяется --reanalyze"},
        {"id": "D-3", "note": f"SEED_BOOT={SEED_BOOT}: зафиксирован ТЗ v2.1 (A-2); бутстрап — робастность, "
                              "в правило решения не входит"},
        {"id": "D-4", "note": "порог SIGN_UNSTABLE зафиксирован ТЗ v2.1 (A-3): счётчик знака < k_min(16)=13, "
                              "см. LODO_RULE_TEXT"},
        {"id": "D-5", "note": "популяция терцилей = j в [1,224] (§0.1 п.6, «единственное определение»); "
                              "F8 упоминает j=0 в популяции — противоречие, реализована нормативная "
                              "глава, вариант с j=0 публикуется описательно (NOTES A-4)"},
        {"id": "D-6", "note": "сид порядка T3-позиций для Q_A зафиксирован ТЗ v2.1 (A-7): "
                              "SEED + doc*7919 + 202, публикуется в selection.seed_pair_order"},
        {"id": "D-7", "note": "повторное использование far-позиции в нескольких парах Q_D ТЗ не запрещено "
                              "(в отличие от Q_A); число повторов публикуется в selection"},
    ]
    if args.limit_docs:
        deviations.append({"id": "D-8", "note": f"--limit-docs={args.limit_docs}: смоук, verdict не "
                                                "публикуется как результат (meta.status=ok_smoke)"})
    # ── стадия 0: скан внимания (16 форвардов) ────────────────────────────────
    tk, model, torch = load_model()
    ids_all = [tk(x, add_special_tokens=False)["input_ids"] for x in pool["texts"]]
    assert min(len(ids_all[d]) for d in docs) > T_PRED + 1, "T <= t+1: док короче префикса"
    nf = {"n": 0}
    scan = phase_scan(ids_all, docs, model, torch, nf)
    tlog("scan", TINFO)
    logline(f"скан: docs={len(docs)} A_mean[225] на документ, "
            f"ce0[:4]={[round(v, 6) for v in scan['ce0'][:4]]} wall={time.time()-T0:.1f}s fwd={nf['n']}")
    labs, thr, terc_meta = {}, {}, {}
    A_by_doc, cand_by_doc = {}, {}
    for i, d in enumerate(docs):
        lab, t2, tm = terciles(scan["A_mean"][i])
        labs[d], thr[d], terc_meta[d] = lab, t2, tm
        A_by_doc[d] = [float(x) for x in scan["A_mean"][i]]
        cand_by_doc[d] = doc_cand_info(ids_all[d])
    scan["tercile_thr"] = [thr[d] for d in docs]
    # описательная сверка с F8 (j=0 в популяции): пороги variante публикуются рядом (D-5, NOTES A-4)
    scan["tercile_thr_incl_j0"] = [terciles(scan["A_mean"][i], include_j0=True)[1]
                                   for i in range(len(docs))]
    scan["tercile_population_j"] = list(J_POP)
    scan["tercile_note"] = ("нормативная популяция j в [1,224] (§0.1 п.6); вариант с j=0 (F8) — "
                            "описательно, в отборе не участвует")
    logline("терцили A (tercile_thr[doc][2]): " +
            "; ".join(f"d{d}:{thr[d][0]:.6f}/{thr[d][1]:.6f}(n0={terc_meta[d]['n_zero_A']})" for d in docs))
    # ── пред-чек носителя и решение S1a/S1b (до измерений) ───────────────────
    dec = decide_near_band(docs, A_by_doc, cand_by_doc, labs, logf=logline)
    sup, pairs, support_state = dec["support"], dec["pairs"], dec["support_state"]
    near_band = dec["near_band"]
    print_support(sup, near_band)
    if dec["degraded_to_wide"]:
        deviations.append({"id": "D-9", "note": "near_band=wide: Q_D выполняется на s в [2,8] "
                                                "(s в [5,8] разбавляет near-сторону: F3 медиана "
                                                "|inf| 0.0829 против 0.3978)"})
        print_support(sup, near_band)
    band_name = "wide" if dec["degraded_to_wide"] else "narrow"
    selection = {"pairs": pairs, "support": sup, "near_band": band_name,
                 "support_state": support_state, "seed_pair_order": {"Q_D": "SEED+doc*7919+101",
                                                                    "Q_A": "SEED+doc*7919+202"}}
    positions, anchors_skipped = measure_positions(docs, pairs, cand_by_doc, support_state)
    P = len(positions)
    far_use = {}
    for p in pairs:
        if p["kind"] == "Q_D" and p["accepted"]:
            far_use[(p["doc"], p["j_b"])] = far_use.get((p["doc"], p["j_b"]), 0) + 1
    selection["q_d_far_reuse"] = {"n_far_positions": len(far_use),
                                  "n_reused": int(sum(1 for v in far_use.values() if v > 1))}
    selection["anchors_skipped_no_candidates"] = anchors_skipped
    selection["n_positions"] = P
    pop_n = [(cand_by_doc[d][j]["n_cand"], j) for d in docs
             for j in range(J_POP[0], J_POP[1] + 1)]
    sel_n = [cand_by_doc[d][j]["n_cand"] for (d, j) in positions]
    selection["n_candidates"] = {
        "n_population_positions": len(pop_n),
        "n_positions_without_candidates": int(sum(1 for v, _ in pop_n if v == 0)),
        "j_without_candidates": sorted(int(j) for v, j in pop_n if v == 0),
        "min_n_cand_population": int(min(v for v, _ in pop_n)),
        "mean_n_cand_population": jnum(sum(v for v, _ in pop_n) / max(1, len(pop_n))),
        "min_n_cand_measured": int(min(sel_n)) if sel_n else None,
        "mean_n_cand_measured": jnum(sum(sel_n) / len(sel_n)) if sel_n else None}
    sha_sel = selection_sha(sup, pairs, near_band)
    selection["selection_sha"] = sha_sel
    logline(f"отбор заморожен: P={P} позиций (вкл. ANCHOR {len(docs) - len(anchors_skipped)}), "
            f"anchors без candidates={anchors_skipped}, far_reuse={selection['q_d_far_reuse']}, "
            f"selection_sha={sha_sel[:16]}")
    mlog({"P": P, "n_docs": len(docs)}, TINFO)
    tlog("support", TINFO)
    return dict(started=started, self_sha=self_sha, pool=pool, pool_sha=pool_sha, store=store,
                zoo_art=zoo_art, ids_all=ids_all, docs=docs, scan=scan,
                cand_by_doc=cand_by_doc, selection=selection, support_state=support_state,
                positions=positions, P=P, nf=nf, model=model, torch=torch, TINFO=TINFO,
                deviations=deviations)


def build_recs(docs, positions, scan, cand_by_doc):
    recs = {}
    idx = {d: i for i, d in enumerate(docs)}
    for (d, j) in positions:
        i = idx[d]
        info = cand_by_doc[d][j]
        recs[(d, j)] = {"doc": d, "j": j, "s": s_of(j), "A": jnum(scan["A_mean"][i][j]),
                        "A_layers": [jnum(scan["A_layer"][i][L][j]) for L in range(N_LAYER)],
                        "tok": info["tok"], "cnt": info["cnt"], "bucket": info["bucket"],
                        "n_cand": info["n_cand"], "ce0": jnum(scan["ce0"][i]),
                        "jp": [], "cej": [], "inf": [], "R": None, "M": None,
                        "is_anchor": bool(j == T_PRED)}
    return recs


def meta_block(started, self_sha, pool, pool_sha, nf, est, k_used, k_max_allowed, escalated,
               selection, near_band, status):
    """meta по схеме §4 + числа правил, которые обязан видеть читатель (п.7 само-аудита)."""
    return {"machine": MACHINE, "machine_subrevision": MACHINE_SUBREVISION, "kind": KIND,
            "script_sha256": self_sha, "tz_sha256": sha256_file(TZ_PATH), "tz_path": TZ_PATH,
            "store_16s": STORE_16S, "store_16s_sha256": sha256_file(STORE_16S),
            "zoo_artifact": ZOO_ART, "zoo_artifact_sha256": sha256_file(ZOO_ART),
            "pool_sha256": pool_sha, "pool_fp": pool.get("fp"), "model": Z.MODEL, "device": "cpu",
            "dtype": "fp32", "n_threads": N_THREADS,
            "torch_get_num_threads": int(nf.get("threads", N_THREADS)),
            "seed": SEED, "SEED_BOOT": SEED_BOOT, "boot_B": BOOT_B, "boot_method": BOOT_METHOD,
            "started_at": started, "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "wall_s": jnum(time.time() - T0), "n_forwards": int(nf["n"]), "n_fwd_est": est,
            "k_used": k_used, "k_start": K_START, "k_max": K_MAX, "k_prime_max": k_max_allowed,
            "k_escalated": bool(escalated), "near_band": near_band, "floor_r": FLOOR_R,
            "floor_d": FLOOR_D, "selection_sha": selection.get("selection_sha"),
            "marker": MARKER, "status": status,
            "docs": [int(d) for d in selection["support"]["docs"]],
            "t_pred": T_PRED, "s_definition": "s = 225 - j (t=224, §0.1 п.5)",
            "k_min_table": {str(k): v for k, v in K_MIN_TABLE.items()},
            "coef_n_16": jnum(coef_n(16)), "t_crit_15": jnum(t_crit(15)), "have_scipy": HAVE_SCIPY,
            "rate_s_per_forward_assumed": RATE_S_PER_FWD,
            "rate_s_per_forward_actual": jnum((time.time() - T0) / nf["n"]) if nf["n"] else None,
            "bands": {"near": list(NEAR), "near_wide": list(NEAR_WIDE), "far": list(FAR),
                      "anchor_s": S_ANCHOR, "tercile_population_j": list(J_POP)},
            "n_measure_positions": selection.get("n_positions"),
            "n_anchor_positions_measured": len(selection["support"]["docs"])
                                           - len(selection.get("anchors_skipped_no_candidates") or [])}


def artifact_block(args, ctx, meta, scan, selection, recs, contr, descriptive, gates, verdict,
                   status):
    positions = [recs[k] for k in sorted(recs)]
    return {"source": "s11_v3_probe_r6", "kind": KIND, "machine": MACHINE,
            "machine_subrevision": MACHINE_SUBREVISION, "meta": meta, "scan": scan,
            "selection": selection,
            "measure": {"positions": positions, "n_positions": len(positions),
                        "definition_R": "R = mean_k(cej_k - ce0), наты (§2.2)",
                        "definition_inf": "inf_k = ce0 - cej_k (§3.3)",
                        "definition_M": "M = mean_k|inf_k| (§3.6)"},
            "contrasts": contr, "descriptive": descriptive, "gates": gates,
            "deviations": ctx["deviations"] + ctx["extra_deviations"], "verdict": verdict,
            "status": status, "status_note": ctx.get("status_note", ""),
            "next_step": verdict.get("next_step"), "canon_path": os.path.abspath(args.out),
            "log_path": os.path.abspath(args.log), "report_path": REPORT_PATH,
            "marker": MARKER}


def run(args):
    """Полный прогон: scan -> support -> решение -> selection -> measure(k) -> эскалация -> analyze."""
    ctx = phase_prepare(args)
    docs, scan, selection = ctx["docs"], ctx["scan"], ctx["selection"]
    ids_all, model, torch, nf = ctx["ids_all"], ctx["model"], ctx["torch"], ctx["nf"]
    cand_by_doc, support_state, P = ctx["cand_by_doc"], ctx["support_state"], ctx["P"]
    TINFO = ctx["TINFO"]
    ctx["extra_deviations"] = []
    nf["threads"] = int(torch.get_num_threads())
    ce0_by_doc = {d: float(scan["ce0"][i]) for i, d in enumerate(docs)}
    y_by_doc = {d: int(scan["y"][i]) for i, d in enumerate(docs)}
    # ── S0: приборные гейты читаются ДО первого контраста (калибровки первыми) ─
    gates = {}
    ident_devs = phase_identity(ids_all, docs, make_fwd_plain(model, torch), ce0_by_doc, nf)
    gates["G6_1"] = gate_g6_1(scan, docs, ctx["store"], ctx["zoo_art"])
    gates["G6_2"] = gate_g6_2(scan, docs, ctx["zoo_art"].get("rows", []))
    gates["G6_3"] = gate_g6_3(ctx["store"].get("rows", []), ids_all, cand_by_doc)
    gates["G6_4"] = gate_g6_4(ident_devs, docs)
    gates["G6_10"] = gate_g6_10({"n_threads": N_THREADS, "torch_get_num_threads": nf["threads"]},
                               ctx["store"], ctx["zoo_art"])
    for k in ("G6_1", "G6_2", "G6_3", "G6_4", "G6_10"):
        logline(f"гейт {k}: ok={gates[k].get('ok')} " +
                " ".join(f"{a}={b}" for a, b in gates[k].items() if a not in ("note", "runs")))
    s0_ok, s0_keys, s0_bad = gates_s0(gates)
    if not gates["G6_10"].get("ok"):
        ctx["extra_deviations"] = ctx.get("extra_deviations", []) + [
            {"id": "D-11", "note": "G6-10 ok=false (n_threads якорей != 4): по §2.4 п.1 S0 охватывает "
                                   "G6-1…G6-9, поэтому прогон продолжен с явной пометкой (NOTES A-6)"}]
        logline("G6_10 ПРОВАЛЕН: " + json.dumps(gates["G6_10"], ensure_ascii=False))
    if not s0_ok:
        return early_stop(args, ctx, gates, s0_bad)
    # ── стадия 1: k=6 розыгрышей на позицию (G6-6: оценка печатается до измерения)
    recs = build_recs(docs, ctx["positions"], scan, cand_by_doc)
    est = fwd_estimate(len(docs), P, K_START)
    logline(f"n_fwd_est(до измерения)={json.dumps(est, ensure_ascii=False)}")
    k_max_allowed = k_max_from_P(P, len(docs))
    afford = (BUDGET_FWD - 2 * len(docs)) // P if P > 0 else K_MAX
    logline(f"k'_max(§3.4 из фактического P={P})={k_max_allowed}, afford по полному бюджету="
            f"{afford} (identity-форварды учтены)")
    k_allowed = min(k_max_allowed, afford)
    phase_measure(ids_all, ctx["positions"], cand_by_doc, ce0_by_doc, y_by_doc, recs, 0, K_START,
                  make_fwd_plain(model, torch), nf)
    tlog("measure", TINFO)
    logline(f"измерено позиций={len(recs)} k={K_START} fwd={nf['n']} wall={time.time()-T0:.1f}s")
    k_used, escalated = K_START, False
    contr, verdict = analyze(selection, recs, docs, support_state)
    wave1 = {q: {k: contr[q][k] for k in ("mean", "median", "sd_doc", "mde_80", "ci_t", "n_used",
                                          "k_same", "sign_test_p", "status", "reason")}
             for q in ("Q_D", "Q_A")}
    k_new, notes = escalation_need(contr, k_used, k_allowed)
    logline("эскалация §3.4: " + "; ".join(str(n) for n in notes) + f" => k'={k_new}")
    if k_new and k_new > k_used:
        if k_allowed < k_max_allowed and k_new >= k_allowed:
            ctx["extra_deviations"].append(
                {"id": "D-10", "note": f"k' урезан бюджетом: k_max_from_P={k_max_allowed}, "
                                       f"фактически разрешено k_allowed={k_allowed} "
                                       f"(identity-форварды + 4000); статус не подменяется (§7 п.5)"})
        phase_measure(ids_all, ctx["positions"], cand_by_doc, ce0_by_doc, y_by_doc, recs, k_used,
                      k_new, make_fwd_plain(model, torch), nf)
        k_used, escalated = k_new, True
        logline(f"вторая волна: k={k_used} fwd={nf['n']} wall={time.time()-T0:.1f}s")
        contr, verdict = analyze(selection, recs, docs, support_state)
    tlog("analyze", TINFO)
    descriptive = descriptive_blocks(selection, recs, docs, scan, ctx["store"], support_state)
    descriptive["wave1_pre_escalation"] = wave1
    descriptive["escalation"] = {"k_start": K_START, "k_used": k_used, "k_allowed": k_allowed,
                                 "k_prime_max": k_max_allowed, "notes": [str(n) for n in notes]}
    if any(v != "OK" for v in support_state.values()):
        logline("support не пройден по крайней мере одному вопросу — измерений этого вопроса нет "
                f"(support_state={support_state})")
    for q in ("Q_D", "Q_A"):
        c = contr[q]
        logline(f"{q}: status={c['label']} mean={c['mean']} ci_t={c['ci_t']} n_used={c['n_used']} "
                f"k_same={c['k_same']}/{c['k_min']} p={c['sign_test_p']} mde_80={c['mde_80']} "
                f"floor={c['floor']} stability={c['lodo']['label']} pairs={c['pairs_used']}")
    logline(f"closure={verdict['closure']} q_d={verdict['q_d']} q_a={verdict['q_a']} "
            f"s9_mandatory={verdict['s9_mandatory']}")
    status = "ok_smoke" if args.limit_docs else "ok"
    ctx["status_note"] = (
        ("смоук --limit-docs: verdict не публикуется как результат; " if args.limit_docs else "") +
        "support: " + json.dumps(support_state, ensure_ascii=False) +
        "; измеренные вопросы: " + ",".join(q for q in ("Q_D", "Q_A")
                                            if support_state[q] == "OK"))
    meta = meta_block(ctx["started"], ctx["self_sha"], ctx["pool"], ctx["pool_sha"], nf, est,
                      k_used, k_max_allowed, escalated, selection,
                      ctx["selection"]["near_band"], status)
    art = artifact_block(args, ctx, meta, scan, selection, recs, contr, descriptive, gates,
                         verdict, status)
    dump_json_atomic(art, args.out)                                        # G6-5
    gates["G6_5"] = gate_g6_5(args.out)
    gates["G6_6"] = gate_g6_6(est, nf["n"], True)
    # G6-9 в этот момент pending: финальная trackio-точка (finished_at + status) пишется в
    # __main__ (trackio_finish); там гейт пересчитывается и дописывается в артефакт.
    gates["G6_9"] = dict(gate_g6_9(TINFO), ok=None,
                         pending="финальная trackio-точка пишется в __main__ (trackio_finish); "
                                "гейт пересчитывается там и дописывается в артефакт")
    with open(args.out, "r", encoding="utf-8") as f:
        art_disk = json.load(f)
    reart_c, reart_v = analyze_from_artifact(art_disk)
    gates["G6_8"] = gate_g6_8({"contrasts": contr, "verdict": verdict},
                              {"contrasts": reart_c, "verdict": reart_v})
    bad_a, cjk_a, term_a = wording_hits(obj=art_disk)
    gates["G6_7"] = {"ok": not (bad_a or cjk_a or term_a),
                     "artifact_hits": bad_a + cjk_a + term_a,
                     "report_exists": os.path.exists(REPORT_PATH),
                     "note": "отчёт пишется после прогона — полный G6-7 (артефакт+отчёт) "
                             "перепроверяется --reanalyze (D-2)"}
    s0_ok2, _, s0_bad2 = s0_recheck(gates)
    if not s0_ok2:
        art["verdict"] = dict(verdict, closure="INSTRUMENT_DEFECT",
                              failed_gates=s0_bad2,
                              next_step=NEXT_STEP_TEXT["INSTRUMENT_DEFECT"] + " " + CARD_NOTE)
        art["status"] = "instrument_defect"
        art["meta"]["status"] = "instrument_defect"
        logline(f"S0: провален гейт {s0_bad2} => INSTRUMENT_DEFECT (вердикта нет)")
    art["gates"] = gates
    dump_json_atomic(art, args.out)
    gates["G6_5"] = gate_g6_5(args.out)
    logline(f"артефакт {args.out} (n_forwards={nf['n']}, wall={time.time()-T0:.1f}s, "
            f"rate={((time.time()-T0)/nf['n'] if nf['n'] else 0):.3f} с/форвард)")
    for q in ("Q_D", "Q_A"):
        c = art["contrasts"][q]
        logline(f"итог {q}: {c['label']} mean={c['mean']} ci_t={c['ci_t']} "
                f"stability={c['lodo']['label']} split_half="
                f"{[v['status'] for v in c['split_half'].values()]}")
    logline(f"verdict.closure={art['verdict']['closure']}")
    return art, TINFO


def early_stop(args, ctx, gates, bad):
    """S0: провал прибора — публикуем числа и проваленный гейт, вердикта нет (§2.4 п.1)."""
    for k in [f"G6_{i}" for i in range(5, 10)]:
        gates[k] = {"ok": None, "note": "не исполнен: остановка на S0 (проваленный приборный гейт)"}
    ctx["extra_deviations"] = ctx.get("extra_deviations", []) + [
        {"id": "D-0", "note": f"INSTRUMENT_DEFECT: провалены гейты {bad}; форварды измерения не "
                              "делались, вердикта нет (ТЗ §2.4 S0)"}]
    verdict = {"closure": "INSTRUMENT_DEFECT", "q_d": None, "q_a": None, "failed_gates": bad,
               "rule_text": RULE_TEXT,
               "next_step": NEXT_STEP_TEXT["INSTRUMENT_DEFECT"] + " " + CARD_NOTE,
               "s9_mandatory": True}
    meta = meta_block(ctx["started"], ctx["self_sha"], ctx["pool"], ctx["pool_sha"], ctx["nf"],
                      fwd_estimate(len(ctx["docs"]), ctx["P"], K_START), K_START,
                      k_max_from_P(ctx["P"], len(ctx["docs"])), False, ctx["selection"],
                      ctx["selection"]["near_band"], "instrument_defect")
    art = artifact_block(args, ctx, meta, ctx["scan"], ctx["selection"], {}, {}, {}, gates,
                         verdict, "instrument_defect")
    dump_json_atomic(art, args.out)
    gates["G6_5"] = gate_g6_5(args.out)
    gates["G6_6"] = gate_g6_6(meta["n_fwd_est"], ctx["nf"]["n"], False)
    gates["G6_7"] = gate_g6_7(art)
    gates["G6_9"] = gate_g6_9(ctx["TINFO"])
    art["gates"] = gates
    dump_json_atomic(art, args.out)
    logline(f"INSTRUMENT_DEFECT: провалены гейты {bad} — артефакт {args.out}, вердикта нет")
    return art, ctx["TINFO"]


# ══════════════════════════════════════════════════════════════════════════════
# SELF-CHECK: батареи правил на синтетике, БЕЗ модели и торча-форвардов.
# ══════════════════════════════════════════════════════════════════════════════
def synth_cand(js_ok=True):
    cb = {}
    for j in range(J_POP[0], J_POP[1] + 1):
        has = (js_ok is True) or (j in js_ok)
        cb[j] = {"tok": 1000 + j, "cnt": 1, "bucket": "B1", "n_cand": 3 if has else 0,
                 "cand": [11, 12, 13] if has else []}
    return cb


def synth_qd_env(n_docs=16, near_far_ratio=1.0, wide_ratio=None, bad_docs=()):
    """Носитель Q_D: near/far уровни A; bad_docs — документы без носителя (ratio > 1.5).

    wide_ratio=None -> в широкой полосе [5,8] тот же уровень, что near; иначе — заданный уровень
    (в [5,8]) для проверки деградации §3.2 п.6.
    """
    docs, A_by_doc, cand, labs = list(range(n_docs)), {}, {}, {}
    for d in docs:
        far_lv, near_lv = 0.005, 0.005 * (near_far_ratio if d in bad_docs else min(near_far_ratio, 1.0))
        rng = np.random.default_rng(100 + d)
        A = [float(x) for x in np.round(rng.uniform(0.0040, 0.0060, 225), 10)]
        A[0] = 0.5
        for j in band_js(FAR):
            A[j] = far_lv * (1.0 + 0.02 * ((j % 3) - 1))
        for j in band_js(NEAR):
            A[j] = near_lv * (1.0 + 0.02 * ((j % 3) - 1))
        for j in [j_of(s) for s in range(NEAR_WIDE[0], NEAR_WIDE[1] + 1) if s > NEAR[1]]:
            A[j] = (far_lv if wide_ratio is None else far_lv * wide_ratio) * (1.0 + 0.02 * ((j % 3) - 1))
        A_by_doc[d] = A
        cand[d] = synth_cand()
        labs[d] = terciles(A)[0]
    return docs, A_by_doc, cand, labs


def synth_qa_env(n_docs=16, pairs_per_doc=2, both_terciles=True):
    """Носитель Q_A: в far соседние (|ds|=1) позиции с A верхнего и нижнего терцилей."""
    docs, A_by_doc, cand, labs = list(range(n_docs)), {}, {}, {}
    far = band_js(FAR)
    for d in docs:
        A = [0.005] * 225
        A[0] = 0.5
        n = pairs_per_doc if both_terciles else 0
        for i in range(n):
            j_hi = far[2 * i]
            A[j_hi] = 0.02 + 0.0001 * i
            A[j_hi - 1] = 0.0002 + 0.00001 * i
        if not both_terciles:                        # только верхний терциль в far -> вырожденные терцили
            for i in range(2):
                A[far[2 * i]] = 0.02 + 0.0001 * i
        A_by_doc[d] = A
        cand[d] = synth_cand()
        labs[d] = terciles(A)[0]
    return docs, A_by_doc, cand, labs


def synth_recs(positions, A_by_doc, cand_by_doc, r_of, k=6):
    """Позиции с k розыгрышами: ce0=1.0, cej_i = ce0 + R +Offsets, sum(Offsets)=0 => mean = R."""
    off = [(-1.0 if i % 3 == 0 else (1.0 if i % 3 == 1 else 0.0)) * 0.001 for i in range(k)]
    off = [o - sum(off) / k for o in off]
    recs = {}
    for (d, j) in positions:
        R = float(r_of(d, j))
        ce0 = 1.0
        cej = [ce0 + R + off[i % k] for i in range(k)]
        recs[(d, j)] = {"doc": d, "j": j, "s": s_of(j), "A": jnum(A_by_doc[d][j]),
                        "A_layers": [jnum(A_by_doc[d][j] / N_LAYER) for _ in range(N_LAYER)],
                        "tok": cand_by_doc[d][j]["tok"], "cnt": 1, "bucket": "B1",
                        "n_cand": cand_by_doc[d][j]["n_cand"], "ce0": ce0,
                        "jp": [11] * k, "cej": cej, "inf": [ce0 - c for c in cej],
                        "R": R, "M": float(np.mean([abs(ce0 - c) for c in cej])),
                        "is_anchor": bool(j == T_PRED)}
    return recs


def synth_scan(docs, A_by_doc):
    return {"doc_T": [400] * len(docs), "A_mean": [A_by_doc[d] for d in docs],
            "A_layer": [[[A_by_doc[d][j] for j in range(225)] for _ in range(N_LAYER)] for d in docs],
            "tercile_thr": [terciles(A_by_doc[d])[1] for d in docs],
            "ce0": [1.0] * len(docs), "y": [7] * len(docs)}


def _sc_part1(ok):
    """SC-01…SC-09: парсер, определения полос, k_min, коэффициенты, сиды, кандидаты, терцили, пары."""

    def ck(cond, name, detail=""):
        if not cond:
            raise AssertionError(f"{name} FAILED: {detail}")
        ok.append(name)
        print(f"PASS {name} {detail}", flush=True)

    args = parse_args(["--limit-docs", "3", "--out", "/tmp/x.json", "--self-check"])
    ck(args.limit_docs == 3 and args.out == "/tmp/x.json" and args.self_check,
       "SC-01 парсер: --limit-docs/--out/--self-check")
    ck(parse_args([]).out.endswith("s11_v3_probe_r6.json") and parse_args([]).log == CANON_LOG,
       "SC-01b парсер: дефолты --out/--log")
    ck(parse_args(["--reanalyze", "a.json"]).reanalyze == "a.json", "SC-01c парсер: --reanalyze")
    # SC-02 определения полос (ТЗ §0.1 п.5)
    ck((s_of(T_PRED), s_of(223), s_of(221)) == (1, 2, 4) and (s_of(201), s_of(177)) == (24, 48),
       "SC-02 s = 225 - j: anchor/near/far границы")
    ck(band_js(NEAR) == [223, 222, 221] and sorted(band_js(FAR)) == list(range(177, 202)),
       "SC-02b полосы: near j={221,222,223}, far j=[177,201]")
    ck(all(s_of(S_OFF - d - i) == d + i for d in (1, 8, 16) for i in range(0, 96)),
       "SC-02c тождество стора: s == d + i == 225 - j (все 384 комбинации d,i)")
    # SC-03 k_min
    ck(all(k_min_exact(n) == K_MIN_TABLE[n] for n in range(6, 17)),
       "SC-03 k_min: таблица ТЗ == точный бином (math.comb)",
       str({n: K_MIN_TABLE[n] for n in range(6, 17)}))
    ck(all(sign_p_two_sided(K_MIN_TABLE[n] - 1, n) > ALPHA for n in range(6, 17)) and
       all(sign_p_two_sided(K_MIN_TABLE[n], n) <= ALPHA for n in range(6, 17)),
       "SC-03b знак-тест: k_min минимален (p(k-1) > 0.05 >= p(k))")
    # SC-04 коэффициенты
    ck(abs(coef_n(16) - float(Z.coef_n(16))) < 1e-15 and abs(coef_n(16) - 2.9977) < 5e-4,
       "SC-04 coef_n импортирован из zoo (n=16 => 2.9977, m3)")
    ck(abs(t_crit(15) - 2.131450) < 1e-5 and t_crit(9) > t_crit(15) > t_crit(30),
       "SC-04b t-квантили ДИ: df=15 -> 2.1315, монотонно убывают")
    # SC-05 сиды подстановок
    rng = np.random.default_rng(3)
    cases = [(int(rng.integers(0, 16)), int(rng.integers(1, 225)),
              sorted(rng.choice(2000, size=int(rng.integers(2, 9)), replace=False).tolist()))
             for _ in range(200)]
    ck(all(pick_jp_k(d, j, c) == Z.pick_jp(d, j, c) for d, j, c in cases),
       "SC-05 pick_jp_k(k=None) == Z.pick_jp на 200 случайных (doc,j,cand) (m4)")
    ck(len({pick_jp_k(0, 221, list(range(50)), k) for k in range(8)}) > 1 and
       all(pick_jp_k(0, 221, list(range(50)), k) == pick_jp_k(0, 221, list(range(50)), k)
           for k in range(8)), "SC-05b k-розыгрыши: разные и детерминированные")
    # SC-06 кандидаты/бакеты
    ids = ([5] * 6 + [7] * 2 + [9] * 5 + list(range(100, 160)) + [5] * 30)
    ids = ids + [999] * (T_PRED + 1 - len(ids))
    assert len(ids) == T_PRED + 1
    cnt = {}
    for x in ids:
        cnt[x] = cnt.get(x, 0) + 1
    ck((Z.bucket(1), Z.bucket(2), Z.bucket(3), Z.bucket(4)) == ("B1", "B2", "B2", "B3"),
       "SC-06 бакеты: B1=1, B2=2..3, B3>=4")
    c7 = Z.candidates(cnt, ids, 7)
    ck(7 not in c7 and all(Z.bucket(cnt[x]) == Z.bucket(cnt[7]) for x in c7) and c7 == sorted(c7),
       "SC-06b candidates: тот же бакет, без tok, отсортированы")
    ci = doc_cand_info(ids)
    ck(len(ci) == 224 and all(kk >= 1 for kk in ci), "SC-06c doc_cand_info: популяция j=[1,224]")
    # SC-07 терцили
    A = [0.001] * 225
    A[0] = 0.5
    for j in range(1, 75):
        A[j] = 0.0001
    for j in range(150, 225):
        A[j] = 0.01
    lab, thr, tm = terciles(A)
    ck(tm["n_pop"] == 224 and lab[1] == "T1" and lab[224] == "T3" and lab[100] == "T2" and
       thr[0] < thr[1] and len(thr) == 2, "SC-07 терцили: метки T1/T2/T3 и пороги (j=0 вне популяции)")
    lab0, thr0, tm0 = terciles(A, include_j0=True)
    ck(0 not in lab and lab0.get(0) == "T3" and tm0["n_pop"] == 225,
       "SC-07b j=0 вне нормативной популяции (§0.1 п.6); вариант с j=0 — только описательно (D-5)")
    ck(all(lab[j] == lab[j + 1] for j in (75, 76, 77)), "SC-07c тай-ранги: равные A в одном терциле")
    # SC-08/09 отбор пар
    d0, A0, c0, l0 = synth_qd_env(n_docs=1, near_far_ratio=1.0)
    pd0, m0 = build_pairs_q_d(0, A0[0], c0[0], NEAR)
    ck(m0["n_near"] == 3 and len([p for p in pd0 if p["accepted"]]) == 3 and
       all(p["ds"] >= DS_MIN_D and p["dlnA"] <= DLN_MAX for p in pd0 if p["accepted"]),
       "SC-08 Q_D: носитель есть => 3 пары, ds>=20, |dlnA|<=ln1.5")
    d1, A1, c1, l1 = synth_qd_env(n_docs=1, near_far_ratio=4.0, bad_docs=(0,))
    pd1, _ = build_pairs_q_d(0, A1[0], c1[0], NEAR)
    ck(all(not p["accepted"] and p["reason"] == "dlnA_gt_ln1.5" for p in pd1),
       "SC-08b Q_D: near в 4x выше far => 0 пар (причина dlnA)")
    d2, A2, c2, _ = synth_qd_env(n_docs=1, near_far_ratio=1.0)
    for j in band_js(NEAR_WIDE):
        A2[0][j] = 0.005 * (1.0 + 0.02 * ((j % 3) - 1))
    pd2, _ = build_pairs_q_d(0, A2[0], c2[0], NEAR_WIDE)
    ck(len([p for p in pd2 if p["accepted"]]) == PAIRS_MAX_D and
       sum(1 for p in pd2 if p["reason"].startswith("cap_")) >= 1,
       "SC-08c Q_D: cap = 3 пары на доку (7 near-позиций в широкой полосе)")
    c3 = synth_cand(js_ok=set(range(1, 224)) - set(band_js(NEAR)))
    pd3, m3 = build_pairs_q_d(0, A0[0], c3, NEAR)
    ck(m3["n_near_no_candidates"] == 3 and not pd3,
       "SC-08d near-позиции без candidates исключаются из пар (§3.2 п.1) и печатаются")
    qa_docs, qa_A, qa_c, qa_l = synth_qa_env(n_docs=1, pairs_per_doc=6)
    pa0, ma0 = build_pairs_q_a(0, qa_A[0], qa_c[0], qa_l[0])
    acc0 = [p for p in pa0 if p["accepted"]]
    ck(ma0["both_terciles_cand"] and len(acc0) == PAIRS_MAX_A and
       all(abs(p["ds"]) <= DS_MAX_A for p in acc0) and
       len({p["j_a"] for p in acc0} | {p["j_b"] for p in acc0}) == 2 * len(acc0),
       "SC-09 Q_A: cap 4 пары, |ds|<=1, без повторов позиций")
    ck(all(p["j_b"] == p["j_a"] - 1 for p in acc0), "SC-09b Q_A: tie-break по меньшему j при равном |ds|")
    nd0, nA0, nc0, nl0 = synth_qa_env(n_docs=1, pairs_per_doc=0, both_terciles=False)
    pa_no, ma_no = build_pairs_q_a(0, nA0[0], nc0[0], nl0[0])
    ck(not [p for p in pa_no if p["accepted"]] and not ma_no["both_terciles_cand"],
       "SC-09c вырожденные терцили в far => нет пар и флаг both_terciles_cand=false")
    return ok


def _sc_part2(ok):
    """SC-10…SC-24: support/NO_CARRIER, деградация, статусы, LODO, closure, next_step, §3.5/§5."""
    def ck(cond, name, detail=""):
        if not cond:
            raise AssertionError(f"{name} FAILED: {detail}")
        ok.append(name)
        print(f"PASS {name} {detail}", flush=True)

    # SC-10 support / S1b
    docs, A_by, cand, labs = synth_qd_env(n_docs=16, near_far_ratio=1.0)
    sup_ok, pairs_ok = support_precheck(docs, A_by, cand, labs, NEAR)
    ck(decide_support_q_d(sup_ok) == ("OK", "") and sup_ok["q_d"]["n_pairs"] >= SUP_MIN_PAIRS,
       "SC-10 Q_D support OK: >=24 пар и >=10 документов",
       f"n_pairs={sup_ok['q_d']['n_pairs']} n_docs={sup_ok['q_d']['n_docs']}")
    docsB, A_b2, c_b2, l_b2 = synth_qd_env(n_docs=16, near_far_ratio=4.0, bad_docs=tuple(range(12)))
    sup_b, _ = support_precheck(docsB, A_b2, c_b2, l_b2, NEAR)
    ck(decide_support_q_d(sup_b) == ("NO_CARRIER", "BAND_EMPTY") and
       sup_b["q_d"]["n_docs_ratio_gt"] == 12 and sup_b["q_d"]["n_pairs"] == 12 and
       sup_b["q_d"]["n_docs"] == 4 < SUP_MIN_DOCS,
       "SC-10b Q_D NO_CARRIER(BAND_EMPTY): >=10 документов с ratio>1.5 (носителя нет = ответ)",
       f"n_docs_ratio_gt={sup_b['q_d']['n_docs_ratio_gt']} n_pairs={sup_b['q_d']['n_pairs']}")
    docsC, A_c3, c_c3, l_c3 = synth_qd_env(n_docs=16, near_far_ratio=4.0, bad_docs=tuple(range(9)))
    sup_c, _ = support_precheck(docsC, A_c3, c_c3, l_c3, NEAR)
    ck(decide_support_q_d(sup_c) == ("UNKNOWN", "POWER_SUPPORT"),
       "SC-10c отказ не структурный => UNKNOWN(POWER, SUPPORT), не NO_CARRIER",
       f"n_docs_ratio_gt={sup_c['q_d']['n_docs_ratio_gt']}")
    docsD, A_d4, c_d4, l_d4 = synth_qd_env(n_docs=16, near_far_ratio=1.0)
    for d in range(16):
        for j in band_js(FAR):
            A_d4[d][j] = 0.005
        l_d4[d] = terciles(A_d4[d])[0]
    sup_d, _ = support_precheck(docsD, A_d4, c_d4, l_d4, NEAR)
    ck(sup_d["q_a"]["n_docs_both_terciles"] == 0 and
       decide_support_q_a(sup_d) == ("NO_CARRIER", "BAND_EMPTY"),
       "SC-10d Q_A NO_CARRIER: <8 документов с T3- и T1-позицией (вырожденные терцили)")
    # SC-11 деградация [2,8] (guard из прогона, тот же код)
    docsW, A_w, c_w, l_w = synth_qd_env(n_docs=16, near_far_ratio=4.0, wide_ratio=1.0,
                                        bad_docs=tuple(range(12)))
    dec_w = decide_near_band(docsW, A_w, c_w, l_w)
    ck(dec_w["degraded_to_wide"] and dec_w["near_band"] == NEAR_WIDE and
       dec_w["support_state"]["Q_D"] == "OK" and dec_w["support"]["q_d"]["n_pairs"] >= SUP_MIN_PAIRS,
       "SC-11 guard §3.2 п.6: NO_CARRIER на [2,4] + носитель на [2,8] => near_band=wide",
       f"wide pairs={dec_w['support']['q_d']['n_pairs']}")
    docsW2, A_w2, c_w2, l_w2 = synth_qd_env(n_docs=16, near_far_ratio=4.0, wide_ratio=4.0,
                                            bad_docs=tuple(range(12)))
    dec_w2 = decide_near_band(docsW2, A_w2, c_w2, l_w2)
    ck(dec_w2["support_state"]["Q_D"] == "NO_CARRIER" and not dec_w2["degraded_to_wide"] and
       dec_w2["wide_check"]["state"] == "NO_CARRIER",
       "SC-11b нет носителя и на [2,8] => NO_CARRIER_D, Q_D не измеряется")
    # SC-12 контраст и Optional-касад
    qa_docs, qa_A, qa_c, qa_l = synth_qa_env(n_docs=16, pairs_per_doc=4)
    sup_qa, pairs_qa = support_precheck(qa_docs, qa_A, qa_c, qa_l, NEAR)
    acc_qa = [p for p in pairs_qa if p["kind"] == "Q_A" and p["accepted"]]
    pos_qa, _ = measure_positions(qa_docs, pairs_qa, qa_c)
    recs_qa = synth_recs(pos_qa, qa_A, qa_c, lambda d, j: 0.12 + 0.01 * d)
    c12 = contrast_from_pairs(acc_qa, r_by_pos(recs_qa), qa_docs, FLOOR_R)
    ck(c12["n_used"] == 16 and abs(c12["mean"] - 0.0) < 1e-12,
       "SC-12 контраст Q_A: R одинаково на обеих сторонах пары => mean = 0",
       f"mean={c12['mean']} n_used={c12['n_used']}")
    recs_qa2 = synth_recs(pos_qa, qa_A, qa_c,
                          lambda d, j: 0.30 if qa_l[d].get(j) == "T3" else 0.0)
    c12b = contrast_from_pairs(acc_qa, r_by_pos(recs_qa2), qa_docs, FLOOR_R)
    ck(c12b["n_used"] == 16 and c12b["mean"] > 0 and c12b["k_same"] == 16,
       "SC-12b контраст с эффектом: k_same = n_used, знак +", f"mean={c12b['mean']:.4f}")
    for k in list(recs_qa2):
        if k[0] in (0, 1):
            recs_qa2[k]["R"] = None
    c12c = contrast_from_pairs(acc_qa, r_by_pos(recs_qa2), qa_docs, FLOOR_R)
    ck(c12c["n_used"] == 14 and c12c["delta_doc"][0] is None and c12c["delta_doc"][2] is not None,
       "SC-12c None-R: доки без измерений -> delta_doc=null, n_used=14, краха нет (§7 п.4)")
    empty = contrast_from_pairs([], {}, qa_docs, FLOOR_D)
    ck(empty["n_used"] == 0 and empty["mean"] is None and empty["ci_t"] is None and
       empty["mde_80"] is None, "SC-12d пустой контраст (NO_CARRIER): все числа null, не 0")
    # SC-13 таблица статусов: дизъюнктность и все шесть значений
    def csyn(lo, hi, floor=0.05, n=16, mde=None, k_same=None):
        c = {"ci_t": [lo, hi], "mean": (lo + hi) / 2.0, "n_used": n, "sign": 1 if (lo + hi) >= 0 else -1,
             "sign_test_p": min(1.0, 2.0 ** (1 - n) * 2.0 ** n / 2.0 ** n * 2.0 ** (1 - n) * 2.0 ** n)
                            if k_same is None else 0.04,
             "k_same": n if k_same is None else k_same, "k_min": K_MIN_TABLE.get(n, k_min_exact(n)),
             "mde_80": floor / 2.0 if mde is None else mde}
        return c
    st_yes = status_of(csyn(0.06, 0.30), 0.05, "OK")
    st_no = status_of(csyn(-0.02, 0.03), 0.05, "OK")
    st_sub = status_of(csyn(0.01, 0.02), 0.05, "OK")
    st_amb = status_of(csyn(0.02, 0.40), 0.05, "OK")
    st_pow = status_of(csyn(-0.10, 0.10, mde=0.07), 0.05, "OK")
    st_neg = status_of(dict(csyn(-0.30, -0.06), sign=-1), 0.05, "OK")
    ck(st_yes == ("YES", "") and st_neg == ("YES_NEG", ""), "SC-13 YES/YES_NEG (CI за порогом + знак-тест)")
    ck(st_no == ("NO", "") and st_sub == ("SUB_FLOOR", ""),
       "SC-13b NO (0 в CI) vs SUB_FLOOR (0 вне CI) — дизъюнктны, CI (0.01,0.02) НЕ NO")
    ck(st_amb == ("UNKNOWN", "AMBIGUOUS") and st_pow == ("UNKNOWN", "POWER"),
       "SC-13c UNKNOWN(AMBIGUOUS) при 0∉CI и CI⊄полосе; UNKNOWN(POWER) при mde>floor")
    ck(status_of(csyn(0.06, 0.30), 0.05, "NO_CARRIER") == ("NO_CARRIER", "BAND_EMPTY") and
       status_of(csyn(0.06, 0.30), 0.05, "UNKNOWN") == ("UNKNOWN", "POWER_SUPPORT"),
       "SC-13d приоритет: NO_CARRIER и UNKNOWN(POWER,SUPPORT) до CI-правил")
    ck(status_of(dict(csyn(0.06, 0.30), sign_test_p=0.5), 0.05, "OK")[0] == "UNKNOWN",
       "SC-13e знак-тест не пройден => не YES (при CI за порогом)")
    n_disj = 0
    for lo in np.linspace(-0.5, 0.5, 41):
        for hi in np.linspace(lo, 0.6, 21):
            ci = [float(lo), float(hi)]
            flags = [ci_inside(ci, 0.05) and ci_contains_zero(ci),
                     ci_inside(ci, 0.05) and ci_excludes_zero(ci),
                     ci_excludes_zero(ci) and not ci_inside(ci, 0.05)]
            n_disj += int(sum(flags) <= 1)
    ck(n_disj == 41 * 21, "SC-13f дизъюнктность правил NO/SUB_FLOOR/AMBIGUOUS на 861 CI")
    print(f"SELF_CHECK_PART2_DONE {len(ok)} checks", flush=True)
    return ok


def _sc_part3(ok):
    """SC-14…SC-24: LODO-атрибут, closure 4x4, next_step, §5/§3.5, числа эскалации, G6-8."""
    def ck(cond, name, detail=""):
        if not cond:
            raise AssertionError(f"{name} FAILED: {detail}")
        ok.append(name)
        print(f"PASS {name} {detail}", flush=True)

    qa_docs, qa_A, qa_c, qa_l = synth_qa_env(n_docs=16, pairs_per_doc=4)
    _, pairs_qa = support_precheck(qa_docs, qa_A, qa_c, qa_l, NEAR)
    pos_qa, anchors = measure_positions(qa_docs, pairs_qa, qa_c)
    ck(all((d, T_PRED) in pos_qa for d in qa_docs) and len(pos_qa) == len(set(pos_qa)),
       "SC-13g ANCHOR: j=224 добавлен в каждый док, позиции уникальны (§3.2 п.7)",
       f"P={len(pos_qa)} anchors={len(anchors)}")
    c_no = {d: synth_cand(js_ok=set(range(1, 224)) - {T_PRED}) for d in qa_docs}
    pos_no, anchors_no = measure_positions(qa_docs, pairs_qa, c_no)
    ck(T_PRED not in [j for _, j in pos_no] and len(anchors_no) == len(qa_docs),
       "SC-13h ANCHOR без candidates не измеряется и ПЕЧАТАЕТСЯ (не молчит)")
    sel_qa = {"pairs": [p for p in pairs_qa if p["kind"] == "Q_A"]}
    # Q_D намеренно NO_CARRIER: проверяем и суффиксы, и порядок _Q_D_UNTESTABLE -> _UNSTABLE
    state_ok = {"Q_D": "NO_CARRIER", "Q_A": "OK"}
    # STABLE
    T3 = lambda d, j: qa_l[d].get(j) == "T3"          # R выше на стороне T3 (жеребьёвка пары)
    recs_s = synth_recs(pos_qa, qa_A, qa_c, lambda d, j: 0.30 if T3(d, j) else 0.0)
    contr_s, verd_s = analyze(sel_qa, recs_s, qa_docs, state_ok)
    ck(contr_s["Q_A"]["lodo"]["value"] == "STABLE" and
       contr_s["Q_A"]["lodo"]["n_sign_preserved"] == 16 and
       contr_s["Q_A"]["status_raw"] == "YES" and
       verd_s["closure"] == "IMPORTANT_PARTIAL_Q_D_UNTESTABLE",
       "SC-14a LODO STABLE + YES: два счётчика в verdict.stability, closure = пример ТЗ",
       f"n_status={contr_s['Q_A']['lodo']['n_status_preserved']} closure={verd_s['closure']}")
    ck(all(k in verd_s for k in ("closure", "q_d", "q_a", "rule_text", "next_step", "stability")) and
       set(verd_s["stability"]) >= {"q_d", "q_a"}, "SC-14a2 verdict содержит все поля §4",
       verd_s["closure"])
    # PARTIAL: один док держит знак
    recs_p = synth_recs(pos_qa, qa_A, qa_c,
                        lambda d, j: ((10.0 if d == 0 else -0.5) if T3(d, j) else 0.0))
    contr_p, verd_p = analyze(sel_qa, recs_p, qa_docs, state_ok)
    ck(contr_p["Q_A"]["lodo"]["value"] == "PARTIAL" and
       contr_p["Q_A"]["lodo"]["n_sign_preserved"] == 15 and
       "_PARTIAL_LODO" in verd_p["closure"],
       "SC-14b LODO PARTIAL(m/16): статус не изменён, суффикс _PARTIAL_LODO",
       f"closure={verd_p['closure']} n_sign={contr_p['Q_A']['lodo']['n_sign_preserved']}")
    # SIGN_UNSTABLE: 4 доков держат знак -> n_sign = 12 < k_min(16) = 13
    recs_u = synth_recs(pos_qa, qa_A, qa_c,
                        lambda d, j: ((10.0 if d < 4 else -3.3) if T3(d, j) else 0.0))
    contr_u, verd_u = analyze(sel_qa, recs_u, qa_docs, state_ok)
    ck(contr_u["Q_A"]["lodo"]["value"] == "SIGN_UNSTABLE" and
       contr_u["Q_A"]["lodo"]["n_sign_preserved"] < 13 and
       contr_u["Q_A"]["status"] == "UNKNOWN" and "LODO" in contr_u["Q_A"]["reason"] and
       contr_u["Q_A"]["reason_raw"] == "POWER" and
       verd_u["closure"].endswith("_UNSTABLE") and
       "k до k_max" in verd_u["next_step"] and "то же измерение шире" in verd_u["next_step"],
       "SC-14c SIGN_UNSTABLE -> UNKNOWN(LODO) ДО таблицы, суффикс _UNSTABLE",
       f"n_sign={contr_u['Q_A']['lodo']['n_sign_preserved']} reason={contr_u['Q_A']['reason']} "
       f"closure={verd_u['closure']}")
    ck(apply_lodo("NO", "", "SIGN_UNSTABLE") == ("UNKNOWN", "LODO") and
       apply_lodo("YES", "", "SIGN_UNSTABLE") == ("UNKNOWN", "LODO") and
       apply_lodo("NO", "", "PARTIAL") == ("NO", "") and
       apply_lodo("UNKNOWN", "POWER", "SIGN_UNSTABLE") == ("UNKNOWN", "POWER,LODO"),
       "SC-14d apply_lodo: решённый статус сбрасывается в UNKNOWN(LODO), PARTIAL не меняет")
    ck("POWER" in verd_u["next_step"] and "LODO" in str(verd_u["reason_a"]),
       "SC-14e комбинированная причина несёт обе ветки next_step", verd_u["reason_a"])
    # SC-15 closure: тотальность 4x4 + NO_CARRIER + порядок суффиксов
    ck(all(CLOSURE_TABLE[(d, a)] for d in AXIS_STATUSES for a in AXIS_STATUSES) and
       len(CLOSURE_TABLE) == 16, "SC-15 таблица closure 4x4 тотальна (16 ячеек)")
    ck(CLOSURE_TABLE[("YES", "NO")] == "CLOSE" and CLOSURE_TABLE[("NO", "YES")] == "IMPORTANT" and
       CLOSURE_TABLE[("NO", "NO")] == "NEITHER" and CLOSURE_TABLE[("YES", "YES")] == "BOTH" and
       CLOSURE_TABLE[("UNKNOWN", "UNKNOWN")] == "NOT_DECIDABLE" and
       CLOSURE_TABLE[("YES_NEG", "YES_NEG")] == "SIGN_REVERSED_BOTH",
       "SC-15b closure: ключевые ячейки совпадают с ТЗ")
    ck(closure_label("SUB_FLOOR", "YES", "STABLE", "STABLE") == "IMPORTANT" and
       axis_of("SUB_FLOOR") == "NO", "SC-15c SUB_FLOOR входит в таблицу как NO")
    ck(closure_label("NO_CARRIER", "YES", None, "STABLE") == "IMPORTANT_PARTIAL_Q_D_UNTESTABLE" and
       closure_label("YES", "NO_CARRIER", "STABLE", None) == "CLOSE_PARTIAL_Q_A_UNTESTABLE" and
       closure_label("NO_CARRIER", "UNKNOWN", None, "STABLE") == "NOT_DECIDABLE_Q_D_UNTESTABLE",
       "SC-15d NO_CARRIER до таблицы: ось = UNKNOWN + суффикс _Q_{D,A}_UNTESTABLE")
    ck(closure_label("NO_CARRIER", "NO_CARRIER", None, None) == "NO_CARRIER_BOTH",
       "SC-15e NO_CARRIER_BOTH при обеих необследованных осях")
    ck(closure_label("NO_CARRIER", "YES", None, "SIGN_UNSTABLE") ==
       "IMPORTANT_PARTIAL_Q_D_UNTESTABLE_UNSTABLE",
       "SC-15f порядок суффиксов = пример ТЗ (IMPORTANT_PARTIAL_Q_D_UNTESTABLE_UNSTABLE)")
    ck(needs_section9("NEITHER") is False and needs_section9("CLOSE") is False and
       needs_section9("BOTH_PARTIAL_LODO") is True and needs_section9("NOT_DECIDABLE") is True and
       needs_section9("CLOSE_PARTIAL_Q_D_UNTESTABLE") is True,
       "SC-15g §9 наступает по суффиксам и метке; BOTH_PARTIAL_LODO обязывает §9 (R3 MINOR-3)")
    # SC-16 next_step по кодам
    ck(all(next_step_text("NOT_DECIDABLE", [c]) for c in NEXT_STEP_TEXT) and
       all(("r7" in NEXT_STEP_TEXT[c] or "починить" in NEXT_STEP_TEXT[c]) for c in NEXT_STEP_TEXT),
       "SC-16 next_step непустой и с дизайном r7 для каждого кода §9", f"n={len(NEXT_STEP_TEXT)}")
    t_res, t_pl = next_step_text("CLOSE", []), next_step_text("BOTH_PARTIAL_LODO", [""])
    ck("§9 не наступил" in t_res and "k до k_max" in t_pl and CARD_NOTE in t_pl,
       "SC-16b next_step: решённая метка без §9; суффикс _PARTIAL_LODO -> ветка UNKNOWN(LODO)")
    # SC-17 гейт формулировок и CJK
    bad, cjk, term = wording_hits(obj={"verdict": {"rule_text": RULE_TEXT,
                                                   "next_step": next_step_text(
                                                       "NOT_DECIDABLE", ["BAND_EMPTY", "LODO"])},
                                        "card": CARD_NOTE})
    ck(not bad and not cjk and not term, "SC-17 §5: в rule_text/next_step/CARD_NOTE нет запрещённых "
                                         "подстрок, CJK и «важность» без термина",
       f"bad={bad[:2]} cjk={cjk[:2]} term={term[:2]}")
    with open(os.path.abspath(__file__), "r", encoding="utf-8") as f:
        src = f.read()
    ck(not CJK_RE.search(src), "SC-17b CJK-гейт по исходному файлу скрипта")
    ck(any(sub in "это доказано и есть механизм" for sub in FORBIDDEN),
       "SC-17c детектор подстрок срабатывает на позитивном контроле")
    probe_cjk = "тест " + chr(0x65E5) + chr(0x53D6)      # не литералом: сам файл обязан быть без CJK
    ck(bool(CJK_RE.search(probe_cjk)) and wording_hits(text="важность без термина")[2] and
       not wording_hits(text="видимый счёт A против расстояния")[2],
       "SC-17d CJK и терминальный флаг детектируются (и не срабатывают на разрешённый термин)")
    ck(gate_g6_4([0.0, 0.0], [0, 1])["ok"] is True and not gate_g6_4([0.0, 1e-12], [0, 1])["ok"],
       "SC-17e G6-4 допуск 0.0: 1e-12 уже провал")
    # SC-18 числа в JSON
    ck(jnum(float("nan")) is None and jnum(float("inf")) is None and jnum(np.float32(1.5)) == 1.5 and
       jnum(np.float64("nan")) is None, "SC-18 jnum: NaN/Inf -> None, numpy -> float")
    probe = False
    try:
        dump_json_atomic({"a": float("nan")}, "/tmp/s11_r6_nan_probe.json")
    except ValueError:
        probe = True
    ck(probe and not os.path.exists("/tmp/s11_r6_nan_probe.json"),
       "SC-18b dump_json_atomic отклоняет NaN и не оставляет файла")
    ck(k_min_of(5) == (None, "comb_exact") and k_min_of(16) == (13, "tz_table") and
       k_min_of(17) == (13, "comb_exact") and k_min_of(18) == (14, "comb_exact"),
       "SC-24 k_min_of: строка таблицы, вне неё comb-фолбэк (n=5: p>=0.05 недостижим -> None)")
    # SC-20/21 эскалация и бюджет (числа ТЗ §2.3/§3.4/§3.8)
    ck(k_max_from_P(240, 16) == 16 and k_max_from_P(100, 16) == K_MAX and k_max_from_P(0, 16) == K_MAX,
       "SC-20 k'_max из фактического P: P=240 => 16 (§3.4, m5)")
    ck(k_escalate(6, 0.0551, FLOOR_R, 16) == 8 and k_escalate(6, 0.220, FLOOR_D, 16) == 8,
       "SC-20b k' = ceil(k*(mde/floor)^2) = 8 на числах достижимости NO из ТЗ §2.3")
    ck(k_escalate(6, 0.03, FLOOR_R, 16) is None and k_escalate(6, None, FLOOR_R, 16) is None and
       k_escalate(6, 0.5, FLOOR_R, 6) is None,
       "SC-20c эскалация не нужна при mde <= floor и невозможна при k_allowed <= k")
    est = fwd_estimate(16, 240, 6)
    ck(est["n_fwd_est"] == 2 * 16 + 240 * 6 and fwd_estimate(16, 240, 16)["n_fwd_est"] <= BUDGET_FWD,
       "SC-21 потолок бюджета: 16+16+240*16 = 3872 <= 4000 (§3.8 + identity D-1)",
       f"est(k=6)={est['n_fwd_est']} (ТЗ §3.8 без identity: 1456)")
    ck(k_max_from_P(240, 16) * 240 + 2 * 16 <= BUDGET_FWD,
       "SC-21b второй волны хватает при худшем P")
    print(f"SELF_CHECK_PART3_DONE {len(ok)} checks", flush=True)
    return ok


def _sc_part4(ok):
    """SC-22…SC-27: описательные блоки, NO_CARRIER-прогон, гейты G6-1/2/6/10, G6-8 из файла."""
    def ck(cond, name, detail=""):
        if not cond:
            raise AssertionError(f"{name} FAILED: {detail}")
        ok.append(name)
        print(f"PASS {name} {detail}", flush=True)

    qa_docs, qa_A, qa_c, qa_l = synth_qa_env(n_docs=16, pairs_per_doc=4)
    sup_qa, pairs_qa = support_precheck(qa_docs, qa_A, qa_c, qa_l, NEAR)
    pos_qa, _ = measure_positions(qa_docs, pairs_qa, qa_c)
    # ANCHOR (j=224) с большим R: проверяет и приборный блок, и что якорь НЕ входит в пары
    recs = synth_recs(pos_qa, qa_A, qa_c,
                      lambda d, j: 5.0 if j == T_PRED else (0.30 if qa_l[d].get(j) == "T3" else 0.0))
    sel = {"pairs": pairs_qa}
    scan = synth_scan(qa_docs, qa_A)
    store = {"doc_info": [{"doc": d, "ce0": 1.0} for d in qa_docs], "n_threads": 4,
             "rows": [{"doc": d, "j": j, "inf": -0.02 * ((d + j) % 5 - 2), "status": "ok",
                       "tok": qa_c[d][j]["tok"], "n_cand": 3, "bucket": "B1", "jp": 11}
                      for d in qa_docs for j in range(200, 225)]}
    desc = descriptive_blocks(sel, recs, qa_docs, scan, store)
    contr, verd = analyze(sel, recs, qa_docs, {"Q_D": "OK", "Q_A": "OK"})
    ck(set(desc) == {"layer_thirds", "buckets", "anchor", "metric_M", "store_check"},
       "SC-22 описательные блоки §3.6+§3.7 (split-half перенесён в contrasts по схеме §4)")
    ck(all(contr["Q_A"]["split_half"][h]["n_used"] >= 1 for h in ("even_draws", "odd_draws")) and
       all(contr["Q_D"]["split_half"][h]["status"].startswith(("NO", "YES", "UNKNOWN", "SUB"))
           for h in ("even_draws", "odd_draws")),
       "SC-22b split-half в contrasts.{Q_D,Q_A}.split_half: обе половины считаются, не гейт")
    ck(all(desc["layer_thirds"]["Q_A"][g]["n_pairs"] >= 1 for g in LAYER_GROUPS) and
       desc["layer_thirds"]["Q_A"]["L4_7"]["delta_same_as_main"] is not None,
       "SC-22c слой-трети: A по 0-3/4-7/8-11 на тех же позициях (пары заморожены)")
    ck(desc["buckets"]["Q_A"]["B1"]["n_pairs"] >= 1 and desc["buckets"]["Q_A"]["B2_B3"]["n_pairs"] == 0,
       "SC-22d бакеты: B1 и B2+B3 считаются на измеренных позициях")
    ck(desc["anchor"]["n_docs_measured"] == 16 and desc["anchor"]["median_R_anchor"] == 5.0 and
       desc["anchor"]["deviation_check"] is True and
       all(T_PRED not in (p["j_a"], p["j_b"]) for p in pairs_qa if p["accepted"]) and
       abs(contr["Q_A"]["split_half"]["even_draws"]["mean"] or 0.3) <= 0.31,
       "SC-22e ANCHOR: R=+5 во всех 16 доках, в контрасты не входит (приборный блок §3.6)",
       f"median_R={desc['anchor']['median_R_anchor']}")
    ck(desc["metric_M"]["Q_A"]["sign_match"] is True and
       desc["store_check"]["n_rows"] > 0 and
       desc["store_check"]["partial_R_A_given_s_rank"] is not None,
       "SC-22f M-метрика и сверка со стором (§3.7 партиалы по рангам)")
    # NO_CARRIER-прогон (пред-регистрируемо вероятный исход Q_D)
    state_nc = {"Q_D": "NO_CARRIER", "Q_A": "OK"}
    contr_nc, verd_nc = analyze(sel, recs, qa_docs, state_nc)
    ck(contr_nc["Q_D"]["status"] == "NO_CARRIER" and contr_nc["Q_D"]["mean"] is None and
       contr_nc["Q_D"]["lodo"]["value"] is None and "_Q_D_UNTESTABLE" in verd_nc["closure"] and
       next_step_text(verd_nc["closure"], ["BAND_EMPTY"]).count("r7") >= 1,
       "SC-23 NO_CARRIER_D: контраста и LODO нет, метка с _Q_D_UNTESTABLE, next_step = r7 §9-а",
       f"closure={verd_nc['closure']}")
    # гейты на синтетике
    g1 = gate_g6_1(scan, qa_docs, store, {"rows": [{"doc": d, "ce0": 1.0} for d in qa_docs],
                                          "threads": 4})
    g1b = gate_g6_1({**scan, "ce0": [1.0 + 1e-9] * 16}, qa_docs, store, {"rows": []})
    ck(g1["ok"] and g1["n_anchor"] == 32, "SC-24 G6-1: 16 сравнений со стором + 4 с zoo, допуск 1e-12",
       f"n_anchor={g1['n_anchor']} max={g1['max_abs_diff']}")
    ck(not g1b["ok"], "SC-24b G6-1 ловит расхождение 1e-9 (допуск 1e-12, M6)")
    g2 = gate_g6_2(scan, qa_docs, [{"doc": d, "j": j, "attn_mass": qa_A[d][j]}
                                   for d in qa_docs for j in (1, 100, 224)])
    g2b = gate_g6_2(scan, qa_docs, [{"doc": d, "j": 224, "attn_mass": qa_A[d][224] + 1e-5}
                                    for d in qa_docs])
    ck(g2["ok"] and g2["n"] == 48 and not g2b["ok"], "SC-25 G6-2: A == attn_mass zoo (1e-6), n=96-формат")
    ck(gate_g6_6(fwd_estimate(16, 100, 6), 700, True)["ok"] and
       not gate_g6_6(fwd_estimate(16, 300, 16), 4001, True)["ok"] and
       not gate_g6_6(fwd_estimate(16, 100, 6), 100, False)["ok"],
       "SC-26 G6-6: оценка до измерения + факт <= 4000")
    ck(gate_g6_10({"n_threads": 4, "torch_get_num_threads": 4}, store, {"threads": 4})["ok"] and
       not gate_g6_10({"n_threads": 6, "torch_get_num_threads": 6}, store, {"threads": 4})["ok"],
       "SC-27 G6-10: n_threads=4 и совпадает с якорями (meta/store/zoo)")
    gs = {"G6_1": {"ok": True}, "G6_2": {"ok": None}, "G6_10": {"ok": False}}
    s0, keys, bad = gates_s0(gs)
    ck(not s0 and bad == ["G6_2"] and "G6_10" not in keys,
       "SC-27b S0 = G6-1…G6-9 (§2.4 п.1); ok=None считается провалом")
    # G6-8: disk-only реанализ синтетического артефакта
    art = {"source": "s11_v3_probe_r6_selfcheck", "machine": MACHINE, "machine_subrevision": 2,
           "meta": {"machine_subrevision": 2},
           "selection": {"pairs": pairs_qa, "support": sup_qa, "support_state": {"Q_D": "OK",
                                                                                "Q_A": "OK"}},
           "measure": {"positions": [recs[k] for k in sorted(recs)]},
           "contrasts": contr, "verdict": verd, "marker": MARKER}
    dump_json_atomic(art, SELF_CHECK_ART)
    out, g = reanalyze(SELF_CHECK_ART, SELF_CHECK_ART + ".reanalyze.json", quiet=True)
    ck(g["ok"] and g["closure_identical"] and (g["max_abs_diff"] or 0) <= 1e-12,
       "SC-19 G6-8: disk-only реанализ из файла воспроизводит contrasts/verdict и метку",
       f"max_abs_diff={g['max_abs_diff']} closure={g['closure_base']}")
    art_bad = json.loads(json.dumps(art))
    art_bad["contrasts"]["Q_A"]["status"] = "NO"
    art_bad["contrasts"]["Q_A"]["mean"] = (art_bad["contrasts"]["Q_A"]["mean"] or 0.0) + 0.5
    gb = gate_g6_8({"contrasts": art_bad["contrasts"], "verdict": verd},
                   {"contrasts": contr, "verdict": verd})
    ck(not gb["ok"], "SC-19b G6-8 ловит подменённый статус/число (1e-12)")
    # SC-28: сборка артефакта по схеме §4 (meta_block/artifact_block без модели) + гейт формулировок
    ns = argparse.Namespace(log="/tmp/s11_r6_smoke.log", out="/tmp/s11_r6_smoke_artifact.json",
                            limit_docs=0, no_trackio=True, reanalyze=None, self_check=False,
                            reanalyze_out=None)
    ctx = {"docs": qa_docs, "deviations": [{"id": "D-1", "note": "проверка схемы"}],
           "extra_deviations": [], "status_note": "selfcheck", "P": len(pos_qa),
           "nf": {"n": 200, "threads": 4}, "pool": {"fp": "36f68b77ea1c6707"},
           "pool_sha": Z.POOL_SHA, "started": "2026-12-02T00:00:00", "self_sha": "abc",
           "selection": {"pairs": pairs_qa, "support": sup_qa, "near_band": "narrow",
                         "support_state": {"Q_D": "OK", "Q_A": "OK"}, "selection_sha": "deadbeef",
                         "n_positions": len(pos_qa), "anchors_skipped_no_candidates": [],
                         "n_candidates": {"n_population_positions": 224 * 16}}}
    meta_s = meta_block(ctx["started"], ctx["self_sha"], ctx["pool"], ctx["pool_sha"], ctx["nf"],
                        fwd_estimate(16, len(pos_qa), 6), 6, 16, False, ctx["selection"],
                        "narrow", "ok_smoke")
    art_s = artifact_block(ns, ctx, meta_s, scan, ctx["selection"], recs, contr, desc, {}, verd,
                           "ok_smoke")
    dump_json_atomic(art_s, ns.out)
    need_top = {"meta", "scan", "selection", "measure", "contrasts", "descriptive", "gates",
                "deviations", "verdict", "canon_path", "log_path", "report_path", "marker"}
    need_meta = {"machine", "machine_subrevision", "kind", "script_sha256", "tz_sha256", "pool_sha256",
                 "pool_fp", "model", "device", "dtype", "n_threads", "seed", "SEED_BOOT", "boot_B",
                 "boot_method", "started_at", "finished_at", "wall_s", "n_forwards", "n_fwd_est",
                 "k_used", "k_max", "k_escalated", "near_band", "floor_r", "floor_d", "selection_sha",
                 "marker", "status"}
    need_contr = {"floor", "pairs_used", "n_used", "delta_doc", "mean", "median", "sd_doc", "mde_80",
                  "ci_t", "ci_boot", "sign_test_p", "k_same", "k_min", "split_half", "lodo", "label",
                  "sign"}
    need_pos = {"doc", "j", "s", "A", "A_layers", "tok", "cnt", "bucket", "ce0", "jp", "cej", "inf",
                "R", "M"}
    need_pair = {"doc", "kind", "j_a", "j_b", "s_a", "s_b", "A_a", "A_b", "dlnA", "ds", "accepted",
                 "reason"}
    ck(need_top <= set(art_s) and need_meta <= set(meta_s) and
       all(need_contr <= set(art_s["contrasts"][q]) for q in ("Q_D", "Q_A")) and
       all(need_pos <= set(p0) for p0 in art_s["measure"]["positions"]) and
       all(need_pair <= set(p0) for p0 in art_s["selection"]["pairs"]) and
       {"doc_T", "A_mean", "A_layer", "tercile_thr", "ce0", "y"} <= set(art_s["scan"]) and
       {"closure", "q_d", "q_a", "rule_text", "next_step", "stability"} <= set(art_s["verdict"]) and
       {"no_carrier"} <= set(art_s["selection"]["support"]["q_d"]) and
       {"n_candidates"} <= set(art_s["selection"]) and art_s["marker"] == MARKER,
       "SC-28 схема артефакта §4 полна (meta/scan/selection/measure/contrasts/verdict)",
       f"keys={len(art_s)}")
    b2, c2, t2 = wording_hits(obj=art_s)
    ck(not b2 and not c2 and not t2, "SC-28b §5/CJK/термины: в собранном артефакте hits=[]",
       f"bad={b2[:1]} term={t2[:1]}")
    g7 = gate_g6_7(art_s)
    ck(g7["ok"] is False and g7["report_exists"] is False and not g7["hits"],
       "SC-28c G6-7 pending без отчёта: hits пусто, ok=false (D-2), не молчит")
    ck(support_state_from_art(json.load(open(SELF_CHECK_ART))) == {"Q_D": "OK", "Q_A": "OK"},
       "SC-19c support пересчитывается из ЧИСЕЛ артефакта")
    try:
        art_wrong = json.loads(json.dumps(art))
        art_wrong["selection"]["support_state"] = {"Q_D": "OK", "Q_A": "NO_CARRIER"}
        support_state_from_art(art_wrong)
        raised = False
    except AssertionError:
        raised = True
    ck(raised, "SC-19d расход stored-vs-recomputed support -> assert (провенанс, AGENTS п.10)")
    # SC-29: симметрия статистики на обеих сторонах пары (AGENTS п.1)
    acc_qa2 = [dict(p, j_a=p["j_b"], j_b=p["j_a"]) for p in pairs_qa
               if p["kind"] == "Q_A" and p["accepted"]]
    c_dir = contrast_from_pairs(acc_qa2, r_by_pos(recs), qa_docs, FLOOR_R, boot=False)
    c_ref = contrast_from_pairs([p for p in pairs_qa if p["kind"] == "Q_A" and p["accepted"]],
                               r_by_pos(recs), qa_docs, FLOOR_R, boot=False)
    ck(abs(c_dir["mean"] + c_ref["mean"]) < 1e-12 and
       abs(c_dir["sd_doc"] - c_ref["sd_doc"]) < 1e-12 and
       abs(c_dir["ci_t"][0] + c_ref["ci_t"][1]) < 1e-12,
       "SC-29 R_a - R_b антисимметрично и без сторонних нормировок (swap => -mean, тот же sd)")
    recs_x3 = {k: dict(v, R=(v["R"] or 0.0) * 3.0) for k, v in recs.items()}
    c_x3 = contrast_from_pairs([p for p in pairs_qa if p["kind"] == "Q_A" and p["accepted"]],
                              r_by_pos(recs_x3), qa_docs, FLOOR_R, boot=False)
    ck(abs(c_x3["mean"] - 3.0 * c_ref["mean"]) < 1e-12 and
       abs(c_x3["ci_t"][0] - (3.0 * c_ref["ci_t"][0])) < 1e-12,
       "SC-29b линейность: масштаб R в 3 раза => ДИ и mean в 3 раза (никакого деления на сторону)")
    seg = ast.get_source_segment(open(os.path.abspath(__file__)).read(),
                                 [n for n in ast.walk(ast.parse(
                                     open(os.path.abspath(__file__)).read()))
                                  if isinstance(n, ast.FunctionDef)
                                  and n.name == "contrast_from_pairs"][0]) or ""
    ck("s_of(" not in seg and "lnav(" not in seg and "A_a" not in seg,
       "SC-29c в машинерии контраста нет ни s-полос, ни A-весов, ни нормировки по стороне (п.1)")
    bad_strips = []
    for p0 in pairs_qa:
        if not p0["accepted"]:
            continue
        if p0["kind"] == "Q_A":
            if not (in_band_chk(p0["s_a"], FAR) and in_band_chk(p0["s_b"], FAR)
                    and abs(p0["s_a"] - p0["s_b"]) <= DS_MAX_A):
                bad_strips.append(p0)
        elif not (in_band_chk(p0["s_a"], NEAR) and in_band_chk(p0["s_b"], FAR)
                  and p0["ds"] >= DS_MIN_D):
            bad_strips.append(p0)
    # SC-35: NO_CARRIER-вопрос не измеряется (бюджет не тратится), ANCHOR остаётся
    nc_state = {"Q_D": "NO_CARRIER", "Q_A": "OK"}
    pos_nc, _ = measure_positions(qa_docs, pairs_qa, qa_c, nc_state)
    pos_all, _ = measure_positions(qa_docs, pairs_qa, qa_c)
    qd_js = {(p["doc"], p["j_a"]) for p in pairs_qa if p["kind"] == "Q_D" and p["accepted"]}
    qa_js = {(p["doc"], p["j_a"]) for p in pairs_qa if p["kind"] == "Q_A" and p["accepted"]}
    ck(len(pos_nc) < len(pos_all) and not (set(pos_nc) & qd_js) and qa_js <= set(pos_nc) and
       all((d, T_PRED) in pos_nc for d in qa_docs),
       "SC-35 NO_CARRIER_D: позиции Q_D не измеряются, Q_A и ANCHOR — измеряются",
       f"P_all={len(pos_all)} P_nc={len(pos_nc)}")
    contr_nc2, _ = analyze({"pairs": [p for p in pairs_qa if p["kind"] == "Q_A"]}, recs, qa_docs,
                           nc_state)
    ck(contr_nc2["Q_D"]["split_half"] == {} and contr_nc2["Q_A"]["split_half"] != {},
       "SC-35b split-half считается только для измеряемого вопроса")
    ck(not bad_strips, "SC-30 обе стороны каждой пары в объявленных полосах (Q_A |ds|<=1, Q_D ds>=20)",
       f"bad={len(bad_strips)}")
    # SC-36: S0-перепроверка после прогона — pending-гейты (ok=None) не являются провалом;
    # реальный провал завершённого гейта — терминален (тот же код s0_recheck, что в run()).
    gates36 = {"G6_1": {"ok": True}, "G6_2": {"ok": True}, "G6_3": {"ok": True}, "G6_4": {"ok": True},
               "G6_5": {"ok": True}, "G6_6": {"ok": True}, "G6_8": {"ok": True},
               "G6_7": {"ok": True, "artifact_hits": [], "report_exists": False},
               "G6_9": {"ok": False, "pending": "final point in __main__"}}
    ok36, keys36, bad36 = s0_recheck(gates36)
    ck(ok36 and bad36 == [] and "G6_9" not in keys36,
       "SC-36 S0-перепроверка: pending G6-9 (ok=None) не провал — здоровый прогон не метится "
       "INSTRUMENT_DEFECT (баг, пойманный само-аудитом)")
    gates36["G6_5"] = {"ok": False}
    ok36b, _, bad36b = s0_recheck(gates36)
    ck(not ok36b and bad36b == ["G6_5"],
       "SC-36b S0-перепроверка: реальный провал завершённого гейта (G6-5 false) остаётся терминальным")
    # SC-37: описательные блоки при NO_CARRIER-вопросе — нет доступа к неизмеренным позициям
    qd_pos = set()
    for p in pairs_qa:
        if p["kind"] == "Q_D" and p["accepted"]:
            qd_pos.add((p["doc"], p["j_a"]))
            qd_pos.add((p["doc"], p["j_b"]))
    recs_nc = {k: v for k, v in recs.items() if k not in qd_pos}
    desc_nc = descriptive_blocks({"pairs": pairs_qa}, recs_nc, qa_docs, scan, store,
                                 {"Q_D": "NO_CARRIER", "Q_A": "OK"})
    ck("note" in desc_nc["layer_thirds"]["Q_D"] and "note" in desc_nc["buckets"]["Q_D"] and
       "note" in desc_nc["metric_M"]["Q_D"] and
       desc_nc["metric_M"]["Q_A"]["delta_M_mean"] is not None,
       "SC-37 описательные блоки: NO_CARRIER-вопрос не измерялся -> пометка, без KeyError "
       "(позиции в recs отсутствуют); Q_A считается",
       f"qd_positions_removed={len(qd_pos)}")
    # SC-31: logline обязан писать и в stdout, и в файл лога (LOG_F, а не мнимый _logf)
    tmp_log = "/tmp/s11_r6_selfcheck.log"
    global LOG_F
    keep = LOG_F
    LOG_F = open(tmp_log, "w")
    try:
        logline("SELF_CHECK_LOG_LINE")
    finally:
        LOG_F.close()
        LOG_F = keep
    with open(tmp_log, encoding="utf-8") as f:
        content = f.read()
    ck("SELF_CHECK_LOG_LINE" in content, "SC-31 logline пишет в файл лога (LOG_F) и в stdout")
    # SC-32: ветка S0 INSTRUMENT_DEFECT (early_stop) — без модели, тот же код, что в прогоне
    ns2 = argparse.Namespace(log="/tmp/s11_r6_s0.log", out="/tmp/s11_r6_s0_artifact.json",
                             limit_docs=0, no_trackio=True, reanalyze=None, self_check=False,
                             reanalyze_out=None)
    ctx0 = {"docs": qa_docs, "deviations": [{"id": "D-1", "note": "x"}], "extra_deviations": [],
            "P": len(pos_qa), "nf": {"n": 16, "threads": 4}, "pool": {"fp": "fp"},
            "pool_sha": Z.POOL_SHA, "started": "2026-12-02T00:00:00", "self_sha": "sha",
            "selection": {"pairs": pairs_qa, "support": sup_qa, "near_band": "narrow",
                          "support_state": {"Q_D": "OK", "Q_A": "OK"}, "n_positions": len(pos_qa),
                          "anchors_skipped_no_candidates": []},
            "scan": scan, "TINFO": dict(TINFO)}
    art0, _ = early_stop(ns2, ctx0, {"G6_1": {"ok": False, "max_abs_diff": 1e-6},
                                     "G6_10": {"ok": True}}, ["G6_1"])
    ck(art0["verdict"]["closure"] == "INSTRUMENT_DEFECT" and art0["status"] == "instrument_defect"
       and art0["verdict"]["failed_gates"] == ["G6_1"] and art0["gates"]["G6_8"]["ok"] is None
       and art0["gates"]["G6_5"]["ok"] is True and art0["gates"]["G6_9"]["ok"] is False
       and "починить проваленный гейт" in art0["verdict"]["next_step"]
       and art0["measure"]["positions"] == [] and art0["contrasts"] == {},
       "SC-32 S0: early_stop публикует числа + проваленный гейт, вердикта нет, форвардов нет",
       f"status={art0['status']}")
    # SC-33: потребность в эскалации считается только по вопросам с пройденным support
    recs_big = synth_recs(pos_qa, qa_A, qa_c, lambda d, j: (0.5 if d % 2 else -0.45)
                          if qa_l[d].get(j) == "T3" else 0.0)
    c33, _ = analyze({"pairs": [p for p in pairs_qa if p["kind"] == "Q_A" and p["accepted"]]},
                     recs_big, qa_docs, {"Q_D": "OK", "Q_A": "OK"})
    k33, notes33 = escalation_need(c33, K_START, 16)
    st33 = {q: c33[q]["support_state"] for q in ("Q_D", "Q_A")}
    ck(k33 is not None and k33 > K_START and k33 <= 16 and
       any(isinstance(n, dict) and n["q"] == "Q_A" and n["k_prime"] == k33 for n in notes33) and
       any(isinstance(n, str) and n.startswith("Q_D:") and "недоступно" in n for n in notes33),
       "SC-33 escalation_need: mde_80 > FLOOR => k' > k; вопрос без контраста — заметка, не триггер",
       f"k'={k33} support={st33} mde_QA={c33['Q_A']['mde_80']}")
    k33b, _ = escalation_need({"Q_D": dict(c33["Q_D"], support_state="NO_CARRIER"),
                               "Q_A": dict(c33["Q_A"], support_state="NO_CARRIER")}, K_START, 16)
    ck(k33b is None, "SC-33b при NO_CARRIER эскалации нет (измерений вопроса нет, бюджет не тратится)")
    # SC-34: порядок фаз в run() — приборные гейты до первого измерения и до контраста
    src = open(os.path.abspath(__file__), encoding="utf-8").read()
    body = src[src.index("def run(args):"):src.index("def early_stop(")]
    ck(body.index("gate_g6_1") < body.index("gate_g6_3") < body.index("phase_measure") and
       body.index("gate_g6_4") < body.index("phase_measure") and
       body.index("phase_measure") < body.index("analyze(selection") and
       body.index("n_fwd_est") < body.index("phase_measure"),
       "SC-34 порядок фаз: G6-1..G6-4 и n_fwd_est до первого форварда измерения и до контраста")
    return ok


def self_check():
    """Полная батарея + артефакт-заглушка; печать сводки и маркера SELF_CHECK_DONE."""
    ok = []
    for part in (_sc_part1, _sc_part2, _sc_part3, _sc_part4):
        part(ok)
    print(f"SELF_CHECK_DONE {len(ok)} checks, 0 failures", flush=True)
    return len(ok)


def crash_artifact(args, err, status="crash"):
    """Прерывание/краш — не молча: краткий артефакт со статусом (AGENTS §7.2, G6-5)."""
    try:
        dump_json_atomic({"source": "s11_v3_probe_r6", "machine": MACHINE,
                          "machine_subrevision": MACHINE_SUBREVISION,
                          "meta": {"machine_subrevision": MACHINE_SUBREVISION,
                                   "script_sha256": sha256_file(__file__), "tz_sha256": TZ_SHA256,
                                   "started_at": STATUS.get("started_at"),
                                   "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                                   "wall_s": jnum(time.time() - T0), "n_threads": N_THREADS,
                                   "seed": SEED, "SEED_BOOT": SEED_BOOT, "boot_B": BOOT_B,
                                   "status": status, "error": f"{type(err).__name__}: {err}"},
                          "status": status, "gates": {}, "verdict": None,
                          "canon_path": os.path.abspath(args.out), "log_path": os.path.abspath(args.log),
                          "report_path": REPORT_PATH, "marker": MARKER}, args.out)
        print(f"артефакт о {status} записан: {args.out}", flush=True)
    except Exception as e2:                                          # noqa: BLE001
        print(f"не удалось записать артефакт о {status}: {e2}", flush=True)


if __name__ == "__main__":
    ap = parse_args()
    if ap.self_check:
        n_checks = self_check()
        print(f"SELF_CHECK_ARTIFACT {SELF_CHECK_ART} checks={n_checks}", flush=True)
        sys.exit(0)
    if ap.reanalyze:
        _, g8 = reanalyze(ap.reanalyze, ap.reanalyze_out)
        print(f"REANALYZE G6_8 ok={g8.get('ok')} closure={g8.get('closure_base')} "
              f"max_abs_diff={g8.get('max_abs_diff')}", flush=True)
        print(MARKER + " (reanalyze)", flush=True)
        sys.exit(0)
    try:
        art_out, tinfo = run(ap)
        STATUS["status"] = art_out["status"]
        if os.path.abspath(ap.log) != os.path.abspath(CANON_LOG):
            with open(ap.log) as f_src, open(CANON_LOG, "w") as f_dst:
                f_dst.write(f_src.read())
        logline(MARKER)
        mlog({"log_md5": md5_file(ap.log), "closure": art_out["verdict"]["closure"],
              "n_forwards": art_out["meta"]["n_forwards"]}, tinfo)
        trackio_finish(RUN, tinfo, art_out["status"])
        # Финальная trackio-точка записана -> G6-9 пересчитывается и дописывается в артефакт
        # (в прогоне был pending, ok=None). Провал G6-9 = S0 по ТЗ §2.4 п.1 (любой G6-1…G6-9 false).
        # --no-trackio (смоук, D-8): гейт не исполняется оператором — verdict не подменяется.
        g9 = gate_g6_9(tinfo)
        if ap.no_trackio:
            g9 = dict(g9, ok=None, skipped="--no-trackio (смоук): гейт не исполняется оператором")
        with open(ap.out, "r", encoding="utf-8") as f:
            a9 = json.load(f)
        a9["gates"]["G6_9"] = g9
        if not ap.no_trackio and not g9["ok"]:
            a9["verdict"] = dict(a9["verdict"], closure="INSTRUMENT_DEFECT",
                                 failed_gates=["G6_9"],
                                 next_step=NEXT_STEP_TEXT["INSTRUMENT_DEFECT"] + " " + CARD_NOTE)
            a9["status"] = "instrument_defect"
            a9["meta"]["status"] = "instrument_defect"
            logline("S0: провален гейт G6_9 (trackio) => INSTRUMENT_DEFECT (вердикта нет)")
        dump_json_atomic(a9, ap.out)
    except BaseException as err:                                     # noqa: BLE001
        STATUS["status"] = "interrupted" if isinstance(err, KeyboardInterrupt) else "crash"
        logline(f"{STATUS['status'].upper()}: {type(err).__name__}: {err}")
        try:                                     # лог отказа обязан дойти до канонического пути
            if os.path.abspath(ap.log) != os.path.abspath(CANON_LOG) and os.path.exists(ap.log):
                with open(ap.log) as f_src, open(CANON_LOG, "w") as f_dst:
                    f_dst.write(f_src.read())
        except Exception:                                            # noqa: BLE001
            pass
        trackio_finish(RUN, TINFO, STATUS["status"])
        crash_artifact(ap, err, STATUS["status"])
        print(STATUS["status"].upper(), flush=True)
        raise
    finally:
        if LOG_F is not None:
            LOG_F.flush()
            LOG_F.close()
    sys.exit(0)
