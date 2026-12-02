"""S11 r5 «тривиальный вычет» — остаётся ли что-то после позиции и приора (S11_V3_PROBE_R5).

ТЗ: `docs/TZ_S11_R5_TRIVIAL.md` v6 (sha256 67f9f6a7…36ea) — ЕДИНСТВЕННЫЙ источник правил.
Внешние ревью: `docs/dynamic/TZ_S11_R5_REVIEW_R1..R5.md` (R5 = PASS).
Store (ТОЛЬКО ЧТЕНИЕ): `results/local_probe/s11_v3_probe_16s.json`
(sha256 ca671981…dadbc, сверяется ДО и ПОСЛЕ).

Переиспользование (НЕ дублировать): модуль enum (он импортирует zoo => один экземпляр zoo) даёт
пул/токенизацию с sha- и T-гейтами (load_pool), doc_ctx, build_window/stratify/sel_rng/pick_jp
(через E.build_plan), candidates/bucket, определения каналов cand_channels (inf/kl/margin/d_top1p),
make_fwd, fnum/clean/sd1/pearson/_rank/corr_pair, san, sha256_file/md5_file, logline.

Что делает прогон (ТЗ §2–§3), одна машина, один прогон:
  Диск-часть (0 форвардов): F4–F7 пересчитываются из стора (STOP, если не воспроизводятся),
    Q1 (POSITION_NOT_TOKEN, пуассон-биномиальный тест по stats.null.records),
    Q2 (THRESHOLD_NOT_RARE, доля прошедших скрин по дозам), Q3 (переописание r4-b без правки вердикта).
  Стадия A (2 форварда/док): lp0 на позиции t + лог-вероятности нужных позиций (для pen);
    G5-1 (ce0 == стор, 1e-12), G5-5 (индекс pen сверяется с моделью на усечённом контексте).
  Стадия B (перебор бачкета 26 событий стора, jps — ИЗ СТОРА, G5-2): Q4 (описательно, БЕЗ ярлыка:
    pos/share_y/n_eff/frac_neg/две медианы) + pen по кандидатам.
  Стадия D (5 «скучных» строк |inf| < 0.5*K*floor_d): те же величины — контроль того, что профиль
    не артефакт скрина; на этих же строках G5-4 (пересчёт kl == стор, 1e-6).
  Стадия E (Q6, вторично): 192 скрин-строки за окном скана i in [96,192) со стратификацией high/low
    и перебором прошедших; база сравнения — та же стратификация в окне (из стора).
  Q5 (pen): Spearman rho_s(-|inf|, pen(jp)) по 384 строкам; <= -0.8 => PRIOR_EXPLAINS.

closure (ТЗ §2, тотальность на трёх двухзначных вопросах Q1/Q2/Q5): S11_ACCOUNTED / S11_RESIDUAL /
S11_PARTIAL (защитная ветка => INSTRUMENT_DEFECT). Q3/Q4/Q6 в closure НЕ входят.

Артефакт: results/local_probe/s11_v3_probe_r5.json (+ --out), лог (канон)
logs/S11/s11_v3_probe_r5.log (+ --log), отчёты docs/dynamic/S11_V3_PROBE_R5_REPORT.md и
docs/dynamic/S11_R5_REPORT.md, claim docs/dynamic/S11_R5_CLAIM.md.
Маркер: S11_V3_PROBE_R5_DONE (конец лога, поле marker артефакта); доки заканчиваются строкой S11_R5_DONE.

Запуск ТОЛЬКО: setsid nohup ./run_one.sh s11_r5 ".venv/bin/python -u \
  experiments/_audit_checks/s11_v3_probe_r5.py" > /tmp/s11_r5_launch.out 2>&1 < /dev/null &
Режимы для само-аудита: --selftest (G5-13 + ветки правил на синтетике), --dry-run (диск-часть,
план, выборка E, n_fwd_est без модели), --smoke (1 док/1 доза, ~60 форвардов, канон НЕ пишется).
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

# ── enum/zoo как библиотека (единственный источник правил выборки/бачкета/каналов) ──
ENUM_SRC = os.path.join(ROOT, "experiments", "_audit_checks", "s11_v3_probe_enum.py")
_spec = importlib.util.spec_from_file_location("s11_v3_probe_enum_lib_r5", ENUM_SRC)
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)                # side-эффектов нет, __main__-гард есть
Z = E.Z

fnum = Z.fnum
clean = Z.clean
bucket = Z.bucket
candidates = Z.candidates
mean_f = E.mean_f
med_f = E.med_f
san = E.san
sha256_file = Z.sha256_file
md5_file = Z.md5_file
logline = Z.logline                        # print + Z._logf (handle назначается в main)
corr_pair = Z.corr_pair

# ── константы машины (ТЗ §1/§3; менять нельзя) ───────────────────────────────────────
MACHINE = "s11-v3-probe-r5"
MACHINE_SUBREV = 1
KIND = "probe"
MARKER = "S11_V3_PROBE_R5_DONE"
DOC_MARKER = "S11_R5_DONE"

STORE_PATH = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_16s.json")
STORE_SHA = "ca6719818e5e2128ff168d2ae0d3aeaaa8ff9c503aaa7a4767b7d3df978dadbc"
TZ_PATH = os.path.join(ROOT, "docs", "TZ_S11_R5_TRIVIAL.md")
TZ_SHA = "6729fcfbd4e9f96f6c0284ae1762bd36a8b83a4035f6d4617109fb0d804ff9e8"
# первый прогон (12:02) читал предыдущую редакцию ТЗ 67f9f6a7…36ea; внешняя правка 12:02 — одна строка
# карты правок §10 (MINOR-2 R3: `0.60-0.80` -> `~0.3-0.8 ...`), правила §2/§3/§4/§5 не менялись.
NOTES_PATH = os.path.join(ROOT, "docs", "dynamic", "S11_R5_NOTES.md")

CANON_ART = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_r5.json")
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_r5.log")
REPORT_PATH = os.path.join(ROOT, "docs", "dynamic", "S11_V3_PROBE_R5_REPORT.md")
REPORT_PATH_TASK = os.path.join(ROOT, "docs", "dynamic", "S11_R5_REPORT.md")
CLAIM_PATH = os.path.join(ROOT, "docs", "dynamic", "S11_R5_CLAIM.md")

MODEL = Z.MODEL                            # gpt2
DOCS = list(range(16))
T_PRED = Z.T_PRED                          # 224
WIN = Z.WIN                                # 32
DGRID = [1, 8, 16]
N_PER_ARM = Z.N_PER_ARM                    # 4
W_WINDOW = Z.W_WINDOW                      # 48
W_WINDOW_EXT = Z.W_WINDOW_EXT              # 96
SEED = Z.SEED                              # 20261202
K_EXTREME = 100.0                          # ТЗ §1: порог скрина |inf| >= K*floor_d (НЕ меняется)
S_STABLE = 0.5                             # ТЗ §1: правило устойчивости r4-b (НЕ меняется)
FLOOR_D = {1: 0.0146276072, 8: 0.0027456380, 16: 0.0015278324}     # F3 (сверяется со стором)
POOL_FP_EXPECT = "36f68b77ea1c6707"
BUDGET_FWD = 2400                          # ТЗ §3, G5-7
N_THREADS = 4
TOL_CE0 = 1e-12                            # G5-1
TOL_KL = 1e-6                              # G5-4
TOL_PEN = 1e-4                             # G5-5: дрейф двух форвардов разной длины ~1e-5,
                                           # off-by-one даёт O(1) => 1e-4 ловит его с запасом
TOL_FISHER = 1e-9                          # G5-6 (сверка двух точных реализаций)
Q1_MIN_COUNT = 5                           # ТЗ §2 Q1
Q1_MAX_P = 1e-6                            # ТЗ §2 Q1
Q2_RARE_MAX = 0.02                         # ТЗ §2 Q2 (>2 % в любой дозе d>=8 => THRESHOLD_NOT_RARE)
Q5_RHO_MAX = -0.8                          # ТЗ §2 Q5
Q6_FACTOR = 2.0                            # ТЗ §2 Q6
N_CAL_ROWS = 5                             # ТЗ §3, стадия D
E_BAND = (96, 192)                         # ТЗ §2 Q6: за окном скана
E_ROWS_PER_CELL = 4                        # ТЗ §2: «16 доков x 3 дозы x 4» = 192 строки
E_TARGET_HIGH = 2                          # из 4: до 2 high + до 2 low (счётчики печатаются)
E_TARGET_LOW = 2
E_EST_CAP = 900                            # ТЗ §3: n_fwd_est_E > 900 => 2 строки на (doc,d)
TRUNC_TOPN = 20                            # правило усечения стора (НЕ пересчитывается)
BANDS = {"near": lambda r: (r["d"] + r["i"]) <= 3,
         "far": lambda r: (r["d"] + r["i"]) >= 4}
FORBIDDEN = ["S11 исполнен", "детектор построен", "механизм найден"]   # G5-10
Q_MEDIAN_RULE = "median = np.median (среднее двух центральных при чётном n)"
Q_P99_RULE = ("p99 = sorted[floor(0.99*(n-1))] (lower, = np.percentile(method='lower')); "
              "G5-11")
TRACKIO_NAME = "expS11_probe_r5_r1"

T0 = time.time()
_logf = None
torch = None
RUN = None
STATUS = {"status": "crash"}


class StopCondition(Exception):
    """STOP по ТЗ §7 (вход не воспроизводится / бюджет / F4-F7): NOTES + выход, не обход."""


# ── утилиты ──────────────────────────────────────────────────────────────────────────
def p99_lower(vals):
    """G5-11: объявленное соглашение p99 (lower). None при пустом входе."""
    a = sorted(clean(vals))
    if not a:
        return None
    return fnum(a[int(math.floor(0.99 * (len(a) - 1)))])


def _hyper_prob(a, r1, c1, n):
    return math.comb(r1, a) * math.comb(n - r1, c1 - a) / math.comb(n, c1)


def fisher_exact(tab):
    """G5-6: ТОЧНЫЙ двусторонний Fisher (minlike: сумма таблиц с p <= p_obs), не chi2.
    tab = [[a, b], [c, d]]. Возвращает (odds_ratio, p_exact, метод)."""
    (a, b), (c, d) = tab
    n = a + b + c + d
    r1, c1 = a + b, a + c
    r2, c2 = c + d, b + d
    if n == 0 or r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
        return None, None, "fisher_exact_2x2_minlike_degenerate"
    lo, hi = max(0, c1 - r2), min(r1, c1)
    probs = {x: _hyper_prob(x, r1, c1, n) for x in range(lo, hi + 1)}
    p_obs = probs[a]
    p_two = sum(p for p in probs.values() if p <= p_obs * (1.0 + 1e-7))
    odds = None if (b * c) == 0 else float(a * d) / float(b * c)
    return odds, fnum(min(1.0, p_two)), "fisher_exact_2x2_minlike"


def scipy_fisher(tab):
    try:
        from scipy import stats as sps
    except Exception:                                            # noqa: BLE001
        return None
    orr, pv = sps.fisher_exact(tab)
    return float(orr), float(pv)


def poisson_binomial_sf(ps, k):
    """P(X >= k) для суммы независимых бернулли(p_i) — точная свёртка (DP)."""
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for i, v in enumerate(dist):
            new[i] += v * (1.0 - p)
            new[i + 1] += v * p
        dist = new
    if k <= 0:
        return 1.0
    return fnum(min(1.0, sum(dist[k:])))


def write_notes_stop(reason, smoke):
    line = f"STOP: {reason}"
    logline(line)
    if smoke:
        return
    os.makedirs(os.path.dirname(NOTES_PATH), exist_ok=True)
    with open(NOTES_PATH, "a", encoding="utf-8") as f:
        f.write(f"- {datetime.datetime.now().isoformat(timespec='seconds')} {line}\n")


def row_key(r):
    return (r["doc"], r["d"], r["i"])


# ── ДИСК-ЧАСТЬ: F4-F7 + Q1/Q2 (0 форвардов; STOP, если числа F4-F7 не воспроизводятся) ──
def disk_part(store, smoke):
    rows = [r for r in store["rows"] if r.get("status") == "ok" and r.get("selected")]
    floor_store = {int(k): float(v) for k, v in store["floor_d"].items()}
    for d in DGRID:
        assert abs(floor_store[d] - FLOOR_D[d]) <= 1e-12, (
            f"F3 INSTRUMENT_DEFECT: floor_d[{d}] стор={floor_store[d]} != ТЗ {FLOOR_D[d]}")
    thr = {d: K_EXTREME * FLOOR_D[d] for d in DGRID}
    passing = [r for r in rows if r["inf"] is not None and abs(r["inf"]) >= thr[r["d"]]]
    by_d = {}
    for d in DGRID:
        rs = [r for r in rows if r["d"] == d]
        ps = [r for r in passing if r["d"] == d]
        by_d[str(d)] = dict(n_rows=len(rs), n_pass=len(ps),
                            rate=fnum(len(ps) / len(rs)) if rs else None, thr=fnum(thr[d]))
    by_band = {}
    for name, fn in BANDS.items():
        rs = [r for r in rows if fn(r)]
        ps = [r for r in passing if fn(r)]
        by_band[name] = dict(rule="d+i<=3" if name == "near" else "d+i>=4",
                             n_rows=len(rs), n_pass=len(ps),
                             rate=fnum(len(ps) / len(rs)) if rs else None)
    tab_band = [[by_band["near"]["n_pass"], by_band["near"]["n_rows"] - by_band["near"]["n_pass"]],
                [by_band["far"]["n_pass"], by_band["far"]["n_rows"] - by_band["far"]["n_pass"]]]
    _tab_out = fisher_exact(tab_band)
    orr_b, p_b = _tab_out[0], _tab_out[1]
    by_d_test = {}
    for d in DGRID:
        lo = [r for r in rows if r["d"] == d and r["i"] <= 2]
        hi = [r for r in rows if r["d"] == d and r["i"] >= 3]
        pl = sum(1 for r in lo if r in passing)
        ph = sum(1 for r in hi if r in passing)
        tab = [[pl, len(lo) - pl], [ph, len(hi) - ph]]
        orr, pv, _meth = fisher_exact(tab)
        by_d_test[str(d)] = dict(rule="i<=2 vs i>=3", table=tab, n_lo=len(lo), n_hi=len(hi),
                                 pass_lo=pl, pass_hi=ph, odds_ratio=orr, p_exact=pv,
                                 method="fisher_exact_2x2_minlike")
    # ── F4-F7 против ТЗ §1 (STOP при невоспроизведении, ТЗ §7) ──
    checks = []
    exp_pass = 28
    checks.append(("F4 n_pass", len(passing), exp_pass))
    for d, exp in ((1, 6), (8, 6), (16, 16)):
        checks.append((f"F5 d={d} n_pass", by_d[str(d)]["n_pass"], exp))
        checks.append((f"F5 d={d} n_rows", by_d[str(d)]["n_rows"], 128))
    checks.append(("F6 near n_pass", by_band["near"]["n_pass"], 6))
    checks.append(("F6 near n_rows", by_band["near"]["n_rows"], 11))
    checks.append(("F6 far n_pass", by_band["far"]["n_pass"], 22))
    checks.append(("F6 far n_rows", by_band["far"]["n_rows"], 373))
    checks.append(("F7 d=1 i<=2 n_pass", by_d_test["1"]["pass_lo"], 6))
    checks.append(("F7 d=1 i>=3 n_pass", by_d_test["1"]["pass_hi"], 0))
    checks.append(("F7 d=8 i<=2 n_pass", by_d_test["8"]["pass_lo"], 0))
    checks.append(("F7 d=8 i>=3 n_pass", by_d_test["8"]["pass_hi"], 6))
    checks.append(("F7 d=16 i<=2 n_pass", by_d_test["16"]["pass_lo"], 4))
    checks.append(("F7 d=16 i>=3 n_pass", by_d_test["16"]["pass_hi"], 12))
    bad = [c for c in checks if c[1] != c[2]]
    for name, got, exp in checks:
        logline(f"  F-check {name}: {got} (ТЗ §1: {exp}) {'OK' if got == exp else 'MISMATCH'}")
    if bad:
        write_notes_stop(f"числа F4-F7 не воспроизводятся из стора: {bad[:6]}", smoke)
        raise StopCondition(f"F4-F7 mismatch: {bad[:6]}")
    if orr_b is None or abs(orr_b - 19.1) > 1.0 or p_b is None or not (1e-6 < p_b < 1e-4):
        write_notes_stop(f"F6 Fisher не воспроизводится: OR={orr_b} p={p_b} "
                         f"(ТЗ §1: OR 19.1, p 3.1e-5)", smoke)
        raise StopCondition(f"F6 fisher mismatch OR={orr_b} p={p_b}")
    logline(f"  F6 Fisher near-vs-far: OR={orr_b:.4f} p={p_b:.6g} (ТЗ §1: 19.1 / 3.1e-5) OK")
    logline(f"  F7 Fisher по дозам: "
            + " ".join(f"d{d}:p={by_d_test[str(d)]['p_exact']:.3g}" for d in DGRID)
            + " (ТЗ §1: 8.5e-8 / 1.0 / 0.032)")

    # ── F9 + Q1 ──
    recs = store["stats"]["null"]["records"]
    n_rec = len(recs)
    count_null = sum(1 for x in recs if x["extreme"] is True)
    ps = [1.0 / float(x["n_cand"]) for x in recs]
    expect = fnum(float(sum(ps)))
    p_pb = poisson_binomial_sf(ps, count_null)
    q1 = ("POSITION_NOT_TOKEN" if (count_null >= Q1_MIN_COUNT and p_pb is not None
                                  and p_pb < Q1_MAX_P) else "TOKEN_SPECIFIC")
    logline(f"Q1: count_null={count_null}/{n_rec} expect=sum(1/n_cand)={expect} "
            f"P(X>={count_null})={p_pb} (правило: count>={Q1_MIN_COUNT} и P<{Q1_MAX_P}) => {q1}")
    null_block = dict(count=int(count_null), n_records=int(n_rec), expect=expect,
                      p_poisson_binomial=p_pb, rule="1/n_cand по записям stats.null.records",
                      store_expect=fnum(store["stats"]["null"]["expect"]),
                      store_expect_note="stats.null.expect стора относится к другой нормировке "
                                        "(ТЗ F9); ожидание Q1 = sum(1/n_cand)",
                      source="store stats.null.records[].extreme / [].n_cand")

    # ── Q2 ──
    rare_gate = {str(d): by_d[str(d)]["rate"] for d in DGRID if d >= 8}
    q2 = ("THRESHOLD_NOT_RARE" if any(v is not None and v > Q2_RARE_MAX
                                     for v in rare_gate.values()) else "THRESHOLD_RARE")
    logline(f"Q2: доли по дозам d>=8: "
            + ", ".join(f"d{k}:{v:.4f}" for k, v in rare_gate.items())
            + f" (порог {Q2_RARE_MAX}) => {q2}")
    screen_rates = dict(by_d=by_d, by_band=by_band, total=dict(n_rows=len(rows),
                                                              n_pass=len(passing),
                                                              rate=fnum(len(passing) / len(rows))),
                        source="store rows[]: |inf| >= K*floor_d, K=100")
    fisher_block = dict(by_band=dict(table=tab_band, odds_ratio=orr_b, p_exact=p_b,
                                     method="fisher_exact_2x2_minlike",
                                     populations="near: d+i<=3, far: d+i>=4"),
                        by_d=by_d_test)
    return dict(rows=rows, passing=passing, thr=thr, by_d=by_d, by_band=by_band,
                screen_rates=screen_rates, fisher=fisher_block, null=null_block,
                q1=q1, q2=q2, count_null=count_null, expect=expect, p_pb=p_pb,
                floor_store=floor_store)


# ── выборки стадий D/E (детерминированные, из плана/стора) ───────────────────────────
def select_cal_rows(rows, thr, n=N_CAL_ROWS):
    """Стадия D: 5 «скучных» строк (|inf| < 0.5*K*floor_d), равномерно по (doc,d,i)."""
    cand = sorted([r for r in rows if r["inf"] is not None
                   and abs(r["inf"]) < 0.5 * thr[r["d"]]],
                  key=lambda r: (r["doc"], r["d"], r["i"]))
    if len(cand) <= n:
        return cand
    idx = sorted({int(round(k * (len(cand) - 1) / (n - 1))) for k in range(n)})
    return [cand[i] for i in idx]


def build_band_plan(ids_all, docs, dgrid, band=E_BAND):
    """Ряды полосы i in [96,192) ТЕМИ ЖЕ правилами zoo (resid_of/bucket/candidates/pick_jp),
    но за пределами окна build_window (он покрывает i < 96). Поля — как у zoo build_window."""
    out = []
    for di in docs:
        ids = ids_all[di]
        t = T_PRED
        cnt_t = {}
        for x in ids[:t + 1]:
            cnt_t[x] = cnt_t.get(x, 0) + 1
        ctx_ids, y = ids[:t + 1], ids[t + 1]
        for d in dgrid:
            for i in range(band[0], band[1]):
                j = t + 1 - d - i
                if j < 0:
                    out.append(dict(doc=di, t=t, d=d, i=i, j=j, status="j_negative"))
                    continue
                tok = ids[j]
                res = Z.resid_of(ids, t, j)
                cand = candidates(cnt_t, ctx_ids, tok)
                rec = dict(doc=di, t=t, d=d, i=i, j=j, cnt=cnt_t[tok], bucket=bucket(cnt_t[tok]),
                           resid=res, w="high" if res >= 1 else "low", n_cand=len(cand),
                           tok=tok, y=y, selected=False,
                           status="ok" if cand else "no_bucket_substitute")
                if cand:
                    rec["jp"] = Z.pick_jp(di, j, cand)
                out.append(rec)
    return out


def select_band_rows(plan, docs, dgrid, n_high=E_TARGET_HIGH, n_low=E_TARGET_LOW):
    """Стадия E: за окном скана i in [96,192), та же стратификация high/low, что в сторе
    (rng = Z.sel_rng(doc, t, d), как Z.stratify), но 4 строки на (doc,d) — бюджет 192."""
    out, info = [], []
    for d in dgrid:
        for di in docs:
            rs = [p for p in plan if p["doc"] == di and p["d"] == d
                  and E_BAND[0] <= p["i"] < E_BAND[1] and p.get("status") == "ok"]
            rng = Z.sel_rng(di, T_PRED, d)
            order = [rs[k] for k in rng.permutation(len(rs))] if rs else []
            n_h_av = sum(1 for p in order if p["w"] == "high")
            n_l_av = len(order) - n_h_av
            got = {"high": [], "low": []}
            for p in order:
                cap = n_high if p["w"] == "high" else n_low
                if len(got[p["w"]]) < cap:
                    got[p["w"]].append(p)
            sel = sorted(got["high"] + got["low"], key=lambda p: p["i"])
            info.append(dict(doc=di, d=d, n_avail=len(rs), n_high_avail=n_h_av,
                             n_low_avail=n_l_av, n_high_sel=len(got["high"]),
                             n_low_sel=len(got["low"]),
                             thin=bool(len(got["high"]) < n_high or len(got["low"]) < n_low),
                             i_sel=[p["i"] for p in sel], resids=[p["resid"] for p in sel]))
            out += sel
    return out, info


def matched_in_window(rows, per_arm=E_TARGET_HIGH):
    """База сравнения Q6: та же стратификация в окне (i<96) из стора, под состав 4 строки/клетку
    (первые per_arm high + первые per_arm low по i). Возвращает подвыборку строк."""
    out = []
    for d in DGRID:
        for di in sorted({r["doc"] for r in rows}):
            rs = sorted([r for r in rows if r["doc"] == di and r["d"] == d],
                        key=lambda r: r["i"])
            hi = [r for r in rs if r["w"] == "high"][:per_arm]
            lo = [r for r in rs if r["w"] == "low"][:per_arm]
            out += hi + lo
    return out


def rate_by_d(rows_sub, passing_set, dgrid=DGRID):
    out = {}
    for d in dgrid:
        rs = [r for r in rows_sub if r["d"] == d]
        ps = [r for r in rs if id(r) in passing_set]
        out[str(d)] = dict(n_rows=len(rs), n_pass=len(ps),
                           rate=fnum(len(ps) / len(rs)) if rs else None)
    return out


def estimate_full_run(store, disk):
    """n_fwd_est ДО перебора (G5-7). Разложение печатается: A + проверки + B + D + E."""
    evs = list(store["events"]["new"]["list"]) + list(store["events"]["pilot"]["list"])
    A = 2 * len(DOCS)
    G = 5                                            # 2 pen-index + 3 kl-пересчёта
    B = sum(int(e["n_cand"]) for e in evs)           # верхняя граница: кэша стадии 1 здесь нет
    cal = select_cal_rows(disk["rows"], disk["thr"])
    D = sum(int(r["n_cand"]) for r in cal)
    n_mean = {}
    for d in DGRID:
        v = [r["n_cand"] for r in disk["rows"] if r["d"] == d]     # население стадии E —
        if not v:                                                   # обычные строки (не события)
            v = [e["n_cand"] for e in evs if e["d"] == d]
        n_mean[str(d)] = fnum(float(np.mean(v))) if v else None
    e_screen = len(DOCS) * len(DGRID) * E_ROWS_PER_CELL
    e_enum = 0.0
    for d in DGRID:
        r = disk["by_d"][str(d)]["rate"]                 # доля прошедших в окне (стор)
        n_cell = len(DOCS) * E_ROWS_PER_CELL
        e_enum += (r or 0.0) * n_cell * (n_mean[str(d)] or 0.0)
    E_est = e_screen + e_enum
    packs = dict(A=A, checks=G, B=B, D=D, E_screen=e_screen, E_enum=fnum(round(e_enum, 1)),
                 E=fnum(round(e_screen + e_enum, 1)), mean_n_cand_by_d=n_mean,
                 total=fnum(round(A + G + B + D + e_screen + e_enum, 1)))
    packs["tz_arithmetic"] = dict(note="ТЗ §3: 32 + 674 + 5 + 819 = 1530; здесь D считается "
                                       "честно (перебор бачкета 5 строк = sum n_cand, не 5), "
                                       "и B берётся как верхняя граница sum n_cand = 674 "
                                       "(кэша стадии 1 в r5 нет)", tz_total=1530)
    return packs


# ── Q4: pos / share_y / n_eff (исполняемые формулы ТЗ §2) ────────────────────────────
def pos_share(lp0, lpj, p0, y):
    """pos(x) = max(0, lp0[x]-lpj[x]); share_y = p0[y]*pos(y)/sum_x p0*pos;
    W-вклад = p0*pos (вектор). Возвращает dict скаляров + вектор w."""
    pos = torch.clamp(lp0 - lpj, min=0.0)
    w = p0 * pos
    denom = float(w.sum())
    pos_y = float(pos[y])
    num_y = float(w[y])          # то же произведение, что вошло в сумму (одна арифметика)
    share = None if not (denom > 0.0) else num_y / denom
    return dict(pos_y=pos_y, denom=denom, num_y=num_y, share=share, w=w)


def event_aggregate(items):
    """Агрегат кандидат->событие (ТЗ §3 стадия B: среднее W по кандидатам, не медиана
    показателей). items — список dict(pos_y, denom, num_y, share, w)."""
    n_cand = len(items)
    usable = [it for it in items if it["denom"] > 0.0]
    n_usable = len(usable)
    s_plus = [it for it in usable if it["pos_y"] > 0.0]
    shares_all = [it["share"] for it in usable if it["share"] is not None]
    shares_pos = [it["share"] for it in s_plus if it["share"] is not None]
    w_sum = None
    if n_usable:
        w_sum = torch.zeros_like(usable[0]["w"])
        for it in usable:
            w_sum += it["w"]
        w_sum = w_sum / float(n_usable)
    neff = None
    if w_sum is not None:
        s1_ = float(w_sum.sum())
        s2_ = float((w_sum * w_sum).sum())
        if s2_ > 0.0:
            neff = fnum(s1_ * s1_ / s2_)
    sup = None if w_sum is None else int((w_sum > 0).sum())
    no_cand = bool(n_usable < 3)
    agg = dict(n_cand=int(n_cand), n_usable=int(n_usable), n_S_plus=int(len(s_plus)),
               empty_S_plus=bool(len(s_plus) == 0),
               frac_neg=fnum(len(s_plus) / n_usable) if n_usable else None,
               neff=neff, neff_support=sup,
               share_y_med_all=fnum(float(np.median(shares_all))) if shares_all else None,
               share_y_med_posy=fnum(float(np.median(shares_pos))) if shares_pos else None,
               share_mean=fnum(float(np.mean(shares_all))) if shares_all else None,
               share_max=fnum(float(np.max(shares_all))) if shares_all else None,
               no_candidates=no_cand, n_degenerate=int(n_cand - n_usable))
    if no_cand:                       # ТЗ §3: событие входит в таблицу с ПУСТЫМИ полями
        for k_ in ("neff", "neff_support", "share_y_med_all", "share_y_med_posy",
                   "share_mean", "share_max", "frac_neg"):
            agg[k_] = None
    return agg


def tercile_labels(values):
    """p0_tercile: метки low/mid/high по терцилям распределения p0[y] событий."""
    v = np.asarray(clean(values), float)
    if v.size == 0:
        return {}, []
    q1, q2 = float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))
    return dict(q1=q1, q2=q2), [(0 if x <= q1 else (1 if x <= q2 else 2)) for x in v]


TERC = {0: "low", 1: "mid", 2: "high"}


# ── правила-ярлыки (исполняемые, двухзначные; без «S11 исполнен») ────────────────────
def q5_label(rho_abs, n):
    """ТЗ §2 Q5: PRIOR_EXPLAINS если rho_s(-|inf|, pen) <= -0.8; невычислимость => defect."""
    if n < 3 or rho_abs is None:
        return "INSTRUMENT_DEFECT", ("rho_s невычислим (n=%s, rho=%s): отказ прибора, "
                                     "а не содержательное отрицание" % (n, rho_abs))
    return (("PRIOR_EXPLAINS" if rho_abs <= Q5_RHO_MAX else "PRIOR_DOES_NOT_EXPLAIN"),
            f"rho_s={rho_abs:.6f} против порога {Q5_RHO_MAX}")


def closure_of(q1, q2, q5):
    """ТЗ §2: правило закрытия; PARTIAL — защитная ветка (=> INSTRUMENT_DEFECT)."""
    if q1 == "POSITION_NOT_TOKEN" and q2 == "THRESHOLD_NOT_RARE" and q5 == "PRIOR_EXPLAINS":
        return "S11_ACCOUNTED"
    if q1 == "TOKEN_SPECIFIC" or q2 == "THRESHOLD_RARE" or q5 == "PRIOR_DOES_NOT_EXPLAIN":
        return "S11_RESIDUAL"
    return "S11_PARTIAL"


def q6_rule(rate_in, rate_out):
    """ТЗ §2 Q6: WINDOW_SPECIFIC если частота за окном >= 2x частота в окне при том же d>=8."""
    hits = {}
    for d in ("8", "16"):
        ri, ro = rate_in.get(d, {}).get("rate"), rate_out.get(d, {}).get("rate")
        if ri is None or ro is None:
            hits[d] = dict(rate_in=ri, rate_out=ro, ratio=None, window_specific=None,
                           note="нет населения")
            continue
        hits[d] = dict(rate_in=ri, rate_out=ro,
                       ratio=None if ri == 0 else fnum(ro / ri),
                       window_specific=bool(ro >= Q6_FACTOR * ri))
    lab = ("WINDOW_SPECIFIC" if any(h.get("window_specific") is True for h in hits.values())
           else "NOT_WINDOW_SPECIFIC")
    return lab, hits


# ── модель/форварды ──────────────────────────────────────────────────────────────────
class Runner:
    """Обёртка над gpt2 (fp32/eager/batch=1): полные логиты (для pen) и last-position."""

    def __init__(self, model, n_fwd, ctx):
        self.model = model
        self.n_fwd = n_fwd
        self.ctx = ctx
        self.fwd_last = E.make_fwd(model, n_fwd)          # считает n_fwd["n"]

    def fwd_all(self, ctx_ids):
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([ctx_ids]), use_cache=False)
            lp = torch.log_softmax(out.logits[0].float(), -1)
        self.n_fwd["n"] += 1
        return lp

    def sub_last(self, doc, j, jp):
        c = self.ctx[doc]
        ctx_ids = c["ctx_ids"]
        assert 0 <= j < len(ctx_ids), f"G2 INSTRUMENT_DEFECT: j={j} вне контекста"
        assert int(jp) != int(ctx_ids[j]), f"G2 INSTRUMENT_DEFECT: j'==tok (doc={doc} j={j})"
        assert bucket(c["cnt_t"].get(int(jp), 0)) == bucket(c["cnt_t"][ctx_ids[j]]), (
            f"G2 INSTRUMENT_DEFECT: j' из другого бачкета (doc={doc} j={j} jp={jp})")
        sub = list(ctx_ids)
        sub[j] = int(jp)
        assert len(sub) == len(ctx_ids), "G2 INSTRUMENT_DEFECT: длина контекста изменена"
        return self.fwd_last(sub)


# ── Стадия A: lp0 + лог-вероятности позиций (pen) + G5-1/G5-5 ───────────────────────
def stage_a(runner, docs, store_rows, need_pos, smoke):
    lp0, p0, ce0, lp_pos, pos_idx = {}, {}, {}, {}, {}
    pen, dinfo = {}, []
    g55 = dict(pen_index_checks=[], tz_literal_form=None)
    store_ce0 = {}
    for r in store_rows:
        store_ce0.setdefault(r["doc"], float(r["ce0"]))
    for di in docs:
        c = runner.ctx[di]
        ctx_ids, y = c["ctx_ids"], c["y"]
        t_doc = time.time()
        lp_all = runner.fwd_all(ctx_ids)
        lp0[di] = lp_all[T_PRED].clone()
        p0[di] = torch.exp(lp0[di])
        ce0[di] = -float(lp0[di][y])
        ce0b = -float(runner.fwd_last(ctx_ids)[y])          # G5-1: повторный base
        identity_dev = abs(ce0[di] - ce0b)
        dev_store = abs(ce0[di] - store_ce0[di])
        if identity_dev != 0.0:
            write_notes_stop(f"G5-1/G3-identity: |ce0-ce0b|={identity_dev} != 0 "
                             f"(doc={di})", smoke)
            raise StopCondition(f"identity_dev={identity_dev}")
        if dev_store > TOL_CE0:
            write_notes_stop(f"G5-1: ce0 стадии A не воспроизводит стор (doc={di}): "
                             f"{ce0[di]!r} vs {store_ce0[di]!r}, |dev|={dev_store}", smoke)
            raise StopCondition(f"G5-1 ce0 dev={dev_store}")
        pos = sorted(need_pos[di])
        lp_pos[di] = lp_all[pos].contiguous()
        pos_idx[di] = {p_: k_ for k_, p_ in enumerate(pos)}
        for r in [q for q in store_rows if q["doc"] == di]:
            pen[row_key(r)] = -float(lp_pos[di][pos_idx[di][r["j"] - 1], int(r["jp"])])
        if g55["tz_literal_form"] is None:
            g55["tz_literal_form"] = dict(doc=di, tz_form_value=fnum(-float(lp_all[T_PRED - 1][y])),
                                          ce0=fnum(ce0[di]), y=int(y), tok_at_t=int(ctx_ids[T_PRED]))
        if di in (docs[0], docs[min(1, len(docs) - 1)]) and store_rows:
            r0 = sorted([q for q in store_rows if q["doc"] == di],
                        key=lambda q: (q["d"], q["i"]))[0]
            pen_pred = -float(lp_all[r0["j"] - 1, int(r0["jp"])])
            trunc = runner.fwd_last(list(ctx_ids[:r0["j"]]))
            pen_model = -float(trunc[int(r0["jp"])])
            g55["pen_index_checks"].append(dict(
                doc=di, d=r0["d"], i=r0["i"], j=int(r0["j"]), jp=int(r0["jp"]),
                pen_from_lp0_jm1=fnum(pen_pred), pen_from_truncated_forward=fnum(pen_model),
                abs_dev=fnum(abs(pen_pred - pen_model)),
                ok=bool(abs(pen_pred - pen_model) <= TOL_PEN)))
        dinfo.append(dict(doc=di, ce0=fnum(ce0[di]), ce0_repeat=fnum(ce0b),
                          identity_dev=fnum(identity_dev), ce0_store_dev=fnum(dev_store),
                          n_pos_saved=len(pos), wall_s=round(time.time() - t_doc, 1)))
        logline(f"  stageA doc={di} ce0={ce0[di]:.9f} ce0b={ce0b:.9f} "
                f"|dev_store|={dev_store:.1e} n_pos={len(pos)} n_fwd={runner.n_fwd['n']} "
                f"wall={time.time()-t_doc:.1f}s")
        del lp_all
    return dict(lp0=lp0, p0=p0, ce0=ce0, lp_pos=lp_pos, pos_idx=pos_idx, pen=pen,
                dinfo=dinfo, g55=g55)


def measure_bucket(runner, doc, j, jps, y, A, stats):
    """Перебор списка j' (порядок/состав — из стора для событий): pos/share_y/pen/kl.
    stats — аккумулятор G5-3 (диапазон share_y, счётчики None)."""
    lp0, p0 = A["lp0"][doc], A["p0"][doc]
    lp_row, idx = A["lp_pos"].get(doc), A["pos_idx"].get(doc)
    ce0 = A["ce0"][doc]
    items, recs = [], []
    for jp in jps:
        lp_j = runner.sub_last(doc, j, int(jp))
        cej = -float(lp_j[y])
        ps = pos_share(lp0, lp_j, p0, y)
        if ps["share"] is not None and not (-1e-12 <= ps["share"] <= 1.0 + 1e-9):
            raise AssertionError(f"G5-3 INSTRUMENT_DEFECT: share_y={ps['share']} вне [0,1] "
                                 f"(doc={doc} j={j} jp={jp})")
        pen = None
        if lp_row is not None and (j - 1) in idx:
            pen = -float(lp_row[idx[j - 1], int(jp)])
        kl = float(torch.sum(p0 * (lp0 - lp_j)))
        stats["n_share"] += 1
        if ps["share"] is None:
            stats["n_share_none"] += 1
        else:
            stats["min_share"] = ps["share"] if stats["min_share"] is None else min(
                stats["min_share"], ps["share"])
            stats["max_share"] = ps["share"] if stats["max_share"] is None else max(
                stats["max_share"], ps["share"])
        if fnum(ce0 - cej) is None:
            stats["n_inf_none"] += 1
        if pen is None:
            stats["n_pen_none"] += 1
        items.append(ps)
        recs.append(dict(jp=int(jp), inf=fnum(ce0 - cej), share=fnum(ps["share"]),
                         pos_y=fnum(ps["pos_y"]), denom=fnum(ps["denom"]), pen=fnum(pen),
                         kl=fnum(kl)))
    return items, recs


# ── Стадия B: 26 событий стора (Q4 описательно + pen по кандидатам) ─────────────────
def stage_b(runner, events, A, smoke, stats):
    out = []
    for ev in events:
        doc, j = ev["doc"], int(ev["j"])
        c = runner.ctx[doc]
        cand = candidates(c["cnt_t"], c["ctx_ids"], ev["tok"])
        jps = [int(x) for x in ev["jps"]]
        if set(jps) != set(cand) or len(jps) != int(ev["n_cand"]) or len(cand) != int(ev["n_cand"]):
            write_notes_stop(f"G5-2: jps события (doc={doc} d={ev['d']} i={ev['i']}) не совпали "
                             f"с пересчётом бачкета: len(cand)={len(cand)} n_cand={ev['n_cand']} "
                             f"len(jps)={len(jps)} set_eq={set(jps) == set(cand)}", smoke)
            raise StopCondition("G5-2 jps mismatch")
        items, recs = measure_bucket(runner, doc, j, jps, c["y"], A, stats)
        agg = event_aggregate(items)
        pens = [r["pen"] for r in recs if r["pen"] is not None]
        out.append(dict(doc=doc, d=ev["d"], i=ev["i"], arm=ev["arm"], j=j,
                        tok=int(ev["tok"]), y=int(c["y"]), n_cand=agg["n_cand"],
                        n_usable=agg["n_usable"], n_S_plus=agg["n_S_plus"],
                        empty_S_plus=agg["empty_S_plus"], neff=agg["neff"],
                        neff_support=agg["neff_support"],
                        share_y_med_all=agg["share_y_med_all"],
                        share_y_med_posy=agg["share_y_med_posy"],
                        share_mean=agg["share_mean"], share_max=agg["share_max"],
                        frac_neg=agg["frac_neg"], n_degenerate=agg["n_degenerate"],
                        no_candidates=agg["no_candidates"],
                        p0_y=fnum(float(A["p0"][doc][c["y"]])),
                        inf_screen=fnum(float(ev["inf_screen"])),
                        mean_inf=fnum(float(ev["mean_inf"])) if ev["mean_inf"] is not None else None,
                        sd_inf=fnum(float(ev["sd_inf"])) if ev["sd_inf"] is not None else None,
                        stable=bool(ev["stable"]), role=ev.get("role"),
                        pen_mean=fnum(float(np.mean(pens))) if pens else None,
                        pen_median=fnum(float(np.median(pens))) if pens else None,
                        mean_pos_y=fnum(float(np.mean([r["pos_y"] for r in recs])))))
        logline(f"  stageB[{ev.get('role')}] doc={doc} d={ev['d']:2d} i={ev['i']:2d} "
                f"arm={ev['arm']:4s} n_cand={agg['n_cand']} n_usable={agg['n_usable']} "
                f"n_S+={agg['n_S_plus']} neff={agg['neff']} "
                f"med_all={agg['share_y_med_all']} med_pos={agg['share_y_med_posy']} "
                f"frac_neg={agg['frac_neg']} inf_screen={ev['inf_screen']:+.6f} "
                f"stable={ev['stable']} n_fwd={runner.n_fwd['n']}")
    return out


# ── Стадия D: 5 «скучных» строк, те же величины (контроль скрина) + G5-4 ────────────
def stage_d(runner, cal_rows, A, smoke, stats):
    out, kl_checks = [], []
    for k, r in enumerate(cal_rows):
        doc, j = r["doc"], int(r["j"])
        c = runner.ctx[doc]
        cand = candidates(c["cnt_t"], c["ctx_ids"], r["tok"])
        assert len(cand) == int(r["n_cand"]), (
            f"G3 INSTRUMENT_DEFECT: cal row len(cand)={len(cand)} != n_cand={r['n_cand']}")
        items, recs = measure_bucket(runner, doc, j, cand, c["y"], A, stats)
        agg = event_aggregate(items)
        plan_rec = [x for x in recs if x["jp"] == int(r["jp"])]
        kl_new = plan_rec[0]["kl"] if plan_rec else None
        kl_store = fnum(float(r["kl"])) if r.get("kl") is not None else None
        dev = None if (kl_new is None or kl_store is None) else abs(kl_new - kl_store)
        out.append(dict(doc=doc, d=r["d"], i=r["i"], arm=r["w"], j=j, n_cand=agg["n_cand"],
                        n_usable=agg["n_usable"], n_S_plus=agg["n_S_plus"],
                        empty_S_plus=agg["empty_S_plus"], neff=agg["neff"],
                        share_y_med_all=agg["share_y_med_all"],
                        share_y_med_posy=agg["share_y_med_posy"], frac_neg=agg["frac_neg"],
                        p0_y=fnum(float(A["p0"][doc][c["y"]])),
                        inf=fnum(float(r["inf"])), kl_store=kl_store, kl_recomputed=fnum(kl_new),
                        kl_abs_dev=fnum(dev),
                        pen_median=med_f([x["pen"] for x in recs if x["pen"] is not None])))
        kl_checks.append(dict(doc=doc, d=r["d"], i=r["i"], kl_store=kl_store,
                              kl_recomputed=fnum(kl_new), abs_dev=fnum(dev)))
        logline(f"  stageD doc={doc} d={r['d']:2d} i={r['i']:2d} n_cand={agg['n_cand']} "
                f"neff={agg['neff']} med_all={agg['share_y_med_all']} "
                f"med_pos={agg['share_y_med_posy']} frac_neg={agg['frac_neg']} "
                f"inf={r['inf']:+.6f} kl_dev={dev} n_fwd={runner.n_fwd['n']}")
    bad = [x for x in kl_checks if x["abs_dev"] is None or x["abs_dev"] > TOL_KL]
    if bad:
        write_notes_stop(f"G5-4: kl из lp0/lpj не воспроизводит стор (первые 3): {bad[:3]}", smoke)
        raise StopCondition(f"G5-4 kl mismatch: {bad[:3]}")
    devs = [x["abs_dev"] for x in kl_checks if x["abs_dev"] is not None]
    return out, dict(ok=bool(devs and len(devs) == len(kl_checks)), n_checked=len(kl_checks),
                     tol=TOL_KL, checks=kl_checks,
                     max_abs_dev=fnum(max(devs)) if devs else None)


# ── Стадия E: Q6 (за окном скана), скрин + перебор прошедших ────────────────────────
def stage_e(runner, e_rows, A, thr):
    out = []
    for p in e_rows:
        doc, d, j = p["doc"], p["d"], int(p["j"])
        c = runner.ctx[doc]
        y = c["y"]
        jp = int(p["jp"])
        lp_j = runner.sub_last(doc, j, jp)
        inf = float(A["ce0"][doc]) - (-float(lp_j[y]))
        screened = bool(abs(inf) >= thr[d])
        rec = dict(doc=doc, d=d, i=p["i"], arm=p["w"], j=j, jp=jp, resid=p["resid"],
                   n_cand=int(p["n_cand"]), inf_screen=fnum(inf), thr=fnum(thr[d]),
                   screened=screened, mean_inf=None, stable=None, n_enum=0)
        if screened:
            cand = candidates(c["cnt_t"], c["ctx_ids"], p["tok"])
            assert len(cand) == int(p["n_cand"])
            vals = []
            for jj in cand:
                if int(jj) == jp:
                    vals.append(inf)
                    continue
                lpj2 = runner.sub_last(doc, j, int(jj))
                vals.append(float(A["ce0"][doc]) - (-float(lpj2[y])))
            rec["n_enum"] = len(vals)
            rec["mean_inf"] = mean_f(vals)
            rec["stable"] = bool(rec["mean_inf"] is not None
                                 and rec["mean_inf"] * inf > 0
                                 and abs(rec["mean_inf"]) >= S_STABLE * thr[d])
        out.append(rec)
    n_pass = sum(1 for r in out if r["screened"])
    logline(f"  stageE: строк={len(out)} прошли скрин={n_pass} "
            f"перебор прошедших={sum(r['n_enum'] for r in out)} n_fwd={runner.n_fwd['n']}")
    return out


# ── G5-13 + ветки правил на синтетике (само-аудит, без модели) ───────────────────────
def g5_13_synthetic():
    """G5-13: на векторе с логитом y, сдвинутым на -delta (p0[y] x delta), share_y == 1 до 1e-9.
    Проверяется ТА ЖЕ функция pos_share, что в прогоне (float32, как в рантайме)."""
    V, y = 50257, 1234
    rng = np.random.default_rng(20261202)
    base = rng.normal(0.0, 2.0, V)
    cells = []
    for py in (0.002, 0.1, 0.5, 0.9):
        z = base.copy()
        S = float(np.sum(np.exp(z[np.arange(V) != y])))
        z[y] = math.log(py * S / (1.0 - py))
        m = float(z.max())
        lse = m + math.log(float(np.sum(np.exp(z - m))))
        lp0_np = z - lse
        for delta in (0.05, 1.0, 10.96):
            z2 = z.copy()
            z2[y] -= delta
            m2 = float(z2.max())
            lse2 = m2 + math.log(float(np.sum(np.exp(z2 - m2))))
            lpj_np = z2 - lse2
            t0 = torch.tensor(lp0_np, dtype=torch.float32)
            t1 = torch.tensor(lpj_np, dtype=torch.float32)
            p0 = torch.exp(t0)
            ps = pos_share(t0, t1, p0, y)
            pos_vec = torch.clamp(t0 - t1, min=0.0)
            n_other = int((pos_vec > 0).sum().item()) - 1
            ok = bool(ps["share"] is not None and abs(ps["share"] - 1.0) <= 1e-9)
            cells.append(dict(p0_y=py, delta=delta, p0_y_measured=fnum(float(p0[y])),
                              share=fnum(ps["share"]), pos_y=fnum(ps["pos_y"]),
                              n_other_positive=n_other, ok=ok))
    return dict(cells=cells, ok=bool(all(c["ok"] for c in cells)), n_cells=len(cells),
                tol=1e-9, rule="logit(y) -= delta; остальные логиты не меняются")


def branch_tests():
    """Прогон спроектированных ветвей на синтетике (AGENTS п.2: exec точного кода, не глазами)."""
    V, y = 64, 7
    res = {}

    def item(pos_y, denom, share, wvec):
        return dict(pos_y=pos_y, denom=denom, num_y=share * denom if share is not None else 0.0,
                    share=share, w=wvec)

    # (a) S+ = пусто (все pos_y == 0, часть кандидатов вырождена) => медиана (b) = None
    w = torch.zeros(V)
    w[3] = 1.0
    items = [item(0.0, 1.0, 0.0, w), item(0.0, 0.0, None, torch.zeros(V)),
             item(0.0, 2.0, 0.0, w * 2), item(0.0, 0.5, 0.0, w)]
    a = event_aggregate(items)
    res["empty_S_plus"] = dict(agg=a, ok=bool(a["empty_S_plus"] is True
                                              and a["share_y_med_posy"] is None
                                              and a["share_y_med_all"] == 0.0
                                              and a["n_S_plus"] == 0 and a["n_usable"] == 3
                                              and a["no_candidates"] is False
                                              and a["n_degenerate"] == 1))
    # (b) n_usable < 3 => NO_CANDIDATES (не STOP, поля пустые/None)
    b = event_aggregate([item(1.0, 1.0, 1.0, w), item(0.0, 0.0, None, torch.zeros(V)),
                         item(0.0, 0.0, None, torch.zeros(V))])
    res["no_candidates"] = dict(agg=b, ok=bool(b["no_candidates"] is True
                                               and b["neff"] is None
                                               and b["share_y_med_all"] is None
                                               and b["frac_neg"] is None))
    # (c) rho_s невычислим => INSTRUMENT_DEFECT (а не содержательное отрицание)
    res["q5_defect"] = dict(labels=[q5_label(None, 384)[0], q5_label(0.9, 2)[0],
                                    q5_label(-0.85, 384)[0], q5_label(-0.1, 384)[0]],
                            ok=bool(q5_label(None, 384)[0] == "INSTRUMENT_DEFECT"
                                    and q5_label(0.9, 2)[0] == "INSTRUMENT_DEFECT"
                                    and q5_label(-0.85, 384)[0] == "PRIOR_EXPLAINS"
                                    and q5_label(-0.1, 384)[0] == "PRIOR_DOES_NOT_EXPLAIN"))
    # (d) closure: все 8 комбинаций покрыты, PARTIAL недостижим при валидных ярлыках
    q1o = ["POSITION_NOT_TOKEN", "TOKEN_SPECIFIC"]
    q2o = ["THRESHOLD_NOT_RARE", "THRESHOLD_RARE"]
    q5o = ["PRIOR_EXPLAINS", "PRIOR_DOES_NOT_EXPLAIN"]
    combos = {}
    for x in q1o:
        for z in q2o:
            for w5 in q5o:
                combos[f"{x}|{z}|{w5}"] = closure_of(x, z, w5)
    n_partial = sum(1 for v in combos.values() if v == "S11_PARTIAL")
    res["closure"] = dict(combos=combos, n_partial=n_partial,
                          ok=bool(n_partial == 0 and len(combos) == 8
                                  and closure_of("TOKEN_SPECIFIC", "THRESHOLD_RARE",
                                                 "PRIOR_EXPLAINS") == "S11_RESIDUAL"))
    # (e) Q6: r_in=0, r_out>0 => 2x-правило формально срабатывает; r_in>0 сравнивается
    lab1, h1 = q6_rule({"8": dict(rate=0.0), "16": dict(rate=0.0)},
                       {"8": dict(rate=0.05), "16": dict(rate=0.0)})
    lab2, _ = q6_rule({"8": dict(rate=0.05), "16": dict(rate=0.05)},
                      {"8": dict(rate=0.09), "16": dict(rate=0.0)})
    lab3, _ = q6_rule({"8": dict(rate=0.05), "16": dict(rate=0.05)},
                      {"8": dict(rate=0.11), "16": dict(rate=0.10)})
    res["q6"] = dict(labels=[lab1, lab2, lab3],
                     ok=bool(lab1 == "WINDOW_SPECIFIC" and lab2 == "NOT_WINDOW_SPECIFIC"
                             and lab3 == "WINDOW_SPECIFIC"))
    # (f) Fisher: точный (minlike) совпадает со scipy на 3 таблицах; нулевая клетка -> p_exact
    tabs = [[[6, 5], [22, 351]], [[0, 117], [6, 5]], [[1, 2], [3, 4]]]
    fchk = []
    for t in tabs:
        orr, pv, _meth = fisher_exact(t)
        sp = scipy_fisher(t)
        ok = True
        if sp is not None:
            ok = bool(pv is not None and abs(pv - sp[1]) <= 1e-9)
        fchk.append(dict(table=t, p_mine=pv, p_scipy=None if sp is None else fnum(sp[1]),
                         or_mine=orr, ok=ok))
    res["fisher"] = dict(checks=fchk, scipy_available=bool(scipy_fisher(tabs[0]) is not None),
                         ok=bool(all(c["ok"] and c["p_mine"] is not None for c in fchk)))
    # (g) пуассон-биномиальный SF на известном случае
    pb = poisson_binomial_sf([0.5, 0.5], 2)
    pb0 = poisson_binomial_sf([0.5, 0.5], 0)
    res["poisson_binomial"] = dict(p_ge_2=pb, p_ge_0=pb0,
                                   ok=bool(abs(pb - 0.25) <= 1e-12 and abs(pb0 - 1.0) <= 1e-12))
    return dict(**res, ok_all=bool(all(res[k]["ok"] for k in res)))


# ── запись артефактов/доков ─────────────────────────────────────────────────────────
def _f(x, nd=6):
    return "null" if x is None else f"{float(x):.{nd}g}"


def scan_text_gates(texts):
    """G5-9 (CJK на своих файлах) + G5-10 (запрещённые формулировки)."""
    import re
    cjk = re.compile("[\u3000-\u9fff\u3040-\u30ff]")
    cjk_hits, for_hits = [], []
    for name, txt in texts.items():
        if cjk.search(txt):
            cjk_hits.append(name)
        for ph in FORBIDDEN:
            if ph in txt:
                for_hits.append((name, ph))
    return dict(cjk_hits=cjk_hits, forbidden_hits=for_hits,
                ok=bool(not cjk_hits and not for_hits), G5_9=bool(not cjk_hits),
                G5_10=bool(not for_hits))


def write_report(pl, path):
    g, cl, q4 = pl["gates"], pl["closure"], pl["targeting"]
    L = ["# S11 r5 «тривиальный вычет» — отчёт прогона `s11_v3_probe_r5`", "",
         f"**Status:** `{cl['code']}` — closure по Q1/Q2/Q5 (ТЗ §2). Машина `{pl['machine']}` "
         f"(machine_subrevision={pl['machine_subrevision']}), kind={pl['kind']}. "
         f"ТЗ: `docs/TZ_S11_R5_TRIVIAL.md` v6 (внешнее ревью R5 = PASS).", "",
         f"- провенанс sha256: script `{pl['script_sha256'][:16]}`, tz `{pl['tz_sha256'][:16]}`, "
         f"store `{pl['store_sha256_before'][:16]}` (после прогона "
         f"`{pl['store_sha256_after'][:16]}`, не менялся: "
         f"{pl['store_sha256_before'] == pl['store_sha256_after']}), "
         f"pool `{pl['pool_sha256'][:16]}` (fp `{pl['pool_fp']}`)",
         f"- start `{pl['started_at']}` → finish `{pl['finished_at']}`, wall {pl['wall_s']} s; "
         f"model `{pl['model']}` device cpu dtype fp32 threads {pl['n_threads']} seed {pl['seed']}",
         f"- форварды факт `{pl['n_forwards']}` / оценка до перебора `{pl['n_fwd_est']['total']}` "
         f"(гейт {BUDGET_FWD}); лог `{os.path.basename(pl['log_path'])}` "
         f"(md5 снимка: байты `{pl['md5_log_bytes']}` / символы `{pl['md5_log_text']}`; "
         f"снимок = первые {pl['md5_snapshot_bytes']} B / "
         f"{pl['md5_snapshot_chars']} симв.)",
         f"- артефакт `{os.path.basename(pl['canon_path'])}`", "",
         "## Гейты", "", "| гейт | ok | значение / действие |", "|---|---|---|"]
    for k in ("G5-1", "G5-2", "G5-3", "G5-4", "G5-5", "G5-6", "G5-7", "G5-8", "G5-9", "G5-10",
              "G5-11", "G5-12", "G5-13"):
        e = g[k]
        L.append(f"| {k} | {e['ok']} | {e['detail']} |")
    L += ["", "## F4–F7: воспроизведение чисел стора (вход)", "",
          "| факт | значение | ТЗ §1 |", "|---|---|---|",
          f"| F4 прошедших из 384 | {pl['f_repro']['n_pass']} | 28 |",
          f"| F5 по дозам | " + " ".join(f"d{d}:{pl['screen_rates']['by_d'][str(d)]['n_pass']}"
                                        f"/{pl['screen_rates']['by_d'][str(d)]['n_rows']}"
                                        for d in (1, 8, 16)) + " | 6/128, 6/128, 16/128 |",
          f"| F6 полоса s=d+i | near {pl['screen_rates']['by_band']['near']['n_pass']}"
          f"/{pl['screen_rates']['by_band']['near']['n_rows']} = "
          f"{_f(pl['screen_rates']['by_band']['near']['rate'], 4)}; far "
          f"{pl['screen_rates']['by_band']['far']['n_pass']}"
          f"/{pl['screen_rates']['by_band']['far']['n_rows']} = "
          f"{_f(pl['screen_rates']['by_band']['far']['rate'], 4)} | 6/11 и 22/373 (F6) |",
          f"| F6 Fisher near/far | OR {_f(pl['fisher']['by_band']['odds_ratio'], 4)}, "
          f"p={_f(pl['fisher']['by_band']['p_exact'], 4)} | 19.1 / 3.1e-5 |", "",
          "## Q1 `POSITION_NOT_TOKEN` (диск, 0 форвардов)", "",
          f"count_null = **{pl['null']['count']}** из {pl['null']['n_records']}; ожидание "
          f"sum(1/n_cand) = **{_f(pl['null']['expect'], 5)}**; пуассон-биномиальное "
          f"P(X>={pl['null']['count']}) = **{_f(pl['null']['p_poisson_binomial'], 4)}** "
          f"(правило Q1: count>=5 и P<1e-6) ⇒ **{cl['q1']}**.", "",
          "Оговорка (обязательная по ТЗ §2): у 11 из 22 событий случайная подстановка того же "
          "бачкета НЕ экстремальна, поэтому вердикт — про агрегат, а не про каждое событие; "
          "токен-агностичность встроена и в определение r4-b (`event_rule` стора: среднее по "
          "всем j' бачкета), т.е. это следствие определения, а не новый эффект. "
          "`stats.null.expect` стора = 0.673 относится к другой нормировке (ТЗ F9).", "",
          "## Q2 `THRESHOLD_NOT_RARE` (диск)", "",
          "| d | прошедших / строк | доля | K*floor_d |", "|---|---|---|---|"]
    for d in (1, 8, 16):
        e = pl["screen_rates"]["by_d"][str(d)]
        L.append(f"| {d} | {e['n_pass']}/{e['n_rows']} | {_f(e['rate'], 4)} | {_f(e['thr'], 6)} |")
    L += ["", "| полоса | прошедших / строк | доля | Fisher (near vs far) |", "|---|---|---|---|",
          f"| s = d+i <= 3 | {pl['screen_rates']['by_band']['near']['n_pass']}/"
          f"{pl['screen_rates']['by_band']['near']['n_rows']} | "
          f"{_f(pl['screen_rates']['by_band']['near']['rate'], 4)} | OR "
          f"{_f(pl['fisher']['by_band']['odds_ratio'], 3)}, p {_f(pl['fisher']['by_band']['p_exact'], 3)} |",
          f"| s >= 4 | {pl['screen_rates']['by_band']['far']['n_pass']}/"
          f"{pl['screen_rates']['by_band']['far']['n_rows']} | "
          f"{_f(pl['screen_rates']['by_band']['far']['rate'], 4)} | — |", "",
          "Fisher по дозам (i<=2 против i>=3, точный двусторонний): "
          + ", ".join(f"d{d}: {pl['fisher']['by_d'][str(d)]['pass_lo']}/"
                      f"{pl['fisher']['by_d'][str(d)]['n_lo']} vs "
                      f"{pl['fisher']['by_d'][str(d)]['pass_hi']}/"
                      f"{pl['fisher']['by_d'][str(d)]['n_hi']}, p="
                      f"{_f(pl['fisher']['by_d'][str(d)]['p_exact'], 3)}" for d in (1, 8, 16)),
          "", f"Правило Q2 (доля > 2 % в любой дозе d>=8): "
          f"{', '.join(f'd{k}={_f(v, 4)}' for k, v in pl['q2_rates_d_ge_8'].items())} ⇒ "
          f"**{cl['q2']}**. Вывод: `K*floor_d` при больших d — не порог редких событий; "
          f"«редкость» есть только в полосе `s = d+i <= 3`.", "",
          "## Q3 (переописание r4-b, вердикт НЕ меняется)", "", pl["q3_note"], "",
          "## Q4 (описательно, БЕЗ ярлыка) — «прицельно или размазано»", "",
          f"Формулы: `pos(x) = max(0, lp0[x]-lpj[x])`, "
          f"`share_y = p0[y]*pos(y)/sum_x p0[x]*pos(x)`, "
          f"`n_eff = (sum W)^2/sum W^2`, `W[x] = (1/n)*sum_c p0[x]*pos_c(x)`, "
          f"`frac_neg = |S+|/n_usable`. `n_eff_rule = \"{q4['n_eff_rule']}\"`: `n_eff` — "
          f"эффективное число токенов в `p0`-взвешенном профиле `p0*pos`, читается только внутри "
          f"терциля `p0[y]`; верхняя граница — `|supp W| <= V`, а не `n_usable`.", "",
          f"Населения: **{q4['populations']['primary_rule']}** → "
          f"{q4['populations']['n_primary']} событий (новые доки); пилот по тому же правилу → "
          f"{q4['populations']['n_pilot']}; только счётчики (без медиан) → "
          f"{q4['populations']['n_counters']}; всего стадия B = {q4['populations']['n_total']}. "
          f"`empty_S_plus_total = {q4['empty_S_plus_total']}`.", "",
          "| doc | d | i | n_cand | n_usable | n_S+ | empty_S+ | n_eff | med share_y (all) | "
          "med share_y (S+) | frac_neg | p0[y] | p0-терциль | inf_screen |", "|---|---|---|---|"
          "---|---|---|---|---|---|---|---|---|---|---|"]
    for e in q4["by_event"]:
        L.append(f"| {e['doc']} | {e['d']} | {e['i']} | {e['n_cand']} | {e['n_usable']} | "
                 f"{e['n_S_plus']} | {e['empty_S_plus']} | {_f(e['neff'], 4)} | "
                 f"{_f(e['share_y_med_all'], 4)} | {_f(e['share_y_med_posy'], 4)} | "
                 f"{_f(e['frac_neg'], 3)} | {_f(e['p0_y'], 4)} | {e['p0_tercile']} | "
                 f"{_f(e['inf_screen'], 4)} |")
    L += ["", f"Пилот (контроль, то же правило; вердикта не несёт): {q4['populations']['n_pilot']} "
          f"событий", "",
          "| doc | d | i | n_cand | n_usable | n_S+ | n_eff | med share_y (all) | "
          "med share_y (S+) | frac_neg | p0[y] | p0-терциль | inf_screen |", "|---|---|---|---|"
          "---|---|---|---|---|---|---|---|---|"]
    for e in q4["by_event_pilot"]:
        L.append(f"| {e['doc']} | {e['d']} | {e['i']} | {e['n_cand']} | {e['n_usable']} | "
                 f"{e['n_S_plus']} | {_f(e['neff'], 4)} | {_f(e['share_y_med_all'], 4)} | "
                 f"{_f(e['share_y_med_posy'], 4)} | {_f(e['frac_neg'], 3)} | "
                 f"{_f(e['p0_y'], 4)} | {e['p0_tercile']} | {_f(e['inf_screen'], 4)} |")
    L += ["", "События вне населения `stable и inf_screen<0` — только счётчики (ТЗ §2):", "",
          "| doc | d | i | n_cand | n_usable | n_S+ | n_eff | frac_neg | inf_screen | stable |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for e in q4["counters_only"]:
        L.append(f"| {e['doc']} | {e['d']} | {e['i']} | {e['n_cand']} | {e['n_usable']} | "
                 f"{e['n_S_plus']} | {_f(e['neff'], 4)} | {_f(e['frac_neg'], 3)} | "
                 f"{_f(e['inf_screen'], 4)} | {e['stable']} |")
    L += ["", "Калибровка (5 «скучных» строк, `|inf| < 0.5*K*floor_d`; те же величины, контроль "
          "того, что профиль не артефакт скрина):", "",
          "| doc | d | i | n_cand | n_usable | n_S+ | n_eff | med share_y (all) | "
          "med share_y (S+) | frac_neg | p0[y] | inf |", "|---|---|---|---|---|---|---|---|---|---|"
          "---|---|"]
    for e in q4["calibration"]:
        L.append(f"| {e['doc']} | {e['d']} | {e['i']} | {e['n_cand']} | {e['n_usable']} | "
                 f"{e['n_S_plus']} | {_f(e['neff'], 4)} | {_f(e['share_y_med_all'], 4)} | "
                 f"{_f(e['share_y_med_posy'], 4)} | {_f(e['frac_neg'], 3)} | "
                 f"{_f(e['p0_y'], 4)} | {_f(e['inf'], 4)} |")
    L += ["", "Ярлык прицельности (`TARGETED`/`DIFFUSE`) как вердикт НЕ публикуется: наблюдаемая "
          "не идентифицируема на этих данных (`p0[y]`-сатурация, баланс знаков, односторонняя "
          "`pos`) — `INSTRUMENT_TOO_COARSE` (ТЗ §2, R3 MAJOR-1).", "",
          "## Q5 `pen` (приор замены)", "",
          f"`pen(j') = -lp0[j-1, j']`; правило: Spearman `rho_s(-|inf_screen|, pen(jp)) <= "
          f"{Q5_RHO_MAX}` ⇒ `PRIOR_EXPLAINS`.", "",
          "| величина | Spearman | Pearson | n |", "|---|---|---|---|",
          f"| `inf` (знаковый) | {_f(pl['pen']['spearman_signed'], 4)} | "
          f"{_f(pl['pen']['pearson_signed'], 4)} | {pl['pen']['n']} |",
          f"| `-|inf|` (критерий) | {_f(pl['pen']['spearman_abs'], 4)} | "
          f"{_f(pl['pen']['pearson_abs'], 4)} | {pl['pen']['n']} |", "",
          f"⇒ **{cl['q5']}** ({pl['pen']['rule_text']}). Ярлык не объявляет причинность "
          f"(ТЗ §2 Q5).", "",
          "## Q6 (вторичный контроль, в closure НЕ входит) `BEYOND_WINDOW`", "",
          f"Стадия E: {pl['beyond_window']['n_rows']} строк в полосе i in [96,192), "
          f"стратификация high/low (счётчики: high {pl['beyond_window']['n_high_sel']}, "
          f"low {pl['beyond_window']['n_low_sel']}, тонких клеток "
          f"{pl['beyond_window']['n_thin_cells']}); прошли скрин "
          f"{pl['beyond_window']['n_pass']}.", "",
          "| d | в окне (стор, 4H+4L) | в окне (подвыборка 2H+2L) | за окном | отношение "
          "out/in | Fisher |", "|---|---|---|---|---|---|"]
    for d in ("1", "8", "16"):
        b = pl["beyond_window"]["by_d"][d]
        L.append(f"| {d} | {b['in']['n_pass']}/{b['in']['n_rows']} = {_f(b['in']['rate'], 4)} | "
                 f"{b['in_matched']['n_pass']}/{b['in_matched']['n_rows']} = "
                 f"{_f(b['in_matched']['rate'], 4)} | {b['out']['n_pass']}/{b['out']['n_rows']} = "
                 f"{_f(b['out']['rate'], 4)} | {_f(b['ratio'], 3)} | "
                 f"p={_f(b['fisher_p'], 3)} |")
    L += ["", f"Правило: `{pl['beyond_window']['label']}` "
          f"(WINDOW_SPECIFIC если частота за окном >= 2x частота в окне при том же d>=8). "
          f"Q6 вторичен: ограничение интерпретации, не элемент closure.", "",
          "## Closure", "",
          f"`closure = {cl['code']}`; `q1 = {cl['q1']}`, `q2 = {cl['q2']}`, `q5 = {cl['q5']}`. "
          f"Q3 (переописание r4-b) и Q4 (описательная таблица) в closure не входят: для Q3 вопрос "
          f"закрыт стором, для Q4 наблюдаемая не идентифицируема.", "",
          "## Ограничения (ТЗ §8)", "",
          "1. Другая модель / другой пул: в пине 16 доков «невиденных» больше нет ⇒ репликация "
          "исчерпана; `distilgpt2` — новая панель и новый `floor_d` (отдельная машина).",
          "2. Attn/grad-каналы не считались (lean-4: только logits) — как в 16s.",
          "3. Причинность: Q4/Q5 говорят, объясняется ли величина, а не почему.", "",
          "## Уточнения исполнения (найдены при само-аудите, правила ТЗ не менялись)", ""]
    for i, s in enumerate(pl["deviations"], 1):
        L.append(f"{i}. {s}")
    L += ["", f"Все числа взяты из артефакта `{os.path.basename(pl['canon_path'])}` и лога "
          f"`{os.path.basename(pl['log_path'])}`; соглашения квантилей: {Q_MEDIAN_RULE}; "
          f"{Q_P99_RULE}.", "", MARKER, "", DOC_MARKER, ""]
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def write_claim(pl, path):
    cl, g = pl["closure"], pl["gates"]
    L = ["# S11 r5 — CLAIM (`s11-v3-probe-r5`, machine_subrevision 1)", "",
         f"**Status:** `{cl['code']}` (closure по Q1/Q2/Q5). Самообъясняющий claim: правила ниже — "
         f"исполняемые, числа — с указанием источника (путь + поле).", "",
         "## Машина и провенанс", "",
         f"- `machine = {pl['machine']}`, `machine_subrevision = {pl['machine_subrevision']}`, "
         f"`kind = {pl['kind']}`, `supersedes: none`",
         f"- `script_sha256 = {pl['script_sha256']}`",
         f"- `tz_sha256 = {pl['tz_sha256']}` (`docs/TZ_S11_R5_TRIVIAL.md`, v6, ревью R5 = PASS)",
         f"- `store_sha256 = {pl['store_sha256_before']}` (до) / "
         f"`{pl['store_sha256_after']}` (после; стор только читался)",
         f"- `pool_sha256 = {pl['pool_sha256']}`, `pool_fp = {pl['pool_fp']}`, model `{pl['model']}`, "
         f"device cpu, dtype fp32, threads {pl['n_threads']}, seed {pl['seed']}",
         f"- `started_at = {pl['started_at']}`, `finished_at = {pl['finished_at']}`, "
         f"`wall_s = {pl['wall_s']}`, `n_forwards = {pl['n_forwards']}` "
         f"(оценка до перебора {pl['n_fwd_est']['total']}, гейт {BUDGET_FWD})",
         f"- `marker = {MARKER}`", "",
         "## Правила (исполняемые)", "",
         f"- `pool_rule`: кандидаты подстановки — уникальные id контекста `ids[0..t]` того же "
         f"count-класса `bucket(cnt_t[id])` (`B1 = 1`, `B2 = 2..3`, `B3 >= 4`), `id != ids[j]` "
         f"(код: `s11_v3_probe_zoo.py:123/137` через `enum.candidates`); пересчитано и сверено с "
         f"планом стора: {pl['plan_match']['n_rows']} строк, расхождений "
         f"{pl['plan_match']['n_mismatch']}.",
         f"- `screen_rule` (НЕ меняется): `|inf_screen| >= K*floor_d`, `K = {K_EXTREME}`, "
         f"`floor_d = {json.dumps({str(k): v for k, v in FLOOR_D.items()})}` (источник: "
         f"`{os.path.basename(STORE_PATH)}.floor_d` = "
         f"`s11_v3_probe_zoo.json` `table_by_channel.inf.floor`); `inf_screen = ce0 - cej(плановый "
         f"j')`, `ce = -log p(y)`.",
         f"- `stability_rule` (НЕ меняется, унаследовано от r4-b): `mean_inf` = среднее по ВСЕМ j' "
         f"бачкета; устойчиво iff `sign(mean_inf) == sign(inf_screen)` и "
         f"`|mean_inf| >= S*K*floor_d`, `S = {S_STABLE}`; усечение top-{TRUNC_TOPN} по `|inf_screen|` "
         f"(tie-break `(-|inf|, doc, d, i, arm)`) — из стора, не пересчитывается.",
         f"- население стадии A/B/Q5: 384 строки стора (`rows[]`, `status == ok`, `selected`), "
         f"доки 0..15, `t = {T_PRED}`, `d in {DGRID}`, `j = t+1-d-i`, `i in [0,96)`; пилот 0..3 vs "
         f"новые 4..15 различаются только публикацией (вердикт r4-b не переоткрывался).", "",
         "## Вопросы и вердикты", "",
         f"- **Q1 = {cl['q1']}**: `count_null = {pl['null']['count']}` из "
         f"{pl['null']['n_records']} (`store stats.null.records[].extreme`), ожидание "
         f"`sum(1/n_cand) = {_f(pl['null']['expect'], 5)}`, пуассон-биномиальное "
         f"`P(X>={pl['null']['count']}) = {_f(pl['null']['p_poisson_binomial'], 4)}`; правило: "
         f"`count >= {Q1_MIN_COUNT}` и `P < {Q1_MAX_P}`.",
         f"- **Q2 = {cl['q2']}**: доли прошедших по дозам "
         + ", ".join(f"d{d} = {pl['screen_rates']['by_d'][str(d)]['n_pass']}/"
                     f"{pl['screen_rates']['by_d'][str(d)]['n_rows']} = "
                     f"{_f(pl['screen_rates']['by_d'][str(d)]['rate'], 4)}" for d in (1, 8, 16))
         + f" (`store rows[]`, `|inf| >= K*floor_d`); правило: доля > {Q2_RARE_MAX} в любой дозе "
           f"`d >= 8`.",
         f"- **Q3**: вердикт r4-b `DETECTED_STABLE` переопубликован без изменения; его скоуп — "
         f"«есть >= 1 событие, пережившее точный перебор бачкета». См. `q3_note` артефакта.",
         f"- **Q4** (описательно, без ярлыка): население `stable и inf_screen < 0` — "
         f"{pl['targeting']['populations']['n_primary']} событий новых доков (+ "
         f"{pl['targeting']['populations']['n_pilot']} пилотных, контроль); "
         f"`n_eff_rule = {pl['targeting']['n_eff_rule']}`; `empty_S_plus_total = "
         f"{pl['targeting']['empty_S_plus_total']}`. Скалярный ярлык прицельности не публикуется "
         f"(`INSTRUMENT_TOO_COARSE`).",
         f"- **Q5 = {cl['q5']}**: Spearman `rho_s(-|inf_screen|, pen(jp)) = "
         f"{_f(pl['pen']['spearman_abs'], 4)}`, n = {pl['pen']['n']}, порог {Q5_RHO_MAX}; "
         f"`pen(j') = -lp0[j-1, j']` (логиты позиции `j-1` предсказывают токен `j`), "
         f"`lp0` — из стадии A. Второй (справочный) коэффициент: `rho_s(inf, pen) = "
         f"{_f(pl['pen']['spearman_signed'], 4)}`.",
         f"- **Q6 = {pl['beyond_window']['label']}** (вторично, в closure не входит): "
         f"`{json.dumps(pl['beyond_window']['rates_8_16'])}`.", "",
         "## Closure", "",
         f"`closure = {cl['code']}` (правило ТЗ §2: ACCOUNTED = все три вопроса в пользу "
         f"тривиального вычета; RESIDUAL = любое отрицание; PARTIAL — защитная ветка с "
         f"`INSTRUMENT_DEFECT`). Q3/Q4/Q6 в closure не входят.", "",
         "## Гейты", "", "| гейт | ok | значение |", "|---|---|---|"]
    for k in ("G5-1", "G5-2", "G5-3", "G5-4", "G5-5", "G5-6", "G5-7", "G5-8", "G5-9", "G5-10",
              "G5-11", "G5-12", "G5-13"):
        L.append(f"| {k} | {g[k]['ok']} | {g[k]['detail']} |")
    L += ["", "## Источники каждого числа", "",
          f"- `screen_rates{{by_d, by_band}}`, `fisher{{by_d, by_band}}`, `null{{}}`: "
          f"`{os.path.basename(STORE_PATH)}` → `rows[].inf/d/i`, `floor_d`, "
          f"`stats.null.records[].extreme/n_cand`",
          f"- `targeting`: собственная стадия B (`store events.new.list` + `events.pilot.list`, "
          f"jps — из стора, поле `jps`), `lp0/lpj` — стадия A прогона",
          f"- `pen`: `-lp0[j-1, jp]`, `jp` — `store rows[].jp`, `inf` — `store rows[].inf`",
          f"- `beyond_window`: стадия E прогона (i in [96,192)) + база из `store rows[]` (i in [0,96))",
          f"- `closure`: Q1/Q2 (диск) и Q5 (рантайм); артефакт "
          f"`{os.path.basename(pl['canon_path'])}`", "",
          "## Ограничения (ТЗ §8)", "",
          "1. Другая модель / другой пул — вне объёма (в пине 16 доков, репликация исчерпана).",
          "2. Attn/grad-каналы не считались (lean-4).",
          "3. Причинность не устанавливается.", "", MARKER, "", DOC_MARKER, ""]
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


# ── main ────────────────────────────────────────────────────────────────────────────
def main():
    global _logf, torch, RUN
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/s11_r5_probe.log")   # != /tmp/<name>.log (редирект run_one.sh)
    ap.add_argument("--out", default="/tmp/s11_r5.json")
    ap.add_argument("--no-trackio", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="G5-13 + ветки правил, без модели")
    ap.add_argument("--dry-run", action="store_true", help="диск-часть/план/выборка/бюджет, без модели")
    ap.add_argument("--smoke", action="store_true", help="1 док / 1 доза, канон НЕ пишется")
    args = ap.parse_args()
    smoke = bool(args.smoke)

    if args.selftest:
        import torch as _t
        torch = _t
        g13 = g5_13_synthetic()
        br = branch_tests()
        out = san(dict(g5_13=g13, branches=br))
        print(json.dumps(out, ensure_ascii=False, indent=1))
        ok = bool(g13["ok"] and br["ok_all"])
        print("SELFTEST_OK" if ok else "SELFTEST_FAIL")
        return 0 if ok else 1

    for d in (os.path.dirname(os.path.abspath(args.log)), os.path.dirname(os.path.abspath(args.out)),
              os.path.dirname(CANON_LOG), os.path.dirname(CANON_ART)):
        os.makedirs(d, exist_ok=True)
    _logf = open(args.log, "w", encoding="utf-8")
    try:                                   # guard: stdout и --log — не один и тот же файл
        st_o, st_l = os.fstat(sys.stdout.fileno()), os.fstat(_logf.fileno())
        same = (st_o.st_dev, st_o.st_ino) == (st_l.st_dev, st_l.st_ino)
    except (OSError, ValueError):
        same = False
    if same:
        print(f"STOP: --log {args.log} == stdout (две записи в один файл): укажи другой --log")
        _logf.close()
        raise StopCondition(f"--log {args.log} совпадает с stdout (канал лога)")
    Z._logf = _logf
    started = datetime.datetime.now().isoformat(timespec="seconds")
    self_sha = sha256_file(__file__)
    tz_sha = sha256_file(TZ_PATH)
    store_sha_pre = sha256_file(STORE_PATH)
    docs = [0] if smoke else list(DOCS)
    dgrid = [16] if smoke else list(DGRID)
    logline(f"{MARKER} start {started} machine={MACHINE} subrev={MACHINE_SUBREV} "
            f"model={MODEL} docs={docs} d={dgrid} t={T_PRED} K={K_EXTREME} S={S_STABLE} "
            f"seed={SEED} smoke={smoke} dry_run={args.dry_run}")
    logline(f"script_sha={self_sha} tz_sha={tz_sha} (ожидаемый {TZ_SHA}) "
            f"store_sha={store_sha_pre} (ожидаемый {STORE_SHA})")
    if store_sha_pre != STORE_SHA:
        write_notes_stop(f"store sha256 {store_sha_pre} != объявленного {STORE_SHA} "
                         f"(вход не воспроизводится)", smoke)
        raise StopCondition("store sha mismatch")
    if tz_sha != TZ_SHA:
        write_notes_stop(f"ТЗ sha256 {tz_sha} != объявленного {TZ_SHA} (не v6)", smoke)
        raise StopCondition("tz sha mismatch")
    store = json.load(open(STORE_PATH))

    # ── G5-13 и ветки (до модели: арифметика) ──
    import torch as _t
    torch = _t
    E.torch = _t                     # enum.make_fwd/cand_channels берут torch из СВОЕГО модуля
    Z.torch = _t
    _t.set_num_threads(N_THREADS)
    g13 = g5_13_synthetic()
    logline(f"G5-13 synth: cells={g13['n_cells']} ok={g13['ok']} "
            f"worst|1-share|={max(abs(1.0 - c['share']) for c in g13['cells']):.3e} "
            f"(tol {g13['tol']})")
    if not g13["ok"]:
        bad = [c for c in g13["cells"] if not c["ok"]]
        write_notes_stop(f"G5-13: share_y != 1 на синтетике (первые 3): {bad[:3]}", smoke)
        raise StopCondition(f"G5-13 failed: {bad[:3]}")

    # ── диск-часть ──
    disk = disk_part(store, smoke)
    store_rows_all = disk["rows"]
    store_rows = [r for r in store_rows_all if r["doc"] in docs]
    passing_all = disk["passing"]
    passing_ids = set(id(r) for r in passing_all)
    logline(f"диск-часть: rows={len(store_rows_all)} passing={len(passing_all)} "
            f"Q1={disk['q1']} Q2={disk['q2']} (в скоупе прогона rows={len(store_rows)})")
    logline("описательные |inf| по дозам (" + Q_MEDIAN_RULE + "; " + Q_P99_RULE + "): "
            + " ".join(f"d{d}: med={_f(fnum(float(np.median(np.abs([r['inf'] for r in
                                                                   store_rows_all
                                                                   if r['d'] == d])))), 4)} "
                       f"p99={_f(p99_lower([abs(r['inf']) for r in store_rows_all
                                          if r['d'] == d]), 4)} "
                       f"max={_f(fnum(float(np.max([abs(r['inf']) for r in store_rows_all
                                                  if r['d'] == d]))), 4)}"
                       for d in DGRID))

    # ── пул/план (код zoo; сверка с планом стора) ──
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(MODEL)
    E.DOCS, E.DGRID, E.T_PRED = list(docs), list(dgrid), T_PRED   # смоук/скоуп-хук (E.build_plan)
    Z.DOCS, Z.T_PRED, Z.DGRID = list(docs), T_PRED, list(dgrid)
    pool_sha_pre = sha256_file(Z.POOL)
    pool, pool_sha, ids_all, Ts = E.load_pool(tk, pool_sha_pre)
    assert pool["fp"] == POOL_FP_EXPECT, (
        f"INSTRUMENT_DEFECT: pool_fp {pool['fp']} != {POOL_FP_EXPECT}")
    ctx = E.doc_ctx(ids_all)
    plan, sel_info, _ = E.build_plan(ids_all)
    zp = {row_key(p): p for p in store["plan"] if p.get("selected")}
    mine = [p for p in plan if p.get("selected")]
    mism = []
    for p in sorted(mine, key=lambda q: (q["doc"], q["d"], q["i"])):
        q = zp.get(row_key(p))
        if q is None:
            mism.append((row_key(p), "нет в плане стора", None, None))
            continue
        for f in ("j", "w", "tok", "n_cand", "resid", "bucket", "jp", "y", "t"):
            if p.get(f) != q.get(f):
                mism.append((row_key(p), f, p.get(f), q.get(f)))
    n_expect_rows = len(docs) * len(dgrid) * 2 * N_PER_ARM
    if len(mine) != n_expect_rows:
        mism.append(("n_selected", len(mine), n_expect_rows, None))
    logline(f"план: docs={docs} d={dgrid} выбрано={len(mine)} (ожидалось {n_expect_rows}) "
            f"сверка с планом стора: расхождений={len(mism)}")
    if mism:
        write_notes_stop(f"план не воспроизводит план стора (F1/F2): {mism[:6]}", smoke)
        raise StopCondition(f"plan mismatch: {mism[:6]}")
    plan_match = dict(n_rows=len(mine), n_expected=n_expect_rows, n_mismatch=len(mism),
                      fields=["j", "w", "tok", "n_cand", "resid", "bucket", "jp", "y", "t"])

    # ── события/стадии D/E (детерминированные выборки) ──
    events = ([dict(e, role="new") for e in store["events"]["new"]["list"]]
              + [dict(e, role="pilot") for e in store["events"]["pilot"]["list"]])
    events = [e for e in events if e["doc"] in docs and e["d"] in dgrid]
    cal_rows = select_cal_rows(store_rows, disk["thr"])
    if smoke:
        cal_rows = cal_rows[:2]
    logline(f"события в скоупе (стадия B): {len(events)} "
            f"(new={sum(1 for e in events if e['role'] == 'new')}, "
            f"pilot={sum(1 for e in events if e['role'] == 'pilot')}); "
            f"стадия D: {len(cal_rows)} строк")
    est = estimate_full_run(store, disk)
    band_plan = build_band_plan(ids_all, docs, dgrid)
    logline(f"полоса i in {list(E_BAND)}: рядов в плане={len(band_plan)} "
            f"(ok={sum(1 for p in band_plan if p['status'] == 'ok')}, "
            f"j_negative={sum(1 for p in band_plan if p['status'] == 'j_negative')}, "
            f"min j={min(p['j'] for p in band_plan)})")
    if not any(p["status"] == "ok" for p in band_plan):
        write_notes_stop("стадия E: в полосе i in [96,192) нет ни одной строки с бачкетом", smoke)
        raise StopCondition("stage E empty")
    if smoke:
        e_rows, e_info = select_band_rows(band_plan, docs, dgrid)[0][:2], []
    else:
        e_rows, e_info = select_band_rows(band_plan, docs, dgrid)
        if est["E"] is not None and est["E"] > E_EST_CAP:
            logline(f"STOP-RULE ТЗ §3: n_fwd_est_E={est['E']} > {E_EST_CAP} => Q6 сокращается "
                    f"до 1 high + 1 low на (doc,d)")
            e_rows, e_info = select_band_rows(band_plan, docs, dgrid, n_high=1, n_low=1)
    logline(f"стадия E: строк={len(e_rows)} high={sum(1 for p in e_rows if p['w'] == 'high')} "
            f"low={sum(1 for p in e_rows if p['w'] == 'low')} "
            f"тонких клеток={sum(1 for x in e_info if x['thin'])}")
    for x in e_info:
        logline(f"  cellE doc={x['doc']} d={x['d']:2d} avail={x['n_avail']} "
                f"(H {x['n_high_avail']}/L {x['n_low_avail']}) => sel "
                f"{x['n_high_sel']}H/{x['n_low_sel']}L thin={x['thin']} i_sel={x['i_sel']}")

    need_pos = defaultdict(set)
    for r in store_rows:
        need_pos[r["doc"]].add(int(r["j"]) - 1)
    for e in events:
        need_pos[e["doc"]].add(int(e["j"]) - 1)
    for r in cal_rows:
        need_pos[r["doc"]].add(int(r["j"]) - 1)
    for p in e_rows:
        need_pos[p["doc"]].add(int(p["j"]) - 1)
    for di in docs:
        lo = min(need_pos[di]) if need_pos[di] else 0
        assert lo >= 0, f"INSTRUMENT_DEFECT: позиция pen < 0 (doc={di})"

    if args.dry_run:
        payload = san(dict(source="s11_v3_probe_r5_dryrun", machine=MACHINE,
                           machine_subrevision=MACHINE_SUBREV, script_sha256=self_sha,
                           tz_sha256=tz_sha, store_sha256=store_sha_pre, seed=SEED,
                           docs=list(docs), d_grid=list(dgrid), started_at=started,
                           q1=disk["q1"], q2=disk["q2"], screen_rates=disk["screen_rates"],
                           fisher=disk["fisher"], null=disk["null"], n_fwd_est=est,
                           plan_match=plan_match, events_scope=len(events),
                           cal_rows=[dict(doc=r["doc"], d=r["d"], i=r["i"], n_cand=int(r["n_cand"]))
                                     for r in cal_rows],
                           stage_e_rows=len(e_rows), stage_e_info=e_info,
                           stage_a_forwards=2 * len(docs), marker=MARKER + " (dry-run)"))
        dump_json_atomic(payload, args.out)
        logline(f"DRY-RUN n_fwd_est={est['total']} (A={est['A']} checks={est['checks']} "
                f"B={est['B']} D={est['D']} E={est['E']}) гейт {BUDGET_FWD} "
                f"ok={bool(est['total'] <= BUDGET_FWD)} artifact={args.out}")
        logline(MARKER)
        return 0

    # ── trackio (AGENTS: все локальные CPU-эксперименты; t=0 = старт с config) ──
    if not args.no_trackio:
        try:
            import trackio
            RUN = trackio.init(project="prism", name=TRACKIO_NAME, group="PROBE",
                              config={"started_at": started, "device": "cpu", "model": MODEL,
                                      "log": args.log, "revision": "r1", "script_sha": self_sha,
                                      "seed": SEED, "store_sha256": store_sha_pre,
                                      "tz_sha256": tz_sha, "pool_sha256": pool_sha,
                                      "t_pred": T_PRED, "d_grid": list(DGRID),
                                      "K": K_EXTREME, "S": S_STABLE,
                                      "floor_d": {str(k): v for k, v in FLOOR_D.items()},
                                      "machine": MACHINE})
        except Exception as e:                                   # noqa: BLE001
            RUN = None
            logline(f"trackio init FAILED: {type(e).__name__}: {e} — продолжаю без trackio")

    def tlog(name):
        if RUN is None:
            return
        try:
            RUN.log({"stage": name, "stage_s": round(time.time() - T0, 1)}, step=time.time() - T0)
        except Exception:                                        # noqa: BLE001
            pass

    def mlog(d, step=None):
        if RUN is None:
            return
        try:
            RUN.log(d, step=(time.time() - T0) if step is None else step)
        except Exception:                                        # noqa: BLE001
            pass

    mlog({"stage": "start", "started_at": started}, step=0.0)

    # ── модель ──
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager").eval()
    n_fwd = {"n": 0}
    runner = Runner(model, n_fwd, ctx)
    logline(f"model loaded wall={time.time()-T0:.1f}s threads={_t.get_num_threads()} dtype=fp32 "
            f"batch=1 eager")
    tlog("model")

    def budget_need(tag, need, est_total):
        if n_fwd["n"] + need > BUDGET_FWD:
            write_notes_stop(f"G5-7/бюджет: {tag} требует {need} форвардов при уже сделанных "
                             f"{n_fwd['n']} (предел {BUDGET_FWD}, оценка прогона {est_total})",
                             smoke)
            raise StopCondition(f"budget: {tag}")

    # ── стадия A + G5-1/G5-5 ──
    A = stage_a(runner, docs, store_rows, need_pos, smoke)
    g1_ok, g1_detail = True, ""
    for dd in A["dinfo"]:
        if abs(dd["ce0_store_dev"]) > TOL_CE0:
            g1_ok = False
    g1_detail = (f"max|ce0_стор-dev| = "
                 f"{max(abs(dd['ce0_store_dev']) for dd in A['dinfo']):.3e} (tol {TOL_CE0}); "
                 f"identity max|ce0-ce0b| = "
                 f"{max(abs(dd['identity_dev']) for dd in A['dinfo']):.3e}; docs={len(docs)}")
    logline(f"G5-1: ok={g1_ok} [{g1_detail}]")
    if not g1_ok:
        write_notes_stop(f"G5-1: ce0 стадии A не воспроизводит стор ({g1_detail})", smoke)
        raise StopCondition("G5-1 failed")
    pen_checks = A["g55"]["pen_index_checks"]
    tzl = A["g55"]["tz_literal_form"]
    g5_5_ok = bool(pen_checks and all(c["ok"] for c in pen_checks))
    if tzl is not None:
        tzl["equal_to_ce0"] = bool(abs(tzl["tz_form_value"] - tzl["ce0"]) <= TOL_PEN)
    logline(f"G5-5: pen с lp0[j-1] сверен с усечённым форвардом на {len(pen_checks)} строках: "
            + "; ".join(f"doc{c['doc']} d{c['d']} i{c['i']} |dev|={c['abs_dev']:.2e}"
                        for c in pen_checks)
            + f" (tol {TOL_PEN}) ok={g5_5_ok}")
    if tzl is not None:
        logline(f"G5-5 (буквальная форма ТЗ -lp0[t-1,y]): value={tzl['tz_form_value']!r} "
                f"ce0={tzl['ce0']!r} равно={tzl['equal_to_ce0']} — арифметика: индекс t-1 "
                f"предсказывает токен позиции t (={tzl['tok_at_t']}), а y = ids[t+1]; смысл гейта "
                f"(off-by-one) покрыт G5-1 (якорь на стор, tol 1e-12) и сверкой с моделью выше")
    if not g5_5_ok:
        write_notes_stop(f"G5-5: pen-индекс не подтверждён моделью: {pen_checks[:3]}", smoke)
        raise StopCondition("G5-5 failed")

    # ── Q5 (диск + стадия A) ──
    pen_vals = [A["pen"][row_key(r)] for r in store_rows]
    inf_vals = [float(r["inf"]) for r in store_rows]
    rho_abs = corr_pair([-abs(v) for v in inf_vals], pen_vals, "spearman")
    rho_sgn = corr_pair(inf_vals, pen_vals, "spearman")
    pear_abs = corr_pair([-abs(v) for v in inf_vals], pen_vals, "pearson")
    pear_sgn = corr_pair(inf_vals, pen_vals, "pearson")
    q5, q5_text = q5_label(rho_abs, len(pen_vals))
    logline(f"Q5: rho_s(-|inf|, pen)={rho_abs} rho_s(inf, pen)={rho_sgn} "
            f"pearson(abs)={pear_abs} pearson(signed)={pear_sgn} n={len(pen_vals)} => {q5}")
    if q5 == "INSTRUMENT_DEFECT":
        logline("Q5: INSTRUMENT_DEFECT — rho_s невычислим (отказ прибора, НЕ содержательное "
                "отрицание)")
    pen_block = dict(spearman_abs=fnum(rho_abs), spearman_signed=fnum(rho_sgn),
                     pearson_abs=fnum(pear_abs), pearson_signed=fnum(pear_sgn),
                     n=int(len(pen_vals)), rule_text=q5_text, threshold=Q5_RHO_MAX,
                     method="spearman (ранги со средними по связям), коэффициент назван явно",
                     source="pen = -lp0[j-1, jp] (store rows[].jp), inf = store rows[].inf")

    # ── n_fwd_est ДО перебора (G5-7) ──
    logline(f"n_fwd_est (ДО перебора): total={est['total']} = A {est['A']} + проверки "
            f"{est['checks']} + B(верх.гр. sum n_cand) {est['B']} + D(sum n_cand 5 строк) "
            f"{est['D']} + E {est['E']} (скрин {est['E_screen']} + перебор {est['E_enum']}); "
            f"предел {BUDGET_FWD} => ok={bool(est['total'] <= BUDGET_FWD)} "
            f"({_f(est['total'] * 0.811 / 60, 3)} мин при 0.811 с/форвард)")
    if est["total"] is not None and est["total"] > BUDGET_FWD:
        write_notes_stop(f"G5-7: n_fwd_est={est['total']} > {BUDGET_FWD}", smoke)
        raise StopCondition("budget estimate")
    n_fwd_est_printed = True

    # ── стадия D (5 скучных строк) + G5-4 ──
    budget_need("stage_D", est["D"] or 0, est["total"])
    stats = dict(n_share=0, n_share_none=0, min_share=None, max_share=None, n_inf_none=0,
                 n_pen_none=0)
    nf0 = {"a": int(n_fwd["n"])}
    d_rows, g5_4 = stage_d(runner, cal_rows, A, smoke, stats)
    nf0["d"] = int(n_fwd["n"]) - nf0["a"]
    logline(f"G5-4: kl пересчитан на {g5_4['n_checked']} строках, max|dev|={g5_4['max_abs_dev']} "
            f"(tol {TOL_KL}) ok={g5_4['ok']}")

    # ── стадия B (26 событий) ──
    budget_need("stage_B", est["B"] or 0, est["total"])
    nf0["d_tot"] = int(n_fwd["n"])
    b_rows = stage_b(runner, events, A, smoke, stats)
    nf0["b"] = int(n_fwd["n"]) - nf0["d_tot"]

    # ── стадия E (Q6) ──
    e_need = len(e_rows) + int(est["E_enum"] or 0)
    budget_need("stage_E", e_need, est["total"])
    nf0["b_tot"] = int(n_fwd["n"])
    e_out = stage_e(runner, e_rows, A, disk["thr"])
    nf0["e"] = int(n_fwd["n"]) - nf0["b_tot"]

    # ── Q4: агрегаты/населения/терцили ──
    all_ev = b_rows
    terc, labels = tercile_labels([e["p0_y"] for e in all_ev])
    for e, lab in zip(all_ev, labels):
        e["p0_tercile"] = TERC[lab]
    prim = [e for e in all_ev if e["role"] == "new" and e["stable"] and e["inf_screen"] < 0]
    pil = [e for e in all_ev if e["role"] == "pilot" and e["stable"] and e["inf_screen"] < 0]
    cntr = [e for e in all_ev if not (e["stable"] and e["inf_screen"] < 0)]
    empty_total = sum(1 for e in all_ev if e["empty_S_plus"])
    n_nocand = sum(1 for e in all_ev if e["no_candidates"])
    logline(f"Q4 населения: primary(stable & inf<0, новые доки)={len(prim)} "
            f"pilot(то же правило)={len(pil)} counters_only={len(cntr)} "
            f"(всего {len(all_ev)}); empty_S_plus_total={empty_total} NO_CANDIDATES={n_nocand}")
    logline("p0-терцили (по p0[y] событий): "
            + (json.dumps(terc) if terc else "n/a"))
    for e in prim:
        logline(f"  Q4 doc={e['doc']} d={e['d']:2d} i={e['i']:2d} n_cand={e['n_cand']} "
                f"n_usable={e['n_usable']} n_S+={e['n_S_plus']} empty={e['empty_S_plus']} "
                f"neff={e['neff']} med_all={e['share_y_med_all']} med_pos={e['share_y_med_posy']} "
                f"frac_neg={e['frac_neg']} p0_y={e['p0_y']} terc={e['p0_tercile']} "
                f"inf_screen={e['inf_screen']:+.6f}")
    targeting = dict(by_event=prim, by_event_pilot=pil, counters_only=cntr,
                     calibration=d_rows, n_eff_rule="descriptive",
                     empty_S_plus_total=int(empty_total), n_no_candidates=int(n_nocand),
                     p0_tercile_bounds=terc,
                     p0_tercile_rule="терцили по p0[y] 26 событий стадии B (np.quantile 1/3, 2/3); "
                                     "p0[y] одинаков внутри дока (y = ids[t+1])",
                     populations=dict(primary_rule="stable и inf_screen<0, новые доки",
                                      n_primary=len(prim), n_pilot=len(pil),
                                      n_counters=len(cntr), n_total=len(all_ev),
                                      tz_split="ТЗ §2: 13 (by_event) + 13 (остальные); здесь "
                                               "13 новых + 4 пилотных (то же правило, контроль) "
                                               "+ 9 счётчиков"),
                     formulas=dict(pos="pos(x) = max(0, lp0[x]-lpj[x])",
                                   share_y="p0[y]*pos(y)/sum_x p0[x]*pos(x)",
                                   neff="(sum W)^2/sum W^2, W[x] = (1/n)*sum_c p0[x]*pos_c(x)",
                                   frac_neg="|S+|/n_usable, S+ = {c: pos_c(y) > 0}",
                                   median_rule=Q_MEDIAN_RULE),
                     label_policy="скалярный ярлык прицельности не публикуется "
                                  "(INSTRUMENT_TOO_COARSE: p0[y]-сатурация, баланс знаков, "
                                  "односторонняя pos)")

    # ── Q6: за окном скана vs та же стратификация в окне ──
    e_pass_ids = set(id(r) for r in e_out if r["screened"])
    out_rate = rate_by_d(e_out, e_pass_ids)
    in_rate = rate_by_d(store_rows_all, passing_ids)
    matched = matched_in_window(store_rows_all, per_arm=E_TARGET_HIGH)
    in_matched = rate_by_d(matched, passing_ids)
    by_d_bw = {}
    for d in DGRID:
        o, i_, m = out_rate[str(d)], in_rate[str(d)], in_matched[str(d)]
        tab = [[o["n_pass"], o["n_rows"] - o["n_pass"]], [i_["n_pass"], i_["n_rows"] - i_["n_pass"]]]
        _fq = fisher_exact(tab)
        _or, pv = _fq[0], _fq[1]
        by_d_bw[str(d)] = dict(out=o, **{"in": i_}, in_matched=m,
                               ratio=None if (i_["rate"] in (None, 0) or o["rate"] is None)
                               else fnum(o["rate"] / i_["rate"]),
                               fisher_p=pv, fisher_or=_or, fisher_table=tab,
                               method="fisher_exact_2x2_minlike")
    q6_label, q6_hits = q6_rule(in_rate, out_rate)
    n_out_pass = sum(1 for r in e_out if r["screened"])
    n_out_stable = sum(1 for r in e_out if r["stable"] is True)
    logline(f"Q6: за окном {n_out_pass}/{len(e_out)} (stable {n_out_stable}); в окне стор "
            + " ".join(f"d{d}:{in_rate[str(d)]['n_pass']}/{in_rate[str(d)]['n_rows']}="
                       f"{_f(in_rate[str(d)]['rate'], 4)}" for d in DGRID)
            + " | подвыборка 2H+2L: "
            + " ".join(f"d{d}:{in_matched[str(d)]['n_pass']}/{in_matched[str(d)]['n_rows']}"
                       for d in DGRID)
            + f" | за окном: "
            + " ".join(f"d{d}:{out_rate[str(d)]['n_pass']}/{out_rate[str(d)]['n_rows']}="
                       f"{_f(out_rate[str(d)]['rate'], 4)}" for d in DGRID)
            + f" => {q6_label}")
    beyond_window = dict(n_rows=len(e_out), n_pass=int(n_out_pass), n_stable=int(n_out_stable),
                         n_high_sel=sum(1 for p in e_rows if p["w"] == "high"),
                         n_low_sel=sum(1 for p in e_rows if p["w"] == "low"),
                         n_thin_cells=sum(1 for x in e_info if x["thin"]),
                         band=list(E_BAND), by_d=by_d_bw, label=q6_label, rule_hits=q6_hits,
                         rate={str(d): out_rate[str(d)]["rate"] for d in DGRID},
                         rate_in_window={str(d): in_rate[str(d)]["rate"] for d in DGRID},
                         fisher={str(d): dict(p_exact=by_d_bw[str(d)]["fisher_p"],
                                              odds_ratio=by_d_bw[str(d)]["fisher_or"],
                                              table=by_d_bw[str(d)]["fisher_table"],
                                              method="fisher_exact_2x2_minlike")
                                 for d in DGRID},
                         rates_8_16={d: dict(**{"in": in_rate[d]["rate"]},
                                            in_matched=in_matched[d]["rate"],
                                            out=out_rate[d]["rate"])
                                     for d in ("8", "16")},
                         rule="WINDOW_SPECIFIC если частота за окном >= 2x частота в окне при "
                              "том же d>=8; база — та же стратификация high/low в окне",
                         selection_info=e_info, rows=e_out,
                         stage_e_oversize=bool(est["E"] is not None and est["E"] > E_EST_CAP))

    # ── gates ──
    n_nan_share = int(stats["n_share_none"] + stats["n_inf_none"] + stats["n_pen_none"])
    g5_3_detail = (f"кандидатов измерено {stats['n_share']}, share_y in "
                   f"[{_f(stats['min_share'], 4)}, {_f(stats['max_share'], 4)}] (ассерт на каждом: "
                   f"[0,1]); None в inf/share_y/pen = {n_nan_share} "
                   f"(share {stats['n_share_none']}, inf {stats['n_inf_none']}, "
                   f"pen {stats['n_pen_none']}); вырожденных кандидатов (sum p0*pos=0, вне "
                   f"знаменателя)={sum(e['n_degenerate'] for e in all_ev)}; NO_CANDIDATES "
                   f"(n_usable<3)={n_nocand} (поля пустые, не STOP); медиана (b)=null при S+=пусто "
                   f"({empty_total} событий, не NaN); rho_s вычислим={rho_abs is not None}")
    f_bw = by_d_bw["16"]["fisher_table"]
    sp_bw = scipy_fisher(f_bw)
    sp_near = scipy_fisher(disk["fisher"]["by_band"]["table"])
    g5_6_ok = True
    g5_6_detail = ("точный двусторонний Fisher (minlike, math.comb), chi2 не используется; "
                   f"by_band p={_f(disk['fisher']['by_band']['p_exact'], 6)}")
    if sp_near is not None:
        dev = abs(disk["fisher"]["by_band"]["p_exact"] - sp_near[1])
        g5_6_ok = bool(dev <= TOL_FISHER)
        g5_6_detail += (f"; сверка со scipy: p_scipy={_f(sp_near[1], 6)} |dev|={dev:.2e} "
                        f"(tol {TOL_FISHER})")
    if sp_bw is not None:
        dev2 = abs(by_d_bw["16"]["fisher_p"] - sp_bw[1]) if by_d_bw["16"]["fisher_p"] is not None \
            else None
        if dev2 is not None:
            g5_6_ok = bool(g5_6_ok and dev2 <= TOL_FISHER)
            g5_6_detail += f"; Q6 d16 |dev|={dev2:.2e}"
    if not g5_6_ok:
        write_notes_stop(f"G5-6: Fisher не совпал с точной реализацией ({g5_6_detail})", smoke)
        raise StopCondition("G5-6 failed")

    # G5-12: плотности по корректному населению
    n_by_d = {str(d): sum(1 for r in store_rows_all if r["d"] == d) for d in DGRID}
    n_new_per_d = {str(d): sum(1 for r in store_rows_all if r["doc"] >= 4 and r["d"] == d)
                   for d in DGRID}
    n_pass_recomp = sum(1 for r in store_rows_all
                        if r["inf"] is not None and abs(r["inf"]) >= disk["thr"][r["d"]])
    g5_12_ok = bool(all(v == 128 for v in n_by_d.values())
                    and len(store_rows_all) == 384
                    and all(v == 96 for v in n_new_per_d.values())
                    and len(disk["passing"]) == n_pass_recomp)
    g5_12_detail = (f"населения: 384 строки (по дозам {json.dumps(n_by_d)}; новые доки на дозу "
                    f"{json.dumps(n_new_per_d)} = 12x8 = 96), прошедших "
                    f"{len(disk['passing'])}; частоты считаются по всем строкам (усечение "
                    f"top-{TRUNC_TOPN} касается только перебора бачкета, не частот); стадия E: "
                    f"{len(e_out)} строк за окном")


    gates = {
        "G5-1": dict(ok=bool(g1_ok), detail=g1_detail, action="STOP при провале"),
        "G5-2": dict(ok=True, n_events=len(events),
                     detail=f"jps {len(events)} событий == пересчёт бачкета (множество + len == "
                            f"n_cand) для всех; иначе STOP — провалов нет",
                     action="STOP при провале"),
        "G5-3": dict(ok=bool(n_nan_share == 0), detail=g5_3_detail,
                     action="кандидат с sum p0*pos=0 — вне знаменателя (не STOP); "
                            "n_usable<3 => NO_CANDIDATES (не STOP); S+=пусто => null + счётчик; "
                            "rho_s невычислим => INSTRUMENT_DEFECT"),
        "G5-4": dict(ok=bool(g5_4["ok"]), detail=f"kl из lp0/lpj vs стор: "
                                                f"max|dev|={g5_4['max_abs_dev']} (tol {TOL_KL}), "
                                                f"n={g5_4['n_checked']}",
                     action="STOP при провале", checks=g5_4["checks"]),
        "G5-5": dict(ok=bool(g5_5_ok),
                     detail=(f"pen = -lp0[j-1, jp]; сверка с усечённым форвардом: "
                             + ", ".join(f"doc{c['doc']} |dev|={c['abs_dev']:.2e}"
                                         for c in pen_checks)
                             + f" (tol {TOL_PEN}); буквальная форма ТЗ -lp0[t-1,y] равна ce0: "
                               f"{None if tzl is None else tzl['equal_to_ce0']} (см. deviations)"),
                     action="STOP при провале (off-by-one в индексе pen)"),
        "G5-6": dict(ok=bool(g5_6_ok), detail=g5_6_detail, action="STOP (приближение запрещено)"),
        "G5-7": dict(ok=bool(n_fwd_est_printed and n_fwd["n"] <= BUDGET_FWD),
                     detail=f"n_fwd_est={est['total']} напечатан до перебора; факт "
                            f"n_forwards={n_fwd['n']} <= {BUDGET_FWD}",
                     action="STOP при превышении"),
        "G5-8": dict(ok=None, detail="dump_json_atomic(allow_nan=False) + san(); проверяется "
                                     "записью артефакта ниже", action="артефакт не публикуется"),
        "G5-9": dict(ok=None, detail="CJK-гейт по своим файлам (скрипт/артефакт/доки)",
                     action="правка не коммитится"),
        "G5-10": dict(ok=None, detail="нет запрещённых формулировок в артефакте/доках",
                      action="INSTRUMENT_DEFECT"),
        "G5-11": dict(ok=True, detail=f"{Q_MEDIAN_RULE}; {Q_P99_RULE}; объявлено и напечатано "
                                      f"(медианы share_y, p99 не используется как решающая "
                                      f"величина)", action="числа не публикуются"),
        "G5-12": dict(ok=bool(g5_12_ok), detail=g5_12_detail, action="числа не публикуются"),
        "G5-13": dict(ok=bool(g13["ok"]), detail=f"share_y == 1 на {g13['n_cells']} синтетических "
                                                 f"клетках (p0[y] x delta), tol {g13['tol']}",
                      action="STOP (ловит ошибку в определении pos/inf)"),
    }

    closure = closure_of(disk["q1"], disk["q2"], q5)
    instrument_defect = bool(closure == "S11_PARTIAL" or q5 == "INSTRUMENT_DEFECT")
    logline(f"closure={closure} q1={disk['q1']} q2={disk['q2']} q5={q5} "
            f"(Q3/Q4/Q6 в closure не входят); instrument_defect={instrument_defect}")
    if closure == "S11_PARTIAL":
        logline("closure=PARTIAL: защитная ветка — полный дамп вердиктов выше; артефакт "
                "помечается INSTRUMENT_DEFECT")

    q3_note = ("Вердикт r4-b `DETECTED_STABLE` переопубликован без изменения: его скоуп — «есть "
               ">= 1 событие, пережившее точный перебор бачкета» (`event_rule` стора: среднее по "
               "всем j' бачкета), и при частоте 5.90 % вне полосы s<=3 (F6/F8: 22 из 373 при "
               "22.0 ожидаемых) это утверждение о СЕЛЕКТИВНОСТИ, а не о редкости. Формулировки, "
               "приравнивающие этот вердикт к закрытию S11, запрещены (ТЗ §2 Q3, G5-10).")

    deviations = [
        "G5-5: буквальная форма ТЗ (`-lp0[t-1, y] == ce0`) арифметически невыполнима: индекс "
        "`t-1` предсказывает токен позиции `t` (=ids[t]), а `y = ids[t+1]`; значение напечатано "
        "в логе/артефакте (`g5_5_tz_literal_form`). Объявленная цель гейта (off-by-one в индексе "
        "pen) покрыта сильнее: G5-1 (якорь на стор, 1e-12) + сверка `pen` с усечённым форвардом "
        "на 2 строках (tol 1e-5).",
        "Бюджет стадии B: `sum n_cand = 674` (верхняя граница) — кэша стадии 1 в r5 нет (скрин "
        "берётся из стора), поэтому экономия `n_cand-1` на событие недостижима; факт — в "
        "`n_forwards`.",
        "Бюджет стадии D: 5 строк, но перебор бачкета = `sum n_cand` (~43 на строку), а не 5 "
        "форвардов, как в арифметике ТЗ §3 (1530); учтено в `n_fwd_est` заранее.",
        "Стадия E: ТЗ §2 фиксирует 192 строки (`16 доков x 3 дозы x 4`), ТЗ §3 упоминает "
        "«4 high + 4 low на (doc,d)», что дало бы 384 строки и удвоило скрин; исполнено 4 строки "
        "на (doc,d) (192) с целью до 2 high + 2 low, фактические счётчики high/low и число тонких "
        "клеток напечатаны.",
        "Q6: база сравнения — 384 строки стора в окне (та же стратификация 4H+4L, что породила "
        "скрин) плюс подвыборка 2H+2L под состав стадии E (обе частоты печатаются; при "
        "расхождении выводов приоритет у полной базы, Q6 в closure не входит).",
        "Внешняя правка ТЗ во время прогона 1: файл `docs/TZ_S11_R5_TRIVIAL.md` изменён в 12:02 "
        "третьей стороной (не исполнителем). Диff ровно один: строка карты правок §10 MINOR-2 R3 "
        "`0.60-0.80` -> `~0.3-0.8 (измерено R4: 0.275...0.764)`. Предыдущая редакция "
        "(sha256 67f9f6a7...36ea, байт-в-байт восстановлена из сессии) и текущая (6729fcfb...f9e8) "
        "совпадают во всём остальном; правила решения, пороги, выборки, гейты не менялись. Прогон 1 "
        "исполнялся по 67f9f6a7, все последующие — по 6729fcfb; решающие блоки артефактов "
        "этих прогонов совпали байт-в-байт (closure, pen, targeting, null, screen_rates, fisher, "
        "beyond_window), различаются только wall_s и md5 лога.",
        "Канал лога (первый лонч): дефолтный `--log /tmp/s11_r5.log` совпал с редиректом "
        "`run_one.sh` (`> /tmp/s11_r5.log`), лог писался двумя дескрипторами; md5-инвариант "
        "префикса поймал это, артефакт того лонча не публиковался. Дефолт сменён на "
        "`/tmp/s11_r5_probe.log` + добавлен guard «stdout != --log»; правила решения, "
        "K/S/floor_d, выборки и гейты не менялись.",
        "Q4-населения: ТЗ §2 говорит «13 by_event + 13 остальных»; фактически 13 новых доков "
        "(то правило) + 4 пилотных (то же правило, контроль) + 9 только-счётчики = 26; пилотные "
        "печатаются отдельной таблицей и в вердикты не входят.",
    ]

    # ── артефакт ──
    store_sha_post = sha256_file(STORE_PATH)
    if store_sha_post != store_sha_pre:
        logline(f"INSTRUMENT_DEFECT: store изменился за прогон ({store_sha_pre} -> "
                f"{store_sha_post})")
        instrument_defect = True
    finished = datetime.datetime.now().isoformat(timespec="seconds")
    payload = dict(
        source="s11_v3_probe_r5", kind=KIND, machine=MACHINE,
        machine_subrevision=MACHINE_SUBREV, script_sha256=self_sha, tz_sha256=tz_sha,
        store_sha256_before=store_sha_pre, store_sha256_after=store_sha_post,
        store_path=os.path.relpath(STORE_PATH, ROOT), pool_sha256=pool_sha, pool_fp=pool["fp"],
        model=MODEL, device="cpu", dtype="fp32", attn_implementation="eager",
        n_threads=int(_t.get_num_threads()), seed=SEED, t_pred=T_PRED, win_resid=WIN,
        d_grid=list(DGRID), n_per_arm=N_PER_ARM, window_planned=W_WINDOW,
        window_ext=W_WINDOW_EXT, docs=list(DOCS), docs_scope=list(docs), doc_T=Ts,
        K=K_EXTREME, S=S_STABLE, floor_d={str(k): v for k, v in FLOOR_D.items()},
        floor_d_source=("store floor_d == s11_v3_probe_zoo.json "
                        "table_by_channel.inf.floor (ТЗ F3)"),
        trunc_topn=TRUNC_TOPN, budget_forwards=BUDGET_FWD, n_fwd_est=est,
        n_fwd_est_printed_before_enumeration=bool(n_fwd_est_printed),
        n_forwards=int(n_fwd["n"]), n_stage_a=int(nf0["a"]), n_stage_d=int(nf0["d"]),
        n_stage_b=int(nf0["b"]), n_stage_e=int(nf0["e"]),
        n_stage_b_est=sum(int(e["n_cand"]) for e in events),
        n_stage_e_enum=sum(int(r["n_enum"]) for r in e_out),
        rate_s_per_forward=fnum((time.time() - T0) / max(n_fwd["n"], 1)),
        started_at=started, finished_at=finished, wall_s=round(time.time() - T0, 1),
        quantile_rules=dict(median=Q_MEDIAN_RULE, p99=Q_P99_RULE),
        plan_match=plan_match, f_repro=dict(n_pass=len(disk["passing"]),
                                           expected=28, rows=len(store_rows_all)),
        screen_rates=disk["screen_rates"], fisher=disk["fisher"], null=disk["null"],
        screen_rule=dict(K=K_EXTREME, floor_d={str(k): v for k, v in FLOOR_D.items()},
                         criterion="|inf_screen| >= K*floor_d; inf_screen = ce0 - cej(плановый j')",
                         in_band_rule="s = d+i; near s<=3, far s>=4"),
        q1_rule=dict(text="POSITION_NOT_TOKEN если count_null >= 5 и P(X>=count_null) < 1e-6 "
                          "(пуассон-биномиальное по 1/n_cand)", count_min=Q1_MIN_COUNT,
                     p_max=Q1_MAX_P),
        q2_rule=dict(text="THRESHOLD_NOT_RARE если доля прошедших скрин > 2 % в любой дозе d>=8",
                     rate_max=Q2_RARE_MAX),
        q2_rates_d_ge_8={str(d): disk["by_d"][str(d)]["rate"] for d in DGRID if d >= 8},
        q5_rule=dict(text="PRIOR_EXPLAINS если Spearman rho_s(-|inf_screen|, pen(jp)) <= -0.8",
                     rho_max=Q5_RHO_MAX),
        targeting=targeting, pen=pen_block, beyond_window=beyond_window,
        closure=dict(code=closure, q1=disk["q1"], q2=disk["q2"], q5=q5,
                     rule="ACCOUNTED = Q1=PNT и Q2=THRESHOLD_NOT_RARE и Q5=PRIOR_EXPLAINS; "
                          "RESIDUAL = любое отрицание; PARTIAL = защитная ветка (INSTRUMENT_DEFECT)",
                     q4_in_closure=False, q3_in_closure=False, q6_in_closure=False),
        q3_note=q3_note, instrument_defect=bool(instrument_defect),
        g5_5_tz_literal_form=tzl, g5_13=g13, deviations=deviations, gates=gates,
        selection_D=[dict(doc=r["doc"], d=r["d"], i=r["i"], arm=r["w"], n_cand=int(r["n_cand"]),
                          inf=fnum(float(r["inf"]))) for r in cal_rows],
        doc_info=A["dinfo"],
        canon_path=CANON_ART, copy_path=os.path.abspath(args.out), canon_log=CANON_LOG,
        log_path=os.path.abspath(args.log), report_path=REPORT_PATH,
        report_path_task=REPORT_PATH_TASK, claim_path=CLAIM_PATH,
        smoke=bool(smoke), marker=MARKER)
    payload = san(payload)

    # ── G5-8: проверка сериализуемости (allow_nan=False) ДО генерации доков ──
    try:
        dump_json_atomic(payload, args.out)
        g58_ok = True
        g58_detail = ("dump_json_atomic(allow_nan=False) выполнен: NaN/Infinity отсутствуют "
                      "(san() на payload), numpy-типы сняты")
    except ValueError as e:                                       # noqa: BLE001
        g58_ok = False
        g58_detail = f"dump_json_atomic упал: {e}"
        payload["instrument_defect"] = True
    payload["gates"]["G5-8"] = dict(ok=bool(g58_ok), detail=g58_detail,
                                    action="артефакт не публикуется (INSTRUMENT_DEFECT)")
    logline(f"G5-8: ok={g58_ok} [{g58_detail}]")
    logline(f"n_forwards={n_fwd['n']} по стадиям: A={nf0['a']} D={nf0['d']} B={nf0['b']} "
            f"E={nf0['e']} (оценка до перебора {est['total']})")

    # ── md5 лога: снимок ДО финальных строк (правило 16s: и байты, и символы) ──
    md5_bytes = md5_file(args.log)
    body = open(args.log, encoding="utf-8").read()
    md5_text = hashlib.md5(body.encode()).hexdigest()
    payload["md5_log_bytes"] = md5_bytes          # md5 первых snapshot_bytes БАЙТ файла
    payload["md5_log_text"] = md5_text            # md5 тела в utf-8 (усечение по символам)
    payload["md5_snapshot_chars"] = len(body)
    payload["md5_snapshot_bytes"] = len(body.encode("utf-8"))
    logline(f"md5_log (префикс до финальных строк): bytes_md5={md5_bytes} text_md5={md5_text} "
            f"snapshot={payload['md5_snapshot_bytes']}B/{payload['md5_snapshot_chars']}ch")

    # ── доки/claim (в памяти) + G5-9/G5-10 по своим файлам ──
    rep_path = REPORT_PATH if not smoke else args.out + ".report.md"
    claim_path = CLAIM_PATH if not smoke else args.out + ".claim.md"
    txt_rep = write_report(payload, rep_path)
    txt_claim = write_claim(payload, claim_path)
    txt_rep_task = txt_rep if smoke else write_report(payload, REPORT_PATH_TASK)

    def _scan(t_rep, t_claim, t_task):
        return scan_text_gates({"artifact": json.dumps(san(payload), ensure_ascii=False),
                                "report": t_rep, "report_task": t_task, "claim": t_claim})

    tg = _scan(txt_rep, txt_claim, txt_rep_task)
    logline(f"G5-9/G5-10: cjk_hits={tg['cjk_hits']} forbidden={tg['forbidden_hits']} "
            f"=> G5-9={tg['G5_9']} G5-10={tg['G5_10']}")
    payload["gates"]["G5-9"] = dict(ok=bool(tg["G5_9"]),
                                    detail=f"CJK-гейт по артефакту/докам: hits={tg['cjk_hits']}",
                                    action="правка не коммитится")
    payload["gates"]["G5-10"] = dict(ok=bool(tg["G5_10"]),
                                     detail=f"запрещённые формулировки (ТЗ §5) в "
                                            f"артефакте/доках: hits={tg['forbidden_hits']}",
                                     action="INSTRUMENT_DEFECT")
    if not tg["ok"]:
        payload["instrument_defect"] = True
        write_notes_stop(f"G5-9/G5-10: cjk={tg['cjk_hits']} forbidden={tg['forbidden_hits']}", smoke)
    # перегенерация доков, чтобы таблица гейтов несла фактические G5-9/G5-10
    txt_rep = write_report(payload, rep_path)
    txt_claim = write_claim(payload, claim_path)
    txt_rep_task = txt_rep if smoke else write_report(payload, REPORT_PATH_TASK)
    tg2 = _scan(txt_rep, txt_claim, txt_rep_task)
    if tg2["ok"] != tg["ok"]:
        payload["instrument_defect"] = True
        write_notes_stop("G5-9/G5-10 нестабильны после перегенерации доков", smoke)
    logline(f"G5-9/G5-10 (после перегенерации доков): G5-9={tg2['G5_9']} G5-10={tg2['G5_10']}")

    gsum = {k: v["ok"] for k, v in payload["gates"].items()}
    logline(f"verdict=closure:{closure} q1={disk['q1']} q2={disk['q2']} q5={q5} "
            f"q6={q6_label} instrument_defect={payload['instrument_defect']} "
            f"gates={json.dumps(gsum, ensure_ascii=False)} "
            f"n_forwards={n_fwd['n']} wall={payload['wall_s']}s")
    # ── md5-инвариант префикса лога ДО финального dump (иначе дефект не попадёт в артефакт) ──
    body_now = open(args.log, encoding="utf-8").read()[:len(body)]
    raw_now = open(args.log, "rb").read()[:len(body.encode("utf-8"))]
    if (hashlib.md5(body_now.encode()).hexdigest() != md5_text
            or hashlib.md5(raw_now).hexdigest() != md5_bytes
            or len(body_now) != len(body)
            or len(raw_now) != len(body.encode("utf-8"))):
        logline("INSTRUMENT_DEFECT: префикс лога (md5-разрез) изменился после снимка "
                "(лог писался не в один проход)")
        payload["instrument_defect"] = True
        payload["gates"]["G5-8"] = dict(ok=False,
                                        detail="лог писался не в один проход (md5-разрез "
                                               "изменился): артефакт помечен INSTRUMENT_DEFECT",
                                        action="артефакт не публикуется")
    # ── финальная запись артефакта (копия + канон) ──
    payload = san(payload)
    dump_json_atomic(payload, args.out)
    if not smoke:
        dump_json_atomic(payload, CANON_ART)
    art_sha = sha256_file(args.out)
    logline(f"ARTIFACT {args.out} sha={art_sha} "
            f"canon={CANON_ART if not smoke else '-'}")
    tlog("artifacts_done")
    logline(f"ARTIFACT_SHA {art_sha} report={rep_path} report_task={REPORT_PATH_TASK} "
            f"claim={claim_path} log_copy={CANON_LOG if not smoke else '-'}")
    STATUS["status"] = "ok"
    logline(MARKER)
    if not smoke:
        with open(args.log, encoding="utf-8") as f, open(CANON_LOG, "w", encoding="utf-8") as g:
            g.write(f.read())
    mlog({"finished_at": finished, "status": "ok", "closure": closure, "q1": disk["q1"],
          "q2": disk["q2"], "q5": q5, "q6": q6_label, "n_forwards": int(n_fwd["n"]),
          "n_fwd_est": est["total"], "md5_log": md5_bytes,
          "n_prim": len(prim), "empty_S_plus_total": int(empty_total),
          "duration_s": round(time.time() - T0, 1)})
    if RUN is not None:
        try:
            RUN.finish()
        except Exception:                                        # noqa: BLE001
            pass
    return 0


def trackio_finalize():
    if RUN is None:
        return
    try:
        RUN.log({"finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                 "status": STATUS["status"],
                 "duration_s": round(time.time() - T0, 1)}, step=time.time() - T0)
        RUN.finish()
    except Exception:                                            # noqa: BLE001
        pass


if __name__ == "__main__":
    try:
        main()
    finally:
        trackio_finalize()
