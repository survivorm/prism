#!/usr/bin/env python
"""AT8_4 r2 — ревизия МАШИНЫ (disk-only).

Машина at8_4-r2 (TZ docs/dynamic/TZ_AT8_4_r2.md):
  * окно шва W=[1,8] (CE) — закрывает дыру «V1 не тестируется (4 позиции < 8)»;
  * induction-клетка IND (CE внутри блока, повторы rep>=1) — квалификатор ветки 5;
  * margin — ТО ЖЕ правило §4.4 r1.5 (max(0.05, |S-null|)), применённое к новым окнам;
  * KL — только V1..V4 (margin_KL(W)=1.05 нат > любых эффектов; KL-нуль для новых
    окон отсутствует в сторе — AT8_4b).

Стор НЕ перепускается, модель не поднимается. Провенанс: store_sha256 и
claim_r3_sha256 сверяются с пинами; S-null/S-pos пересчитываются и assert-ятся
против claim r3; verdict_r15 пересчитывается из того же стора и обязан совпасть
с опубликованным LONG_RANGE_GENERIC.

Использование:
    AT8_4_r2_reanalyze.py --calib      калибровка машины r2 на синтетике
    AT8_4_r2_reanalyze.py --reanalyze  диск-реанализ -> claim r2
"""
import atexit
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

# ----------------------------- провенанс-пины (TZ §«Статус») -----------------------------
STORE = os.path.join(ROOT, "results", "AT8", "AT8_4_store.json")
STORE_SHA = "1278d40bab386e84d996b7e7d9975cff35fa9e87923d51ea90bbeb1b1a425fea"
CLAIM_R3 = os.path.join(ROOT, "results", "AT8", "AT8_4_LOOP_FUNCTIONAL_r3.json")
CLAIM_R3_SHA = "45b2f7f947626172c03248801f017855d1bdefe96d74a97cff350c0b0844064d"
MARGINS_R15 = os.path.join(ROOT, "results", "AT8", "AT8_4_margins.json")
MARGINS_R15_SHA = "a8b65e44a1b578cdb930e9a8eb611fadf25b1ae3e9df724a0c9bf23b591aeda1"
TZ_R2 = os.path.join(ROOT, "docs", "dynamic", "TZ_AT8_4_r2.md")

OUT_CLAIM = os.path.join(ROOT, "results", "AT8", "AT8_4_r2_REANALYSIS.json")
OUT_MARGINS = os.path.join(ROOT, "results", "AT8", "AT8_4_r2_margins.json")
OUT_CALIB = os.path.join(ROOT, "results", "AT8", "AT8_4_r2_machine_calibration.json")
OUT_MANIFEST = os.path.join(ROOT, "results", "AT8", "AT8_4_r2_manifest.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_4_r2_reanalyze.log")

REVISION = "r2"
MACHINE = "at8_4-r2"
MACHINE_SUBREVISION = 2.1  # r2.1: реализация приведена к TZ §5.2 по ревью
                            # (R1 ветка 4 с ind_p2, R2 ветка 7; правило решения
                            #  НЕ менялось — см. TZ_AT8_4_r2.md §9)
DONE_MARKER = "AT8_4_R2_DONE"
SEED = 0

ALPHA = 0.05
DOSES = [2, 4, 8, 16]
N_WIN = 8
# V1..V4 — окна r1.5 (не меняются); W — новое окно шва (TZ r2 §2.1)
WINDOWS = [("V1", 0, 3), ("V2", 4, 15), ("V3", 16, 63), ("V4", 64, None),
           ("W", 1, 8)]
WIN_R15 = ["V1", "V2", "V3", "V4"]      # KL тестируется только здесь
WIN_234 = ["V2", "V3", "V4"]
WIN_234W = ["V2", "V3", "V4", "W"]
OBS = WIN_R15 + ["W"]
IND_DOSES = [8, 16]
PAIR_NAMES = ["loop_text", "loop_P2", "loop_shuf"]
CTRL_NAMES = ["loop_ctrl", "text_ctrl"]
MARGIN_CE0 = 0.05
MARGIN_KL0 = 0.02
SNULL_MAX_SIG = 1          # TZ r1.5 §6.2 (r1.4-правило: только CE-клетки)
LODO_RAW_K = 18            # 18/24 == p_sign<0.05 при n=24 (TZ §4.1); используется в exec_rules.lodo
CSPOS = (1, 71)            # TZ r1.5 п.1

_TR = {"active": False}


def logline(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(o):
    """json-safe: numpy -> python, NaN/inf -> None (TZ §: артефакт != stdout)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return x if math.isfinite(x) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ----------------------------- статистика (копия AT8_4.py, sha 61bc444d) ---------------


def sign_test_p(k_pos, k_neg):
    """Точный двусторонний знаковый тест, метод упорядочения вероятностей
    (ТЗ r1.5 §4.1; 23/32 -> 0.0201, 25/32 -> 0.0021, 24/32 -> 0.0070)."""
    n = k_pos + k_neg
    if n == 0:
        return 1.0
    k_obs = min(k_pos, k_neg)
    pk = math.comb(n, k_obs)
    return sum(math.comb(n, j) for j in range(n + 1)
               if math.comb(n, j) <= pk) / (2 ** n)


def holm_pass(pvals, m_total):
    """Holm step-down; None (мёртвая клетка) входит в m как непрошедшая."""
    items = sorted([(float("inf") if p is None else float(p), c)
                    for c, p in pvals.items()])
    passed = set()
    for i, (p, c) in enumerate(items):
        if p == float("inf"):
            continue
        if p <= ALPHA / (m_total - i):
            passed.add(c)
    return passed


def boot_ci(vals, B=20000, seed=SEED):
    if not vals:
        return [None, None]
    v = np.asarray([float(x) for x in vals], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cell_stats(vals, wilcoxon=False):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return dict(n=0, k_pos=0, k_neg=0, mean=None, median=None,
                    p_sign=None, wilcoxon_p=None)
    out = dict(n=int(v.size), k_pos=int((v > 0).sum()),
               k_neg=int((v < 0).sum()), mean=float(v.mean()),
               median=float(np.median(v)),
               p_sign=sign_test_p(int((v > 0).sum()), int((v < 0).sum())),
               wilcoxon_p=None)
    if wilcoxon and v.size >= 8 and np.any(v != 0):
        try:
            from scipy.stats import wilcoxon as _w
            out["wilcoxon_p"] = float(_w(v, zero_method="wilcox").pvalue)
        except Exception:       # noqa: BLE001 — вторичный критерий, не гейт
            out["wilcoxon_p"] = None
    return out


def _check_sign_thresholds():
    checks = [(sign_test_p(23, 9), 0.0201, 5e-4),
              (sign_test_p(25, 7), 0.0021, 2e-4),
              (sign_test_p(24, 8), 0.0070, 2e-4),
              (sign_test_p(18, 6), 0.0227, 5e-4)]
    for got, want, tol in checks:
        assert abs(got - want) <= tol, \
            f"sign-test: got {got} != TZ {want} (tol {tol}) — стоп"
    logline(f"sign-test: пороги сверены (23/32={sign_test_p(23, 9):.4f}, "
            f"24/32={sign_test_p(24, 8):.4f}, 25/32={sign_test_p(25, 7):.4f}, "
            f"18/24={sign_test_p(18, 6):.4f})")


def _check_holm_thresholds():
    """Holm-16: 25/32 pass, 24/32 fail; Holm-4: 24/32 pass, 23/32 fail;
    Holm-2: 23/32 pass, 22/32 fail (двусторонний знаковый тест)."""
    for m_total, k_pass, k_fail in ((16, 25, 24), (4, 24, 23), (2, 23, 22)):
        cells = {f"c{i}": None for i in range(m_total)}
        cells["c0"] = sign_test_p(k_pass, 32 - k_pass)
        assert "c0" in holm_pass(cells, m_total), \
            f"Holm-{m_total}: p({k_pass}/32) должна проходить"
        cells["c0"] = sign_test_p(k_fail, 32 - k_fail)
        assert "c0" not in holm_pass(cells, m_total), \
            f"Holm-{m_total}: p({k_fail}/32) не должна проходить"
    logline("holm: пороги сверены (m=16/4/2; 25-24, 24-23, 23-22)")


def _check_windows():
    assert [w[1] for w in WINDOWS] == [0, 4, 16, 64, 1], "окна: порядок/границы"
    w = [d for d in range(1, 9)]
    assert len(w) == N_WIN, "W=[1,8] должна давать 8 позиций"
    assert set(w) & set(range(4, 16)) == set(range(4, 9)), "W ∩ V2 = {4..8}"
    logline(f"windows: V1..V4 + W=[1,8] ({len(w)} позиций, пересечение с V2 = 5)")


# ----------------------------- загрузка стора (с пинами) -----------------------------


def load_store():
    got = sha256_file(STORE)
    assert got == STORE_SHA, f"store sha {got} != пин {STORE_SHA} — STOP"
    got_c = sha256_file(CLAIM_R3)
    assert got_c == CLAIM_R3_SHA, f"claim r3 sha {got_c} != пин — STOP"
    got_m = sha256_file(MARGINS_R15)
    assert got_m == MARGINS_R15_SHA, f"margins r1.5 sha {got_m} != пин — STOP"
    S = json.load(open(STORE))
    C = json.load(open(CLAIM_R3))
    logline(f"prov: store {got[:12]} claim_r3 {got_c[:12]} margins {got_m[:12]}")
    return S, C


def L_of(tag, n):
    """Длина блока (TZ r1.5 §2): ctrl=0, self(8)=144, остальное 9n."""
    if tag == "ctrl":
        return 0
    if tag == "self":
        return 144
    return 9 * n


def wpos(lo, hi, D, metric):
    """Доступные d окна: CE определён на p <= Tc-2 => d <= D-1; KL — d <= D."""
    hi_eff = (D - 1) if metric == "CE" else D
    hi_eff = hi_eff if hi is None else min(hi, hi_eff)
    return [] if hi_eff < lo else list(range(lo, hi_eff + 1))


def _ce(S, name, tag, n):
    return S["conds_ce"][f"{name}|primary|{tag}|{0 if tag == 'ctrl' else n}"]


def _kl(S, a, b, n, name):
    return S["kl"].get(f"{a}-{b}|{n}|{name}|primary")


def pair_window(S, docs, a, b, n, metric, lo, hi):
    """Per-doc значения клетки в окне [lo,hi] (TZ §2.1, §3: среднее по d)."""
    out = []
    La, Lb = L_of(a, n), L_of(b, n)
    for name, d in docs.items():
        ds = wpos(lo, hi, d["D"], metric)
        if not ds:
            out.append(None)
            continue
        if metric == "CE":
            ca, cb = _ce(S, name, a, n), _ce(S, name, b, n)
            out.append(float(np.mean([ca[d["cut"] + La + x] - cb[d["cut"] + Lb + x]
                                      for x in ds])))
        else:
            arr = _kl(S, a, b, n, name)
            out.append(None if arr is None else
                       float(np.mean([arr[x] for x in ds])))
    return out


def pair_ind(S, docs, a, b, n):
    """IND: CE внутри блока на повторах rep>=1 (TZ r2 §2.2), CE-only."""
    out = []
    L = L_of(a, n)
    assert L == L_of(b, n), "IND: длины блоков пары обязаны совпадать"
    idx = [9 * r + k for r in range(1, n) for k in range(9)]
    for name, d in docs.items():
        ca, cb = _ce(S, name, a, n), _ce(S, name, b, n)
        base = d["cut"]
        if base + max(idx) >= min(len(ca), len(cb)) or max(idx) >= L:
            out.append(None)
            continue
        out.append(float(np.mean([ca[base + i] - cb[base + i] for i in idx])))
    return out


# ----------------------------- S-null, margins, гейты -----------------------------


def compute_snull(S, docs):
    snull = {}
    for V, lo, hi in WINDOWS:
        for n in DOSES:
            snull[f"{V}|{n}"] = dict(
                ce=pair_window(S, docs, "text", "textB", n, "CE", lo, hi),
                kl=pair_window(S, docs, "text", "textB", n, "KL", lo, hi)
                if V in WIN_R15 else [None] * len(docs))
    for n in IND_DOSES:
        snull[f"IND|{n}"] = dict(ce=pair_ind(S, docs, "text", "textB", n),
                                 kl=[None] * len(docs))
    return snull


def compute_margins(snull):
    margins = {}
    for V, _, _ in WINDOWS:
        mces = [abs(cell_stats(snull[f"{V}|{n}"]["ce"])["mean"]) for n in DOSES
                if cell_stats(snull[f"{V}|{n}"]["ce"])["mean"] is not None]
        assert mces, f"margins: нет S-null CE для {V} — стоп"
        if V in WIN_R15:
            mkls = [abs(cell_stats(snull[f"{V}|{n}"]["kl"])["mean"]) for n in DOSES
                    if cell_stats(snull[f"{V}|{n}"]["kl"])["mean"] is not None]
            assert mkls, f"margins: нет S-null KL для {V} — стоп"
            margin_kl = max(MARGIN_KL0, max(mkls))
        else:
            margin_kl = None   # KL в новых окнах не тестируется (TZ r2 §4.3)
        margins[V] = dict(margin_ce=max(MARGIN_CE0, max(mces)), margin_kl=margin_kl)
    mces = [abs(cell_stats(snull[f"IND|{n}"]["ce"])["mean"]) for n in IND_DOSES
            if cell_stats(snull[f"IND|{n}"]["ce"])["mean"] is not None]
    assert mces, "margins: нет S-null CE для IND — стоп"
    margins["IND"] = dict(margin_ce=max(MARGIN_CE0, max(mces)), margin_kl=None)
    return margins


def check_snull_against_claim(C, snull):
    """S-null r1.5: 12 CE-клеток V2..V4 x 4 дозы; сверка n_sig_ce с claim r3."""
    n_sig = 0
    for V in WIN_234:
        for n in DOSES:
            s = cell_stats(snull[f"{V}|{n}"]["ce"])
            if max(s["k_pos"], s["k_neg"]) >= 23 and s["p_sign"] < ALPHA:
                n_sig += 1
    want = C["s_null_check"]["n_sig_ce"]
    assert n_sig == want, f"S-null: n_sig_ce {n_sig} != claim {want} — STOP"
    ok = n_sig <= SNULL_MAX_SIG
    logline(f"S-null: n_sig_ce={n_sig} (claim {want}) ok={ok}")
    return dict(n_sig_ce=n_sig, claim_n_sig_ce=want, max_sig=SNULL_MAX_SIG,
                ok=bool(ok))


def check_spos_against_claim(S, docs, C):
    """S-pos по r1.5: CSPOS=[1,71], k_neg>=23/32 и dMeanCE<=-0.5; сверка с claim."""
    vals = pair_window(S, docs, "self", "ctrl", 8, "CE", CSPOS[0], CSPOS[1])
    s = cell_stats(vals)
    want = C["s_pos"]["ce_cspos"]
    assert s["k_neg"] == want["k_neg"], f"S-pos: k_neg {s['k_neg']} != claim"
    assert abs(s["mean"] - want["mean"]) < 1e-9, f"S-pos: mean {s['mean']} != claim"
    ok = (s["k_neg"] >= 23) and (s["mean"] <= -0.5)
    logline(f"S-pos(CSPOS): k_neg={s['k_neg']}/32 mean={s['mean']:.4f} ok={ok}")
    return dict(ce_cspos={k: s[k] for k in ("n", "k_pos", "k_neg", "mean", "p_sign")},
                claim_ce_cspos={k: want[k] for k in ("n", "k_pos", "k_neg", "mean",
                                                     "p_sign")}, ok=bool(ok))


def check_s2(S, docs):
    """S2: полнота стора (TZ §7): 976 условий; ce длины Tc-1; no-NaN."""
    n_exp = 28 * len(docs) + 80
    assert len(S["conds_ce"]) == n_exp, \
        f"S2: {len(S['conds_ce'])} условий != {n_exp} — стоп"
    for key, ce in S["conds_ce"].items():
        name, cut, tag, n = key.split("|")
        Tc = docs[name]["T"] + L_of(tag, int(n))
        assert len(ce) == Tc - 1, f"S2: {key}: len(ce)={len(ce)} != Tc-1={Tc - 1}"
        assert all(math.isfinite(float(x)) for x in ce), f"S2: {key}: NaN/inf"
    logline(f"S2: {len(S['conds_ce'])} условий, длины и no-NaN — ok")
    return dict(n_cond=len(S["conds_ce"]), n_exp=n_exp, lengths_ok=True,
                nan_free=True)


# ----------------------------- контрасты -----------------------------


def build_cells(S, docs, margins, with_ci=True):
    """Клетки пар: CE для V1..V4,W,IND; KL только V1..V4."""
    fams = {"loop_P2": ("loop", "P2"), "loop_shuf": ("loop", "shuf"),
            "loop_text": ("loop", "text"), "loop_ctrl": ("loop", "ctrl"),
            "text_ctrl": ("text", "ctrl")}
    cells = {}
    for pname, (a, b) in fams.items():
        fam = {}
        for n in DOSES:
            for V, lo, hi in WINDOWS:
                # TZ §3 (r1.5, не меняется): окно тестируется только при >= N=8
                # позиций; V1 ([0,3] = 4 позиции) -> клетка-дескриптор (tested=False)
                tested = all(len(wpos(lo, hi, d["D"], "CE")) >= N_WIN
                             for d in docs.values())
                ce = pair_window(S, docs, a, b, n, "CE", lo, hi)
                kl = (pair_window(S, docs, a, b, n, "KL", lo, hi)
                      if V in WIN_R15 else [None] * len(docs))
                cs, ks = cell_stats(ce, wilcoxon=True), cell_stats(kl)
                mce = margins[V]["margin_ce"]
                mkl = margins[V].get("margin_kl")
                ce_pass = (tested and cs["p_sign"] is not None
                           and cs["p_sign"] < ALPHA and cs["mean"] is not None
                           and cs["mean"] < 0.0 and abs(cs["mean"]) >= mce)
                kl_pass = (tested and ks["p_sign"] is not None
                           and ks["p_sign"] < ALPHA and ks["mean"] is not None
                           and mkl is not None and abs(ks["mean"]) >= mkl)
                fam[f"{n}|{V}"] = dict(
                    tested=bool(tested), dose=n, window=V,
                    ce={k: cs[k] for k in ("n", "k_pos", "k_neg", "mean",
                                           "median", "p_sign", "wilcoxon_p")},
                    ce_ci=boot_ci([x for x in ce if x is not None]) if with_ci
                    else None,
                    kl={k: ks[k] for k in ("n", "k_pos", "k_neg", "mean",
                                           "median", "p_sign")} if mkl is not None
                    else None,
                    kl_ci=(boot_ci([x for x in kl if x is not None])
                           if (mkl is not None and with_ci) else None),
                    margin_ce=mce, margin_kl=mkl,
                    ce_pass=ce_pass, kl_pass=kl_pass, raw_pass=ce_pass or kl_pass,
                    testable_n_pos=sorted({len(wpos(lo, hi, d["D"], "CE"))
                                           for d in docs.values()}))
        # IND — CE-only, дозы {8,16}, только для трёх пар (TZ r2 §5.1)
        if (a, b) in (("loop", "shuf"), ("loop", "P2"), ("loop", "text")):
            for n in IND_DOSES:
                ce = pair_ind(S, docs, a, b, n)
                cs = cell_stats(ce, wilcoxon=True)
                mce = margins["IND"]["margin_ce"]
                ce_pass = (cs["p_sign"] is not None and cs["p_sign"] < ALPHA
                           and cs["mean"] is not None and cs["mean"] < 0.0
                           and abs(cs["mean"]) >= mce)
                fam[f"{n}|IND"] = dict(
                    tested=True, dose=n, window="IND",
                    ce={k: cs[k] for k in ("n", "k_pos", "k_neg", "mean",
                                           "median", "p_sign", "wilcoxon_p")},
                    ce_ci=boot_ci([x for x in ce if x is not None]) if with_ci
                    else None,
                    kl=None, kl_ci=None, margin_ce=mce, margin_kl=None,
                    ce_pass=ce_pass, kl_pass=False, raw_pass=ce_pass,
                    n_pos=9 * (n - 1))  # R11: единый тип (у окон — список по докам)
        cells[pname] = fam
    return cells


def build_holm(cells):
    """Holm внутри семейств: Q3 (V1..V4 x дозы) = 16, Q3W (W x дозы) = 4,
    Q3I (IND x {8,16}) = 2. CE и KL — раздельно, KL только V1..V4 (TZ r2 §5.1)."""
    holm = {}
    for pname, fam in cells.items():
        out = {}
        for tag, cards, m_total in (("Q3", [f"{n}|{V}" for V in WIN_R15
                                            for n in DOSES], 16),
                                    ("Q3W", [f"{n}|W" for n in DOSES], 4),
                                    ("Q3I", [f"{n}|IND" for n in IND_DOSES], 2)):
            if tag == "Q3I" and pname not in PAIR_NAMES:
                continue
            keys = [c for c in cards if c in fam]
            if not keys:
                continue
            for ch in ("ce", "kl"):
                pv = {}
                for c in keys:
                    cell = fam[c]
                    if cell.get(ch) is None:
                        pv[c] = None
                        continue
                    pv[c] = cell[ch]["p_sign"] if cell.get("tested") else None
                hp = holm_pass(pv, m_total)
                for c in keys:
                    hk = f"holm_{ch}_{tag}"
                    fam[c][hk] = bool(c in hp)
                    fam[c][f"pass_{ch}_{tag}"] = bool(
                        c in hp and fam[c][f"{ch}_pass"])
        out["families"] = (["Q3(16)", "Q3W(4)", "Q3I(2)"] if pname in PAIR_NAMES
                           else ["Q3(16)", "Q3W(4)"])
        out["m_total"] = ({"Q3": 16, "Q3W": 4, "Q3I": 2} if pname in PAIR_NAMES
                          else {"Q3": 16, "Q3W": 4})
        # M4: не декларация, а фактический список прошедших клеток (как в r3)
        out["passed_ce_Q3"] = sorted(c for c in fam if fam[c].get("pass_ce_Q3"))
        out["passed_ce_Q3W"] = sorted(c for c in fam if fam[c].get("pass_ce_Q3W"))
        out["passed_ce_Q3I"] = sorted(c for c in fam if fam[c].get("pass_ce_Q3I"))
        out["passed_kl_Q3"] = sorted(c for c in fam if fam[c].get("pass_kl_Q3"))
        holm[pname] = out
    return holm


def pass_maps(cells, hmode):
    """pair_pass[пары][V] -> (ce,kl) по выбранному режиму: 'raw' | 'holm'."""
    res = {}
    for pname in PAIR_NAMES + CTRL_NAMES:
        d = {}
        for V in OBS + ["IND"]:
            okce = okkl = False
            for c, cell in cells[pname].items():
                if cell.get("window") != V or not cell.get("tested"):
                    continue
                if hmode == "raw":
                    okce = okce or bool(cell["ce_pass"])
                    okkl = okkl or bool(cell["kl_pass"])
                else:
                    okce = okce or bool(cell.get("pass_ce_Q3I" if V == "IND"
                                                 else "pass_ce_Q3W" if V == "W"
                                                 else "pass_ce_Q3"))
                    okkl = okkl or bool(cell.get("pass_kl_Q3"))
            d[V] = (bool(okce), bool(okkl))
        res[pname] = d
    return res


# ----------------------------- машина r2 -----------------------------


def machine_r2(pair_pass, controls, holm_pair_pass, holm_ctrl_pass,
               strict_window=True, all_nan=False):
    """TZ r2 §5.2. pair_pass — raw (ветки 2/3 и LODO); holm_* — после Holm и
    margin (ветки 4/5/6). strict_window: ветка 5a требует СОВПАДЕНИЯ окна
    loop_text и пары специфичности (как r1.5); False — любое окно (TZ r2 §5.2a,
    «разные профили затухания»); публикуются оба варианта.
    Возвращает (verdict, info)."""
    if all_nan:
        return "INCONCLUSIVE", {"reason": "degenerate: все клетки NaN"}
    if not (controls["s_pos"] and controls["s_cal"] and controls["s_null"]):
        bad = [k for k in ("s_pos", "s_cal", "s_null") if not controls[k]]
        return "INCONCLUSIVE", {"reason": "контроль(и) не пройдены: " + ",".join(bad)}

    def anyw(pr, ws):
        return any(any(pr.get(V, (False, False))) for V in ws)

    # ветка 2: NO_EFFECT — ни одна пара ни в одном окне OBS ∪ {IND}
    if not any(anyw(pair_pass[p], OBS + ["IND"]) for p in PAIR_NAMES):
        return "NO_EFFECT", {}
    # ветка 3: SEAM_ONLY — все три пары только в V1
    if all(anyw(pair_pass[p], ["V1"]) and not anyw(pair_pass[p], WIN_234W + ["IND"])
           for p in PAIR_NAMES):
        return "SEAM_ONLY", {}
    hp = holm_pair_pass
    lt_h = [V for V in WIN_234 if any(hp.get("loop_text", {}).get(V, (False, False)))]
    # окна loop_text для проверки «того же окна» в ветке 5a: V2..V4 ∪ {W}
    lt_all = [V for V in WIN_234W
              if any(hp.get("loop_text", {}).get(V, (False, False)))]
    if lt_h:
        p2_h = [V for V in WIN_234W if any(hp.get("loop_P2", {}).get(V, (False, False)))]
        sh_h = [V for V in WIN_234W if any(hp.get("loop_shuf", {}).get(V, (False, False)))]
        ind_sh = bool(any(hp.get("loop_shuf", {}).get("IND", (False, False))))
        ind_p2 = bool(any(hp.get("loop_P2", {}).get("IND", (False, False))))
        # ветка 4: LONG_RANGE_GENERIC (ни P2, ни shuf ни в одном окне, включая IND;
        # R1 ревью: проход matched-контроля loop-P2 в IND блокирует ветку 4 —
        # по TZ §5.2п.5 такой проход трактуется в пользу 5a)
        if not p2_h and not sh_h and not ind_sh and not ind_p2:
            return "LONG_RANGE_GENERIC", {"loop_text_holm_windows": lt_h,
                                          "loop_P2_holm_windows": p2_h,
                                          "loop_shuf_holm_windows": sh_h,
                                          "loop_shuf_ind_pass": ind_sh,
                                          "loop_P2_ind_pass": ind_p2}
        # ветка 5: LOOP_SPECIFIC
        same_win = sorted(set(lt_all) & set(p2_h + sh_h))
        spec_win = same_win if strict_window else same_win or sorted(
            set(p2_h + sh_h))
        if spec_win:
            return "LOOP_SPECIFIC", {"basis": "seam_window",
                                     "window": spec_win,
                                     "window_rule": ("same_window" if same_win
                                                     else "any_window"),
                                     "strict_window": bool(strict_window),
                                     "loop_text_holm_windows": lt_h,
                                     "loop_P2_holm_windows": p2_h,
                                     "loop_shuf_holm_windows": sh_h}
        if ind_sh:
            return "LOOP_SPECIFIC", {"basis": "induction",
                                     "loop_text_holm_windows": lt_h,
                                     "loop_ind_shuf": True,
                                     "note": "IND — механический контроль "
                                             "(копирование порядка), long-range "
                                             "подтверждён loop_text в V2..V4"}
        # пары проходят, но не в одном окне и не в IND -> дыра
        return "NOT_RESOLVED", {"reason": "пары проходят в разных окнах",
                                "loop_text_holm_windows": lt_h,
                                "loop_P2_holm_windows": p2_h,
                                "loop_shuf_holm_windows": sh_h}
    # ветка 6: GENERIC_INSERTION_FOOTPRINT
    g = {k: [V for V in WIN_234W
             if any(holm_ctrl_pass.get(k, {}).get(V, (False, False)))]
         for k in CTRL_NAMES}
    if any(g.values()):
        return "GENERIC_INSERTION_FOOTPRINT", g
    return "NOT_RESOLVED", {"note": "ни одна ветка не выполнена (включая «дыру»)"}


def add_doses(vinfo, cells, pairs=("loop_P2", "loop_shuf")):
    """R11: публиковать не только окна, но и дозы, где прошла пара
    специфичности (TZ §5.2п.5 «список окон/доз»)."""
    if not isinstance(vinfo, dict):
        return vinfo
    wins = vinfo.get("window") or []
    if not wins:
        return vinfo
    wd, td = {}, {}
    for V in wins:
        ds, tds = [], []
        for p in pairs:
            for c, cell in cells.get(p, {}).items():
                if cell.get("window") != V:
                    continue
                n = int(c.split("|")[0])
                if cell.get("pass_ce_Q3" if V not in ("W", "IND")
                            else "pass_ce_Q3I" if V == "IND"
                            else "pass_ce_Q3W"):
                    ds.append(n)
                if cell.get("ce_pass"):
                    tds.append(n)
        wd[V] = sorted(set(ds))
        td[V] = sorted(set(tds))
    vinfo = dict(vinfo)
    vinfo["window_doses_holm"] = wd
    vinfo["window_doses_raw"] = td
    return vinfo


def apply_domain_dependent(verdict, vinfo, lodo, loose=False):
    """Ветка 7 (TZ §5.2п.7): если вердикт меняется при leave-one-domain-out —
    публикуется DOMAIN_DEPENDENT с базовым вердиктом (как r1.5, AT8_4.py:1160)."""
    key = "verdict_loose" if loose else "verdict"
    dep = any(v[key] != verdict for v in lodo.values())
    if not dep:
        return verdict, vinfo, False
    info = dict(vinfo) if isinstance(vinfo, dict) else {}
    info["base_verdict"] = verdict
    info["lodo"] = {k: v[key] for k, v in lodo.items()}
    info["note"] = ("вердикт меняется при leave-one-domain-out — публикуется "
                    "вместе с базовым (TZ §5.2п.7)")
    return "DOMAIN_DEPENDENT", info, True


def machine_r15(pair_pass, controls, holm_pair_pass, holm_ctrl_pass,
                all_nan=False):
    """Пересчёт правил r1.5 (TZ_AT8_4.md §5, патч r1.5) — для сверки с claim r3."""
    if all_nan:
        return "INCONCLUSIVE", {"reason": "degenerate: все клетки NaN"}
    if not (controls["s_pos"] and controls["s_cal"] and controls["s_null"]):
        bad = [k for k in ("s_pos", "s_cal", "s_null") if not controls[k]]
        return "INCONCLUSIVE", {"reason": "контроль(и) не пройдены: " + ",".join(bad)}

    def anyw(pr, ws):
        return any(any(pr.get(V, (False, False))) for V in ws)

    if not any(anyw(pair_pass[p], WIN_R15) for p in PAIR_NAMES):
        return "NO_EFFECT", {}
    if all(anyw(pair_pass[p], ["V1"]) and not anyw(pair_pass[p], WIN_234)
           for p in PAIR_NAMES):
        return "SEAM_ONLY", {}
    lt_h = [V for V in WIN_234
            if any(holm_pair_pass.get("loop_text", {}).get(V, (False, False)))]
    if lt_h:
        p2_h = [V for V in WIN_234
                if any(holm_pair_pass.get("loop_P2", {}).get(V, (False, False)))]
        sh_h = [V for V in WIN_234
                if any(holm_pair_pass.get("loop_shuf", {}).get(V, (False, False)))]
        if not p2_h and not sh_h:
            return "LONG_RANGE_GENERIC", {"loop_text_holm_windows": lt_h}
        if any(V in lt_h for V in (set(p2_h) | set(sh_h))):
            return "LOOP_SPECIFIC", {"loop_text_holm_windows": lt_h,
                                     "loop_P2_holm_windows": p2_h,
                                     "loop_shuf_holm_windows": sh_h}
    g = {k: [V for V in WIN_234
             if any(holm_ctrl_pass.get(k, {}).get(V, (False, False)))]
         for k in CTRL_NAMES}
    if any(g.values()):
        return "GENERIC_INSERTION_FOOTPRINT", g
    return "NOT_RESOLVED", {"note": "ни одна ветка не выполнена (включая «дыру»)"}


# ----------------------------- калибровка машины r2 -----------------------------


def run_calibration():
    _check_sign_thresholds()
    _check_holm_thresholds()
    _check_windows()
    T, F = (True, False), (False, False)
    OKC = {"s_pos": True, "s_cal": True, "s_null": True}

    def mk(**kw):
        out = {}
        for p in PAIR_NAMES + CTRL_NAMES:
            out[p] = {V: F for V in OBS + ["IND"]}
        for p, d in kw.items():
            out[p].update(d)
        return out

    scenarios = [
        dict(name="null", raw=mk(), holm=mk(), ctrl=mk(), controls=OKC,
             expect="NO_EFFECT", expect_loose="NO_EFFECT",
             note="нулевой стор -> NO_EFFECT"),
        dict(name="long_range_generic",
             raw=mk(loop_text={"V2": T, "V3": T}),
             holm=mk(loop_text={"V2": T, "V3": T}), ctrl=mk(), controls=OKC,
             expect="LONG_RANGE_GENERIC", expect_loose="LONG_RANGE_GENERIC",
             note="только loop_text в V2..V4 -> LONG_RANGE_GENERIC"),
        dict(name="loop_specific_seam_window",
             raw=mk(loop_text={"V2": T, "W": T}, loop_shuf={"W": T}),
             holm=mk(loop_text={"V2": T, "W": T}, loop_shuf={"W": T}),
             ctrl=mk(), controls=OKC,
             expect="LOOP_SPECIFIC", expect_loose="LOOP_SPECIFIC",
             note="loop_shuf прошёл в W, loop_text тоже в W -> LOOP_SPECIFIC "
                  "basis=seam_window (обе версии правила 5a)"),
        dict(name="loop_specific_induction",
             raw=mk(loop_text={"V2": T}, loop_shuf={"IND": T}),
             holm=mk(loop_text={"V2": T}, loop_shuf={"IND": T}),
             ctrl=mk(), controls=OKC,
             expect="LOOP_SPECIFIC", expect_loose="LOOP_SPECIFIC",
             note="loop_shuf только в IND -> LOOP_SPECIFIC basis=induction"),
        dict(name="generic_not_loop_specific",
             raw=mk(loop_text={"V2": T}, loop_shuf={"W": T}),
             holm=mk(loop_text={"V2": T}), ctrl=mk(), controls=OKC,
             expect="LONG_RANGE_GENERIC", expect_loose="LONG_RANGE_GENERIC",
             note="raw-проход loop_shuf не выжил Holm -> LONG_RANGE_GENERIC"),
        dict(name="hole_window_split",
             raw=mk(loop_text={"V2": T}, loop_P2={"V3": T}),
             holm=mk(loop_text={"V2": T}, loop_P2={"V3": T}),
             ctrl=mk(), controls=OKC,
             expect="NOT_RESOLVED", expect_loose="LOOP_SPECIFIC",
             note="пары в РАЗНЫХ окнах: strict -> NOT_RESOLVED (как r1.5), "
                  "loose -> LOOP_SPECIFIC (разные профили затухания)"),
        dict(name="hole_p2_ind",
             raw=mk(loop_text={"V2": T}, loop_P2={"IND": T}),
             holm=mk(loop_text={"V2": T}, loop_P2={"IND": T}),
             ctrl=mk(), controls=OKC,
             expect="NOT_RESOLVED", expect_loose="NOT_RESOLVED",
             note="R1: matched-контроль loop_P2 прошёл в IND -> ветка 4 НЕ должна "
                  "срабатывать (TZ §5.2п.4/п.5); окна пары специфичности нет -> "
                  "NOT_RESOLVED в обоих вариантах правила 5a"),
        dict(name="seam_only",
             raw=mk(loop_text={"V1": T}, loop_P2={"V1": T}, loop_shuf={"V1": T}),
             holm=mk(), ctrl=mk(), controls=OKC,
             expect="SEAM_ONLY", expect_loose="SEAM_ONLY",
             note="шов (только V1) -> SEAM_ONLY"),
        dict(name="generic_footprint",
             raw=mk(loop_text={"V2": T}), holm=mk(loop_ctrl={"W": T}),
             ctrl=mk(loop_ctrl={"W": T}), controls=OKC,
             expect="GENERIC_INSERTION_FOOTPRINT",
             expect_loose="GENERIC_INSERTION_FOOTPRINT",
             note="контраст с ctrl в W -> GENERIC_INSERTION_FOOTPRINT"),
        dict(name="inconclusive_s_pos", raw=mk(), holm=mk(), ctrl=mk(),
             controls={"s_pos": False, "s_cal": True, "s_null": True},
             expect="INCONCLUSIVE", expect_loose="INCONCLUSIVE",
             note="провал S-pos -> INCONCLUSIVE"),
        dict(name="inconclusive_all_nan", raw=None, holm=None, ctrl=None,
             controls=OKC, all_nan=True,
             expect="INCONCLUSIVE", expect_loose="INCONCLUSIVE",
             note="дегенеративный случай -> INCONCLUSIVE"),
    ]
    results, ok = [], True
    for sc in scenarios:
        got = {}
        infos = {}
        for tag, strict in (("strict", True), ("loose", False)):
            if sc.get("raw") is not None:
                v, info = machine_r2(sc["raw"], sc["controls"], sc["holm"],
                                     sc["holm"], strict_window=strict)
            else:
                v, info = machine_r2({}, sc["controls"], {}, {},
                                     strict_window=strict,
                                     all_nan=sc["all_nan"])
            got[tag] = v
            infos[tag] = _clean(info)
        exp = {"strict": sc["expect"], "loose": sc["expect_loose"]}
        good = got == exp
        ok = ok and good
        results.append(dict(name=sc["name"], expected=exp, got=got, ok=good,
                            info=infos, note=sc["note"]))
        logline(f"calib: {sc['name']}: expect {exp}, got {got} "
                f"{'OK' if good else 'FAIL'}")
    # R2: калибровка ветки 7 (DOMAIN_DEPENDENT) — пост-обработка по LODO
    lodo_scen = []
    base = "LOOP_SPECIFIC"
    for nm, lodo, exp, exp_loose in (
            ("lodo_all_same",
             {d: dict(n=24, verdict=base, verdict_loose=base)
              for d in ("chat", "code", "math", "wiki")},
             "LOOP_SPECIFIC", "LOOP_SPECIFIC"),
            ("lodo_one_differs",
             {"chat": dict(n=24, verdict="LONG_RANGE_GENERIC",
                           verdict_loose=base),
              "code": dict(n=24, verdict=base, verdict_loose=base),
              "math": dict(n=24, verdict=base, verdict_loose=base),
              "wiki": dict(n=24, verdict=base, verdict_loose=base)},
             "DOMAIN_DEPENDENT", "LOOP_SPECIFIC")):
        v_s, i_s, dep_s = apply_domain_dependent(base, {"basis": "x"}, lodo, False)
        v_l, i_l, dep_l = apply_domain_dependent(base, {"basis": "x"}, lodo, True)
        good = (v_s, v_l) == (exp, exp_loose)
        ok = ok and good
        lodo_scen.append(dict(name=nm, expected=dict(strict=exp, loose=exp_loose),
                              got=dict(strict=v_s, loose=v_l), ok=good,
                              domain_dependent=dict(strict=dep_s, loose=dep_l),
                              info=_clean({"strict": i_s, "loose": i_l})))
        logline(f"calib: {nm}: expect {(exp, exp_loose)}, got {(v_s, v_l)} "
                f"{'OK' if good else 'FAIL'}")
    art = dict(machine=MACHINE,
               machine_subrevision=MACHINE_SUBREVISION,
               lodo_scenarios=lodo_scen,
               tz="docs/dynamic/TZ_AT8_4_r2.md",
               tz_sha256=sha256_file(TZ_R2),
               rule="TZ r2 §5.2 (ветки 1-8, порядок фиксирован; basis=seam_window"
                    "|induction для ветки 5)",
               scenarios=results, all_pass=bool(ok),
               done_marker="AT8_4_R2_CALIB_DONE",
               created_at=datetime.now(timezone.utc).isoformat())
    dump_json_atomic(_clean(art), OUT_CALIB)
    logline(f"AT8_4_R2_CALIB_DONE all_pass={ok}")
    if not ok:
        raise SystemExit("калибровка машины r2: не все ветки — стоп (TZ r2 §5.2)")
    return art


# ----------------------------- trackio -----------------------------


def init_trackio(t0):
    try:
        import trackio
    except Exception as e:      # noqa: BLE001
        logline(f"trackio: недоступен ({e}) — прогон без трекинга")
        return None
    try:
        # имя run: ревизия машины + итерация прогона (trackio: повторный init
        # с тем же именем создаёт дубль — AGENTS.md; черновики r1..r2a/r2)
        run_tag = os.environ.get("AT8_4_R2_RUN_TAG", "r2b")
        trackio.init(project="prism", name=f"at8_4_r2_reanalyze_{run_tag}",
                     config=dict(device="cpu", model="none(disk-only)",
                                 log=LOG, md5=hashlib.md5(open(LOG, "rb").read()
                                                          ).hexdigest() if os.path.exists(LOG) else "",
                                 revision=REVISION, script_sha=sha256_file(__file__),
                                 seed=SEED, machine=MACHINE,
                                 machine_subrevision=MACHINE_SUBREVISION,
                                 store_sha256=STORE_SHA,
                                 claim_r3_sha256=CLAIM_R3_SHA,
                                 started_at=datetime.now(timezone.utc).isoformat()))
        _TR["active"] = True
        _TR["t0"] = t0
        trackio.log({"stage": "start", "stage_s": 0.0}, step=0)
        return trackio
    except Exception as e:      # noqa: BLE001
        logline(f"trackio: init упал ({e}) — прогон без трекинга")
        return None


def tstage(tr, t0, name):
    if tr is None:
        return
    try:
        tr.log({"stage": name, "stage_s": round(time.time() - t0, 1)},
               step=int(time.time() - t0))
    except Exception:           # noqa: BLE001
        pass


def finish_trackio(tr, t0, status):
    if tr is None:
        return
    try:
        tr.log({"status": status, "finished_at":
                datetime.now(timezone.utc).isoformat()},
               step=int(time.time() - t0))
        tr.finish()
    except Exception:           # noqa: BLE001
        pass


def _atexit_crash():
    if _TR["active"]:
        finish_trackio(_TR.get("tr"), _TR.get("t0", time.time()), "crash")


# ----------------------------- реанализ -----------------------------


def run_reanalyze():
    t0 = time.time()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    # R8: лог НЕ обнуляется здесь — его обнуляет лаунчер один раз, поэтому
    # строки --calib остаются в том же логе (TZ §7)
    logline(f"=== AT8_4 {REVISION} (machine {MACHINE}, subrevision "
            f"{MACHINE_SUBREVISION}) reanalyze start ===")
    logline(f"tz_r2 sha {sha256_file(TZ_R2)[:12]} script sha "
            f"{sha256_file(__file__)[:12]}")
    tr = init_trackio(t0)
    _TR["tr"], _TR["t0"] = tr, t0
    atexit.register(_atexit_crash)
    try:
        _check_sign_thresholds()
        _check_holm_thresholds()
        _check_windows()
        S, C = load_store()
        docs = S["docs"]
        names = list(docs.keys())
        assert len(names) == 32, "стор: ожидается 32 дока"
        s2 = check_s2(S, docs)
        tstage(tr, t0, "store")

        # ---------- S-null таблица ДО контрастов ----------
        snull = compute_snull(S, docs)
        margins = compute_margins(snull)
        s_null = check_snull_against_claim(C, snull)
        s_pos = check_spos_against_claim(S, docs, C)
        s_ind = {f"{n}": {k: cell_stats(snull[f"IND|{n}"]["ce"])[k]
                          for k in ("n", "k_pos", "k_neg", "mean", "p_sign")}
                 for n in IND_DOSES}
        logline("margins: " + ", ".join(
            f"{V}: CE {margins[V]['margin_ce']:.4f}"
            + (f" KL {margins[V]['margin_kl']:.4f}" if margins[V]['margin_kl'] else "")
            for V in OBS + ["IND"]))
        margins_art = dict(
            machine=MACHINE, rule="TZ §4.4 r1.5 (не меняется): margin_CE(V) = "
                                  "max(0.05, max_n |dMeanCE S-null(V)|); KL только "
                                  "V1..V4 (TZ r2 §4.3); маржи всех окон — ДО контрастов",
            snull_table={k: {"ce_stats": cell_stats(v["ce"]),
                             "kl_stats": cell_stats(v["kl"])}
                         for k, v in snull.items()},
            margins={V: margins[V] for V in OBS + ["IND"]},
            s_null_check=s_null, s_ind=s_ind,
            written_before_contrasts=True,
            created_at=datetime.now(timezone.utc).isoformat())
        dump_json_atomic(_clean(margins_art), OUT_MARGINS)
        tstage(tr, t0, "snull")
        tstage(tr, t0, "margins")

        # ---------- контрасты ----------
        cells = build_cells(S, docs, margins)
        holm_summary = build_holm(cells)  # R11: сводка семейств публикуется
        tstage(tr, t0, "cells")
        tstage(tr, t0, "holm")

        pair_raw = pass_maps(cells, "raw")
        pair_holm = pass_maps(cells, "holm")
        # ctrl-мапы для машины r2: holm_pass считается внутри pass_*
        ctrl_holm = {k: {V: pair_holm[k][V] for V in OBS + ["IND"]}
                     for k in CTRL_NAMES}

        # R6: наследуемые гейты читаются из claim r3 С ASSERT (TZ §6.3/§6.4)
        for g in ("s1", "s8", "s9"):
            assert str(C["gates"][g]).startswith("pass"), \
                f"claim r3 gates.{g} != pass — STOP"
        assert C["gates"]["s3"]["pool_n"] == len(docs), \
            "claim r3 gates.s3.pool_n != n_docs — STOP"
        assert C["gates"]["s6"]["ce_bit_identical"] == 1, \
            "claim r3 gates.s6.ce_bit_identical != 1 — STOP"
        for V in WIN_R15:
            assert C["s_cal"][V]["ok"] == 1, f"claim r3 s_cal.{V}.ok != 1 — STOP"
        # M2: дескрипторы r1.3/r1.4 обязаны присутствовать в claim r3 (иначе null)
        for k in ("verdict_r13", "verdict_r14"):
            assert C.get(k), f"claim r3 {k} отсутствует/пуст — STOP"
        assert C["s_null_check"]["n_sig_ce"] == 0, "claim r3 n_sig_ce != 0 — STOP"
        controls = dict(s_pos=bool(s_pos["ok"]),
                        s_cal=bool(all(C["s_cal"][V]["ok"] for V in WIN_R15)),
                        s_null=bool(s_null["ok"]))
        # R12: известная перегрузка KL-нуля r1.5 публикуется (KL остаётся V1..V4)
        s_null = dict(s_null)
        s_null["n_sig_kl_inherited"] = C["s_null_check"].get("n_sig_kl")
        s_null["note_kl"] = ("KL-нуль r1.5 давал n_sig_kl=12/12 (перегрузка); в r2 KL "
                             "тестируется только в V1..V4, CE и KL — раздельные "
                             "семейства (TZ r2 §5.1); ветка 6 на этом сторе "
                             "недостижима (lt_h != [])")
        # первичный — консервативный вариант 5a (то же окно, как r1.5)
        verdict, vinfo = machine_r2(pair_raw, controls, pair_holm, ctrl_holm,
                                    strict_window=True)
        verdict_loose, vinfo_loose = machine_r2(pair_raw, controls, pair_holm,
                                                ctrl_holm, strict_window=False)
        # пересчёт r1.5 из того же стора (duty: обязан совпасть с claim)
        hm_r15 = {}
        for pname in PAIR_NAMES + CTRL_NAMES:
            d = {}
            for V in WIN_R15:
                ok = False
                for c, cell in cells[pname].items():
                    if cell.get("window") != V:
                        continue
                    ok = ok or bool(cell.get("pass_ce_Q3"))
                d[V] = (ok, ok)
            hm_r15[pname] = d
        pr_r15 = {}
        for pname in PAIR_NAMES + CTRL_NAMES:
            d = {}
            for V in WIN_R15:
                okce = okkl = False
                for c, cell in cells[pname].items():
                    if cell.get("window") != V:
                        continue
                    okce = okce or bool(cell["ce_pass"])
                    okkl = okkl or bool(cell["kl_pass"])
                d[V] = (okce, okkl)
            pr_r15[pname] = d
        verdict_r15, vinfo_r15 = machine_r15(pr_r15, controls, hm_r15, hm_r15)
        assert verdict_r15 == C["verdict"], \
            f"r1.5-пересчёт {verdict_r15} != опубликованный {C['verdict']} — STOP"

        # ---------- LODO (знак + сырой порог; Holm/margin не пересчитываются) ----
        lodo = {}
        for dom in sorted({d["domain"] for d in docs.values()}):
            sub = {n: d for n, d in docs.items() if d["domain"] != dom}
            c_sub = build_cells(S, sub, margins, with_ci=False)
            pr = pass_maps(c_sub, "raw")
            v_s, _ = machine_r2(pr, controls, pr, pr, strict_window=True)
            v_l, _ = machine_r2(pr, controls, pr, pr, strict_window=False)
            lodo[dom] = dict(n=len(sub), verdict=v_s, verdict_loose=v_l)
        # ветка 7 (TZ §5.2п.7): расхождение LODO -> вердикт DOMAIN_DEPENDENT
        verdict_base, vinfo_base = verdict, vinfo
        verdict, vinfo, domain_dependent = apply_domain_dependent(
            verdict, vinfo, lodo, loose=False)
        verdict_loose, vinfo_loose, domain_dependent_loose = apply_domain_dependent(
            verdict_loose, vinfo_loose, lodo, loose=True)
        vinfo = add_doses(vinfo, cells)
        vinfo_loose = add_doses(vinfo_loose, cells)
        vinfo_base = add_doses(vinfo_base, cells)
        tstage(tr, t0, "lodo")
        tstage(tr, t0, "machine")

        # ---------- KL-репорт в W (R5: число для оговорки — из стора) ----------
        def kl_w(pair_a, pair_b, n, lo=1, hi=8):
            vals = []
            for nm, d in docs.items():
                arr = _kl(S, pair_a, pair_b, n, nm)
                if arr is None:
                    continue
                ds = [i for i in wpos(lo, hi, d["D"], "KL") if i < len(arr)]
                if ds:
                    vals.append(float(np.mean([arr[i] for i in ds])))
            return float(np.mean(vals)) if vals else None
        kl_report = dict(
            snull_kl_W={str(n): kl_w("text", "textB", n) for n in DOSES},
            loop_shuf_kl_W={str(n): kl_w("loop", "shuf", n) for n in DOSES},
            loop_text_kl_W={str(n): kl_w("loop", "text", n) for n in DOSES},
            note="report-only: KL-клетки W/IND в claim не тестируются (TZ r2 §4.3); "
                 "arr в сторе квантован до 1e-6 (R12: отсюда <=3.6e-8 vs r1.5)")
        kl_report["margin_kl_W"] = max(0.02, max(
            abs(v) for v in kl_report["snull_kl_W"].values() if v is not None))
        kl_report["max_dkl_loop_shuf_W"] = max(
            abs(v) for v in kl_report["loop_shuf_kl_W"].values() if v is not None)
        logline(f"KL(W) report: margin {kl_report['margin_kl_W']:.4f} vs "
                f"max dKL(loop-shuf) {kl_report['max_dkl_loop_shuf_W']:.4f}")

        # ---------- Q4-профиль (описательно, r1.5 + W-носитель) ----------
        q4 = {}
        for pname, (a, b) in {"loop_text": ("loop", "text"),
                              "loop_shuf": ("loop", "shuf")}.items():
            prof = {}
            for d in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16):
                vals = pair_window(S, docs, a, b, 16, "CE", d, d)
                prof[str(d)] = cell_stats(vals)["mean"]
            q4[pname] = dict(dose=16, per_d=prof)
        tstage(tr, t0, "verdict")

        exec_rules = dict(
            machine=MACHINE, machine_subrevision=MACHINE_SUBREVISION,
            pool_rule="store r3, 32 дока (все ключи стора в их порядке; порядок не "
                      "входит в средние); per-doc = mean по d окна "
                      "(TZ_AT8_4 r1.5 §3); D по доку (CE: d<=D-1, KL: d<=D)",
            windows={V: [lo, hi] for V, lo, hi in WINDOWS},
            window_W_note="W=[1,8]; V1 (4 позиции) не тестируется по §3 (N=8) — "
                          "первый тестируемый d в r1.5 = 4; W закрывает d=1..3",
            ind_rule="mean по i=9r+k (r=1..n-1, k=0..8) of ce_a[cut+i]-ce_b[cut+i]; "
                     "CE-only; дозы {8,16}; margin из S-null в той же геометрии",
            margins={V: margins[V] for V in OBS + ["IND"]},
            margin_rule="TZ §4.4 r1.5 (max(0.05,|S-null|) пооконно) — не менялось; "
                        "KL: только V1..V4 "
                        f"(margin_KL(W)={kl_report['margin_kl_W']:.4f} > max "
                        f"dMeanKL(loop-shuf,W)={kl_report['max_dkl_loop_shuf_W']:.4f}; "
                        "см. kl_report)",
            holm="Q3=16 (V1..V4 x 4 дозы), Q3W=4 (W x 4), Q3I=2 (IND x {8,16}); "
                 "CE и KL — раздельно",
            sign_test="двусторонний, метод упорядочения вероятностей (AT8_4.py "
                      "sign_test_p); α=0.05",
            lodo=f"знак + сырой порог {LODO_RAW_K}/24 (== p_sign<0.05 при n=24); "
                 "Holm/margin не пересчитываются",
            gates=dict(s1=C["gates"]["s1"], s2=s2,
                       s3=C["gates"]["s3"], s6=C["gates"]["s6"],
                       s8=C["gates"]["s8"], s9=C["gates"]["s9"]),
            s_pos=s_pos, s_null_check=s_null, s_ind=s_ind,
            s_cal="провенанс claim r3 (формула требует канала нормы h, которого нет "
                  "в сторе); ok по V1..V4")

        claim = dict(
            experiment="AT8_4", revision="r2", machine=MACHINE,
            machine_subrevision=MACHINE_SUBREVISION,
            tz="docs/dynamic/TZ_AT8_4_r2.md", tz_sha256=sha256_file(TZ_R2),
            mode="disk-only-reanalysis",
            prev_claim=dict(path="results/AT8/AT8_4_LOOP_FUNCTIONAL_r3.json",
                            sha256=CLAIM_R3_SHA, verdict=C["verdict"],
                            machine=C["machine"]),
            verdict=verdict, verdict_info=_clean(vinfo),
            verdict_base=verdict_base,  # ветка 7: базовый вердикт до LODO-надстройки
            verdict_loose_window=verdict_loose,
            verdict_loose_window_info=_clean(vinfo_loose),
            verdict_window_rules=dict(
                primary="strict: ветка 5a требует совпадения окна loop_text и "
                        "пары специфичности (как r1.5)",
                secondary="loose: любое окно из {V2,V3,V4,W} (TZ r2 §5.2a, "
                          "разные профили затухания); публикуется рядом"),
            verdict_r15=verdict_r15, verdict_r15_info=_clean(vinfo_r15),
            # R7: r1.3/r1.4 — ДЕСКРИПТОРЫ прошлых машин (их правила в коде r2 не
            # реализованы); читаются из claim r3 как провенанс, не пересчитываются
            verdict_r14=C["verdict_r14"], verdict_r13=C["verdict_r13"],
            verdict_r13_r14_provenance="copy-from-claim-r3 (дескрипторы машин "
                                       "at8_4-r1.3/r1.4; в r2 не пересчитываются)",
            verdicts_history=[
                dict(machine="at8_4-r1.3", verdict=C.get("verdict_r13"),
                     claim="results/AT8/AT8_4_LOOP_FUNCTIONAL_r3.json",
                     note="дескриптор r1.3 из claim r3 (НЕ пересчитывается в r2)"),
                dict(machine="at8_4-r1.4", verdict=C.get("verdict_r14"),
                     claim="results/AT8/AT8_4_LOOP_FUNCTIONAL_r3.json"),
                dict(machine="at8_4-r1.5", verdict=C["verdict"],
                     claim="results/AT8/AT8_4_LOOP_FUNCTIONAL_r3.json",
                     note="опубликован; не переписывается"),
                dict(machine=MACHINE, verdict=verdict,
                     claim="results/AT8/AT8_4_r2_REANALYSIS.json",
                     note="exploratory (окно W и IND выбраны после r3-стора); "
                          f"strict={verdict}, loose={verdict_loose}"),
            ],
            controls=controls, s_pos=s_pos, s_null_check=s_null, s_ind=s_ind,
            s_cal=C["s_cal"], margins=margins, exec_rules=exec_rules,
            holm=_clean(holm_summary), kl_report=_clean(kl_report),
            cells=_clean(cells), lodo=_clean(lodo),
            domain_dependent=bool(domain_dependent),
            domain_dependent_loose=bool(domain_dependent_loose),
            q4=_clean(q4),
            exploratory=True,
            exploratory_note="TZ r2 §8: W/IND введены после просмотра r3-стора; "
                             "confirmatory — AT8_4b (окно и правило до прогона, "
                             "N=64..128, KL-нуль shufA-shufB)",
            store_sha256=STORE_SHA, claim_r3_sha256=CLAIM_R3_SHA,
            margins_r15_sha256=MARGINS_R15_SHA,
            script_sha=sha256_file(__file__),
            n_docs=len(docs),
            wall_s=round(time.time() - t0, 1),
            finished_at=datetime.now(timezone.utc).isoformat(),
            done_marker=DONE_MARKER,
            # md5 лога на момент сборки claim: финальные строки дописываются
            # ПОСЛЕ (см. log_md5_note и финальную строку лога с claim_sha256)
            log_md5_upto_claim=hashlib.md5(open(LOG, "rb").read()).hexdigest(),
            log_md5_note="md5 лога до записи финальных строк; проверяемая связка — "
                         "финальная строка лога 'claim_sha256=...'",
            notes=["exploratory: окно W и клетка IND введены после просмотра стора "
                   "r3 (TZ r2 §8); confirmatory — AT8_4b",
                   # R5: число — из kl_report (измерение), не из прозы
                   "KL в новых окнах не тестируется: margin_KL(W)="
                   f"{kl_report['margin_kl_W']:.4f} нат > max dMeanKL(loop-shuf, W)="
                   f"{kl_report['max_dkl_loop_shuf_W']:.4f} (все KL-клетки W/IND "
                   "null по замыслу; TZ r2 §4.3)",
                   "строгий/мягкий варианты правила 5a публикуются оба "
                   "(verdict / verdict_loose_window)",
                   # R3: обязательная оговорка о перекрытии
                   "W ∩ V2 = {4..8}: клетки W и V2 НЕ независимы; Holm-семейства "
                   "раздельные (Q3 m=16, Q3W m=4) и публикуются оба, «выбора "
                   "лучшего окна» нет (TZ r2 §5.3)",
                   # R4: обязательная семантическая оговорка IND
                   "IND — механический контроль (копирование порядка/периодичности "
                   "внутри блока), НЕ long-range: basis=induction не заявляет "
                   "длинный след, long-range подтверждается только loop_text в V2..V4",
                   # R12
                   "KL-массивы в сторе квантованы до 1e-6, поэтому KL-клетки V1..V4 "
                   "в r2 отличаются от r1.5 не более чем на 3.6e-8 (CE — 0.0); "
                   "статусы проходов не изменились",
                   "ветка 7: при расхождении LODO публикуется DOMAIN_DEPENDENT с "
                   "вердиктом базы (verdict_base) — как в r1.5"],
            domain_dependent_note="domain_dependent -> verdict=DOMAIN_DEPENDENT "
                                  "(verdict_base — базовый вердикт)",
        )
        manifest = dict(
            experiment="AT8_4", revision="r2", machine=MACHINE,
            machine_subrevision=MACHINE_SUBREVISION,
            mode="disk-only-reanalysis",
            store_sha256=STORE_SHA, claim_r3_sha256=CLAIM_R3_SHA,
            claim_sha256=None,  # заполняется ниже (после записи claim)
            script_sha=sha256_file(__file__),
            tz_sha256=sha256_file(TZ_R2),
            n_docs=len(docs),
            created_at=datetime.now(timezone.utc).isoformat())
        dump_json_atomic(_clean(claim), OUT_CLAIM)
        manifest["claim_sha256"] = sha256_file(OUT_CLAIM)
        dump_json_atomic(_clean(manifest), OUT_MANIFEST)
        tstage(tr, t0, "verdict")
        logline(f"verdict r2: {verdict} {json.dumps(_clean(vinfo), ensure_ascii=False)}")
        logline(f"verdict r15 (пересчёт): {verdict_r15}")
        logline(f"verdicts: r2={verdict} (base={verdict_base}, "
                f"loose={verdict_loose}) r15={verdict_r15} "
                f"domain_dependent={domain_dependent}/{domain_dependent_loose}")
        logline(f"claim_sha256={sha256_file(OUT_CLAIM)}")
        logline(f"{DONE_MARKER} wall={claim['wall_s']}s claim={OUT_CLAIM}")
        finish_trackio(tr, t0, "ok")
        _TR["active"] = False
    except BaseException:
        finish_trackio(tr, t0, "crash")
        _TR["active"] = False
        raise


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--reanalyze"
    if mode == "--calib":
        run_calibration()
    elif mode == "--reanalyze":
        run_reanalyze()
    else:
        raise SystemExit(f"неизвестный режим: {mode}")


if __name__ == "__main__":
    main()
