"""S11 v3 — ЗОНД «МЕНЮ НАБЛЮДАЕМЫХ» (экзотические каналы, стратифицированный high/low).

Отличие от s11_v3_probe_dense.py: выборка СТРАТИФИЦИРОВАНА — в каждой клетке (doc, t, d)
ровно 4 позиции `high` (resid >= 1) и 4 позиции `low` (resid == 0), отобранные детерминированным
shuffle окна скана j = t+1-d-i, i = 0..47 (при n_high < 4 окно расширяется до i = 0..95,
фактическое n_high записывается). Контраст high vs low — ВНУТРИ клетки => Delta_in на клетку.

Правило замены — дословно §2 ТЗ docs/TZ_S11_r3_influence.md (k_rep = 1):
  bucket(c) = B1 (c==1) / B2 (c in {2,3}) / B3 (c>=4); cnt_t(id) = #{k <= t: ids[k]=id};
  кандидаты — уникальные id контекста ids[0..t] того же бакета, j' != ids[j];
  rng = default_rng(SEED + crc32(f"{doc}|{j}") % 100003), SEED = 20261202;
  resid(j) = #{k in [t-32, t], k != j: ids[k] == ids[j]}; high <=> resid >= 1, low <=> resid == 0.

Каналы (пара (j, j'), d — расстояние до позиции предсказания):
  1. Каузальные (эталон, §2): inf = ce0 - cej, kl, margin.
  2. attn_mass  = mean_{L,h} attn[L][h][t][j]     (0 доп. форвардов,ce0-instr-форвард)
  3. grad_attr  = -sum_d g[ids[j]][d]*wte[ids[j]][d], grad_norm_j = ||g[ids[j]]||,
     g = d(ce0)/d(wte)  (1 backward на (doc,t), 0 доп. форвардов на пару)
  4. h_align_j  = cos(h_j^(L_last), W_lm[y] - mean_v W_lm[v])  (ce0-форвард)
  5. h_shift_j  = cos(h_j^after, h_j^before) по L_last (после замены)
  6. greedy_prefix = длина совпадающего префикса жадной генерации K=3 от позиции t
     (ce0-контекст vs заменённый); только d in {1,16}
  7. Порядковые/энтропийные (с логитов, конвенции знака как в dense): d_rank = rank0 - rank_j,
     top5_overlap = |top5_0 & top5_j|, d_entropy = H(p_j) - H(p_0), d_top1p = p_j[y] - p_0[y]

Инструментальная гигиена: ce0 считается ОБЫЧНЫМ no-grad форвардом (дважды, битовый
identity_dev == 0), как в dense; instr-форвард (output_attentions + output_hidden_states +
grad) и форвард с forward-hook на последнем слое дают каналы 2-5, их расхождение по ce0 /
по hidden пишется в артефакт как измеренная величина (dev_instr_by_doc, dev_hook_vs_flags).

Артефакт: results/local_probe/s11_v3_probe_zoo.json (+ --out копия),
лог: logs/S11/s11_v3_probe_zoo.log (+ --log копия). Вердикта нет: `probe_no_verdict`.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
import zlib

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

POOL = os.path.join(ROOT, "data", "calib_pins",
                    "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json")
POOL_SHA = "251ea70a8c6925a21f50aba141a28d8e4a53c10fa019810119b2b0ce176692ca"
CANON_ART = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_zoo.json")
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_zoo.log")

MODEL = "gpt2"
DOCS = [0, 1, 2, 3]
T_PRED = 224
DGRID = [1, 8, 16]
GREEDY_D = [1, 16]
WIN = 32
SEED = 20261202
N_PER_ARM = 4                      # 4 high + 4 low на клетку
W_WINDOW = 48                      # окно скана i = 0..47
W_WINDOW_EXT = 96                  # расширение при n_high < 4
COEF_FROZEN = 1.6625               # t_{.975,4}+t_{.80,4} (ТЗ §5)
COEF_FALLBACK = 2.8016
FLOOR_REL = 0.1
N_MDE_MAIN = 10                    # порог пригодности: mde_80(10) <= floor
CORR_GATE = 0.5                    # |corr(канал, inf)| >= 0.5
ORTH_GATE = 0.5                    # «ортогональная» пара: |r_within_cell| <= 0.5
K_GREEDY_PLAN = 3
K_GREEDY_CUT = 2
RATE_CUT = 2.6                     # с/форвард: выше => K = 2 (сокращение записывается)
CALIB_FORWARDS = 6
CHANNELS = ["inf", "kl", "margin", "attn_mass", "attn_mass_rel", "grad_attr", "grad_attr_cos",
            "grad_norm", "h_align", "h_align_ln", "h_shift", "h_shift_ln", "greedy_prefix",
            "d_rank", "top5_overlap", "d_entropy", "d_top1p"]
MARKER = "S11_V3_PROBE_ZOO_DONE"

_logf = None
torch = None
T0 = time.time()
STATUS = {"status": "crash"}
RUN = None


def logline(s):
    print(s, flush=True)
    if _logf:
        _logf.write(s + "\n")
        _logf.flush()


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


def fnum(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


# ── правила ТЗ §2 (дословно, как в s11_v3_probe_dense.py) ─────────────────────
def bucket(c):
    if c == 1:
        return "B1"
    if c in (2, 3):
        return "B2"
    return "B3"


def resid_of(ids, t, j):
    tok = ids[j]
    lo = max(0, t - WIN)
    return sum(1 for k in range(lo, t + 1) if k != j and ids[k] == tok)


def candidates(cnt_t, ids_until_t, tok):
    b = bucket(cnt_t[tok])
    return sorted({x for x in set(ids_until_t) if x != tok and bucket(cnt_t.get(x, 0)) == b})


def pick_jp(doc_i, j, cand):
    rng = np.random.default_rng(SEED + zlib.crc32(f"{doc_i}|{j}".encode()) % 100003)
    return int(cand[int(rng.integers(len(cand)))])


def sel_rng(doc_i, t, d):
    return np.random.default_rng(SEED + doc_i * 7919 + t * 104729 + d * 1299709)


def margin(lp, y):
    my = float(lp[y])
    lp2 = lp.clone()
    lp2[y] = float("-inf")
    return my - float(lp2.max())


def rank_of(lp, y):
    return int(1 + int((lp > lp[y]).sum()))


def topk_set(lp, k=5):
    return set(int(x) for x in torch.topk(lp, k).indices.tolist())


def ent(lp):
    p = lp.exp()
    return float(-(p * lp).sum())


# ── статистика ────────────────────────────────────────────────────────────────
def clean(a):
    return np.asarray([x for x in a if x is not None], float)


def sd1(a):
    a = clean(a)
    return None if len(a) < 2 else float(a.std(ddof=1))


try:
    from scipy import stats as _sps

    def coef_n(n):
        return float(_sps.t.ppf(0.975, n - 1) + _sps.t.ppf(0.80, n - 1))
    HAVE_SCIPY = True
except Exception:                                       # noqa: BLE001
    HAVE_SCIPY = False

    def coef_n(n):
        return COEF_FALLBACK


def _rank(a):
    """Ранги со средними по связям (для Спирмена без scipy)."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or float(x.std()) <= 0 or float(y.std()) <= 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def corr_pair(xa, xb, method):
    xa, xb = clean(xa), clean(xb)
    m = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[m], xb[m]
    if method == "spearman":
        if len(xa) < 4:
            return None
        return fnum(pearson(_rank(xa), _rank(xb)))
    return fnum(pearson(xa, xb))


def mde_pack(deltas, n_main=N_MDE_MAIN):
    """Панель Delta_in (одна величина на клетку). mde_80(n) = 1.6625*sd/sqrt(n)."""
    a = clean(deltas)
    sd = sd1(a)
    med_abs = float(np.median(np.abs(a))) if len(a) else None
    floor = None if (med_abs is None or med_abs <= 0) else FLOOR_REL * med_abs
    mde = None if sd is None else COEF_FROZEN * sd / math.sqrt(n_main)
    mde_n = None if sd is None else coef_n(max(n_main, 2)) * sd / math.sqrt(n_main)
    n_req = None
    if sd is not None and floor is not None and floor > 0:
        n_req = int(math.ceil((COEF_FROZEN * sd / floor) ** 2))
    return {"n_cells": int(len(a)), "sd_delta": fnum(sd), "median_abs_delta": fnum(med_abs),
            "floor": fnum(floor), "cv_delta": None if (sd is None or not med_abs) else fnum(sd / med_abs),
            "mde80_frozen": fnum(mde), "mde80_coef_of_n": fnum(mde_n),
            "coef_of_n": fnum(coef_n(max(n_main, 2))),
            "floor_over_mde": None if (mde is None or floor is None) else fnum(floor / mde),
            "mde_over_floor": None if (mde is None or floor is None or floor <= 0) else fnum(mde / floor),
            "ok_mde80_le_floor": None if (mde is None or floor is None) else bool(mde <= floor),
            "n_cells_required": n_req}


def pooled_sd(groups):
    num, den = 0.0, 0
    for g in groups:
        g = np.asarray([x for x in g if x is not None], float)
        if len(g) >= 2:
            num += (len(g) - 1) * float(g.var(ddof=1))
            den += len(g) - 1
    return None if den == 0 else float(np.sqrt(num / den))


# ── стратифицированная выборка ────────────────────────────────────────────────
def build_window(ids_all):
    """Все кандидаты окна i = 0..W_WINDOW_EXT-1 по каждой клетке (doc, t, d)."""
    plan = []
    for di in DOCS:
        ids = ids_all[di]
        t = T_PRED
        cnt_t = {}
        for x in ids[:t + 1]:
            cnt_t[x] = cnt_t.get(x, 0) + 1
        ctx_ids, y = ids[:t + 1], ids[t + 1]
        for d in DGRID:
            for i in range(W_WINDOW_EXT):
                j = t + 1 - d - i
                if j < 0:
                    plan.append(dict(doc=di, t=t, d=d, i=i, j=j, status="j_negative"))
                    continue
                tok = ids[j]
                res = resid_of(ids, t, j)
                cand = candidates(cnt_t, ctx_ids, tok)
                rec = dict(doc=di, t=t, d=d, i=i, j=j, cnt=cnt_t[tok], bucket=bucket(cnt_t[tok]),
                           resid=res, w="high" if res >= 1 else "low", n_cand=len(cand),
                           tok=tok, y=y, selected=False)
                rec["status"] = "ok" if cand else "no_bucket_substitute"
                if cand:
                    rec["jp"] = pick_jp(di, j, cand)
                plan.append(rec)
    return plan


def stratify(plan):
    """Из окна i=0..47 — первые 4 high и первые 4 low в порядке rng.permutation.
    n_high(окно 48) < 4 => окно i=0..95 (фактическое n_high записывается)."""
    sel_info, sel_keys = [], set()
    for d in DGRID:
        for di in DOCS:
            rows48 = [p for p in plan if p["d"] == d and p["doc"] == di and p["i"] < W_WINDOW]
            elig48 = [p for p in rows48 if p["status"] == "ok"]
            rng = sel_rng(di, T_PRED, d)
            order48 = [elig48[k] for k in rng.permutation(len(elig48))]
            n_h48 = sum(1 for p in elig48 if p["w"] == "high")
            n_l48 = len(elig48) - n_h48
            pool_order, window_used = list(order48), W_WINDOW
            if n_h48 < N_PER_ARM or n_l48 < N_PER_ARM:
                rows_ext = [p for p in plan if p["d"] == d and p["doc"] == di
                            and W_WINDOW <= p["i"] < W_WINDOW_EXT and p["status"] == "ok"]
                order_ext = [rows_ext[k] for k in rng.permutation(len(rows_ext))]
                pool_order += order_ext
                window_used = W_WINDOW_EXT
            got = {"high": [], "low": []}
            for p in pool_order:
                if len(got[p["w"]]) < N_PER_ARM:
                    got[p["w"]].append(p)
                    p["selected"] = True
                    sel_keys.add((di, d, p["i"]))
            chosen = sorted(got["high"] + got["low"], key=lambda p: p["i"])
            sel_info.append(dict(doc=di, t=T_PRED, d=d, window_planned=W_WINDOW,
                                 window_used=window_used, n_eligible_48=len(elig48),
                                 n_high_48=n_h48, n_low_48=n_l48,
                                 n_high_sel=len(got["high"]), n_low_sel=len(got["low"]),
                                 extended=bool(window_used > W_WINDOW),
                                 js=[p["j"] for p in chosen],
                                 i_sel=[p["i"] for p in chosen],
                                 arms=[p["w"] for p in chosen],
                                 resids=[p["resid"] for p in chosen],
                                 jps=[p.get("jp") for p in chosen],
                                 thin=bool(min(len(got["high"]), len(got["low"])) < 2)))
    return sel_info, sel_keys


# ── клетки / панели / корреляции ──────────────────────────────────────────────
def arm_split(rows, key):
    hi = [r[key] for r in rows if r["w"] == "high" and r.get(key) is not None]
    lo = [r[key] for r in rows if r["w"] == "low" and r.get(key) is not None]
    return hi, lo


def cell_table(ok):
    cells = []
    for d in DGRID:
        for di in DOCS:
            rs = [r for r in ok if r["d"] == d and r["doc"] == di]
            if not rs:
                continue
            n_h = sum(1 for r in rs if r["w"] == "high")
            cell = dict(doc=di, t=T_PRED, d=d, n_rows=len(rs), n_high=n_h, n_low=len(rs) - n_h,
                        thin=bool(min(n_h, len(rs) - n_h) < 2),
                        js=[r["j"] for r in rs], arms=[r["w"] for r in rs],
                        resids=[r["resid"] for r in rs], cnts=[r["cnt"] for r in rs],
                        i_sel=[r["i"] for r in rs])
            for k in CHANNELS:
                hi, lo = arm_split(rs, k)
                e = {"n_high": len(hi), "n_low": len(lo),
                     "mean_high": fnum(np.mean(hi)) if hi else None,
                     "mean_low": fnum(np.mean(lo)) if lo else None,
                     "delta_in": fnum(float(np.mean(hi) - np.mean(lo))) if hi and lo else None,
                     "sd_high": fnum(np.std(hi, ddof=1)) if len(hi) >= 2 else None,
                     "sd_low": fnum(np.std(lo, ddof=1)) if len(lo) >= 2 else None,
                     "min_high": fnum(np.min(hi)) if hi else None,
                     "max_high": fnum(np.max(hi)) if hi else None,
                     "min_low": fnum(np.min(lo)) if lo else None,
                     "max_low": fnum(np.max(lo)) if lo else None,
                     "median_high": fnum(np.median(hi)) if hi else None,
                     "median_low": fnum(np.median(lo)) if lo else None}
                cell[k] = e
            cells.append(cell)
    return cells


def panel(cells, key, d_only=None):
    """[(doc, d, Delta_in)] по не-thin клеткам."""
    out = []
    for c in cells:
        if c["thin"] or (d_only is not None and c["d"] != d_only):
            continue
        v = c[key]["delta_in"]
        if v is not None:
            out.append((c["doc"], c["d"], v))
    return out


def channel_row(ok, cells, key, d_only):
    """Строка таблицы: d | n_cells | sigma_between | sigma_within_j | median|.| | CV_b |
    corr с inf | mde_80(10) | годится."""
    tag = "all" if d_only is None else str(d_only)
    rs = [r for r in ok if d_only is None or r["d"] == d_only]
    vals = [r[key] for r in rs if r.get(key) is not None]
    inf_v = [r["inf"] for r in rs if r.get("inf") is not None and r.get(key) is not None]
    key_v = [r[key] for r in rs if r.get(key) is not None and r.get("inf") is not None]
    # sigma_between(cell means) — по не-thin клеткам данного среза
    cmeans = [c[key]["mean_high"] for c in cells
              if not c["thin"] and (d_only is None or c["d"] == d_only)
              and c[key]["mean_high"] is not None]
    cmeans_all = []
    for c in cells:
        if c["thin"] or (d_only is not None and c["d"] != d_only):
            continue
        v = [x for x in (c[key]["mean_high"], c[key]["mean_low"]) if x is not None]
        if v:
            cmeans_all.append(float(np.mean(v)))
    # sigma_within_j — пул внутри-клеточный (по 8 j в клетке)
    groups = []
    for c in cells:
        if c["thin"] or (d_only is not None and c["d"] != d_only):
            continue
        rs_c = [r for r in ok if r["doc"] == c["doc"] and r["d"] == c["d"]
                and r.get(key) is not None]
        cm = float(np.mean([r[key] for r in rs_c])) if rs_c else None
        if cm is None:
            continue
        groups.append([r[key] - cm for r in rs_c])
    med_abs = float(np.median(np.abs(vals))) if vals else None
    sb = sd1(cmeans_all)
    pan = [v for (_d, _dd, v) in panel(cells, key, d_only=d_only)]
    mp = mde_pack(pan)
    r_lvl_p = corr_pair(key_v, inf_v, "pearson")
    r_lvl_s = corr_pair(key_v, inf_v, "spearman")
    # внутри-клеточные отклонения: x - mean(cell, arm-pooled)
    dev_k, dev_i = [], []
    for c in cells:
        if c["thin"] or (d_only is not None and c["d"] != d_only):
            continue
        rs_c = [r for r in ok if r["doc"] == c["doc"] and r["d"] == c["d"]]
        mk = [r[key] for r in rs_c if r.get(key) is not None]
        mi = [r["inf"] for r in rs_c if r.get("inf") is not None]
        if not mk or not mi:
            continue
        ck, ci = float(np.mean(mk)), float(np.mean(mi))
        for r in rs_c:
            if r.get(key) is None or r.get("inf") is None:
                continue
            dev_k.append(r[key] - ck)
            dev_i.append(r["inf"] - ci)
    r_wc_p = corr_pair(dev_k, dev_i, "pearson")
    r_wc_s = corr_pair(dev_k, dev_i, "spearman")
    r_arm_p = None
    if d_only is None:                              # внутри-руки (pooled по arms)
        dk, di_ = [], []
        for c in cells:
            if c["thin"]:
                continue
            for w in ("high", "low"):
                rs_w = [r for r in ok if r["doc"] == c["doc"] and r["d"] == c["d"]
                        and r["w"] == w and r.get(key) is not None and r.get("inf") is not None]
                if len(rs_w) < 3:
                    continue
                mk = float(np.mean([r[key] for r in rs_w]))
                mi = float(np.mean([r["inf"] for r in rs_w]))
                dk += [r[key] - mk for r in rs_w]
                di_ += [r["inf"] - mi for r in rs_w]
        r_arm_p = corr_pair(dk, di_, "pearson")
    ok_flag = None
    if mp["ok_mde80_le_floor"] is not None and r_wc_p is not None:
        ok_flag = bool(mp["ok_mde80_le_floor"] and abs(r_wc_p) >= CORR_GATE)
    ok_flag_lvl = None
    if mp["ok_mde80_le_floor"] is not None and r_lvl_p is not None:
        ok_flag_lvl = bool(mp["ok_mde80_le_floor"] and abs(r_lvl_p) >= CORR_GATE)
    return {"d": tag, "n_rows": len(vals), "n_cells": mp["n_cells"],
            "sigma_between_cell_means": fnum(sb),
            "sigma_between_cell_means_high_only": fnum(sd1(cmeans)),
            "sigma_within_j": fnum(pooled_sd(groups)),
            "median_abs_level": fnum(med_abs),
            "cv_b": None if (sb is None or not med_abs) else fnum(sb / med_abs),
            "median_abs_delta_in": mp["median_abs_delta"], "sd_delta_in": mp["sd_delta"],
            "cv_delta_in": mp["cv_delta"], "floor": mp["floor"],
            "mde80_10": mp["mde80_frozen"], "mde80_10_coef_of_n": mp["mde80_coef_of_n"],
            "coef_of_n": mp["coef_of_n"], "mde_over_floor": mp["mde_over_floor"],
            "ok_mde_le_floor": mp["ok_mde80_le_floor"],
            "n_cells_required": mp["n_cells_required"],
            "r_inf_pearson_levels": r_lvl_p, "r_inf_spearman_levels": r_lvl_s,
            "r_inf_pearson_within_cell": r_wc_p, "r_inf_spearman_within_cell": r_wc_s,
            "r_inf_pearson_within_arm": r_arm_p,
            "corr_gate_within_cell": None if r_wc_p is None else bool(abs(r_wc_p) >= CORR_GATE),
            "suitable": ok_flag, "suitable_levels_corr": ok_flag_lvl}


def corr_matrices(ok, cells, keys):
    """Корреляции каналов между собой: уровни и внутри-клеточные отклонения.
    BUGFIX r2 (zoo r1): r1 строил вектор ПО КАНАЛУ (длины разные: greedy_prefix —
    подмножество строк) и парил поэлементно => векторы рассинхронизированы (и краш при
    разной длине). Теперь: для каждой пары (a, b) строится ПАРНЫЙ вектор — по строке,
    где оба канала присутствуют."""
    out = {}
    for name in ("levels", "within_cell"):
        m = {a: {} for a in keys}
        ms = {a: {} for a in keys}
        for a in keys:
            for b in keys:
                if a == b:
                    m[a][b] = 1.0
                    ms[a][b] = 1.0
                    continue
                xa, xb = [], []
                if name == "levels":
                    for r in ok:
                        va, vb = r.get(a), r.get(b)
                        if va is not None and vb is not None:
                            xa.append(va)
                            xb.append(vb)
                else:
                    for c in cells:
                        if c["thin"]:
                            continue
                        rs_c = [r for r in ok if r["doc"] == c["doc"] and r["d"] == c["d"]]
                        ma = [r[a] for r in rs_c if r.get(a) is not None]
                        mb = [r[b] for r in rs_c if r.get(b) is not None]
                        if not ma or not mb:
                            continue
                        ca, cb = float(np.mean(ma)), float(np.mean(mb))
                        for r in rs_c:
                            va, vb = r.get(a), r.get(b)
                            if va is not None and vb is not None:
                                xa.append(va - ca)
                                xb.append(vb - cb)
                m[a][b] = corr_pair(xa, xb, "pearson")
                ms[a][b] = corr_pair(xa, xb, "spearman")
        out[name] = m
        out[name + "_spearman"] = ms
    return out


def composites(cells, keys, base="inf", r_gate=ORTH_GATE,
               wgrid=tuple(round(-1.5 + 0.25 * i, 2) for i in range(13)), d_only=None):
    """C = Delta_inf + w * s * Delta_X (s = med|Delta_inf| / med|Delta_X| по клеткам).
    Возвращает ранжирование по floor/mde, отдельно — только «ортогональные» (|r| <= r_gate)."""
    docsd = {}
    for k in keys:
        docsd[k] = {}
        for (doc, dd, v) in panel(cells, k, d_only=d_only):
            docsd[k].setdefault((doc, dd), v)
    cand = []
    for k in keys:
        if k == base:
            continue
        common = [key for key in docsd[base] if key in docsd[k]]
        if len(common) < 3:
            continue
        vb = np.array([docsd[base][key] for key in common], float)
        vk = np.array([docsd[k][key] for key in common], float)
        mk = float(np.median(np.abs(vk)))
        r = fnum(pearson(vb, vk))
        if mk <= 0:
            continue
        s = float(np.median(np.abs(vb))) / mk
        best = None
        for w in wgrid:
            mp = mde_pack(list(vb + w * s * vk))
            ratio = mp["floor_over_mde"]
            cur = {"pair": [base, k], "weight_w": w, "scale_s": fnum(s), "r_delta_panel": r,
                   "n_cells": mp["n_cells"], "sd_delta": mp["sd_delta"],
                   "median_abs_delta": mp["median_abs_delta"], "floor": mp["floor"],
                   "mde80_10": mp["mde80_frozen"], "mde80_10_coef_of_n": mp["mde80_coef_of_n"],
                   "mde_over_floor": mp["mde_over_floor"],
                   "ok_mde_le_floor": mp["ok_mde80_le_floor"],
                   "n_cells_required": mp["n_cells_required"]}
            if best is None or (ratio or -1) > (best["_ratio"] or -1):
                cur["_ratio"] = ratio
                best = cur
        if best:
            best["orthogonal"] = None if r is None else bool(abs(r) <= r_gate)
            best.pop("_ratio", None)
            cand.append(best)
    cand.sort(key=lambda c: (c["mde_over_floor"] if c["mde_over_floor"] is not None else 9e9))
    orth = [c for c in cand if c["orthogonal"]]
    return {"base": base, "d_only": "all" if d_only is None else d_only,
            "inf_alone": mde_pack([docsd[base][k] for k in sorted(docsd[base])]),
            "n_pairs": len(cand), "all_pairs_ranked": cand, "orthogonal_only": orth}


def pooled_arm_stats(ok, key):
    hi, lo = arm_split(ok, key)
    return {"n_high": len(hi), "n_low": len(lo),
            "mean_high": fnum(np.mean(hi)) if hi else None,
            "mean_low": fnum(np.mean(lo)) if lo else None,
            "sd_high": fnum(np.std(hi, ddof=1)) if len(hi) >= 2 else None,
            "sd_low": fnum(np.std(lo, ddof=1)) if len(lo) >= 2 else None,
            "min_high": fnum(np.min(hi)) if hi else None,
            "max_high": fnum(np.max(hi)) if hi else None,
            "min_low": fnum(np.min(lo)) if lo else None,
            "max_low": fnum(np.max(lo)) if lo else None,
            "median_high": fnum(np.median(hi)) if hi else None,
            "median_low": fnum(np.median(lo)) if lo else None,
            "median_abs_high": fnum(np.median(np.abs(hi))) if hi else None,
            "median_abs_low": fnum(np.median(np.abs(lo))) if lo else None,
            "share_pos_high": fnum(float(np.mean([1.0 if x > 0 else 0.0 for x in hi]))) if hi else None,
            "share_pos_low": fnum(float(np.mean([1.0 if x > 0 else 0.0 for x in lo]))) if lo else None}


def main():
    global _logf, RUN, torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/s11_zoo.log")
    ap.add_argument("--out", default="/tmp/s11_zoo.json")
    ap.add_argument("--dry-run", action="store_true", help="без модели: только выборка/руки")
    ap.add_argument("--no-trackio", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(CANON_LOG), exist_ok=True)
    os.makedirs(os.path.dirname(CANON_ART), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    _logf = open(args.log, "w")
    started = datetime.datetime.now().isoformat(timespec="seconds")
    self_sha = sha256_file(__file__)
    pool_sha = sha256_file(POOL)
    pool = json.load(open(POOL))
    logline(f"S11_V3_PROBE_ZOO start {started} model={MODEL} docs={DOCS} t={T_PRED} d={DGRID} "
            f"arms={N_PER_ARM}x2 window={W_WINDOW}/{W_WINDOW_EXT} greedy_d={GREEDY_D} "
            f"K_plan={K_GREEDY_PLAN} seed={SEED} script_sha={self_sha[:16]}")
    logline(f"pool sha={pool_sha[:16]} fp={pool['fp']} (ожидаемый sha16={POOL_SHA[:16]})")
    assert pool_sha == POOL_SHA, f"G8: sha пула {pool_sha} != {POOL_SHA}"
    logline("mde: coef_frozen=%.4f coef_of_n(10)=%.4f (scipy=%s) | floor=%.2f*median|Delta_in| "
            "| corr_gate=%.2f" % (COEF_FROZEN, coef_n(10), HAVE_SCIPY, FLOOR_REL, CORR_GATE))

    if not args.no_trackio:
        try:
            import trackio
            RUN = trackio.init(project="prism", name="expS11_probe_zoo_r1", group="PROBE",
                              config={"started_at": started, "device": "cpu", "model": MODEL,
                                      "log": args.log, "revision": "r1", "script_sha": self_sha,
                                      "seed": SEED, "pool_sha256": pool_sha, "t_pred": T_PRED,
                                      "d_grid": DGRID, "arms_per_cell": N_PER_ARM,
                                      "window": W_WINDOW, "window_ext": W_WINDOW_EXT,
                                      "threads": 4})
        except Exception as e:                                       # noqa: BLE001
            RUN = None
            logline(f"trackio init FAILED: {type(e).__name__}: {e} — продолжаю без trackio")

    def tlog(name):
        if RUN is None:
            return
        try:
            RUN.log({"stage": name, "stage_s": round(time.time() - T0, 1)}, step=time.time() - T0)
        except Exception:                                            # noqa: BLE001
            pass

    def mlog(d):
        if RUN is None:
            return
        try:
            RUN.log(d, step=time.time() - T0)
        except Exception:                                            # noqa: BLE001
            pass

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(MODEL)
    ids_all = [tk(x, add_special_tokens=False)["input_ids"] for x in pool["texts"]]
    Ts = [len(ids_all[i]) for i in DOCS]
    logline(f"tokenized T(doc0..3)={Ts} (gpt2, add_special_tokens=False)")
    assert min(Ts) > T_PRED + 1, f"ГЕЙТ ТЗ §1: t+1 <= T-1 нарушен, T={Ts}"

    plan = build_window(ids_all)
    sel_info, sel_keys = stratify(plan)
    n_sel = len(sel_keys)
    logline(f"выборка: окон={len(sel_info)} строк выбрано={n_sel} "
            f"thin={sum(1 for s in sel_info if s['thin'])} "
            f"extended={sum(1 for s in sel_info if s['extended'])}")
    for s in sel_info:
        logline(f"  cell doc={s['doc']} d={s['d']:2d} window={s['window_used']} "
                f"elig48={s['n_eligible_48']} n_high48={s['n_high_48']} n_low48={s['n_low_48']} "
                f"=> sel {s['n_high_sel']}H/{s['n_low_sel']}L thin={s['thin']} "
                f"i_sel={s['i_sel']} j={s['js']} resid={s['resids']}")
    for p in plan:
        if p["selected"]:
            logline(f"  sel doc={p['doc']} d={p['d']:2d} i={p['i']:2d} j={p['j']} tok={p['tok']} "
                    f"cnt={p['cnt']} {p['bucket']} resid={p['resid']} {p['w']:4s} "
                    f"n_cand={p['n_cand']} jp={p.get('jp')}")
    tlog("sampling_done")

    K_greedy = K_GREEDY_PLAN
    reductions = []
    if args.dry_run:
        dump_json_atomic(dict(source="s11_v3_probe_zoo_dryrun", script_sha256=self_sha,
                              pool_sha256=pool_sha, selection=sel_info, plan=plan,
                              marker=MARKER + " (dry-run)"), args.out)
        logline(f"DRY-RUN artifact {args.out}")
        STATUS["status"] = "ok"
        logline(MARKER + " (dry-run)")
        return

    import torch as _t
    torch = _t
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager").eval()
    logline(f"model loaded wall={time.time()-T0:.1f}s threads={torch.get_num_threads()}")
    tlog("model_loaded")

    n_fwd = {"n": 0}
    wte = model.get_input_embeddings().weight
    last_layer = model.transformer.h[-1]
    cap = {}

    def _hook(mod, inp, out):
        h = out[0] if isinstance(out, (tuple, list)) else out   # GPT2Block: tensor или tuple
        cap["h"] = h.detach()[0] if h.dim() == 3 else h.detach()   # -> (T, H)

    handle = last_layer.register_forward_hook(_hook)

    def _pick(x):
        return (x[0] if x.dim() == 3 else x).detach().float().clone()      # -> (T, H)

    ln_f = model.transformer.ln_f

    def with_ln(h):
        """post-ln_f скрытое состояние из того же тензора: ln_f — элементное, без доп. форвардов."""
        return ln_f(h.float()).detach()

    def lp_last(ctx):
        out = model(input_ids=torch.tensor([ctx]), use_cache=False)
        return torch.log_softmax(out.logits[0, -1].float(), -1)

    def fwd_plain(ctx):
        with torch.no_grad():
            lp = lp_last(ctx)
        n_fwd["n"] += 1
        return lp

    def fwd_hooked(ctx):
        with torch.no_grad():
            cap.clear()
            lp = lp_last(ctx)
            h = cap["h"].clone()                                   # (T, H)
        n_fwd["n"] += 1
        return lp, h

    def fwd_instr(ctx, y):
        """grad-enabled + output_attentions + output_hidden_states; backward -> g = d(ce0)/d(wte)."""
        was = torch.is_grad_enabled()
        torch.set_grad_enabled(True)
        wte.grad = None
        out = model(input_ids=torch.tensor([ctx]), use_cache=False,
                    output_attentions=True, output_hidden_states=True)
        lpg = torch.log_softmax(out.logits[0, -1].float(), -1)
        ce = -lpg[y]
        lp = lpg.detach()
        A = torch.stack(out.attentions, 0)                    # (L,B,H,T,T)
        attn_vec = A[:, 0, :, T_PRED, :].float().mean(dim=(0, 1)).clone()   # (T,)
        h_ln_instr = _pick(out.hidden_states[-1])     # post ln_f (HF last_hidden_state)
        h_pre_instr = _pick(out.hidden_states[-2])    # output transformer.h[-1], pre ln_f
        ce.backward()
        g = None if wte.grad is None else wte.grad.detach().clone()
        wte.grad = None
        torch.set_grad_enabled(was)
        n_fwd["n"] += 1
        return lp, ce, attn_vec, h_ln_instr, h_pre_instr, g

    def cosd(a, b):
        a, b = a.float(), b.float()
        return fnum(float(torch.dot(a, b)
                          / ((torch.linalg.norm(a) * torch.linalg.norm(b)) + 1e-12)))

    def greedy_seq(ctx, k):
        cur, toks = list(ctx), []
        for _ in range(k):
            nxt = int(fwd_plain(cur).argmax())
            toks.append(nxt)
            cur.append(nxt)
        return toks

    # ── калибровка ставки ──
    ctx0 = list(ids_all[DOCS[0]][:T_PRED + 1])
    ctx0[200] = ctx0[5]
    t_cal = time.time()
    for _ in range(CALIB_FORWARDS):
        fwd_plain(ctx0)
    rate = (time.time() - t_cal) / CALIB_FORWARDS
    n_fwd["n"] = 0
    greedy_pairs = sum(1 for p in plan if p["selected"] and p["d"] in GREEDY_D)
    base_greedy_docs = sum(1 for di in DOCS if any(p["selected"] and p["doc"] == di
                                                   and p["d"] in GREEDY_D for p in plan))
    n_fwd_plan = len(DOCS) * (4 + len(DGRID) * N_PER_ARM * 2 + 1) + greedy_pairs * K_greedy \
        + base_greedy_docs * K_greedy   # + base_greedy_seq на доку (был пропущен в r1)
    logline(f"calibration: {CALIB_FORWARDS} fwd rate={rate:.2f} s/fwd (ctx len={len(ctx0)}) "
            f"projection={rate*(n_fwd_plan+CALIB_FORWARDS)/60:.1f} min, K_greedy={K_greedy}")
    if rate > RATE_CUT and K_greedy > K_GREEDY_CUT:
        K_greedy = K_GREEDY_CUT
        reductions.append(f"rate {rate:.2f} s/fwd > {RATE_CUT} => K_greedy {K_GREEDY_PLAN} -> "
                          f"{K_GREEDY_CUT}")
        logline("STOP-RULE: " + reductions[-1])
    mlog({"rate_s_per_forward": round(rate, 3), "K_greedy": K_greedy})
    tlog("calibrated")

    # ── прогон ──
    rows, instr_dev, hook_dev, hidden_dev = [], [], [], []
    for di in DOCS:
        ids = ids_all[di]
        t, y = T_PRED, ids[T_PRED + 1]
        ctx_ids = ids[:t + 1]
        cnt_t = {}
        for x in ctx_ids:
            cnt_t[x] = cnt_t.get(x, 0) + 1
        lp0 = fwd_plain(ctx_ids)
        ce0 = float(-lp0[y])
        ce0b = float(-fwd_plain(ctx_ids)[y])
        identity_dev = abs(ce0 - ce0b)
        lp0h, h_before = fwd_hooked(ctx_ids)
        hook_dev.append(fnum(ce0 - float(-lp0h[y])))
        lp0i, ce, attn_vec, h_ln_instr, h_pre_instr, g = fwd_instr(ctx_ids, y)
        ce0_instr = float(-lp0i[y])
        instr_dev.append(dict(doc=di, ce0_plain=ce0, ce0_instr=ce0_instr,
                              dev=fnum(ce0 - ce0_instr)))
        hidden_dev.append(dict(
            doc=di,
            dev_preln_max_abs=fnum(float((h_before.float() - h_pre_instr).abs().max())),
            dev_ln_max_abs=fnum(float((with_ln(h_before) - h_ln_instr).abs().max())),
            note="dev_preln: hook(transformer.h[-1]) vs hidden_states[-2]; "
                 "dev_ln: ln_f(hook) vs hidden_states[-1] — both like-for-like"))
        w_lm = model.get_output_embeddings().weight.detach()
        u = (w_lm[y] - w_lm.mean(0)).float()
        u = u / (torch.linalg.norm(u) + 1e-12)
        g_wte = None if g is None else g.detach().float()
        base_greedy = None
        if any(p["selected"] and p["d"] in GREEDY_D for p in plan
               if p["doc"] == di):
            base_greedy = greedy_seq(ctx_ids, K_greedy)
        cache = {}
        for p in [q for q in plan if q["doc"] == di and q["selected"]]:
            if p["status"] != "ok":
                rows.append(dict(p, ce0=ce0))
                continue
            j, jp, tok = p["j"], p["jp"], p["tok"]
            assert jp != tok, "G2: j' == ids[j]"
            assert bucket(cnt_t.get(jp, 0)) == bucket(cnt_t[tok]), "G2: j' из другого бакета"
            key = (j, jp)
            if key not in cache:
                ctx = list(ctx_ids)
                ctx[j] = jp
                assert len(ctx) == len(ctx_ids), "G2: длина контекста изменена"
                lpj, h_after = fwd_hooked(ctx)
                d_ = {"cej": float(-lpj[y]),
                      "kl": float(torch.sum(lp0.exp() * (lp0 - lpj))),
                      "margin": fnum(margin(lp0, y) - margin(lpj, y)),
                      "d_rank": float(rank_of(lp0, y) - rank_of(lpj, y)),
                      "top5_overlap": float(len(topk_set(lp0) & topk_set(lpj))),
                      "d_entropy": fnum(ent(lpj) - ent(lp0)),
                      "d_top1p": fnum(float(lpj.exp()[y]) - float(lp0.exp()[y])),
                      "h_shift": cosd(h_after[j], h_before[j]),
                      "h_shift_ln": cosd(with_ln(h_after[j]), with_ln(h_before[j]))}
                if p["d"] in GREEDY_D:
                    gs = greedy_seq(ctx, K_greedy)
                    pl = 0
                    for a, b in zip(base_greedy, gs):
                        if a != b:
                            break
                        pl += 1
                    d_["greedy_prefix"] = float(pl)
                    d_["greedy_tokens"] = gs
                cache[key] = d_
            # BUGFIX r2 (zoo r1): та же пара (j, jp) может попасть в два d; при первом
            # использовании вне GREEDY_D кэш не имел greedy_prefix, и второй (greedy)
            # d терял канал молча. Считаем per-row, если ключа нет.
            d_ = cache[key]
            if p["d"] in GREEDY_D and "greedy_prefix" not in d_:
                ctx2 = list(ctx_ids)
                ctx2[j] = jp
                gs = greedy_seq(ctx2, K_greedy)
                pl = 0
                for a, b in zip(base_greedy, gs):
                    if a != b:
                        break
                    pl += 1
                d_["greedy_prefix"] = float(pl)
                d_["greedy_tokens"] = gs
            r = dict(p)
            r.update(ce0=ce0, margin0=fnum(margin(lp0, y)), rank0=rank_of(lp0, y),
                     ent0=fnum(ent(lp0)), p0y=fnum(float(lp0.exp()[y])),
                     identity_dev=identity_dev, **cache[key])
            r["inf"] = fnum(ce0 - r["cej"])
            r["attn_mass"] = fnum(float(attn_vec[j]))
            r["h_align"] = fnum(float(torch.dot(h_before[j].float(), u)))
            r["h_align_ln"] = fnum(float(torch.dot(h_ln_instr[j], u)))
            if g_wte is not None:
                gr = g_wte[tok]
                r["grad_attr"] = fnum(float(-torch.dot(gr, wte.detach().float()[tok])))
                r["grad_norm"] = fnum(float(torch.linalg.norm(gr)))
                # масштаб-нормировка: |grad_attr| пропорционален ||wte[tok]|| (норма эмбеддинга
                # токена), а не только каузальной роли — публикуем косинусный вариант рядом.
                wnorm = float(torch.linalg.norm(wte.detach().float()[tok]))
                r["wte_norm"] = fnum(wnorm)
                r["grad_attr_cos"] = fnum(float(-torch.dot(gr, wte.detach().float()[tok])
                                               / (float(r["grad_norm"]) * wnorm + 1e-12)))
            else:
                r["grad_attr"] = r["grad_norm"] = r["grad_attr_cos"] = None
                r["wte_norm"] = None
            if p["d"] not in GREEDY_D:
                r["greedy_prefix"] = None
            rows.append(r)
        # масштаб-нормировка attn_mass: масса внимания на позицию j затухает с расстоянием
        # i, а high/low руки лежат на разных i => контраст конфаунден с позицией.
        # Публикуем отношение к среднему по клетке (уровень убирает, контраст сохраняет).
        for dcell in DGRID:
            rs_d = [r for r in rows if r["doc"] == di and r["d"] == dcell
                    and r.get("attn_mass") is not None]
            if len(rs_d) >= 2:
                am = float(np.mean([r["attn_mass"] for r in rs_d]))
                for r in rs_d:
                    r["attn_mass_rel"] = fnum(r["attn_mass"] / (am + 1e-12))
            else:
                for r in rs_d:
                    r["attn_mass_rel"] = None
        logline(f"  doc={di} ce0={ce0:.6f} ce0_instr={ce0_instr:.6f} dev_instr={ce0-ce0_instr:+.2e} "
                f"dev_hook={hook_dev[-1]} base_greedy={base_greedy} n_fwd={n_fwd['n']} "
                f"wall={time.time()-T0:.1f}s")
    handle.remove()
    tlog("forwards_done")

    idmax = max((r.get("identity_dev") or 0.0) for r in rows)
    assert idmax == 0.0, f"G1/G3 INSTRUMENT_DEFECT: identity_dev_max={idmax} != 0"
    hookmax = max(abs(x) for x in hook_dev)
    logline(f"G1/G3: identity_dev_max={idmax} | dev_hook_max={hookmax} "
            f"(forward-hook бит-тождественен: {hookmax == 0.0}) | "
            f"dev_instr: {[d['dev'] for d in instr_dev]} | "
            # BUGFIX r2 (zoo r1): ключи hidden_dev — dev_preln_max_abs / dev_ln_max_abs;
            # r1 читал dev_max_abs => KeyError ПОСЛЕ всех форвардов, артефакт не писался.
            f"dev_hidden_preln: {[d['dev_preln_max_abs'] for d in hidden_dev]} | "
            f"dev_hidden_ln: {[d['dev_ln_max_abs'] for d in hidden_dev]}")
    ok = [r for r in rows if r.get("status") == "ok" and r.get("selected")]
    logline(f"rows={len(rows)} ok={len(ok)} n_fwd={n_fwd['n']} "
            f"rate_actual={(time.time()-T0)/max(n_fwd['n'],1):.2f} s/fwd wall={time.time()-T0:.0f}s")
    for r in ok:
        logline(f"  ok doc={r['doc']} d={r['d']:2d} i={r['i']:2d} j={r['j']} resid={r['resid']} "
                f"w={r['w']:4s} inf={r['inf']:+.6f} kl={r['kl']:+.6f} margin={r['margin']:+.4f} "
                f"attn={r['attn_mass']:.6f} gattr={r['grad_attr']:+.4e} gnorm={r['grad_norm']:.4e} "
                f"halign={r['h_align']:+.5f} hshift={r['h_shift']:.6f} "
                f"greedy={r['greedy_prefix']} d_rank={r['d_rank']:+.0f} top5={r['top5_overlap']:.0f} "
                f"d_ent={r['d_entropy']:+.5f} d_p1={r['d_top1p']:+.6f}")

    # шкалы: median|inf|(d) — ссылка на известную шкалу; median|Delta_in| — floor-база
    m_inf = {}
    for d in DGRID:
        v = [r["inf"] for r in ok if r["d"] == d and r.get("inf") is not None]
        m_inf[d] = fnum(float(np.median(np.abs(v)))) if v else None
    logline("median|inf|(d) = " + " ".join(f"d{d}:{m_inf[d]}" for d in DGRID)
            + " (медианы Δ_in по каналам — ниже в таблице)")

    cells = cell_table(ok)
    logline("=== клетки (doc,t,d): nH/nL | thin | Delta_in по каналам ===")
    for c in cells:
        logline("  cell doc=%d d=%2d n=%d nh=%d nl=%d thin=%s | " % (
            c["doc"], c["d"], c["n_rows"], c["n_high"], c["n_low"], c["thin"])
            + " ".join(f"{k}={c[k]['delta_in']}" for k in
                       ["inf", "attn_mass", "grad_attr", "grad_norm", "h_align", "h_shift",
                        "greedy_prefix", "d_rank", "d_entropy"]))

    # ── главная таблица: канал x (d | all) ──
    table = {}
    for k in CHANNELS:
        table[k] = {}
        for d in DGRID + [None]:
            table[k]["all" if d is None else str(d)] = channel_row(ok, cells, k, d)
    logline("=== ТАБЛИЦА КАНАЛОВ (d | n_cells | sig_b | sig_w | med|.| | CV_b | r(inf) lev/wc "
            "| mde80_10 | floor | mde/floor | годен) ===")
    for k in CHANNELS:
        for tag in [str(d) for d in DGRID] + ["all"]:
            e = table[k][tag]
            logline(f"  {k:14s} d={tag:3s} n={e['n_rows']:2d} ncell={e['n_cells']} "
                    f"sig_b={e['sigma_between_cell_means']} sig_w={e['sigma_within_j']} "
                    f"med|.|={e['median_abs_level']} CV_b={e['cv_b']} "
                    f"r_lev={e['r_inf_pearson_levels']}/{e['r_inf_spearman_levels']} "
                    f"r_wc={e['r_inf_pearson_within_cell']}/{e['r_inf_spearman_within_cell']} "
                    f"med|d_in|={e['median_abs_delta_in']} sd={e['sd_delta_in']} "
                    f"floor={e['floor']} mde80_10={e['mde80_10']} mde/floor={e['mde_over_floor']} "
                    f"ok_mde={e['ok_mde_le_floor']} suit={e['suitable']}")
    tlog("table_done")

    arm_pooled = {k: pooled_arm_stats(ok, k) for k in CHANNELS}
    arm_by_d = {str(d): {k: pooled_arm_stats([r for r in ok if r["d"] == d], k) for k in CHANNELS}
                for d in DGRID}
    logline("=== high vs low (pooled по всем клеткам) ===")
    for k in CHANNELS:
        a = arm_pooled[k]
        logline(f"  {k:14s} nH={a['n_high']} nL={a['n_low']} meanH={a['mean_high']} "
                f"meanL={a['mean_low']} sdH={a['sd_high']} sdL={a['sd_low']} "
                f"medH={a['median_high']} medL={a['median_low']} "
                f"shareH={a['share_pos_high']} shareL={a['share_pos_low']}")

    # ── ранжирование по mde/floor (панель «all») ──
    rank = sorted(CHANNELS, key=lambda k: (table[k]["all"]["mde_over_floor"]
                                           if table[k]["all"]["mde_over_floor"] is not None
                                           else 9e9))
    summary = []
    for k in rank:
        e = table[k]["all"]
        summary.append({"channel": k, "suitable": e["suitable"],
                        "mde_over_floor": e["mde_over_floor"], "mde80_10": e["mde80_10"],
                        "floor": e["floor"], "cv_delta_in": e["cv_delta_in"],
                        "r_inf_pearson_within_cell": e["r_inf_pearson_within_cell"],
                        "r_inf_pearson_levels": e["r_inf_pearson_levels"],
                        "cv_b": e["cv_b"], "n_cells": e["n_cells"],
                        "n_cells_required": e["n_cells_required"],
                        "suitable_levels_corr": e["suitable_levels_corr"]})
    logline("=== СВОДКА (ранг по mde/floor, панель all) ===")
    for s in summary:
        logline(f"  {s['channel']:14s} suit={s['suitable']} mde/floor={s['mde_over_floor']} "
                f"mde80_10={s['mde80_10']} floor={s['floor']} cv={s['cv_delta_in']} "
                f"r_wc={s['r_inf_pearson_within_cell']} r_lev={s['r_inf_pearson_levels']} "
                f"CV_b={s['cv_b']} ncell={s['n_cells']} n_треб={s['n_cells_required']}")
    tlog("rank_done")

    corr = corr_matrices(ok, cells, CHANNELS)
    logline("=== корреляции каналов между собой (levels | within_cell, Пирсон) ===")
    for a in CHANNELS:
        logline("  " + a.ljust(14) + " ".join(
            f"{b}:{'' if corr['levels'][a][b] is None else '%.2f' % corr['levels'][a][b]}"
            f"/{'' if corr['within_cell'][a][b] is None else '%.2f' % corr['within_cell'][a][b]}"
            for b in CHANNELS))

    comp = {"pooled": composites(cells, CHANNELS, base="inf", d_only=None)}
    for d in DGRID:
        comp[f"d{d}"] = composites(cells, CHANNELS, base="inf", d_only=d)
    best_pair = comp["pooled"]["orthogonal_only"][0] if comp["pooled"]["orthogonal_only"] else None
    best_pair_any = comp["pooled"]["all_pairs_ranked"][0] if comp["pooled"]["all_pairs_ranked"] else None
    logline("=== композиты C = Delta_inf + w*s*Delta_X (панель all) ===")
    ia = comp["pooled"]["inf_alone"]
    logline(f"  inf alone: n={ia['n_cells']} sd={ia['sd_delta']} med|d|={ia['median_abs_delta']} "
            f"floor={ia['floor']} mde80_10={ia['mde80_frozen']} mde/floor={ia['mde_over_floor']}")
    for c in comp["pooled"]["all_pairs_ranked"][:8]:
        logline(f"  {c['pair']} w={c['weight_w']:+.2f} s={c['scale_s']} r_panel={c['r_delta_panel']} "
                f"orth={c['orthogonal']} sd={c['sd_delta']} med|d|={c['median_abs_delta']} "
                f"floor={c['floor']} mde80_10={c['mde80_10']} mde/floor={c['mde_over_floor']} "
                f"ok={c['ok_mde_le_floor']}")

    # ── вердикт зонда ──
    suitable = [s for s in summary if s["suitable"]]
    suitable_lvl = [s for s in summary if s["suitable_levels_corr"]]
    best = suitable[0] if suitable else None
    headline = {
        "n_cells_total": len(cells),
        "n_cells_nonthin": sum(1 for c in cells if not c["thin"]),
        "n_ok_rows": len(ok),
        "gate_mde80_10_le_floor_inf": table["inf"]["all"]["ok_mde_le_floor"],
        "inf_mde80_10": table["inf"]["all"]["mde80_10"], "inf_floor": table["inf"]["all"]["floor"],
        "inf_mde_over_floor": table["inf"]["all"]["mde_over_floor"],
        "suitable_channels_within_cell_corr": [s["channel"] for s in suitable],
        "suitable_channels_levels_corr": [s["channel"] for s in suitable_lvl],
        "best_channel": None if not best else {
            "channel": best["channel"], "mde80_10": best["mde80_10"], "floor": best["floor"],
            "mde_over_floor": best["mde_over_floor"],
            "r_inf_pearson_within_cell": best["r_inf_pearson_within_cell"],
            "r_inf_pearson_levels": best["r_inf_pearson_levels"], "cv_delta_in": best["cv_delta_in"]},
        "best_by_mde_over_floor": {"channel": summary[0]["channel"],
                                   "mde_over_floor": summary[0]["mde_over_floor"],
                                   "mde80_10": summary[0]["mde80_10"],
                                   "floor": summary[0]["floor"],
                                   "r_inf_within_cell": summary[0]["r_inf_pearson_within_cell"]},
        "best_orthogonal_composite": best_pair,
        "best_composite_any": best_pair_any,
        "identity_dev_max": fnum(idmax), "identity_dev_hook_max": fnum(hookmax),
        "dev_instr_by_doc": instr_dev, "dev_hidden_by_doc": hidden_dev,
        "K_greedy_used": K_greedy, "reductions": reductions,
        "note": "зонд, не вердикт: панель = 12 клеток (4 doc x 3 d), sd из 11 до в/н; "
                "корреляционный гейт |r| >= 0.5 (within-cell Пирсон — primary); "
                "n_cells_required — сколько клеток нужно при том же sd",
    }
    logline("=== HEADLINE ===")
    for k_, v_ in headline.items():
        logline(f"  {k_}: {json.dumps(v_, ensure_ascii=False)}")
    tlog("headline_done")

    payload = dict(source="s11_v3_probe_zoo", kind="probe_no_verdict",
                   machine="s11_v3_influence (зонд меню наблюдаемых, стратифицированный; "
                           "НЕ машина вердикта)",
                   script_sha256=self_sha, pool_sha256=pool_sha, pool_fp=pool["fp"],
                   model=MODEL, device="cpu", dtype="fp32", threads=4, seed=SEED, k_rep=1,
                   coef_frozen_mde80=COEF_FROZEN, coef_of_n_10=fnum(coef_n(10)),
                   have_scipy=bool(HAVE_SCIPY), floor_rel=FLOOR_REL, corr_gate=CORR_GATE,
                   orth_gate=ORTH_GATE, n_mde_main=N_MDE_MAIN, started_at=started,
                   finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                   wall_s=round(time.time() - T0, 1), docs=DOCS, doc_T=Ts, t_pred=T_PRED,
                   d_grid=DGRID, greedy_d=GREEDY_D, win_resid=WIN, channels=CHANNELS,
                   n_per_arm=N_PER_ARM, window_planned=W_WINDOW, window_ext=W_WINDOW_EXT,
                   K_greedy_planned=K_GREEDY_PLAN, K_greedy_used=K_greedy,
                   reductions=reductions, rate_s_per_forward=round(rate, 3),
                   n_forwards=n_fwd["n"], n_rows=len(rows), n_ok=len(ok),
                   identity_dev_max=fnum(idmax), identity_dev_hook_max=fnum(hookmax),
                   dev_instr_by_doc=instr_dev, dev_hidden_by_doc=hidden_dev,
                   median_abs_inf_by_d=m_inf, selection=sel_info, plan=plan, rows=rows,
                   cells=cells, table_by_channel=table, summary_ranked=summary,
                   arm_pooled=arm_pooled, arm_by_d=arm_by_d, correlations=corr,
                   composites=comp, headline=headline, marker=MARKER)
    for p_ in (CANON_ART, args.out):
        dump_json_atomic(payload, p_)
    with open(args.log) as f:
        body = f.read()
    with open(CANON_LOG, "w") as f:
        f.write(body)
    logline(f"ARTIFACT {CANON_ART} sha={sha256_file(CANON_ART)[:16]} copy={args.out} "
            f"log_copy={CANON_LOG} log_md5={md5_file(args.log)} wall={payload['wall_s']}s")
    STATUS["status"] = "ok"
    mlog({"finished_at": datetime.datetime.now().isoformat(timespec="seconds"), "status": "ok",
          "duration_s": round(time.time() - T0, 1), "n_ok": len(ok),
          "n_forwards": n_fwd["n"], "rate_s_per_forward": round(rate, 3)})
    if RUN is not None:
        try:
            RUN.finish()
        except Exception:                                            # noqa: BLE001
            pass
    logline(MARKER)
    with open(args.log) as f, open(CANON_LOG, "w") as g:
        g.write(f.read())


if __name__ == "__main__":
    try:
        main()
    finally:
        if RUN is not None:
            try:
                RUN.log({"finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                         "status": STATUS["status"],
                         "duration_s": round(time.time() - T0, 1)}, step=time.time() - T0)
                RUN.finish()
            except Exception:                                        # noqa: BLE001
                pass
