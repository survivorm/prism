"""S11 v3 — зонд ПЛОТНОЙ выборки токенов (внутри-клеточный контраст high vs low).

Гипотеза архитектора: узкое место прежних зондов — МЕЖКЛЕТОЧНЫЙ контраст (сравниваются
разные doc/t). Здесь контраст `high vs low` строится ВНУТРИ клетки (doc, t, d) по W=8
соседним позициям j => конфаунд doc/t исчезает, а дисперсия контраста падает как 1/sqrt(n_j).

Правило замены — дословно §2 ТЗ docs/TZ_S11_r3_influence.md (k_rep = 1):
  bucket(c) = B1 (c==1) / B2 (c in {2,3}) / B3 (c>=4); cnt_t(id) = #{k <= t: ids[k]=id};
  кандидаты — уникальные id контекста ids[0..t] того же КЛАССОВОГО бакета, j' != ids[j];
  rng = default_rng(SEED + crc32(f"{doc}|{j}") % 100003), SEED = 20261202;
  resid(j) = #{k in [t-32, t], k != j: ids[k] == ids[j]}; high <=> resid >= 1, low <=> resid == 0.

Дизайн: docs 0..3 (пилотный сплит), t = 224, d in {1,8,16}, окно W позиций
j_i = t + 1 - d - i, i = 0..W-1. Один ce0 на (doc,t), переиспользуется.
Наблюдаемые на пару (j, j'): inf, kl, margin, d_rank, top5_overlap, d_entropy, d_top1p.

Конвенции знака (для d_rank/d_entropy/d_top1p): d_rank = rank0 - rank_j (>0 — y поднялся в
сортировке, т.е. замена ПОМОГЛА предсказанию, согласованно с inf = ce0 - cej > 0 «мешала»);
d_entropy = H(p_j) - H(p_0); d_top1p = p_j[y] - p_0[y]; top5_overlap = |top5_0 & top5_j|.

Артефакт: results/local_probe/s11_v3_probe_dense.json (+ --out копия),
лог: logs/S11/s11_v3_probe_dense.log (+ --log копия). Вердикта нет: `probe_no_verdict`.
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

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

POOL = os.path.join(ROOT, "data", "calib_pins",
                    "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json")
POOL_SHA = "251ea70a8c6925a21f50aba141a28d8e4a53c10fa019810119b2b0ce176692ca"
CANON_ART = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_dense.json")
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_dense.log")

MODEL = "gpt2"
DOCS = [0, 1, 2, 3]                 # пилотный сплит (ТЗ §1)
T_PRED = 224
DGRID = [1, 8, 16]
W_FULL = 8                          # позиций j на клетку
W_SMALL = 5                         # stop-правило: ставка > 2 с/форвард => W = 5
RATE_LIMIT_S = 2.0
WIN = 32                            # окно resid (ТЗ §2)
SEED = 20261202
COEF_FROZEN = 1.6625                # t_{0.975,4}+t_{0.80,4} (ТЗ §5, заморожено: n = 5)
N_GRID_MDE = (4, 10, 16, 24)          # n_doc, при которых считается mde_80
COEF_FALLBACK = 2.8016                # z_{.975}+z_{.80} (large-n предел), если нет scipy
N_DOCS_MAIN = 10                    # порог пригодности: mde_80(10) <= floor
FLOOR_REL = 0.1
OBS = ["inf", "kl", "margin", "d_rank", "top5_overlap", "d_entropy", "d_top1p"]
CALIB_FORWARDS = 6
MARKER = "S11_V3_PROBE_DENSE_DONE"

_logf = None
torch = None                        # bind в main()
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


# ── правила ТЗ §2 ─────────────────────────────────────────────────────────────
def bucket(c):
    if c == 1:
        return "B1"
    if c in (2, 3):
        return "B2"
    return "B3"


def resid_of(ids, t, j):
    """#{k in [t-WIN, t], k != j : ids[k] == ids[j]} — окно ИСКЛЮЧАЕТ позицию j."""
    tok = ids[j]
    lo = max(0, t - WIN)
    return sum(1 for k in range(lo, t + 1) if k != j and ids[k] == tok)


def candidates(cnt_t, ids_until_t, tok):
    """Уникальные id контекста ids[0..t] того же классового бакета, j' != ids[j]."""
    b = bucket(cnt_t[tok])
    return sorted({x for x in set(ids_until_t) if x != tok and bucket(cnt_t.get(x, 0)) == b})


def pick_jp(doc_i, j, cand):
    """k_rep = 1: rng = default_rng(SEED + crc32(f"{doc}|{j}") % 100003)."""
    rng = np.random.default_rng(SEED + zlib.crc32(f"{doc_i}|{j}".encode()) % 100003)
    return int(cand[int(rng.integers(len(cand)))])


def margin(lp, y):
    """m = lp[y] - max_{v != y} lp[v] (свободная альтернатива CE)."""
    my = float(lp[y])
    lp2 = lp.clone()
    lp2[y] = float("-inf")
    return my - float(lp2.max())


def rank_of(lp, y):
    """1 + #{v: lp[v] > lp[y]} — позиция y в сортировке логитов (1 = top1)."""
    return int(1 + int((lp > lp[y]).sum()))


def topk_set(lp, k=5):
    return set(int(x) for x in torch.topk(lp, k).indices.tolist())


def ent(lp):
    p = lp.exp()
    return float(-(p * lp).sum())


# ── статистика ────────────────────────────────────────────────────────────────
def sd1(a):
    a = np.asarray([x for x in a if x is not None], float)
    return None if len(a) < 2 else float(a.std(ddof=1))


try:                                                    # точные квантили t (если есть scipy)
    from scipy import stats as _sps

    def coef_n(n):
        return float(_sps.t.ppf(0.975, n - 1) + _sps.t.ppf(0.80, n - 1))
    HAVE_SCIPY = True
except Exception:                                       # noqa: BLE001
    HAVE_SCIPY = False

    def coef_n(n):
        return COEF_FALLBACK


def mde_pack(deltas):
    """Панель Delta_in (одна величина на документ). mde = coef*sd/sqrt(n_doc).

    mde80_frozen_coef — замороженный 1.6625 (ТЗ §5, выведен при n=5) — ПЕРВИЧНО по заданию;
    mde80_coef_of_n — коэффициент от собственного n (чувствительность: 1.6625 при n=10
    занижает mde примерно вдвое, t_{.975,9}+t_{.80,9} = 3.1456).
    """
    a = np.asarray([x for x in deltas if x is not None], float)
    sd = sd1(a)
    med_abs = float(np.median(np.abs(a))) if len(a) else None
    floor = None if (med_abs is None or med_abs <= 0) else FLOOR_REL * med_abs
    per_n = {}
    for n in N_GRID_MDE:
        mf = None if sd is None else COEF_FROZEN * sd / math.sqrt(n)
        mn = None if sd is None else coef_n(n) * sd / math.sqrt(n)
        per_n[str(n)] = {
            "coef_frozen": COEF_FROZEN, "coef_of_n": fnum(coef_n(n)),
            "mde80_frozen_coef": fnum(mf), "mde80_coef_of_n": fnum(mn),
            "floor_over_mde_frozen": None if (mf is None or floor is None) else fnum(floor / mf),
            "ok_mde80_le_floor": None if (mf is None or floor is None) else bool(mf <= floor),
        }
    n_req_f = None
    if sd is not None and floor is not None:
        n_req_f = int(math.ceil((COEF_FROZEN * sd / floor) ** 2))
    n_req_n = None
    if sd is not None and floor is not None:
        n = 10
        for _ in range(200):
            need = int(math.ceil((coef_n(n) * sd / floor) ** 2))
            if need <= n:
                break
            n = need
        n_req_n = n
    return {"n_cells": int(len(a)), "sd_delta": fnum(sd),
            "median_abs_delta": fnum(med_abs), "floor_nat": fnum(floor),
            "cv_delta": None if (sd is None or med_abs in (None, 0)) else fnum(sd / med_abs),
            "mde80_by_ndoc": per_n,
            "mde80_10_frozen": fnum(None if sd is None else COEF_FROZEN * sd / math.sqrt(10)),
            "mde80_10_coef_of_n": fnum(None if sd is None else coef_n(10) * sd / math.sqrt(10)),
            "ok_mde80_10_le_floor": None if (sd is None or floor is None)
            else bool(COEF_FROZEN * sd / math.sqrt(10) <= floor),
            "n_doc_required_frozen_coef": n_req_f, "n_doc_required_coef_of_n": n_req_n}


def pooled_sd(groups):
    num, den = 0.0, 0
    for g in groups:
        g = np.asarray(g, float)
        if len(g) >= 2:
            num += (len(g) - 1) * float(g.var(ddof=1))
            den += len(g) - 1
    return None if den == 0 else float(np.sqrt(num / den))


def two_way(mat):
    """Аддитивная two-way (doc x j) по полным строкам/столбцам: доли SS и sd эффектов."""
    M = np.asarray(mat, float)
    keep_c = np.where(np.isfinite(M).all(axis=0))[0]
    M = M[:, keep_c]
    keep_r = np.where(np.isfinite(M).all(axis=1))[0]
    M = M[keep_r, :]
    R, C = M.shape
    if R < 2 or C < 2:
        return None
    g = float(M.mean())
    ss_t = float(((M - g) ** 2).sum())
    ss_doc = C * float(((M.mean(axis=1) - g) ** 2).sum())
    ss_j = R * float(((M.mean(axis=0) - g) ** 2).sum())
    ss_res = max(0.0, ss_t - ss_doc - ss_j)
    df_res = (R - 1) * (C - 1)
    return {"n_doc": int(R), "n_j": int(C),
            "sd_doc_effect": fnum(math.sqrt(ss_doc / (R - 1))),
            "sd_j_effect": fnum(math.sqrt(ss_j / (C - 1))),
            "sd_resid": fnum(math.sqrt(ss_res / df_res)) if df_res > 0 else None,
            "frac_ss_doc": fnum(ss_doc / ss_t if ss_t > 0 else None),
            "frac_ss_j": fnum(ss_j / ss_t if ss_t > 0 else None),
            "frac_ss_resid": fnum(ss_res / ss_t if ss_t > 0 else None)}


def corr_mat(vecs):
    """Парный Пирсон по попарно полным наблюдениям; vecs: {obs: [x...]}"""
    out = {}
    for a in OBS:
        out[a] = {}
        for b in OBS:
            xa, xb = np.asarray(vecs[a], float), np.asarray(vecs[b], float)
            m = np.isfinite(xa) & np.isfinite(xb)
            if int(m.sum()) < 4 or float(xa[m].std()) <= 0 or float(xb[m].std()) <= 0:
                out[a][b] = None
            else:
                out[a][b] = fnum(float(np.corrcoef(xa[m], xb[m])[0, 1]))
    return out


def arm_split(rows, key):
    """(values_high, values_low) по наблюдаемой key внутри набора строк."""
    hi = [r[key] for r in rows if r["w"] == "high" and r.get(key) is not None]
    lo = [r[key] for r in rows if r["w"] == "low" and r.get(key) is not None]
    return hi, lo


# ── панели/композиты ──────────────────────────────────────────────────────────
def cell_table(ok, t_pred=T_PRED):
    """Клетки (doc, t, d): n_high/n_low, mean/median/delta_in по каждой наблюдаемой."""
    cells = []
    for d in DGRID:
        for di in DOCS:
            rs = [r for r in ok if r["d"] == d and r["doc"] == di]
            if not rs:
                continue
            n_h = sum(1 for r in rs if r["w"] == "high")
            n_l = len(rs) - n_h
            cell = dict(doc=di, t=t_pred, d=d, n_rows=len(rs), n_high=n_h, n_low=n_l,
                        thin=bool(min(n_h, n_l) < 2),
                        js=[r["j"] for r in rs], arms=[r["w"] for r in rs],
                        resids=[r["resid"] for r in rs], cnts=[r["cnt"] for r in rs])
            for k in OBS:
                hi, lo = arm_split(rs, k)
                e = {"n_high": len(hi), "n_low": len(lo),
                     "mean_high": fnum(np.mean(hi)) if hi else None,
                     "mean_low": fnum(np.mean(lo)) if lo else None,
                     "delta_in": fnum(float(np.mean(hi) - np.mean(lo))) if hi and lo else None,
                     "sd_high": fnum(np.std(hi, ddof=1)) if len(hi) >= 2 else None,
                     "sd_low": fnum(np.std(lo, ddof=1)) if len(lo) >= 2 else None,
                     "median_delta_in": fnum(float(np.median(hi) - np.median(lo)))
                     if hi and lo else None,
                     "q90_abs_high": fnum(np.quantile(np.abs(hi), 0.9)) if hi else None,
                     "q90_abs_low": fnum(np.quantile(np.abs(lo), 0.9)) if lo else None}
                e["q90_abs_delta_in"] = None if (e["q90_abs_high"] is None or
                                                 e["q90_abs_low"] is None) else \
                    fnum(e["q90_abs_high"] - e["q90_abs_low"])
                if hi and lo:
                    e["share_pos_high"] = float(np.mean([1.0 if x > 0 else 0.0 for x in hi]))
                    e["share_pos_low"] = float(np.mean([1.0 if x > 0 else 0.0 for x in lo]))
                    e["share_pos_delta_in"] = fnum(e["share_pos_high"] - e["share_pos_low"])
                else:
                    e["share_pos_high"] = e["share_pos_low"] = e["share_pos_delta_in"] = None
                cell[k] = e
            cells.append(cell)
    return cells


def panel(cells, key, field="delta_in", d_only=None, docs_only=None):
    out = []
    for c in cells:
        if c["thin"] or (d_only is not None and c["d"] != d_only) \
           or (docs_only is not None and c["doc"] not in docs_only):
            continue
        v = c[key][field]
        if v is not None:
            out.append((c["doc"], c["d"], v))
    return out


def doc_level(cells, key, field="delta_in", scale_by_minf=None, d_only=None, agg="mean"):
    """doc -> агрегат по d (студентизация Delta/median|inf|(d), как шкала ТЗ §5)."""
    per = {}
    for c in cells:
        if c["thin"] or (d_only is not None and c["d"] != d_only):
            continue
        v = c[key][field]
        if v is None:
            continue
        if scale_by_minf:
            m = scale_by_minf.get(c["d"])
            if not m:
                continue
            v = v / m
        per.setdefault(c["doc"], []).append(v)
    def _agg(vals):
        return float(np.sum(vals)) if agg == "sum" else float(np.mean(vals))
    return {d: fnum(_agg(vs)) for d, vs in sorted(per.items())}


def composite_grid(doc_level_by_obs, label):
    """C = inf + w * s * X (s — match масштабов эффектов по median|.| панели), грид w."""
    base = {int(k): v for k, v in doc_level_by_obs["inf"].items() if v is not None}
    if len(base) < 2:
        return {"label": label, "n_docs_panel": len(base),
                "inf_alone": mde_pack(list(base.values())), "candidates": []}
    mb = float(np.median(np.abs(list(base.values()))))
    cands = []
    for k in OBS:
        if k == "inf":
            continue
        o = {int(a): b for a, b in doc_level_by_obs[k].items() if b is not None}
        ds = [d for d in sorted(base) if d in o]
        if len(ds) < 2:
            continue
        vb = np.array([base[d] for d in ds], float)
        vo = np.array([o[d] for d in ds], float)
        mo = float(np.median(np.abs(vo)))
        r = None
        if float(vb.std(ddof=1)) > 0 and float(vo.std(ddof=1)) > 0:
            r = fnum(float(np.corrcoef(vb, vo)[0, 1]))
        if mo <= 0:
            cands.append({"observable": k, "r_doc_panel": r, "best": None})
            continue
        s = mb / mo
        best = None
        for w in [round(-1.5 + 0.25 * i, 2) for i in range(13)]:
            pack = mde_pack([base[d] + w * s * o[d] for d in ds])
            ratio = pack["mde80_by_ndoc"]["10"]["floor_over_mde_frozen"]
            cand = {"observable": k, "weight_w": w, "scale_s": fnum(s), "r_doc_panel": r,
                    "sd_delta": pack["sd_delta"], "median_abs_delta": pack["median_abs_delta"],
                    "floor_nat": pack["floor_nat"],
                    "mde80_10_frozen": pack["mde80_10_frozen"],
                    "mde80_10_coef_of_n": pack["mde80_10_coef_of_n"],
                    "floor_over_mde_frozen": ratio,
                    "ok_mde80_10_le_floor": pack["ok_mde80_10_le_floor"],
                    "n_doc_required_frozen_coef": pack["n_doc_required_frozen_coef"],
                    "n_doc_required_coef_of_n": pack["n_doc_required_coef_of_n"]}
            if best is None or ((ratio or -1) > (best["floor_over_mde_frozen"] or -1)):
                best = cand
        cands.append({"observable": best["observable"], "r_doc_panel": best["r_doc_panel"],
                      "best": best})
    cands = [c for c in cands if c and c.get("best")]
    cands.sort(key=lambda c: -(c["best"]["floor_over_mde_frozen"] or -1))
    return {"label": label, "n_docs_panel": len(base),
            "inf_alone": mde_pack(list(base.values())), "candidates": cands}


# ── основная часть ────────────────────────────────────────────────────────────
def build_plan(ids_all):
    plan = []
    for di in DOCS:
        ids = ids_all[di]
        t = T_PRED
        if t + 1 >= len(ids):                       # гейт ТЗ §1: t+1 <= T-1
            plan.append(dict(doc=di, t=t, d=None, i=None, j=None, status="t_gate"))
            continue
        cnt_t = {}
        for x in ids[:t + 1]:
            cnt_t[x] = cnt_t.get(x, 0) + 1
        ctx_ids, y = ids[:t + 1], ids[t + 1]
        for d in DGRID:
            for i in range(W_FULL):
                j = t + 1 - d - i
                if j < 0:
                    plan.append(dict(doc=di, t=t, d=d, i=i, j=j, status="j_negative"))
                    continue
                tok = ids[j]
                res = resid_of(ids, t, j)
                cand = candidates(cnt_t, ctx_ids, tok)
                rec = dict(doc=di, t=t, d=d, i=i, j=j, cnt=cnt_t[tok], resid=res,
                           w="high" if res >= 1 else "low", n_cand=len(cand), tok=tok, y=y)
                rec["status"] = "ok" if cand else "no_bucket_substitute"
                if cand:
                    rec["jp"] = pick_jp(di, j, cand)
                plan.append(rec)
    return plan


def main():
    global _logf, RUN, torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/s11_dense.log")
    ap.add_argument("--out", default="/tmp/s11_dense.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="без модели: только сетка клеток/кандидатов/рук")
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
    logline(f"S11_V3_PROBE_DENSE start {started} model={MODEL} docs={DOCS} t={T_PRED} "
            f"d={DGRID} W={W_FULL} seed={SEED} script_sha={self_sha[:16]}")
    logline(f"pool sha={pool_sha[:16]} fp={pool['fp']} (ожидаемый sha16={POOL_SHA[:16]})")
    assert pool_sha == POOL_SHA, f"G8: sha пула {pool_sha} != {POOL_SHA}"
    logline("mde-коэффициенты: frozen=%.4f | coef_of_n=%s (scipy=%s)" % (
        COEF_FROZEN, {n: round(coef_n(n), 4) for n in N_GRID_MDE}, HAVE_SCIPY))

    if not args.no_trackio:
        try:
            import trackio
            RUN = trackio.init(project="prism", name="expS11_probe_dense_r2", group="PROBE",
                              config={"started_at": started, "device": "cpu", "model": MODEL,
                                      "log": args.log, "revision": "r2",
                                      "revision_note": "r1 = crash NameError в анализе "
                                                       "(после форвардов), не засчитан",
                                      "script_sha": self_sha, "seed": SEED,
                                      "pool_sha256": pool_sha, "t_pred": T_PRED,
                                      "d_grid": DGRID, "W": W_FULL})
        except Exception as e:                                       # noqa: BLE001
            RUN = None
            logline(f"trackio init FAILED: {type(e).__name__}: {e} — продолжаю без trackio")

    def tlog(name):
        if RUN is None:
            return
        try:
            RUN.log({"stage": name, "stage_s": round(time.time() - T0, 1)},
                    step=time.time() - T0)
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
    logline(f"tokenized T(doc0..3)={[len(ids_all[i]) for i in range(4)]} used={Ts} "
            f"(gpt2, add_special_tokens=False)")
    assert min(Ts) > T_PRED + 1, f"ГЕЙТ ТЗ: t+1 <= T-1 нарушен, T={Ts}"

    plan = build_plan(ids_all)
    n_ok_plan = sum(1 for p in plan if p["status"] == "ok")
    uniq_fwd = len({(p["doc"], p["j"], p["jp"]) for p in plan if p["status"] == "ok"})
    n_fwd_plan = 2 * len(DOCS) + uniq_fwd + CALIB_FORWARDS
    logline(f"grid: rows={len(plan)} ok={n_ok_plan} "
            f"no_bucket_sub={sum(1 for p in plan if p['status']=='no_bucket_substitute')} "
            f"j_negative={sum(1 for p in plan if p['status']=='j_negative')} "
            f"unique(j,jp)={uniq_fwd} forwards_plan<={n_fwd_plan}")
    n_h = sum(1 for p in plan if p["status"] == "ok" and p["w"] == "high")
    logline(f"руки (ok rows): high={n_h} low={n_ok_plan - n_h}")
    for p in plan:
        logline(f"  row doc={p['doc']} d={p['d']} i={p['i']} j={p['j']} cnt={p.get('cnt')} "
                f"resid={p.get('resid')} w={p.get('w')} n_cand={p.get('n_cand')} "
                f"jp={p.get('jp')} status={p['status']}")
    tlog("grid_built")
    if args.dry_run:
        dump_json_atomic(dict(source="s11_v3_probe_dense_dryrun", script_sha256=self_sha,
                              pool_sha256=pool_sha, plan=plan, marker=MARKER), args.out)
        logline(f"DRY-RUN artifact {args.out}")
        STATUS["status"] = "ok"
        logline(MARKER + " (dry-run)")
        return

    import torch as _t
    torch = _t
    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    logline(f"model loaded wall={time.time()-T0:.1f}s")
    tlog("model_loaded")

    def fwd(ctx):
        out = model(torch.tensor([ctx]))
        return torch.log_softmax(out.logits[0, -1].float(), -1)

    # ── калибровка ставки (CALIB_FORWARDS форвардов на контексте длины t+1) ──
    ctx0 = list(ids_all[DOCS[0]][:T_PRED + 1])
    ctx0[200] = ctx0[5]
    t_cal = time.time()
    for _ in range(CALIB_FORWARDS):
        fwd(ctx0)
    rate = (time.time() - t_cal) / CALIB_FORWARDS
    w_used = W_SMALL if rate > RATE_LIMIT_S else W_FULL
    logline(f"calibration: {CALIB_FORWARDS} fwd rate={rate:.2f} s/fwd (ctx len={len(ctx0)}) "
            f"projection={rate*n_fwd_plan/60:.1f} min => W_used={w_used}")
    if w_used != W_FULL:
        for p in plan:
            if p["i"] is not None and p["i"] >= W_SMALL and p["status"] == "ok":
                p["status"] = "dropped_by_rate"
        logline(f"STOP-RULE: ставка {rate:.2f} с/форвард > {RATE_LIMIT_S} => W срезан "
                f"{W_FULL} -> {W_SMALL} (строки i>={W_SMALL}: status=dropped_by_rate)")
    mlog({"rate_s_per_forward": round(rate, 3), "W_used": w_used,
          "projection_s": round(rate * n_fwd_plan, 1)})
    tlog("calibrated")

    # ── прогон ──
    n_fwd, rows = 0, []
    for di in DOCS:
        ids = ids_all[di]
        t, y = T_PRED, ids[T_PRED + 1]
        ctx_ids = ids[:t + 1]
        cnt_t = {}
        for x in ctx_ids:
            cnt_t[x] = cnt_t.get(x, 0) + 1
        lp0 = fwd(ctx_ids)
        n_fwd += 1
        ce0, m0 = float(-lp0[y]), margin(lp0, y)
        p0, r0, t5_0, h0 = lp0.exp(), rank_of(lp0, y), topk_set(lp0), ent(lp0)
        ce0b = float(-fwd(ctx_ids)[y])                    # G1/G3: повторный forward базиса
        n_fwd += 1
        identity_dev = abs(ce0 - ce0b)
        if identity_dev != 0.0:
            logline(f"  WARN G1/G3 identity_dev={identity_dev} doc={di}")
        cache = {}
        for base in [p for p in plan if p["doc"] == di]:
            if base["status"] != "ok":
                rows.append(dict(base, ce0=ce0))
                continue
            j, jp, tok = base["j"], base["jp"], base["tok"]
            assert jp != tok, "G2: j' == ids[j]"
            assert bucket(cnt_t.get(jp, 0)) == bucket(cnt_t[tok]), "G2: j' из другого бакета"
            key = (j, jp)
            if key not in cache:
                ctx = list(ctx_ids)
                ctx[j] = jp
                assert len(ctx) == len(ctx_ids), "G2: длина контекста изменена"
                lpj = fwd(ctx)
                n_fwd += 1
                cache[key] = dict(cej=float(-lpj[y]),
                                  kl=float(torch.sum(p0 * (lp0 - lpj))),
                                  margin=fnum(m0 - margin(lpj, y)),
                                  d_rank=float(r0 - rank_of(lpj, y)),
                                  top5_overlap=float(len(t5_0 & topk_set(lpj))),
                                  d_entropy=fnum(ent(lpj) - h0),
                                  d_top1p=fnum(float(lpj.exp()[y]) - float(p0[y])))
            r = dict(base)
            r.update(ce0=ce0, margin0=m0, rank0=r0, ent0=fnum(h0), p0y=fnum(float(p0[y])),
                     identity_dev=identity_dev, **cache[key])
            r["inf"] = fnum(ce0 - r["cej"])
            rows.append(r)
        logline(f"  doc={di} ce0={ce0:.4f} m0={m0:.3f} rank0={r0} n_fwd={n_fwd} "
                f"wall={time.time()-T0:.1f}s")
    tlog("forwards_done")

    idmax = max((r.get("identity_dev") or 0.0) for r in rows)
    assert idmax == 0.0, f"G1/G3 INSTRUMENT_DEFECT: identity_dev_max={idmax} != 0"
    logline(f"G1/G3: identity_dev_max={idmax} (битовая воспроизводимость базиса)")
    ok = [r for r in rows if r.get("status") == "ok"]
    logline(f"rows={len(rows)} ok={len(ok)} n_fwd={n_fwd} "
            f"rate_actual={(time.time()-T0)/max(n_fwd,1):.2f} s/fwd")
    for r in ok:
        logline(f"  ok doc={r['doc']} d={r['d']:2d} i={r['i']} j={r['j']} cnt={r['cnt']} "
                f"resid={r['resid']} w={r['w']:4s} inf={r['inf']:+.5f} kl={r['kl']:.5f} "
                f"margin={r['margin']:+.4f} d_rank={r['d_rank']:+.0f} top5={r['top5_overlap']:.0f} "
                f"d_ent={r['d_entropy']:+.4f} d_p1={r['d_top1p']:+.5f} ce0={r['ce0']:.4f}")

    # шкала студентизации: median|inf|(d) по всем ok-строкам данного d (ТЗ §5)
    m_inf = {}
    for d in DGRID:
        v = [r["inf"] for r in ok if r["d"] == d and r.get("inf") is not None]
        m_inf[d] = fnum(float(np.median(np.abs(v)))) if v else None
    logline("median|inf|(d) = " + " ".join(f"d{d}:{m_inf[d]}" for d in DGRID))

    cells = cell_table(ok)
    logline("=== клетки (doc,t,d): n_high/n_low | thin | mean_high/mean_low/delta_in (inf) ===")
    for c in cells:
        e = c["inf"]
        logline(f"  cell doc={c['doc']} d={c['d']:2d} n={c['n_rows']} nh={c['n_high']} "
                f"nl={c['n_low']} thin={c['thin']} | inf: mh={e['mean_high']} ml={e['mean_low']} "
                f"d_in={e['delta_in']} | d_rank d_in={c['d_rank']['delta_in']} "
                f"top5 d_in={c['top5_overlap']['delta_in']} "
                f"d_ent d_in={c['d_entropy']['delta_in']}")

    # ── (2) дисперсионные компоненты ──
    anova, sdj = {}, {}
    for d in DGRID:
        sdj[d] = {}
        for k in OBS:
            mat = [[next((r[k] for r in ok if r["doc"] == di and r["d"] == d and r["i"] == i),
                         float("nan")) for i in range(w_used)] for di in DOCS]
            anova.setdefault(str(d), {})[k] = two_way(mat)
        allj = [[r["inf"] for r in ok if r["doc"] == di and r["d"] == d] for di in DOCS]
        arm = [[r["inf"] for r in ok if r["doc"] == di and r["d"] == d and r["w"] == w]
               for di in DOCS for w in ("high", "low")]
        sdj[d]["sigma_between_j_all_j"] = fnum(pooled_sd([g for g in allj if len(g) >= 2]))
        sdj[d]["sigma_between_j_within_arm"] = fnum(pooled_sd([g for g in arm if len(g) >= 2]))

    # ── (3),(4) панели Delta_in: mean / median / share_pos / q90(|inf|) + mde ──
    ALT = [("mean_high_minus_mean_low", "delta_in"), ("median_high_minus_median_low",
           "median_delta_in"), ("share_pos_high_minus_low", "share_pos_delta_in"),
           ("q90_abs_high_minus_low", "q90_abs_delta_in")]
    power = {}
    for d in DGRID:
        for agg_name, field in ALT:
            pan = [v for (_doc, _dd, v) in panel(cells, "inf", field, d_only=d)]
            power[f"d{d}|inf|{agg_name}"] = mde_pack(pan)
    for k in OBS:                                    # mean-контраст по всем наблюдаемым, per-d
        for d in DGRID:
            power[f"d{d}|{k}|mean"] = mde_pack([v for (_doc, _dd, v)
                                               in panel(cells, k, "delta_in", d_only=d)])
    # глобальные панели по документам: Delta/doc, студентизованные median|inf|(d)
    dl_mean, power_g = {}, {}
    for k in OBS:
        dl_mean[k] = doc_level(cells, k, "delta_in", scale_by_minf=m_inf)
        power_g[f"global|{k}|mean_std"] = mde_pack(list(dl_mean[k].values()))
    for agg_name, field in ALT[1:]:
        dl = doc_level(cells, "inf", field, scale_by_minf=m_inf)
        power_g[f"global|inf|{agg_name}_std"] = mde_pack(list(dl.values()))

    logline("=== mde_80(n_doc) панели Delta_in (frozen coef 1.6625 | coef of n) ===")
    for key, p_ in list(power.items()) + list(power_g.items()):
        logline(f"  {key:34s} n={p_['n_cells']} sd={p_['sd_delta']} med|d|={p_['median_abs_delta']} "
                f"floor={p_['floor_nat']} mde80_10={p_['mde80_10_frozen']} "
                f"(coef_n {p_['mde80_10_coef_of_n']}) ok={p_['ok_mde80_10_le_floor']} "
                f"n_doc_треб={p_['n_doc_required_frozen_coef']} (coef_n "
                f"{p_['n_doc_required_coef_of_n']})")
    tlog("power_done")
    # ── (2b) ВТОРИЧНАЯ диагностика (помечена; НЕ панель правила §2). Primary-панель
    # схлопнута: high-рука редка, min(n_high,n_low) < 2 в 9/12 клеток. Тот же контраст
    # считается ВНУТРИ ДОКА по всем ok-строкам, каждая наблюдаемая студентизована своим
    # median|.| по данному d (иначе d=1 доминирует из-за 96x разброса шкалы inf).
    m_obs = {}
    for d in DGRID:
        m_obs[d] = {}
        for k in OBS:
            v = [abs(r[k]) for r in ok if r["d"] == d and r.get(k) is not None]
            m_obs[d][k] = fnum(float(np.median(v))) if v else None
    for r in ok:
        for k in OBS:
            m = m_obs[r["d"]][k]
            r["z_" + k] = fnum(r[k] / m) if (m and r.get(k) is not None) else None
    sec, sec_counts = {}, {}
    for di in DOCS:
        rs = [r for r in ok if r["doc"] == di]
        sec_counts[str(di)] = {"n_rows": len(rs),
                               "n_high": sum(1 for r in rs if r["w"] == "high"),
                               "n_low": sum(1 for r in rs if r["w"] == "low")}
    for k in OBS:
        per = {}
        for di in DOCS:
            hi, lo = arm_split([r for r in ok if r["doc"] == di], "z_" + k)
            if len(hi) >= 2 and len(lo) >= 2:
                per[di] = fnum(float(np.mean(hi) - np.mean(lo)))
        sec[k] = per
    power_sec = {k: mde_pack(list(sec[k].values())) for k in OBS}
    comp_sec = composite_grid(sec, "secondary_within_doc_z")
    p_high = float(np.mean([1.0 if r["w"] == "high" else 0.0 for r in ok])) if ok else None
    q = 1.0 - p_high
    p_thin_w8 = q ** W_FULL + W_FULL * p_high * q ** (W_FULL - 1)
    logline("=== ВТОРИЧНО (within-doc, d-std): doc | nh/nl | delta_in(z_inf) | mde80_10 ===")
    for di in DOCS:
        logline(f"  doc={di} nh={sec_counts[str(di)]['n_high']} "
                f"nl={sec_counts[str(di)]['n_low']} d_in_z_inf={sec['inf'].get(di)}")
    for k in OBS:
        pk = power_sec[k]
        logline(f"  sec {k:14s} n={pk['n_cells']} sd={pk['sd_delta']} "
                f"med|d|={pk['median_abs_delta']} floor={pk['floor_nat']} "
                f"mde80_10={pk['mde80_10_frozen']} ok={pk['ok_mde80_10_le_floor']} "
                f"n_doc_треб={pk['n_doc_required_frozen_coef']}")
    logline(f"p_high={p_high:.4f} P(thin при W={W_FULL})={p_thin_w8:.3f} "
            f"W для n_high>=4: {int(math.ceil(4.0 / p_high)) if p_high else None}")
    tlog("secondary_done")

    # ── (5) корреляции наблюдаемых: уровни / внутри-клеточные / внутри-руки ──
    lvl, wc, wa = {k: [] for k in OBS}, {k: [] for k in OBS}, {k: [] for k in OBS}
    for c in cells:
        rs = [r for r in ok if r["doc"] == c["doc"] and r["d"] == c["d"]]
        for k in OBS:
            vals = [r[k] for r in rs if r.get(k) is not None]
            if not vals:
                continue
            mc = float(np.mean(vals))
            for w in ("high", "low"):
                sub = [r[k] for r in rs if r["w"] == w and r.get(k) is not None]
                mw = float(np.mean(sub)) if sub else mc
                for r in rs:
                    if r["w"] != w or r.get(k) is None:
                        continue
                    lvl[k].append(r[k])
                    wc[k].append(r[k] - mc)
                    wa[k].append(r[k] - mw)
    corr = {"levels": corr_mat(lvl), "within_cell": corr_mat(wc), "within_arm": corr_mat(wa)}
    sigma_within_arm = {k: fnum(pooled_sd([[x for x in wa[k]]])) for k in OBS}
    logline("=== корреляции (уровни | внутри-клеточные | внутри-руки), sigma_within_arm, "
            "mde80_10/global ===")
    for k in OBS:
        logline(f"  {k:14s} r(inf)={corr['levels']['inf'][k]} / {corr['within_cell']['inf'][k]} "
                f"/ {corr['within_arm']['inf'][k]}  sd_w={sigma_within_arm[k]}  "
                f"global mde80_10={power_g.get('global|' + k + '|mean_std', {}).get('mde80_10_frozen')} "
                f"floor={power_g.get('global|' + k + '|mean_std', {}).get('floor_nat')} "
                f"ok={power_g.get('global|' + k + '|mean_std', {}).get('ok_mde80_10_le_floor')}")

    # ── композиты C = inf + w*s*X ──
    comp = {"global_std": composite_grid(dl_mean, "global_std")}
    for d in DGRID:
        comp[f"d{d}"] = composite_grid({k: doc_level(cells, k, "delta_in", d_only=d)
                                       for k in OBS}, f"d{d}")
    logline("=== композиты C = inf + w*s*X (глобальная панель, std по median|inf|(d)) ===")
    ia = comp["global_std"]["inf_alone"]
    logline(f"  inf alone: n={ia['n_cells']} sd={ia['sd_delta']} med|d|={ia['median_abs_delta']} "
            f"floor={ia['floor_nat']} mde80_10={ia['mde80_10_frozen']} "
            f"ok={ia['ok_mde80_10_le_floor']} n_doc_треб={ia['n_doc_required_frozen_coef']}")
    for c in comp["global_std"]["candidates"]:
        b = c["best"]
        logline(f"  X={c['observable']:14s} w={b['weight_w']:+.2f} s={b['scale_s']} "
                f"r_panel={c['r_doc_panel']} sd={b['sd_delta']} med|d|={b['median_abs_delta']} "
                f"floor={b['floor_nat']} mde80_10={b['mde80_10_frozen']} "
                f"floor/mde={b['floor_over_mde_frozen']} ok={b['ok_mde80_10_le_floor']} "
                f"n_doc_треб={b['n_doc_required_frozen_coef']}")
    tlog("composite_done")

    best = comp["global_std"]["candidates"][0] if comp["global_std"]["candidates"] else None
    pk_inf = power_g["global|inf|mean_std"]
    d10_inf = pk_inf["mde80_by_ndoc"]["10"]
    gate_std_coef_of_n = (None if (d10_inf["mde80_coef_of_n"] is None or
                                  pk_inf["floor_nat"] is None)
                          else bool(d10_inf["mde80_coef_of_n"] <= pk_inf["floor_nat"]))
    headline = {
        "gate_mde80_10_le_floor_inf_global_frozen_coef":
            power_g["global|inf|mean_std"]["ok_mde80_10_le_floor"],
        "gate_mde80_10_le_floor_inf_global_coef_of_n": gate_std_coef_of_n,
        "inf_global_mde80_10": power_g["global|inf|mean_std"]["mde80_10_frozen"],
        "inf_global_floor": power_g["global|inf|mean_std"]["floor_nat"],
        "best_composite": None if not best else {
            "observables": ["inf", best["observable"]], "weight_w": best["best"]["weight_w"],
            "mde80_10": best["best"]["mde80_10_frozen"],
            "floor": best["best"]["floor_nat"],
            "ok_mde80_10_le_floor": best["best"]["ok_mde80_10_le_floor"],
            "n_doc_required": best["best"]["n_doc_required_frozen_coef"]},
        "primary_panel_nonthin_docs": power_g["global|inf|mean_std"]["n_cells"],
        "primary_thin_collapse": bool(power_g["global|inf|mean_std"]["n_cells"] <= 3),
        "secondary_within_doc_inf_mde80_10": power_sec["inf"]["mde80_10_frozen"],
        "secondary_gate_mde80_10_le_floor_inf": power_sec["inf"]["ok_mde80_10_le_floor"],
        "best_composite_secondary": None if not comp_sec["candidates"] else {
            "observables": ["inf", comp_sec["candidates"][0]["observable"]],
            "weight_w": comp_sec["candidates"][0]["best"]["weight_w"],
            "mde80_10": comp_sec["candidates"][0]["best"]["mde80_10_frozen"],
            "floor": comp_sec["candidates"][0]["best"]["floor_nat"],
            "ok": comp_sec["candidates"][0]["best"]["ok_mde80_10_le_floor"]},
        "p_high": fnum(p_high), "prob_thin_at_W8": fnum(p_thin_w8),
        "n_docs_pilot": len(DOCS),
        "note": "n_doc = 4 (пилот);sd панели из 4 точек — грубая оценка; вывод лишь о порядке",
    }
    logline("=== HEADLINE ===")
    for k_, v_ in headline.items():
        logline(f"  {k_}: {json.dumps(v_, ensure_ascii=False)}")

    payload = dict(source="s11_v3_probe_dense", kind="probe_no_verdict",
                   machine="s11_v3_influence (зонд плотной выборки, не машина вердикта)",
                   script_sha256=self_sha, pool_sha256=pool_sha, pool_fp=pool["fp"],
                   model=MODEL, device="cpu", dtype="fp32", seed=SEED, k_rep=1,
                   coef_frozen_mde80=COEF_FROZEN, coef_by_n={str(k): fnum(coef_n(k))
                                                             for k in N_GRID_MDE},
                   have_scipy=bool(HAVE_SCIPY), floor_rel=FLOOR_REL, n_docs_main=N_DOCS_MAIN,
                   started_at=started,
                   finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                   wall_s=round(time.time() - T0, 1), docs=DOCS, doc_T=Ts, t_pred=T_PRED,
                   d_grid=DGRID, win_resid=WIN, W_planned=W_FULL, W_used=w_used,
                   rate_s_per_forward=round(rate, 3), n_forwards=n_fwd,
                   n_rows=len(rows), n_ok=len(ok),
                   identity_dev_max=max((r.get("identity_dev") or 0.0 for r in ok), default=None),
                   median_abs_inf_by_d=m_inf, plan=plan, rows=rows, cells=cells,
                   anova_doc_x_j=anova, sigma_between_j=sdj,
                   power_by_d=power, power_global_by_doc=power_g,
                   doc_level_delta_in_std={k: dl_mean[k] for k in OBS},
                   correlations=corr, sigma_within_arm=sigma_within_arm, composites=comp,
                   headline=headline,
                   secondary_within_doc=dict(
                       note="помеченная диагностика: primary-панель thin; контраст внутри "
                            "doc по всем ok-строкам, каждая наблюдаемая /median|.| своего d",
                       scale_by_d_median_abs=m_obs, doc_delta_in=sec, counts_by_doc=sec_counts,
                       power=power_sec, composite=comp_sec, p_high=fnum(p_high),
                       prob_thin_at_W8=fnum(p_thin_w8),
                       w_required_n_high_ge4=int(math.ceil(4.0 / p_high)) if p_high else None),
                   marker=MARKER)
    for p_ in (CANON_ART, args.out):
        dump_json_atomic(payload, p_)
    with open(args.log) as f:
        body = f.read()
    with open(CANON_LOG, "w") as f:
        f.write(body)
    logline(f"ARTIFACT {CANON_ART} sha={sha256_file(CANON_ART)[:16]} copy={args.out} "
            f"log_copy={CANON_LOG} log_md5={md5_file(args.log)} wall={payload['wall_s']}s")
    STATUS["status"] = "ok"
    mlog({"finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
          "status": "ok", "duration_s": round(time.time() - T0, 1),
          "n_ok": len(ok), "n_forwards": n_fwd})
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
