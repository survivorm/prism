"""S11 v3 — зонд РЕПЛИК замены (шум наблюдаемой `inf_j`, ICC). Архитектор, НЕ вердикт.

Вопрос: `inf_j = ce0 - ce_j` при ОДНОЙ in-place замене `ids[j] := j'` смешивает
«вклад токена» (σ_b) и «реакцию на конкретную пару (j, j')» (σ_w). Кандидат-решение:
`inf_j(k) = (1/k)·Σ_m inf_{(j, j'_m)}` ⇒ `Var = σ_b² + σ_w²/k`. Зонд мёрит фактические
σ_b, σ_w, ICC, знаковую стабильность и требуемое `k` для `mde_80(5) ≤ 0.1·median|inf|`.

Правило замены — дословно §2 ТЗ `docs/TZ_S11_r3_influence.md`:
  bucket(c) = B1 (c==1) / B2 (c∈{2,3}) / B3 (c≥4);  cnt_t(id) = #{k ≤ t: ids[k]=id};
  resid(j) = #{k ∈ [t-32, t], k ≠ j: ids[k] == ids[j]}; high ⇔ resid ≥ 1, low ⇔ resid == 0
  ( cnt ≥ 2 НЕ требуется: low существует и при cnt ≥ 2, если повтор вне окна — в старом
    зонде s11_v3_probe_inf.py это было ошибкой: 22/72 строк отброшено `no_pair_frequency`);
  кандидаты — уникальные id контекста ids[0..t] с bucket(cnt_t(j')) == bucket(cnt_t(ids[j])),
  j' ≠ ids[j].

Реплики: k = 4, rng_m = default_rng(SEED + crc32(f"{doc}|{j}|{m}") % 100003), m = 0..3
(значение j'_m может повториться — это нормально, пишется n_unique_jp; повторный forward
для повторившейся j' не делается — контекст бит-в-бит тот же, см. G1 ТЗ).

Артефакт: results/local_probe/s11_v3_probe_rep.json (+ --out копия),
лог: logs/S11/s11_v3_probe_rep.log (+ --log копия). Вердикта нет: `probe_no_verdict`.
"""
import argparse
import datetime
import hashlib
import json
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
CANON_ART = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_rep.json")
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_rep.log")

MODEL = "gpt2"
N_DOCS = 4
TGRID_FULL = [128, 224, 320]
TGRID_SMALL = [128, 224]
DGRID = [1, 8, 32]
WIN = 32
SEED = 20261202
K_REP = 4
COEF_5 = 1.6625            # t_{0.975,4} + t_{0.80,4} (ТЗ §5, заморожено)
FLOOR_REL = 0.1            # k = 0.1 (ТЗ §5, заморожено)
N_DOCS_MDE = 5             # mde_80 при n = 5 (|tested| = 5, ТЗ §3)
PROJ_LIMIT_S = 25 * 60     # стоп-правило зонда: проекция > 25 мин ⇒ t-сетка {128,224}
CALIB_FORWARDS = 20
MARKER = "S11_V3_PROBE_REP_DONE"

_logf = None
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


def repl_jps(doc_i, j, cand):
    """k реплик замены: rng_m = default_rng(SEED + crc32(f"{doc}|{j}|{m}") % 100003)."""
    out = []
    for m in range(K_REP):
        rng = np.random.default_rng(SEED + zlib.crc32(f"{doc_i}|{j}|{m}".encode()) % 100003)
        out.append(int(cand[int(rng.integers(len(cand)))]))
    return out


def margin(lp, y):
    """m = lp[y] - max_{v != y} lp[v] (свободная альтернатива CE)."""
    my = float(lp[y])
    lp2 = lp.clone()
    lp2[y] = float("-inf")
    return my - float(lp2.max())


# ── статистика реплик ─────────────────────────────────────────────────────────
def var_components(means, sds, ks):
    """Однофакторная (unbalanced) ANOVA-декомпозиция: σ_w² — pooled within, σ_b² — between.

    При равных k=4 оценка σ_b² = var(cell means) - σ_w²/k (unweighted-means ANOVA, k0 = k).
    """
    a = len(means)
    if a < 2:
        return None, None, None
    var_means = float(np.var(means, ddof=1))
    df = sum(k - 1 for k in ks if k >= 2)
    if df <= 0:
        return None, var_means, None
    sw2 = sum((k - 1) * sd ** 2 for sd, k in zip(sds, ks) if k >= 2) / df
    kbar = float(np.mean(ks))
    sb2 = max(0.0, var_means - sw2 / kbar)
    return sw2, sb2, var_means


def k_required(sw2, sb2, thresh):
    """Минимальное k: sd_mean_k(k) = sqrt(sb2 + sw2/k) <= thresh. None — недостижимо."""
    if sw2 is None or sb2 is None or thresh is None or thresh <= 0:
        return None
    den = thresh ** 2 - sb2
    if den <= 0:
        return None            # даже k = ∞ не даёт: σ_b сам больше порога
    k = sw2 / den
    return float(max(1.0, k))


def sign_agree_of(mean, vals):
    """Доля реплик со знаком, совпадающим со знаком среднего (0 == 0 считается совпадением)."""
    def sgn(x):
        return 0 if abs(x) < 1e-12 else (1 if x > 0 else -1)
    s = sgn(mean)
    return float(np.mean([1.0 if sgn(v) == s else 0.0 for v in vals]))


def aggregate(rows, d, w, min_uniq=0):
    """Агрегаты по (d, w) — обе наблюдаемые (inf, margin), знаковая стабильность.

    min_uniq > 0 — только клетки, где все k реплик дали РАЗНЫЕ j' (иначе σ_w внутри клетки
    оценивается по меньшему числу независимых замен и занижена; публикуется отдельно).
    """
    sel = [r for r in rows if r["d"] == d and (w == "all" or r["w"] == w)
           and r.get("n_unique_jp", 0) >= min_uniq]
    out = {"d": d, "w": w, "min_uniq": min_uniq, "n_cells": len(sel)}
    for arm, mk in (("inf", "inf_mean"), ("margin", "margin_mean")):
        key = "inf_sd" if arm == "inf" else "margin_sd"
        sel2 = [r for r in sel if r.get(mk) is not None and r.get(key) is not None
                and r.get("k_eff", 0) >= 2]
        means = [r[mk] for r in sel2]
        sds = [r[key] for r in sel2]
        ks = [r["k_eff"] for r in sel2]
        sw2, sb2, var_means = var_components(means, sds, ks)
        sw = None if sw2 is None else float(np.sqrt(sw2))
        sb = None if sb2 is None else float(np.sqrt(sb2))
        denom = None if (sw2 is None or sb2 is None) else (sb2 + sw2)
        icc = None if (denom is None or denom <= 0) else float(sb2 / denom)
        absmed = float(np.median(np.abs(means))) if means else None
        thresh = None if absmed is None else FLOOR_REL * absmed * np.sqrt(N_DOCS_MDE) / COEF_5
        sd_mean_k4 = None if (sw2 is None or sb2 is None) else float(np.sqrt(sb2 + sw2 / K_REP))
        sd_mean_k16 = None if (sw2 is None or sb2 is None) else float(np.sqrt(sb2 + sw2 / 16.0))
        mde4 = None if sd_mean_k4 is None else COEF_5 * sd_mean_k4 / np.sqrt(N_DOCS_MDE)
        mde16 = None if sd_mean_k16 is None else COEF_5 * sd_mean_k16 / np.sqrt(N_DOCS_MDE)
        agree_key = "sign_agree" if arm == "inf" else "margin_sign_agree"
        ag = [r[agree_key] for r in sel2 if r.get(agree_key) is not None]
        out[arm] = {
            "n": len(means),
            "sd_within": fnum(sw),
            "sd_between": fnum(sb),
            "sd_between_raw": fnum(None if var_means is None else np.sqrt(var_means)),
            "ICC": fnum(icc),
            "sd_mean_k1": fnum(None if var_means is None else np.sqrt(var_means)),
            "sd_mean_k4": fnum(sd_mean_k4),
            "sd_mean_k16": fnum(sd_mean_k16),
            "median_abs_mean": fnum(absmed),
            "floor_nat": fnum(None if absmed is None else FLOOR_REL * absmed),
            "thresh_sd_mean_k": fnum(thresh),
            "mde80_k4": fnum(mde4),
            "mde80_k16": fnum(mde16),
            "k_required": k_required(sw2, sb2, thresh),
            "k_required_conservative": k_required(sw2, var_means, thresh),
            "sign_agree_median": fnum(float(np.median(ag))) if ag else None,
            "n_cells_sign_all4": sum(1 for x in ag if x >= 0.999),
            "n_cells_sign_le34": sum(1 for x in ag if x <= 0.75),
        }
    return out


# ── основная часть ────────────────────────────────────────────────────────────
def main():
    global _logf, RUN
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/s11_rep.log")
    ap.add_argument("--out", default="/tmp/s11_rep.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="без модели: только разбор клеток/кандидатов/реплик (логики)")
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
    logline(f"S11_V3_PROBE_REP start {started} model={MODEL} docs={N_DOCS} "
            f"k_rep={K_REP} seed={SEED} script_sha={self_sha[:16]}")
    logline(f"pool sha={pool_sha[:16]} fp={pool['fp']} (ожидаемый sha16={POOL_SHA[:16]})")
    assert pool_sha == POOL_SHA, f"G8: sha пула {pool_sha} != {POOL_SHA}"

    if not args.no_trackio:
        try:
            import trackio
            RUN = trackio.init(project="prism", name="expS11_probe_rep_r1", group="PROBE",
                              config={"started_at": started, "device": "cpu", "model": MODEL,
                                      "log": args.log, "revision": "r1", "script_sha": self_sha,
                                      "seed": SEED, "pool_sha256": pool_sha, "k_rep": K_REP})
        except Exception as e:  # noqa: BLE001
            RUN = None
            logline(f"trackio init FAILED: {type(e).__name__}: {e} — продолжаю без trackio")

    def tlog(name):
        if RUN is None:
            return
        try:
            RUN.log({"stage": name, "stage_s": round(time.time() - T0, 1)},
                    step=time.time() - T0)
        except Exception:  # noqa: BLE001
            pass

    def mlog(d):
        if RUN is None:
            return
        try:
            RUN.log(d, step=time.time() - T0)
        except Exception:  # noqa: BLE001
            pass

    docs = pool["texts"][:N_DOCS]
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_grad_enabled(False)
    tk = AutoTokenizer.from_pretrained(MODEL)
    ids_all = [tk(t, add_special_tokens=False)["input_ids"] for t in docs]
    Ts = [len(x) for x in ids_all]
    logline(f"tokenized T={Ts} (gpt2, add_special_tokens=False)")
    assert min(Ts) >= 384, "пул не тот: T<384"

    # ── сетка клеток (model-free): статусы, w, кандидаты, реплики ──
    plan = []
    for di, ids in enumerate(ids_all):
        for t in TGRID_FULL:
            if t + 1 >= len(ids):        # гейт ТЗ: t+1 <= T-1
                logline(f"  skip doc={di} t={t}: t+1 >= T={len(ids)}")
                continue
            cnt_t = {}
            for x in ids[:t + 1]:
                cnt_t[x] = cnt_t.get(x, 0) + 1
            ctx_ids = ids[:t + 1]
            y = ids[t + 1]
            for d in DGRID:
                j = t + 1 - d
                if j < 0:
                    plan.append(dict(doc=di, t=t, d=d, j=j, status="j_negative"))
                    continue
                tok = ids[j]
                c = cnt_t[tok]
                res = resid_of(ids, t, j)
                w = "high" if res >= 1 else "low"
                cand = candidates(cnt_t, ctx_ids, tok)
                if not cand:
                    plan.append(dict(doc=di, t=t, d=d, j=j, cnt=c, resid=res, w=w,
                                     status="no_bucket_substitute"))
                    continue
                plan.append(dict(doc=di, t=t, d=d, j=j, cnt=c, resid=res, w=w,
                                 status="ok", y=y, tok=tok, n_cand=len(cand),
                                 jps=repl_jps(di, j, cand)))
    n_ok = sum(1 for p in plan if p["status"] == "ok")
    n_fwd_plan = sum(1 for t in TGRID_FULL for di in range(N_DOCS) if t + 1 < len(ids_all[di])) \
        + sum(len(set(p["jps"])) for p in plan if p["status"] == "ok")
    n_groups_full = sum(1 for t in TGRID_FULL for di in range(N_DOCS)
                        if t + 1 < len(ids_all[di]))
    n_fwd_plan_max = 2 * n_groups_full + 4 * n_ok   # 2 = ce0 + G1/G3 повторный базис
    logline(f"grid: cells={len(plan)} ok={n_ok} "
            f"no_bucket_sub={sum(1 for p in plan if p['status']=='no_bucket_substitute')} "
            f"j_negative={sum(1 for p in plan if p['status']=='j_negative')} "
            f"forwards_plan={n_fwd_plan} (max без дублей j' = {n_fwd_plan_max})")
    for p in plan:
        if p["status"] == "ok":
            logline(f"  cell doc={p['doc']} t={p['t']} d={p['d']:2d} j={p['j']} cnt={p['cnt']} "
                    f"resid={p['resid']} w={p['w']:4s} n_cand={p['n_cand']} "
                    f"jps={p['jps']} n_unique_jp={len(set(p['jps']))}")
        else:
            logline(f"  cell doc={p['doc']} t={p['t']} d={p['d']:2d} j={p['j']} "
                    f"status={p['status']}")
    tlog("grid_built")
    if args.dry_run:
        dump_json_atomic(dict(source="s11_v3_probe_rep_dryrun", script_sha256=self_sha,
                              pool_sha256=pool_sha, plan=plan, marker=MARKER), args.out)
        logline(f"DRY-RUN artifact {args.out}")
        STATUS["status"] = "ok"
        logline(MARKER + " (dry-run)")
        return

    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    logline(f"model loaded wall={time.time()-T0:.1f}s")
    tlog("model_loaded")

    def fwd(ctx):
        out = model(torch.tensor([ctx]))
        return torch.log_softmax(out.logits[0, -1].float(), -1)

    # ── калибровка ставки (20 форвардов) ⇒ проекция ⇒ (опц.) срез t-сетки ──
    cal_t, cal_d = [], []
    ids0 = ids_all[0]
    t_start_cal = time.time()
    n_cal = 0
    while n_cal < CALIB_FORWARDS:
        t = TGRID_FULL[n_cal % len(TGRID_FULL)]
        d = DGRID[n_cal % len(DGRID)]
        cnt_t = {}
        for x in ids0[:t + 1]:
            cnt_t[x] = cnt_t.get(x, 0) + 1
        j = t + 1 - d
        cand = candidates(cnt_t, ids0[:t + 1], ids0[j])
        ctx = list(ids0[:t + 1])
        ctx[j] = cand[0] if cand else ids0[j]
        cal_t.append(time.time() - t_start_cal)
        fwd(ctx)
        cal_d.append(len(ctx))
        n_cal += 1
    rate = (time.time() - t_start_cal) / CALIB_FORWARDS
    t_grid = list(TGRID_FULL)
    t_reduced, proj = False, rate * n_fwd_plan_max
    logline(f"calibration: {CALIB_FORWARDS} fwd rate={rate:.2f} s/fwd "
            f"(ctx len {min(cal_d)}..{max(cal_d)}) projection({n_fwd_plan_max} fwd)="
            f"{proj/60:.1f} min")
    if proj > PROJ_LIMIT_S:
        t_grid = list(TGRID_SMALL)
        n_groups_used = sum(1 for t in t_grid for di in range(N_DOCS)
                            if t + 1 < len(ids_all[di]))
        n_fwd_plan_max = 2 * n_groups_used + 4 * sum(
            1 for p in plan if p["status"] == "ok" and p["t"] in t_grid)
        proj2 = rate * n_fwd_plan_max
        logline(f"STOP-RULE: проекция {proj/60:.1f} мин > {PROJ_LIMIT_S//60} мин ⇒ "
                f"t-сетка сокращена до {t_grid}; новая проекция={proj2/60:.1f} мин")
        t_reduced, proj = True, proj2
    mlog({"rate_s_per_forward": round(rate, 3), "projection_s": round(proj, 1),
          "t_grid_reduced": int(t_reduced)})
    tlog("calibrated")

    # ── прогон ──
    n_fwd = 0
    rows = []
    for di, ids in enumerate(ids_all):
        for t in t_grid:
            if t + 1 >= len(ids):
                continue
            cnt_t = {}
            for x in ids[:t + 1]:
                cnt_t[x] = cnt_t.get(x, 0) + 1
            ctx_ids = ids[:t + 1]
            y = ids[t + 1]
            lp0 = fwd(ctx_ids)
            n_fwd += 1
            ce0 = float(-lp0[y])
            p0 = lp0.exp()
            m0 = margin(lp0, y)
            ce0b = float(-fwd(ctx_ids)[y])          # G1/G3: повторный forward базиса
            n_fwd += 1
            identity_dev = abs(ce0 - ce0b)
            if identity_dev != 0.0:
                logline(f"  WARN G1/G3 identity_dev={identity_dev} doc={di} t={t}")
            for d in DGRID:
                base = next(p for p in plan if p["doc"] == di and p["t"] == t and p["d"] == d)
                if base["status"] != "ok":
                    r = dict(base)
                    r.update(k_eff=0, ce0=ce0)
                    rows.append(r)
                    continue
                j, cand_n, jps = base["j"], base["n_cand"], base["jps"]
                assert jps and all(x != base["tok"] for x in jps), "G2: j' == ids[j]"
                assert bucket(cnt_t.get(jps[0], 0)) == bucket(cnt_t[base["tok"]]), \
                    "G2: j' из другого бакета"
                cache, inf_v, kl_v, mar_v, jp_used = {}, [], [], [], []
                for jp in jps:
                    if jp in cache:                 # дубль j' — тот же контекст, forward не нужен
                        a, b, c = cache[jp]
                    else:
                        ctx = list(ctx_ids)
                        ctx[j] = jp
                        assert len(ctx) == len(ctx_ids), "G2: длина изменена"
                        lpj = fwd(ctx)
                        n_fwd += 1
                        a = float(-lpj[y])
                        b = float(torch.sum(p0 * (lp0 - lpj)))
                        c = m0 - margin(lpj, y)
                        cache[jp] = (a, b, c)
                    inf_v.append(ce0 - a)
                    kl_v.append(b)
                    mar_v.append(c)
                    jp_used.append(jp)
                iv = np.array(inf_v)
                mv = np.array(mar_v)
                sm = float(iv.mean())
                mm = float(mv.mean())
                rows.append(dict(doc=di, t=t, d=d, j=j, cnt=base["cnt"], resid=base["resid"],
                                 w=base["w"], status="ok", n_cand=cand_n, k_eff=len(jp_used),
                                 n_unique_jp=len(set(jp_used)), jp=jp_used, ce0=ce0,
                                 margin0=m0, identity_dev=identity_dev,
                                 inf=[fnum(x) for x in iv], kl=[fnum(x) for x in kl_v],
                                 margin=[fnum(x) for x in mv],
                                 inf_mean=fnum(sm), inf_sd=fnum(iv.std(ddof=1)),
                                 kl_mean=fnum(float(np.mean(kl_v))),
                                 margin_mean=fnum(mm), margin_sd=fnum(mv.std(ddof=1)),
                                 sign_agree=sign_agree_of(sm, iv),
                                 margin_sign_agree=sign_agree_of(mm, mv)))
            logline(f"  doc={di} t={t} ce0={ce0:.4f} m0={m0:.3f} n_fwd={n_fwd} "
                    f"wall={time.time()-T0:.1f}s")
    tlog("forwards_done")

    ok = [r for r in rows if r.get("status") == "ok"]
    logline(f"rows={len(rows)} ok={len(ok)} n_fwd={n_fwd} rate={n_fwd and (time.time()-T0)/n_fwd:.2f}")
    for r in ok:
        logline(f"  ok doc={r['doc']} t={r['t']} d={r['d']:2d} w={r['w']:4s} "
                f"inf_mean={r['inf_mean']:+.4f} inf_sd={r['inf_sd']} "
                f"sign_agree={r['sign_agree']:.2f} | margin_mean={r['margin_mean']:+.4f} "
                f"margin_sd={r['margin_sd']} m_agree={r['margin_sign_agree']:.2f} "
                f"|inf_reps|={[round(abs(x),3) for x in r['inf']]}")

    aggs = {}
    for d in DGRID:
        for w in ("high", "low", "all"):
            aggs[f"{d}|{w}"] = aggregate(ok, d, w)
        aggs[f"{d}|uniq4"] = aggregate(ok, d, "all", min_uniq=K_REP)

    logline("=== агрегаты: d | w | n | sd_between | sd_within | ICC | sd_mean_k4 | "
            "median|inf_mean| | k_треб (inf) ===")
    for key, a in aggs.items():
        i, mg = a["inf"], a["margin"]
        logline(f"  {key:8s} n={a['n_cells']:2d} sd_b={i['sd_between']} sd_w={i['sd_within']} "
                f"ICC={i['ICC']} sd_k4={i['sd_mean_k4']} med|inf|={i['median_abs_mean']} "
                f"k_req={i['k_required']} k_req_cons={i['k_required_conservative']} "
                f"agree_med={i['sign_agree_median']} || margin: sd_b={mg['sd_between']} "
                f"ICC={mg['ICC']} med|mar|={mg['median_abs_mean']} k_req={mg['k_required']}")
    logline("=== требуемое k: mde_80(5)=1.6625*sd_mean_k/sqrt(5) <= 0.1*median|inf_mean| ===")
    verdict_k = {}
    for key0 in list(aggs.keys()):
        if not (key0.endswith("|all") or key0.endswith("|uniq4")):
            continue
        a = aggs[key0]
        for arm in ("inf", "margin"):
            x = a[arm]
            kr = x["k_required"]
            cons = x["k_required_conservative"]
            if kr is None:
                tag = "k=∞ НЕДОСТИЖИМО (sd_b сам > порога)"
            elif kr <= 16:
                tag = "k<=16 ХВАТАЕТ"
            else:
                tag = "k<=16 НЕ хватает"
            logline(f"  {key0:10s} arm={arm:6s} n={x['n']:2d} "
                    f"median|.={x['median_abs_mean']} floor0.1={x['floor_nat']} "
                    f"thresh_sd={x['thresh_sd_mean_k']} sd_b={x['sd_between']} "
                    f"sd_w={x['sd_within']} ICC={x['ICC']} "
                    f"k_треб={'inf' if kr is None else round(kr, 2)} "
                    f"(консерв.={'inf' if cons is None else round(cons, 2)}) "
                    f"mde80_k4={x['mde80_k4']} mde80_k16={x['mde80_k16']} => {tag}")
            verdict_k[f"{key0}|{arm}"] = (kr is not None and kr <= 16)
    tlog("aggregates_done")

    payload = dict(source="s11_v3_probe_rep", kind="probe_no_verdict",
                   machine="s11_v3_influence (зонд реплик, не машина вердикта)",
                   script_sha256=self_sha, pool_sha256=pool_sha, pool_fp=pool["fp"],
                   model=MODEL, device="cpu", dtype="fp32", seed=SEED, k_rep=K_REP,
                   coef_mde80_n5=COEF_5, floor_rel=FLOOR_REL, n_docs_mde=N_DOCS_MDE,
                   started_at=started,
                   finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                   wall_s=round(time.time() - T0, 1), docs=N_DOCS, doc_T=Ts,
                   t_grid_planned=TGRID_FULL, t_grid_used=t_grid,
                   t_grid_reduced=bool(t_reduced), d_grid=DGRID, win=WIN,
                   n_cells=len(plan), n_ok=len(ok), n_forwards=n_fwd,
                   rate_s_per_forward=round(rate, 3), projection_s=round(proj, 1),
                   identity_dev_max=max((r.get("identity_dev") or 0.0 for r in ok), default=None),
                   calib_forwards=CALIB_FORWARDS, plan=plan, rows=rows, aggregates=aggs,
                   k_le_16_ok_arm_d=verdict_k, marker=MARKER)
    for p in (CANON_ART, args.out):
        dump_json_atomic(payload, p)
    with open(args.log) as f:
        body = f.read()
    with open(CANON_LOG, "w") as f:
        f.write(body)
    logline(f"ARTIFACT {CANON_ART} sha={sha256_file(CANON_ART)[:16]} "
            f"copy={args.out} log_copy={CANON_LOG} log_md5={md5_file(args.log)} "
            f"wall={payload['wall_s']}s")
    STATUS["status"] = "ok"
    mlog({"finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
          "status": "ok", "duration_s": round(time.time() - T0, 1),
          "n_ok": len(ok), "n_forwards": n_fwd})
    if RUN is not None:
        try:
            RUN.finish()
        except Exception:  # noqa: BLE001
            pass
    logline(MARKER)
    with open(args.log) as f, open(CANON_LOG, "w") as g:   # копия уже полного лога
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
            except Exception:  # noqa: BLE001
                pass
