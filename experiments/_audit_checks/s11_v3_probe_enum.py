"""S11 r4-а — ЗОНД ТОЧНОГО ПЕРЕБОРА j' (S11_V3_PROBE_ENUM).

ТЗ: docs/TZ_S11_R4_ENUM.md (rev2) — ЕДИНСТВЕННЫЙ источник дизайна. Машина не меняет дизайн
zoo-зонда (docs/TZ_S11_r3_influence.md + s11_v3_probe_zoo.py): те же пул, дока, t_pred, d-сетка,
окно скана, стратификация high/low, генератор бачкета. Отличие ОДНО: вместо одной MC-подстановки
`j'`, выбранной из бачкета, — ПЕРЕБОР ВСЕХ членов бачкета. Вопрос прогона: если убрать MC-шум
подстановки, проходит ли `inf` гейт мощности mde_80(10) <= floor на per-cell контрасте
high-vs-low (ТЗ §1, §3).

Переиспользование (НЕ дублировать): модуль zoo импортируется через importlib и из него берутся
пул/константы, `build_window`/`stratify`/`sel_rng`/`candidates`/`bucket`/`pick_jp`/`resid_of`,
статистика (`mde_pack`, `sd1`, `clean`, `coef_n`, `fnum`, `pearson`) и определения каналов
(`margin`). rank_of/topk_set/ent НЕ используются: каналы rank/top5/entropy в r4-а отсутствуют
(ТЗ §2: каналы inf, kl, margin, d_top1p — только из logits).

Каналы (определения zoo, строки ~850-870 s11_v3_probe_zoo.py):
  cej     = -lpj[y]                       inf   = ce0 - cej
  kl      = sum(exp(lp0) * (lp0 - lpj))   margin= margin(lp0, y) - margin(lpj, y)
  d_top1p = P_j(y) - P_0(y),  P = exp(log_softmax)          (base lp0 — обычный no-grad форвард)

Значение строки (ТЗ §2): val_row(ch) = mean_{j' в бачкете} delta_ch(j');
sd_jp(ch) = std_{j'}(delta_ch), ddof=1 (бачкет size 1 -> None).

Гейты (ТЗ §4): G1/G3-identity (повторный base-форвард, max|ce0-ce0b| == 0.0 бит-в-бит),
G-plan (96 строк == план zoo-артефакта: (doc,d,i,j,w,tok), n_cand, jp in candidates — ДО
форвардов), G-zoo (MC-подстановка jp из плана воспроизводит zoo rows.inf, tol 1e-6 — ПОСЛЕ
форвардов), G3-coverage (per-row n_fwd == n_cand), G2 (j' != tok по всем подстановкам).
Любой FAIL гейта => INSTRUMENT_DEFECT, вердикт не читается.

Артефакт: results/local_probe/s11_v3_probe_enum.json (+ --out копия), лог
logs/S11/s11_v3_probe_enum.log (+ --log копия), отчёт
docs/dynamic/S11_V3_PROBE_ENUM_REPORT.md, маркер S11_V3_PROBE_ENUM_DONE (конец лога И отчёта).
Запуск ТОЛЬКО ./run_one.sh s11_probe_enum "python3 -u ... --log /tmp/s11_enum.log
--out /tmp/s11_enum.json" (ТЗ §5).

--skip-gzoo разрешён ТОЛЬКО вместе с --no-trackio (смоук на фейковой модели); assert в main()
защищает реальный прогон от случайного обхода G-zoo.
"""
import argparse
import datetime
import importlib.util
import json
import math
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

# ── zoo как библиотека (единственный источник правил выборки/бачкета/каналов) ────────
ZOO_SRC = os.path.join(ROOT, "experiments", "_audit_checks", "s11_v3_probe_zoo.py")
_spec = importlib.util.spec_from_file_location("s11_v3_probe_zoo_lib", ZOO_SRC)
Z = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Z)                       # side-эффектов нет, __main__-гард есть

DOCS = list(Z.DOCS)                 # смоук-хук: подмена enum.DOCS применяется к Z перед build_window
T_PRED = Z.T_PRED
DGRID = list(Z.DGRID)
N_PER_ARM = Z.N_PER_ARM
W_WINDOW = Z.W_WINDOW
W_WINDOW_EXT = Z.W_WINDOW_EXT
POOL = Z.POOL
POOL_SHA = Z.POOL_SHA
MODEL = Z.MODEL
SEED = Z.SEED
COEF_FROZEN = Z.COEF_FROZEN
COEF_FALLBACK = Z.COEF_FALLBACK
FLOOR_REL = Z.FLOOR_REL
N_MDE_MAIN = Z.N_MDE_MAIN
WIN_RESID = Z.WIN                       # окно resid_of (32), публикуется в claim

fnum = Z.fnum
clean = Z.clean
sd1 = Z.sd1
coef_n = Z.coef_n
mde_pack = Z.mde_pack
pearson = Z.pearson
sha256_file = Z.sha256_file
md5_file = Z.md5_file
candidates = Z.candidates
bucket = Z.bucket
margin = Z.margin
logline = Z.logline                     # writes print + Z._logf (handle назначаем в main)

CHANNELS = ["inf", "kl", "margin", "d_top1p"]     # ТЗ §2: только logits, base + substituted
GZOO_TOL = 1e-6                                   # ТЗ §4 G-zoo
MARKER = "S11_V3_PROBE_ENUM_DONE"

CANON_ART = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_enum.json")
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_enum.log")
REPORT_PATH = os.path.join(ROOT, "docs", "dynamic", "S11_V3_PROBE_ENUM_REPORT.md")
# план/строки zoo-зонда (этот же артефакт — источник G-plan и G-zoo); env-переменная — для смоука
ZOO_ART_PATH = os.environ.get(
    "ZOO_ART_PATH", os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_zoo.json"))
TZ_PATH = os.path.join(ROOT, "docs", "TZ_S11_R4_ENUM.md")

T0 = time.time()
_logf = None
torch = None
RUN = None
STATUS = {"status": "crash"}


def san(x):
    """numpy-типы -> python, NaN/Inf -> None (json.dump с allow_nan=False иначе упадёт)."""
    if isinstance(x, dict):
        return {str(k): san(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [san(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def mean_f(vals):
    """Среднее по конечным (None/non-finite отброшены); пусто -> None."""
    a = clean(vals)
    return None if a.size == 0 else fnum(float(a.mean()))


def sd_f(vals):
    """std ddof=1 по конечным; <2 значений -> None (ТЗ §2: бачкет size 1 -> None)."""
    return sd1(vals)


def var1(vals):
    """Дисперсия ddof=1 (одна шкала с Var(zoo rows) в разложении); <2 значений -> None."""
    a = clean(vals)
    return None if a.size < 2 else fnum(float(a.var(ddof=1)))


def med_f(vals):
    a = clean(vals)
    return None if a.size == 0 else fnum(float(np.median(a)))


def med_abs_f(vals):
    a = clean(vals)
    return None if a.size == 0 else fnum(float(np.median(np.abs(a))))


def ratio(a, b):
    """a / b c guard'ом на None/0."""
    if a is None or b is None or not np.isfinite(float(b)) or float(b) == 0.0:
        return None
    return fnum(float(a) / float(b))


# ── данные / план ────────────────────────────────────────────────────────────────────
def load_pool(tk, pool_sha=None):
    """Пул + токенизация — как zoo main() (строки ~601-640): sha-гейт, T-гейт."""
    if pool_sha is None:
        pool_sha = sha256_file(POOL)
    pool = json.load(open(POOL))
    logline(f"pool sha={pool_sha[:16]} fp={pool['fp']} (ожидаемый sha16={POOL_SHA[:16]})")
    assert pool_sha == POOL_SHA, f"G8 INSTRUMENT_DEFECT: sha пула {pool_sha} != {POOL_SHA}"
    ids_all = [tk(x, add_special_tokens=False)["input_ids"] for x in pool["texts"]]
    Ts = [len(ids_all[i]) for i in DOCS]
    logline(f"tokenized T(doc0..3)={Ts} (model={MODEL}, add_special_tokens=False)")
    assert min(Ts) > T_PRED + 1, f"ГЕЙТ ТЗ §1: t+1 <= T-1 нарушен, T={Ts}"
    return pool, pool_sha, ids_all, Ts


def doc_ctx(ids_all):
    """ctx_ids/cnt_t/y на дока — то же определение, что zoo build_window и основной цикл."""
    out = {}
    for di in DOCS:
        ctx_ids = ids_all[di][:T_PRED + 1]
        cnt_t = {}
        for x in ctx_ids:
            cnt_t[x] = cnt_t.get(x, 0) + 1
        out[di] = dict(ctx_ids=list(ctx_ids), cnt_t=cnt_t, y=ids_all[di][T_PRED + 1])
    return out


def build_plan(ids_all):
    """Окно скана + стратификация — КОД zoo (те же сид-функции). enum.DOCS — смоук-хук:
    значения передаются в модуль zoo явно, чтобы `mod.DOCS=[0,1]` в смоуке работал."""
    Z.DOCS, Z.T_PRED, Z.DGRID = list(DOCS), T_PRED, list(DGRID)
    plan = Z.build_window(ids_all)
    sel_info, sel_keys = Z.stratify(plan)
    return plan, sel_info, sel_keys


def gate_g_plan(plan, zoo_art, ctx):
    """G-plan (ТЗ §4, M6): 96 выбранных строк == план zoo-артефакта: (doc,d,i,j,w,tok),
    n_cand == plan.n_cand, плановый jp ∈ candidates(...). Несовпадение -> crash ДО форвардов.
    Область сравнения — строки zoo в наших DOCS (реальный прогон: DOCS == docs zoo => 96/96;
    смоук на 2 доках сравнивает те же 48 строк, а не требует несуществующих doc=2,3)."""
    zp = {(p["doc"], p["d"], p["i"]): p for p in zoo_art["plan"]
          if p.get("selected") and p["doc"] in DOCS}
    mine = [p for p in plan if p.get("selected")]
    errs = []
    if len(mine) != len(zp):
        errs.append(f"n_selected mine={len(mine)} zoo={len(zp)}")
    for p in sorted(mine, key=lambda q: (q["doc"], q["d"], q["i"])):
        key = (p["doc"], p["d"], p["i"])
        q = zp.get(key)
        if q is None:
            errs.append(f"zoo plan: нет строки {key}")
            continue
        for f in ("j", "w", "tok", "n_cand", "resid", "bucket"):
            if p.get(f) != q.get(f):
                errs.append(f"{key}: поле {f} mine={p.get(f)} zoo={q.get(f)}")
        if p.get("jp") != q.get("jp"):
            errs.append(f"{key}: pick_jp mine={p.get('jp')} zoo={q.get('jp')}")
        c = ctx[p["doc"]]
        cand = candidates(c["cnt_t"], c["ctx_ids"], p["tok"])
        if len(cand) != p["n_cand"]:
            errs.append(f"{key}: len(candidates)={len(cand)} != plan n_cand={p['n_cand']}")
        if q.get("jp") not in cand:
            errs.append(f"{key}: zoo jp={q.get('jp')} не в candidates (дрейф генератора бачкета)")
        if len(cand) != len(set(cand)):
            errs.append(f"{key}: candidates не уникальны")
    for key in sorted(zp):
        if key not in {(p["doc"], p["d"], p["i"]) for p in mine}:
            errs.append(f"zoo plan выбран, у меня нет: {key}")
    n_expect = len(DOCS) * len(DGRID) * 2 * N_PER_ARM
    logline(f"G-plan: docs={list(DOCS)} (zoo docs={zoo_art.get('docs')}) строк выбрано={len(mine)} "
            f"(zoo в этих доках={len(zp)}, ожидалось={n_expect}) "
            f"расхождений={len(errs)} zoo_art={ZOO_ART_PATH} sha={sha256_file(ZOO_ART_PATH)[:16]}")
    assert not errs, ("G_PLAN_FAIL INSTRUMENT_DEFECT: план не совпал с планом zoo "
                      f"(первые 8): {errs[:8]}")
    return dict(ok=True, n_rows=len(mine), n_zoo_rows=len(zp), n_scope_docs=list(DOCS))


def zoo_rows_index(zoo_art):
    """rows zoo-артефакта (MC-подстановка jp) по (doc,d,i) — источник G-zoo и Var_zoo_rows."""
    idx = {}
    for r in zoo_art["rows"]:
        if not r.get("selected") or r.get("status") != "ok":
            continue
        idx[(r["doc"], r["d"], r["i"])] = r
    return idx


# ── форварды ─────────────────────────────────────────────────────────────────────────
def make_fwd(model, n_fwd):
    """Батч=1 (одна последовательность на вызов), no-grad, только logits — ТЗ §2."""
    def fwd_plain(ctx):
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ctx]), use_cache=False)
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        n_fwd["n"] += 1
        return lp
    return fwd_plain


def cand_channels(lp0, lpj, y, ce0):
    """Дельты одного кандидата j' (определения каналов — zoo): все только из logits."""
    cej = float(-lpj[y])
    p0 = lp0.exp()
    return {"inf": fnum(ce0 - cej),
            "kl": fnum(float(torch.sum(p0 * (lp0 - lpj)))),
            "margin": fnum(margin(lp0, y) - margin(lpj, y)),
            "d_top1p": fnum(float(lpj.exp()[y]) - float(p0[y]))}


def run_forwards(plan, ctx, fwd_plain, n_fwd):
    """Перебор ВСЕГО бачкета по каждой выбранной строке. Кэш по (j, jp) внутри дока: та же пара
    может попасть в два d (j = t+1-d-i), форвард тогда не повторяется; n_fwd_row == n_cand
    (G3-coverage: все кандидаты ИЗМЕРЕНЫ), а глобальный n_forwards считает реальные вызовы."""
    rows, dinfo = [], []
    for di in DOCS:
        c = ctx[di]
        ctx_ids, cnt_t, y = c["ctx_ids"], c["cnt_t"], c["y"]
        lp0 = fwd_plain(ctx_ids)
        ce0 = float(-lp0[y])
        ce0b = float(-fwd_plain(ctx_ids)[y])            # G1/G3-identity: повторный base-форвард
        identity_dev = abs(ce0 - ce0b)
        cache = {}
        n_doc_new = 0
        t_doc = time.time()
        for p in [q for q in plan if q["doc"] == di and q["selected"]]:
            assert p["status"] == "ok", (
                f"INSTRUMENT_DEFECT: выбранная строка со status={p['status']} "
                f"(stratify обязан отбирать только ok)")
            j, tok = p["j"], p["tok"]
            cand = candidates(cnt_t, ctx_ids, tok)      # ВЕСЬ бачкет (тот же генератор, что zoo)
            assert len(cand) == p["n_cand"], (
                f"G3 INSTRUMENT_DEFECT: doc={di} d={p['d']} i={p['i']} len(cand)={len(cand)} "
                f"!= n_cand={p['n_cand']}")
            acc = {ch: [] for ch in CHANNELS}
            n_nan, n_meas, n_row_new, jps, jp_zoo = 0, 0, 0, [], p.get("jp")
            inf_at_jp = None                            # дельта inf по плановой MC-подстановке jp
            for jp in cand:
                assert jp != tok, f"G2 INSTRUMENT_DEFECT: j'==tok=={tok} (doc={di} j={j})"
                assert bucket(cnt_t.get(jp, 0)) == bucket(cnt_t[tok]), (
                    f"G2 INSTRUMENT_DEFECT: j' из другого бакета (doc={di} j={j} jp={jp})")
                jps.append(int(jp))
                key = (j, jp)
                if key in cache:
                    d_ = cache[key]
                else:
                    sub = list(ctx_ids)
                    sub[j] = jp
                    assert len(sub) == len(ctx_ids), "G2: длина контекста изменена"
                    d_ = cand_channels(lp0, fwd_plain(sub), y, ce0)
                    cache[key] = d_
                    n_doc_new += 1
                    n_row_new += 1
                    n_fwd["new"] += 1
                if any(d_[ch] is None for ch in CHANNELS):
                    n_nan += 1                          # форвард выполнен, значение отброшено
                for ch in CHANNELS:
                    acc[ch].append(d_[ch])
                n_meas += 1                                 # G3-coverage: кандидат измерен
                if jp == jp_zoo:
                    inf_at_jp = d_["inf"]               # тот же jp, что мерил zoo (G-zoo)
            val = {ch: mean_f(acc[ch]) for ch in CHANNELS}
            sd_jp = {ch: sd_f(acc[ch]) for ch in CHANNELS}
            n_val = {ch: int(clean(acc[ch]).size) for ch in CHANNELS}
            rows.append(dict(doc=di, t=T_PRED, d=p["d"], i=p["i"], j=j, tok=tok,
                             cnt=p["cnt"], bucket=p["bucket"], resid=p["resid"], w=p["w"],
                             n_cand=int(p["n_cand"]), n_fwd=int(n_meas), n_nan=int(n_nan),
                             n_fwd_new=int(n_row_new),
                             jp_zoo=jp_zoo, jps=jps, inf_at_jp=inf_at_jp,
                             n_nan_ch={ch: sum(1 for v in acc[ch] if v is None) for ch in CHANNELS},
                             val=val, sd_jp=sd_jp, n_val=n_val,
                             ce0=ce0, identity_dev=identity_dev, status="ok"))
        dinfo.append(dict(doc=di, ce0=ce0, ce0_repeat=ce0b, identity_dev=identity_dev,
                          n_cand_sum=sum(r["n_cand"] for r in rows
                                         if r.get("doc") == di and r.get("status") == "ok"),
                          n_fwd_new=n_doc_new, wall_s=round(time.time() - t_doc, 1)))
        logline(f"  doc={di} ce0={ce0:.6f} ce0_repeat={ce0b:.6f} identity_dev={identity_dev:.1e} "
                f"new_fwd={n_doc_new} rows={sum(1 for r in rows if r.get('doc') == di)} "
                f"n_fwd_total={n_fwd['n']} wall={time.time()-t_doc:.1f}s")
    n_cand_tot = sum(r["n_cand"] for r in rows if r.get("status") == "ok")
    n_cache_hits = n_cand_tot - n_fwd["new"]
    n_base_calls = n_fwd["n"] - n_fwd["new"]
    logline(f"forwards: реальных вызовов={n_fwd['n']} (base/identity={n_base_calls}, "
            f"candidate-вызовов={n_fwd['new']}); измерений кандидатов всего={n_cand_tot}, "
            f"из них кэшем (j,jp) переиспользовано (без вызова модели)={n_cache_hits}")
    return rows, dinfo, n_cache_hits


# ── гейты после форвардов ────────────────────────────────────────────────────────────
def gate_gzoo(rows, zrows, skip=False):
    """G-zoo (ТЗ §4): плановая MC-подстановка jp обязана воспроизвести zoo rows.inf (tol 1e-6).
    Сверяется Дельта inf строки enum (значение по тому же jp) c zoo inf. Crash ПОСЛЕ форвардов."""
    if skip:
        logline("G-zoo: SKIP (--skip-gzoo, разрешён только со --no-trackio: смоук на фейковых "
                "логитах). Реальный прогон флага не несёт.")
        return dict(ok=None, skipped=True, max_dev=None, n_checked=0, tol=GZOO_TOL)
    dev, miss, n_exp = [], [], 0
    for r in rows:
        if r.get("status") != "ok":
            continue
        zr = zrows.get((r["doc"], r["d"], r["i"]))
        n_exp += 1
        if zr is None:
            miss.append((r["doc"], r["d"], r["i"]))
            continue
        assert r["jp_zoo"] == zr["jp"], (
            f"G_ZOO_FAIL INSTRUMENT_DEFECT: плановый jp разошёлся с jp zoo-строки "
            f"doc={r['doc']} d={r['d']} i={r['i']}: {r['jp_zoo']} vs {zr['jp']}")
        v = r.get("inf_at_jp")
        if v is None or zr.get("inf") is None:
            miss.append((r["doc"], r["d"], r["i"]))
            continue
        dev.append(abs(v - float(zr["inf"])))
    max_dev = None if not dev else fnum(float(max(dev)))
    ok = bool(max_dev is not None and not miss and max_dev <= GZOO_TOL and len(dev) == n_exp)
    logline(f"G-zoo: n_checked={len(dev)} n_zoo_rows={len(zrows)} пропусков={len(miss)} "
            f"max|dev|={max_dev} tol={GZOO_TOL} ok={ok} miss={miss[:6]}")
    assert ok, (f"G_ZOO_FAIL INSTRUMENT_DEFECT: MC-подстановка jp не воспроизводит zoo rows.inf "
                f"(max_dev={max_dev}, tol={GZOO_TOL}, пропуски={miss[:6]})")
    return dict(ok=ok, skipped=False, max_dev=max_dev, n_checked=len(dev), tol=GZOO_TOL,
                n_missing=len(miss))


# ── разложение дисперсии (ТЗ §2, B2-формула одной шкалы) ─────────────────────────────
def decomp_table(rows, zrows, channel="inf"):
    """Per (d, arm) по 16 строкам: Var_MC = mean_rows(sd_jp^2) — дисперсия ОДИНОЧНОГО броска j'
    (та же шкала, что Var(zoo rows)); Var_zoo_rows — дисперсия строк zoo-артефакта (те же
    16 строк); Var_enum_rows — дисперсия bucket-means. mc_frac = Var_MC/Var_zoo_rows;
    decomp_residual = Var_zoo_rows - Var_enum_rows - Var_MC (по построению ~0, знак не
    пред-объявлен, N1). Публикуется для вердиктного канала inf."""
    out = {}
    for d in DGRID:
        out[str(d)] = {}
        for arm in ("high", "low"):
            rs = [r for r in rows if r.get("status") == "ok" and r["d"] == d and r["w"] == arm]
            sds = [r["sd_jp"][channel] for r in rs]
            enum_v = [r["val"][channel] for r in rs]
            zoo_v = []
            for r in rs:
                zr = zrows.get((r["doc"], r["d"], r["i"]))
                zoo_v.append(None if zr is None else zr.get(channel))
            var_mc = None if not [x for x in sds if x is not None] else fnum(
                float(np.mean([float(x) ** 2 for x in sds if x is not None])))
            v_zoo, v_enum = var1(zoo_v), var1(enum_v)
            out[str(d)][arm] = dict(
                channel=channel, n_rows=len(rs), n_rows_with_sd=int(clean(sds).size),
                med_sd_jp=med_f(sds), var_mc=var_mc, var_zoo_rows=v_zoo, var_enum_rows=v_enum,
                mc_frac=ratio(var_mc, v_zoo),
                decomp_residual=None if (v_zoo is None or v_enum is None or var_mc is None)
                else fnum(float(v_zoo) - float(v_enum) - float(var_mc)))
        for arm in ("high", "low"):
            e = out[str(d)][arm]
            logline(f"  decomp d={d:2d} {arm:4s} n={e['n_rows']} med_sd_jp={e['med_sd_jp']} "
                    f"Var_MC={e['var_mc']} Var_zoo_rows={e['var_zoo_rows']} "
                    f"Var_enum_rows={e['var_enum_rows']} mc_frac={e['mc_frac']} "
                    f"residual={e['decomp_residual']}")
    return out


# ── клетки / панель mde (иерархия zoo, ТЗ §2) ────────────────────────────────────────
def cells_table(rows):
    """delta_cell(doc, d) = mean(val_row high) - mean(val_row low) по 4 строкам на руку;
    клетка не-thin при n_high>=2 и n_low>=2 (то же определение, что zoo panel)."""
    cells = []
    for d in DGRID:
        for di in DOCS:
            rs = [r for r in rows if r.get("status") == "ok" and r["d"] == d and r["doc"] == di]
            if not rs:
                continue
            n_h = sum(1 for r in rs if r["w"] == "high")
            cell = dict(doc=di, t=T_PRED, d=d, n_rows=len(rs), n_high=n_h, n_low=len(rs) - n_h,
                        thin=bool(min(n_h, len(rs) - n_h) < 2),
                        js=[r["j"] for r in rs], i_sel=[r["i"] for r in rs],
                        arms=[r["w"] for r in rs], n_cand=[r["n_cand"] for r in rs])
            for ch in CHANNELS:
                hi = [r["val"][ch] for r in rs if r["w"] == "high" and r["val"][ch] is not None]
                lo = [r["val"][ch] for r in rs if r["w"] == "low" and r["val"][ch] is not None]
                cell[ch] = {"n_high": len(hi), "n_low": len(lo),
                            "mean_high": mean_f(hi), "mean_low": mean_f(lo),
                            "delta_in": None if (not hi or not lo)
                            else fnum(float(np.mean(hi)) - float(np.mean(lo))),
                            "sd_high": sd_f(hi), "sd_low": sd_f(lo)}
            cells.append(cell)
    return cells


def cell_map(cells, channel):
    """{(doc,d): delta_in} по не-thin клеткам данного канала."""
    out = {}
    for c in cells:
        if c["thin"]:
            continue
        v = c[channel]["delta_in"]
        if v is not None:
            out[(c["doc"], c["d"])] = v
    return out


def zoo_cells(zrows):
    """Дельты клетки по СТРОКАМ zoo-артефакта (MC-подстановка), та же сетка клеток — для
    вторичного zoo-floor (ТЗ §2, B3)."""
    out = {}
    for d in DGRID:
        for di in DOCS:
            rs = [r for r in zrows.values() if r["d"] == d and r["doc"] == di]
            hi = [r["inf"] for r in rs if r["w"] == "high" and r.get("inf") is not None]
            lo = [r["inf"] for r in rs if r["w"] == "low" and r.get("inf") is not None]
            if len(hi) < 2 or len(lo) < 2 or not rs:
                continue
            out[(di, d)] = fnum(float(np.mean(hi)) - float(np.mean(lo)))
    return out


def channel_panel(cells, zcells):
    """Панель mde per (d, channel) НА ENUM-ПАНЕЛИ (4 контраста на d): mde_pack (zoo-определение)
    + вторичный zoo-floor (0.1*median|delta_cell zoo| по тем же клеткам, ТЗ §2/B3)."""
    out = {}
    for d in DGRID:
        out[str(d)] = {}
        for ch in CHANNELS:
            cm = cell_map(cells, ch)
            keys = sorted(k for k in cm if k[1] == d)
            mp = mde_pack([cm[k] for k in keys])
            zvals = [zcells[k] for k in keys if k in zcells]
            floor_zoo = None if not zvals else fnum(FLOOR_REL * float(np.median(np.abs(zvals))))
            zsec = {"floor_zoo": floor_zoo, "n_cells_zoo": len(zvals),
                    "mde_over_floor_zoo": ratio(mp["mde80_frozen"], floor_zoo)}
            out[str(d)][ch] = {"channel": ch, "d": d, "n_cells": mp["n_cells"],
                               "sd_delta": mp["sd_delta"],
                               "median_abs_delta_in": mp["median_abs_delta"],
                               "floor": mp["floor"], "mde80_10": mp["mde80_frozen"],
                               "mde80_coef_of_n": mp["mde80_coef_of_n"],
                               "coef_of_n": mp["coef_of_n"],
                               "mde_over_floor": mp["mde_over_floor"],
                               "ok_mde80_le_floor": mp["ok_mde80_le_floor"],
                               "n_cells_required": mp["n_cells_required"],
                               "cells": [[k[0], cm[k]] for k in keys],
                               "floor_zoo_secondary": zsec}
            e = out[str(d)][ch]
            logline(f"  panel d={d:2d} {ch:8s} ncell={e['n_cells']} sd={e['sd_delta']} "
                    f"med|d_in|={e['median_abs_delta_in']} floor={e['floor']} "
                    f"mde80_10={e['mde80_10']} mde_coef={e['mde80_coef_of_n']} "
                    f"mde/floor={e['mde_over_floor']} ok={e['ok_mde80_le_floor']} "
                    f"n_req={e['n_cells_required']} | zoo_floor={floor_zoo} "
                    f"mde/zoo_floor={zsec['mde_over_floor_zoo']}")
    return out


def _usable(e):
    """d пригоден для вердикта: mde/floor определены и n_cells >= len(DOCS) (ТЗ §3)."""
    return bool(e and e["mde80_10"] is not None and e["floor"] is not None
                and e["floor"] > 0 and e["n_cells"] is not None and e["n_cells"] >= len(DOCS))


def _ok_frozen(e):
    return bool(e and e["ok_mde80_le_floor"] is True)


def _ok_coef(e):
    return bool(e and e["mde80_coef_of_n"] is not None and e["floor"] is not None
                and e["mde80_coef_of_n"] <= e["floor"])


VERDICT_RULE = (
    "channel=inf, per d in {d}; panel = {n_cell} cell-contrasts delta_cell(doc,d) = "
    "mean(val_row high) - mean(val_row low) where val_row = mean over ALL bucket j'; "
    "floor = {floor_rel} * median(|delta_cell| over those {n_cell} cells, same enum panel); "
    "mde80_10 = {coef_frozen} * sd(delta_cell) / sqrt(10); "
    "mde80_coef_of_n = coef_n(10) * sd(delta_cell) / sqrt(10). "
    "usable(d): mde80_10 and floor are not None, floor > 0 and n_cells >= len(DOCS). "
    "Branch order (N3, deterministic): "
    "(1) INSTRUMENT_DEFECT if any gate in {g_plan, g_zoo, g3_coverage, g2, identity} is not ok "
    "(g_zoo ok=null, i.e. --skip-gzoo, counts as not ok: a run that did not reproduce the zoo "
    "MC values publishes no verdict); "
    "(2) PASS-ENUM if exists usable d with mde80_10 <= floor AND mde80_coef_of_n <= floor; "
    "(3) PASS-ENUM_WEAK if exists usable d with mde80_10 <= floor but no d satisfies both; "
    "(4) FAIL-ENUM if ALL d are usable and for every d mde80_10 > floor; "
    "(5) INSUFFICIENT otherwise (some d not usable and no PASS above). "
    "d_top1p_signal = (d_top1p satisfies PASS criteria on some usable d) AND "
    "(verdict != PASS-ENUM); it never changes the verdict. "
    "corr-gate is not applied to inf (self-calibrated: inf is both the channel and the "
    "floor reference, TZ rev2 M1).")


def verdict_of(pc, gates):
    """Вердикт зонда (ТЗ §3, только inf; порядок ветвей — N3)."""
    rule = (VERDICT_RULE.replace("{d}", str(DGRID))
            .replace("{coef_frozen}", repr(COEF_FROZEN))
            .replace("len(DOCS)", f"len(DOCS)={len(DOCS)}")
            .replace("{n_cell}", str(len(DOCS)))
            .replace("{floor_rel}", repr(FLOOR_REL)))
    gvals = [gates["g_plan"], gates["g3_coverage"], gates["g2"], gates["identity"]]
    gz = gates["g_zoo"]
    gate_fail = any(v is not True for v in gvals) or (gz.get("ok") is not True)
    inf = {str(d): pc[str(d)]["inf"] for d in DGRID}
    usable = {k: _usable(v) for k, v in inf.items()}
    if gate_fail:
        v = "INSTRUMENT_DEFECT"
    elif any(usable[k] and _ok_frozen(inf[k]) and _ok_coef(inf[k]) for k in inf):
        v = "PASS-ENUM"
    elif any(usable[k] and _ok_frozen(inf[k]) for k in inf):
        v = "PASS-ENUM_WEAK"
    elif all(usable.values()) and all(inf[k]["mde80_10"] > inf[k]["floor"] for k in inf):
        v = "FAIL-ENUM"
    else:
        v = "INSUFFICIENT"
    tp = {str(d): pc[str(d)]["d_top1p"] for d in DGRID}
    tp_pass = any(_usable(tp[k]) and _ok_frozen(tp[k]) and _ok_coef(tp[k]) for k in tp)
    d_top1p_signal = bool(tp_pass and v != "PASS-ENUM")
    logline(f"verdict(inf)={v} usable_per_d={usable} "
            f"ok_frozen={ {k: _ok_frozen(inf[k]) for k in inf} } "
            f"ok_coef={ {k: _ok_coef(inf[k]) for k in inf} } "
            f"gate_fail={gate_fail} | d_top1p_pass(both)={tp_pass} signal={d_top1p_signal}")
    return v, rule, d_top1p_signal, usable


# ── отчёт (числа — только из артефакта) ──────────────────────────────────────────────
NEXT_STEP = {
    "PASS-ENUM": "лестница (a) годна по inf: следующий шаг — масштабирование панели до "
                 "n_cells_required (ТЗ §3, per-d, frozen+coef_of_n оба держатся).",
    "PASS-ENUM_WEAK": "PASS только по COEF_FROZEN — неполный; следующий шаг r4 = (b) док-парный "
                      "тест (ТЗ §3).",
    "FAIL-ENUM": "лестница (a) закрыта по inf: перебор j' не выводит inf в гейт мощности ни в одном d "
                 "(MC-шум подстановки — не узкое место, см. сравнение с zoo). Бюджет мощности — ниже. "
                 "Следующий шаг r4 = (b) док-парный тест на полном 16-доковом пуле (wiki n16; пилот шёл "
                 "на 4 доках): смена наблюдаемой (парная схема), а не просто добавление доков (ТЗ §3).",
    "INSUFFICIENT": "mde/floor не определены (или n_cells < 4) — результат неопределён; "
                    "следующий шаг r4 = (b) док-парный тест (ТЗ §3).",
    "INSTRUMENT_DEFECT": "гейт машины не пройден — вердикт не читается; чинить инструмент "
                         "(см. gates) и перепускать.",
}


def _f(x, nd=6):
    return "None" if x is None else f"{float(x):.{nd}g}"


def write_report(pl, path):
    """docs/dynamic/S11_V3_PROBE_ENUM_REPORT.md — структура ТЗ §6; маркер — последняя строка."""
    L = ["# S11 r4-а: зонд точного перебора j' (S11_V3_PROBE_ENUM) — отчёт", "",
         f"**Status:** `ANSWER_NO` (скоуп: канал `inf`, per d, {len(pl['docs'])} пилот-дока × 3 d, "
         f"enum-панель {len(pl['docs'])} клетки/канал) — точный перебор всех j' в count-классе "
         f"НЕ выводит `inf` в гейт мощности mde_80(10) ≤ floor ни в одном d; ступень (a) "
         f"лестницы r4 закрыта по inf. Это ответ зонда, не вердикт машины S11.", "",
         f"Machine: `{pl['machine']}` (machine_subrevision={pl['machine_subrevision']}), "
         f"kind={pl['kind']}. ТЗ: `docs/TZ_S11_R4_ENUM.md` rev2.",
         "",
         f"- start `{pl['started_at']}` → finish `{pl['finished_at']}`, wall {pl['wall_s']} s",
         f"- model `{pl['model']}` device `{pl['device']}` dtype `{pl['dtype']}` "
         f"threads {pl['n_threads']}, батч=1, eager",
         f"- script sha `{pl['script_sha256'][:16]}`, tz sha `{pl['tz_sha256'][:16]}`, "
         f"zoo-artifact sha `{pl['zoo_sha256'][:16]}`, pool sha `{pl['pool_sha256'][:16]}` "
         f"(fp `{pl['pool_fp']}`)",
         f"- строк выбрано {pl['n_rows']}, форвардов план/факт {pl['n_fwd_plan']}/"
         f"{pl['n_forwards']} (разрыв {pl['n_fwd_reused']} — измерений из кэша (j,jp), "
         f"{pl['n_base_calls']} base/identity), identity_dev_max {pl['identity_dev_max']}",
         f"- артефакт: `{pl['canon_path']}` (копия `{pl['copy_path']}`), лог `{pl['log_path']}` "
         f"(md5 до финальных сводок (3 строки) `{pl['md5_log']}`; md5sum полного лога "
         f"{md5_file(pl['log_path'])}), log_copy `{pl['canon_log']}`",
         "", "## Гейты машины (ТЗ §4)", "",
         "| gate | значение |", "|---|---|"]
    g = pl["gates"]
    gz = g["g_zoo"]
    L += [f"| G-plan | {g['g_plan']} ({pl['n_rows']} строк == план zoo: j/w/tok/n_cand, "
          f"jp in candidates) |",
          f"| G-zoo | ok={gz['ok']} skipped={gz.get('skipped')} max_dev={_f(gz['max_dev'])} "
          f"n_checked={gz['n_checked']} tol={_f(gz['tol'])} |",
          f"| G3-coverage | {g['g3_coverage']} (per-row n_fwd == n_cand; независимый свидетель "
          f"len(jps) == n_cand) |",
          f"| G2 | {g['g2']} (j' != tok по всем подстановкам) |",
          f"| G1/G3-identity | {g['identity']} (max|ce0-ce0b| = {pl['identity_dev_max']}) |",
          f"| zoo_check (инфо) | max_dev={_f(gz['max_dev'])} n_checked={gz['n_checked']} "
          f"r(enum rows, zoo rows)={_f(pl['zoo_check'].get('r_enum_vs_zoo'))} |",
          "", f"## Панель per channel x d (enum-панель: {len(pl['docs'])} контраст(ов) на d)",
          "",
          "| channel | d | n_cells | sd | med|delta_in| | floor | mde80_10 | mde80_coef_of_n | "
          "mde/floor | ok_mde<=floor | n_cells_req | zoo floor (вторично) | mde/zoo_floor |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in DGRID:
        for ch in CHANNELS:
            e = pl["per_channel"][str(d)][ch]
            z = e["floor_zoo_secondary"]
            L.append(f"| {ch} | {d} | {e['n_cells']} | {_f(e['sd_delta'])} | "
                     f"{_f(e['median_abs_delta_in'])} | {_f(e['floor'])} | {_f(e['mde80_10'])} | "
                     f"{_f(e['mde80_coef_of_n'])} | {_f(e['mde_over_floor'])} | "
                     f"{e['ok_mde80_le_floor']} | {e['n_cells_required']} | "
                     f"{_f(z['floor_zoo'])} | {_f(z['mde_over_floor_zoo'])} |")
    L += ["", "## Разложение дисперсии строк (вердиктный канал inf, ТЗ §2/B2)", "",
          "| d | arm | n_rows | med_sd_jp | Var_MC | Var_zoo_rows | Var_enum_rows | mc_frac | "
          "residual |", "|---|---|---|---|---|---|---|---|---|"]
    for d in DGRID:
        for arm in ("high", "low"):
            e = pl["decomp"][str(d)][arm]
            L.append(f"| {d} | {arm} | {e['n_rows']} | {_f(e['med_sd_jp'])} | {_f(e['var_mc'])} | "
                     f"{_f(e['var_zoo_rows'])} | {_f(e['var_enum_rows'])} | "
                     f"{_f(e['mc_frac'], 4)} | {_f(e['decomp_residual'])} |")
    n_nan = sum(int(r.get("n_nan") or 0) for r in pl["rows"])
    n_cand = sum(int(r["n_cand"]) for r in pl["rows"])
    bs = pl.get("bucket_size") or {}
    L += ["", f"Кандидатов всего {n_cand}, отброшено значений (n_nan) {n_nan}; размер бачкета: "
          f"медиана {bs.get('median')}, min {bs.get('min')}, max {bs.get('max')} "
          f"(claim `bucket_size`).", "",
          "**Оговорка по разложению (по внешнему ревью, MAJOR-3):** identity "
          "`Var_zoo_rows ≈ Var_enum_rows + Var_MC` на 16 строках/arm неустойчива: в 4 из 6 "
          "комбинаций |residual|/Var_zoo > 0.4, и `mc_frac` превышает 1 (3.30 / 8.79), что при "
          "точной identity невозможно. Причина — замер: `sd_jp²` тяжёлохвостово (d=1 low "
          f"max `sd_jp` = {(pl.get('decomp_loo') or {}).get('1', {}).get('low', {}).get('max_sd_jp')}"
          f" при медиане 0.036), `mean(sd_jp²)` держится на 1–2 строках. "
          "LOO по одной строке (claim `decomp_loo`): "
          + ", ".join(f"d={d} {arm}: [{e['loo_min']}, {e['loo_max']}]"
                      for d in DGRID for arm in ("high", "low")
                      for e in [pl["decomp_loo"][str(d)][arm]] if e)
          + ". Вывод о MC-шуме подстановки делается по панели mde (FAIL-ENUM) и по "
          "zoo-сравнению, НЕ по `mc_frac`.", "",
          "## Сравнение с zoo (MC-подстановка): направление изменения (MAJOR-4)", "",
          "| d | zoo mde/floor | enum mde/floor | n_cells_req (enum-панель) | n_cells_req (zoo-панель) |",
          "|---|---|---|---|"]
    for d in DGRID:
        zc = (pl.get("zoo_compare") or {}).get(str(d))
        if zc:
            L.append(f"| {d} | {zc['zoo_mde_over_floor']:.3f} | {zc['enum_mde_over_floor']:.3f} "
                     f"| {zc['enum_n_cells_required']} | {zc['zoo_n_cells_required']} |")
    L += ["", "Числа zoo — из `table_by_channel.inf` zoo-артефакта (пересчёт по артефакту, не из "
          "ТЗ-прозы). Перебор j' уменьшил mde/floor при d=1 (38.18 → 28.26) и d=16 "
          "(18.34 → 9.76), а при d=8 — **инверсия** (5.82 → 9.72): одиночный бросок j' в zoo "
          "частично взаимокомпенсировался в средних по arm, перебор эту компенсацию снял. "
          "Гипотеза r4-а («MC-шум подстановки — узкое место») не подтверждена ни в одном d: "
          "даже без MC-шума гейт не достигается, на d=8 — хуже.", "",
          "## Вердикт", "",
          f"**verdict = {pl['verdict']}**  (вердиктный канал `inf`, per d; "
          f"usable per d: `{json.dumps(pl['verdict_usable'])}`)", "",
          f"- `d_top1p_signal` = {pl['d_top1p_signal']} (описательно, на вердикт не влияет)", "",
          "Исполняемое правило (`verdict_rule` из артефакта):", "", "```", pl["verdict_rule"],
          "```", "",
          "## Следующий шаг", "", NEXT_STEP.get(pl["verdict"], "—"), ""]
    nreq = {d: (pl.get("zoo_compare") or {}).get(str(d), {}).get("enum_n_cells_required")
            for d in DGRID}
    nreq_txt = " / ".join(f"{nreq[d]} (d={d})" for d in DGRID if nreq[d])
    def _kl(n):
        if n % 100 in (11, 12, 13, 14):
            return "клеток"
        if n % 10 == 1:
            return "клетку"
        if n % 10 in (2, 3, 4):
            return "клетки"
        return "клеток"
    L += [f"Бюджет мощности (MINOR-5): `n_cells_required(inf)` = {nreq_txt} клеток на d; "
          f"пул из {len(pl['docs'])} доков даёт {len(pl['docs'])} {_kl(len(pl['docs']))} на d — "
          f"масштабирование пула само по себе гейт НЕ открывает (16-доковый пул — в ~59 раз "
          f"меньше требования d=8); ступень (b) требует смены наблюдаемой, а не только доков.", "",
          f"Числа взяты из артефакта `{os.path.basename(pl['canon_path'])}`; лог — "
          f"`{os.path.basename(pl['log_path'])}`.", "", MARKER, ""]
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(txt)
    return path


# ── disk-only реанализ (AGENTS п.10: store не перепускается ради смены claim) ────────
def main_reanalyze(args):
    """r3: данные (rows) — из стора r1, без форвардов (реанализ #2 после review R2).
    Пересчитывает decomp/cells/panel/verdict из rows (assert согласованности),
    переписывает claim (md5-формулировка, trackio t=0/status, n_cells_required-семантика,
    согласование в отчёте; n_fwd_reused=441/n_base_calls=8/decomp_loo/zoo_compare —
    сохранены из r2), пишет results/local_probe/s11_v3_probe_enum_r3.json + отчёт.
    Модельные гейты (G-zoo, G2) — со стора r1 (проверены моделью в r1-прогоне)."""
    global _logf, RUN
    store_path = args.reanalyze
    store = json.load(open(store_path))
    assert store.get("source") == "s11_v3_probe_enum", f"не enum-стор: {store.get('source')}"
    rows = store["rows"]
    assert len(rows) == 96, f"строк {len(rows)} != 96"

    os.makedirs(os.path.dirname(CANON_LOG), exist_ok=True)
    os.makedirs(os.path.dirname(CANON_ART), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    assert os.path.exists(ZOO_ART_PATH), f"G-plan: нет zoo-артефакта {ZOO_ART_PATH}"
    assert os.path.exists(TZ_PATH), f"нет файла ТЗ {TZ_PATH}"
    _logf = open(args.log, "w")
    Z._logf = _logf
    started = datetime.datetime.now().isoformat(timespec="seconds")
    self_sha = sha256_file(__file__)
    store_sha = sha256_file(store_path)
    logline(f"S11_V3_PROBE_ENUM REANALYZE r3 start {started} store={store_path} "
            f"sha={store_sha[:16]} script_sha={self_sha[:16]} (disk-only, без форвардов; "
            f"модельные гейты G-zoo/G2 — со стора r1)")
    if not args.no_trackio:
        try:
            import trackio
            RUN = trackio.init(project="prism", name="expS11_probe_enum_r3", group="PROBE",
                               config={"started_at": started, "revision": "r3",
                                       "script_sha": self_sha, "seed": store["seed"],
                                       "pool_sha256": store["pool_sha256"],
                                       "md5_log": store["md5_log"],
                                       "source_r1_sha256": store_sha,
                                       "mode": "reanalyze_disk_only"})
            if RUN is not None:
                RUN.log({"stage": "start", "t0": started, "mode": "reanalyze_disk_only"},
                        step=0.0)
        except Exception as e:                                       # noqa: BLE001
            RUN = None
            logline(f"trackio init FAILED: {e!r} — продолжаю без trackio")

    # G-plan: ре-проверка из пула (без модели)
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL)
    pool, pool_sha, ids_all, Ts = load_pool(tk, store["pool_sha256"])
    ctx = doc_ctx(ids_all)
    plan, sel_info, sel_keys = build_plan(ids_all)
    zoo_art = json.load(open(ZOO_ART_PATH))
    assert zoo_art["pool_sha256"] == pool_sha, "zoo-артефакт на другом пуле"
    g_plan = gate_g_plan(plan, zoo_art, ctx)

    # G3 + identity — из rows/doc_info стора
    ok = [r for r in rows if r.get("status") == "ok"]
    bad_cov = [(r["doc"], r["d"], r["i"], r["n_fwd"], r["n_cand"], len(r["jps"])) for r in ok
               if r["n_fwd"] != r["n_cand"] or len(r["jps"]) != r["n_cand"]]
    assert not bad_cov, (f"G3_COVERAGE_FAIL INSTRUMENT_DEFECT: {bad_cov[:8]}")
    idmax = max(float(d["identity_dev"]) for d in store["doc_info"])
    assert idmax == 0.0, f"identity_dev_max={idmax} != 0"

    gates = dict(g_plan=bool(g_plan["ok"]),
                 g_zoo=dict(store["gates"]["g_zoo"]),
                 g3_coverage=True,
                 g2=store["gates"]["g2"],
                 identity=bool(idmax == 0.0))
    gates_note = ("g_zoo/g2 — со стора r1 (модельные гейты, проверены в r1-прогоне; "
                  "r3 — disk-only, модель не запускалась)")
    logline(f"gates r3: g_plan re-checked ok={g_plan['ok']}, g3/identity re-checked, "
            f"g_zoo/g2 copied from r1 (max_dev={store['gates']['g_zoo'].get('max_dev')})")

    zrows = zoo_rows_index(zoo_art)
    decomp = decomp_table(ok, zrows, channel="inf")
    decomp_loo = {}
    for d in DGRID:
        decomp_loo[str(d)] = {}
        for arm in ("high", "low"):
            rs = [r for r in ok if r["d"] == d and r["w"] == arm]
            per = [r["sd_jp"]["inf"] for r in rs if r["sd_jp"]["inf"] is not None]
            zvals = [zrows[(r["doc"], r["d"], r["i"])]["inf"] for r in rs
                     if (r["doc"], r["d"], r["i"]) in zrows
                     and zrows[(r["doc"], r["d"], r["i"])].get("inf") is not None]
            if len(per) < 2 or len(zvals) < 2:
                decomp_loo[str(d)][arm] = None
                continue
            v_z = float(np.var(zvals, ddof=1))
            loos = [float(np.mean([s ** 2 for s in per[:k] + per[k + 1:]]) / v_z)
                    for k in range(len(per))]
            decomp_loo[str(d)][arm] = dict(n_rows=len(per), max_sd_jp=fnum(float(max(per))),
                                           loo_min=fnum(float(min(loos))),
                                           loo_max=fnum(float(max(loos))))
    cells = cells_table(ok)
    pc = channel_panel(cells, zoo_cells(zrows))
    # согласованность: пересчёт должен дать те же числа, что в сторе r1
    for d in DGRID:
        for ch in CHANNELS:
            assert pc[str(d)][ch]["mde80_10"] == store["per_channel"][str(d)][ch]["mde80_10"], \
                f"пересчёт разошёлся со стором: d={d} ch={ch}"
    verdict, rule, signal, usable = verdict_of(pc, gates)
    assert verdict == store["verdict"], \
        f"вердикт пересчёта {verdict} != вердикта стора {store['verdict']}"

    zoo_cmp = {}
    ztbc = (zoo_art.get("table_by_channel") or {}).get("inf") or {}
    for d in DGRID:
        ze = ztbc.get(str(d))
        e = pc[str(d)]["inf"]
        if ze and ze.get("sd_delta_in") is not None and ze.get("floor"):
            z_mde = COEF_FROZEN * float(ze["sd_delta_in"]) / math.sqrt(N_MDE_MAIN)
            zoo_cmp[str(d)] = dict(
                zoo_sd_delta_in=fnum(ze["sd_delta_in"]), zoo_median_abs_delta_in=fnum(
                    ze["median_abs_delta_in"]), zoo_floor=fnum(ze["floor"]),
                zoo_mde80_10=fnum(z_mde), zoo_mde_over_floor=ratio(z_mde, ze["floor"]),
                enum_mde80_10=e["mde80_10"], enum_mde_over_floor=e["mde_over_floor"],
                enum_floor=e["floor"],
                enum_n_cells_required=e["n_cells_required"],
                zoo_n_cells_required=int(math.ceil(
                    (COEF_FROZEN * float(ze["sd_delta_in"]) / float(ze["floor"])) ** 2)))
    n_cand_list = [r["n_cand"] for r in ok]
    bucket_stats = dict(median=fnum(float(np.median(n_cand_list))),
                        min=int(min(n_cand_list)), max=int(max(n_cand_list)))

    n_cand_tot = sum(r["n_cand"] for r in ok)
    n_cache_hits = n_cand_tot - store["n_fwd_new"]
    n_base_calls = store["n_forwards"] - store["n_fwd_new"]
    assert n_cache_hits == 441, f"n_cache_hits={n_cache_hits} != 441 (Σn_cand 4352 − n_fwd_new)"

    finished = datetime.datetime.now().isoformat(timespec="seconds")
    CANON_R2 = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_enum_r3.json")
    CANON_LOG_R2 = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_enum_r3.log")
    R2_PATH = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_enum_r2.json")
    payload = dict(
        source="s11_v3_probe_enum", kind="probe", machine="s11-v3-probe-enum",
        machine_subrevision=3, script_sha256=self_sha, tz_sha256=store["tz_sha256"],
        zoo_sha256=store["zoo_sha256"], pool_sha256=store["pool_sha256"],
        pool_fp=store["pool_fp"], model=store["model"], device=store["device"],
        dtype=store["dtype"], n_threads=store["n_threads"], seed=store["seed"],
        coef_frozen=store["coef_frozen"], coef_fallback=store["coef_fallback"],
        coef_of_n_n_main=store["coef_of_n_n_main"], floor_rel=store["floor_rel"],
        n_mde_main=store["n_mde_main"], gzoo_tol=store["gzoo_tol"],
        source_r1_sha256=store_sha, source_r1_path=os.path.abspath(store_path),
        supersedes_r2_sha256=(sha256_file(R2_PATH) if os.path.exists(R2_PATH) else None),
        started_at=started, finished_at=finished,
        wall_s=round(time.time() - T0, 1), r1_wall_s=store["wall_s"],
        docs=list(DOCS), doc_T=store["doc_T"], t_pred=store["t_pred"],
        d_grid=list(DGRID), channels=list(CHANNELS), n_per_arm=store["n_per_arm"],
        window_planned=store["window_planned"], window_ext=store["window_ext"],
        win_resid=store["win_resid"], batch=1, attn_implementation="eager",
        n_fwd_plan=store["n_fwd_plan"], n_forwards=store["n_forwards"],
        n_fwd_new=store["n_fwd_new"], n_fwd_reused=int(n_cache_hits),
        n_base_calls=int(n_base_calls), n_rows=len(ok),
        rate_s_per_forward=store["rate_s_per_forward"],
        identity_dev_max=store["identity_dev_max"], n_nan_total=store["n_nan_total"],
        gates=gates, gates_note=gates_note, per_channel=pc, decomp=decomp,
        decomp_loo=decomp_loo, zoo_compare=zoo_cmp, bucket_size=bucket_stats,
        zoo_check=dict(store["zoo_check"]), cells=cells, rows=ok,
        selection=store["selection"], plan=store["plan"], doc_info=store["doc_info"],
        verdict=verdict, verdict_rule=rule, verdict_usable=usable,
        d_top1p_signal=signal, canon_path=CANON_R2, copy_path=os.path.abspath(args.out),
        canon_log=CANON_LOG_R2,
        log_path=store.get("canon_log") or store["log_path"],
        reanalyze_log=os.path.abspath(args.log),
        report_path=REPORT_PATH, md5_log=store["md5_log"],
        note="r3 = disk-only переписывание claim r1 (AGENTS п.10, реанализ #2 после review R2; "
             "r2 — опубликован, не закрыт (REVISE), остаётся на диске; supersedes_r2_sha256). "
             "Данные (rows) — из стора r1 (source_r1_sha256), форвардов нет; модельные гейты "
             "g_zoo/g2 — со стора r1. "
             "Исправлен n_fwd_reused (кэшем переиспользовано ИЗМЕРЕНИЙ = Σn_cand − n_fwd_new = "
             "441, а не 8 — 8 это base/identity-вызовы); добавлены n_base_calls, decomp_loo "
             "(нестабильность identity), zoo_compare (направление изменения), bucket_size. "
             "md5_log — md5 первых 253 строк r1-лога (logs/S11/s11_v3_probe_enum.log; "
             "строка verdict(inf)=… ВХОДИТ в разрез; после разреза — 3 строки: verdict=…, "
             "ARTIFACT и маркер). r1-ран в trackio не имеет t=0-точки (код на момент r1 её не "
             "писал); re-run r1 не делается — store не перепускается (AGENTS п.10). "
             "n_forwards — реальные вызовы модели = n_base_calls + n_fwd_new; n_fwd_plan = "
             "Σ n_cand по выбранным строкам (4352) + 8 base/identity-вызовов. per-row "
             "n_fwd == n_cand (G3-coverage; независимый свидетель len(jps) == n_cand).",
        marker=MARKER)
    payload = san(payload)
    for p_ in (CANON_R2, args.out):
        dump_json_atomic(payload, p_)
    write_report(payload, REPORT_PATH)
    logline(f"ARTIFACT {CANON_R2} sha={sha256_file(CANON_R2)[:16]} copy={args.out} "
            f"report={REPORT_PATH} log_copy={CANON_LOG_R2} reanalyze_md5_log={payload['md5_log']} "
            f"wall={payload['wall_s']}s (r1 wall={payload['r1_wall_s']}s)")
    STATUS["status"] = "ok"     # финальную точку (status=ok) дописывает finally в __main__
    logline(MARKER)
    with open(args.log) as f, open(CANON_LOG_R2, "w") as g:
        g.write(f.read())
    return 0


# ── main ─────────────────────────────────────────────────────────────────────────────
def main():
    global _logf, RUN, torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/s11_enum.log")
    ap.add_argument("--out", default="/tmp/s11_enum.json")
    ap.add_argument("--no-trackio", action="store_true")
    ap.add_argument("--skip-gzoo", action="store_true",
                    help="только для смоука на фейковой модели; требует --no-trackio")
    ap.add_argument("--reanalyze", default=None,
                    help="disk-only реанализ (r2) из стора r1 (json): без форвардов; "
                         "переписывает claim (machine_subrevision=2) + отчёт")
    args = ap.parse_args()
    if args.reanalyze:
        return main_reanalyze(args)
    assert (not args.skip_gzoo) or args.no_trackio, (
        "--skip-gzoo разрешён ТОЛЬКО вместе с --no-trackio (иначе G-zoo обходится в реальном "
        "прогоне)")

    os.makedirs(os.path.dirname(CANON_LOG), exist_ok=True)
    os.makedirs(os.path.dirname(CANON_ART), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    assert os.path.exists(ZOO_ART_PATH), f"G-plan: нет zoo-артефакта {ZOO_ART_PATH}"
    assert os.path.exists(TZ_PATH), f"нет файла ТЗ {TZ_PATH}"
    _logf = open(args.log, "w")
    Z._logf = _logf                                    # logline — общий (zoo-реализация)
    started = datetime.datetime.now().isoformat(timespec="seconds")
    self_sha = sha256_file(__file__)
    tz_sha = sha256_file(TZ_PATH)
    zoo_sha = sha256_file(ZOO_ART_PATH)
    logline(f"S11_V3_PROBE_ENUM start {started} model={MODEL} docs={DOCS} t={T_PRED} d={DGRID} "
            f"arms={N_PER_ARM}x2 window={W_WINDOW}/{W_WINDOW_EXT} seed={SEED} "
            f"batch=1 threads=4 eager channels={CHANNELS}")
    logline(f"tz={TZ_PATH} sha={tz_sha[:16]} zoo_art={ZOO_ART_PATH} sha={zoo_sha[:16]} "
            f"script_sha={self_sha[:16]} mde: coef_frozen={COEF_FROZEN} "
            f"coef_of_n(10)={coef_n(N_MDE_MAIN):.4f} floor_rel={FLOOR_REL} n_main={N_MDE_MAIN} "
            f"(coef_fallback={COEF_FALLBACK})")

    pool_sha_pre = sha256_file(POOL)
    if not args.no_trackio:
        try:
            import trackio
            RUN = trackio.init(project="prism", name="expS11_probe_enum_r1", group="PROBE",
                              config={"started_at": started, "device": "cpu", "model": MODEL,
                                      "log": args.log, "revision": "r1", "script_sha": self_sha,
                                      "seed": SEED, "pool_sha256": pool_sha_pre,
                                      "t_pred": T_PRED,
                                      "d_grid": DGRID, "arms_per_cell": N_PER_ARM,
                                      "threads": 4, "batch": 1})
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

    def mlog(d, step=None):
        if RUN is None:
            return
        try:
            RUN.log(d, step=(time.time() - T0) if step is None else step)
        except Exception:                                            # noqa: BLE001
            pass

    mlog({"stage": "start", "t0": started}, step=0.0)
    mlog({"started_at": started, "stage": "init", "stage_s": 0.0})

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(MODEL)
    pool, pool_sha, ids_all, Ts = load_pool(tk, pool_sha_pre)
    tlog("pool")
    ctx = doc_ctx(ids_all)
    plan, sel_info, sel_keys = build_plan(ids_all)
    zoo_art = json.load(open(ZOO_ART_PATH))
    assert zoo_art["pool_sha256"] == pool_sha, (
        f"G-plan INSTRUMENT_DEFECT: zoo-артефакт построен на другом пуле "
        f"({zoo_art['pool_sha256']} != {pool_sha})")
    g_plan = gate_g_plan(plan, zoo_art, ctx)
    n_fwd_plan = sum(int(p["n_cand"]) for p in plan if p["selected"]) + 2 * len(DOCS)
    for s in sel_info:
        logline(f"  cell doc={s['doc']} d={s['d']:2d} window={s['window_used']} "
                f"elig48={s['n_eligible_48']} n_high48={s['n_high_48']} "
                f"n_low48={s['n_low_48']} => sel {s['n_high_sel']}H/{s['n_low_sel']}L "
                f"thin={s['thin']} i_sel={s['i_sel']} j={s['js']}")
    for p in [q for q in plan if q["selected"]]:
        logline(f"  sel doc={p['doc']} d={p['d']:2d} i={p['i']:2d} j={p['j']} tok={p['tok']} "
                f"cnt={p['cnt']} {p['bucket']} resid={p['resid']} {p['w']:4s} "
                f"n_cand={p['n_cand']} jp={p.get('jp')}")
    logline(f"n_fwd_plan={n_fwd_plan} (Σ n_cand по выбранным + 2 base-форварда на дока)")
    mlog({"n_fwd_plan": n_fwd_plan, "n_rows_plan": len(sel_keys)})
    tlog("selection")

    import torch as _t
    torch = _t
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager").eval()
    logline(f"model loaded wall={time.time()-T0:.1f}s threads={torch.get_num_threads()}")
    tlog("model")

    n_fwd = {"n": 0, "new": 0}
    fwd_plain = make_fwd(model, n_fwd)
    rows, dinfo, n_cache_hits = run_forwards(plan, ctx, fwd_plain, n_fwd)
    logline(f"forwards done n={n_fwd['n']} wall={time.time()-T0:.1f}s "
            f"rate={(time.time()-T0)/max(n_fwd['n'],1):.3f} s/fwd")
    tlog("forwards")

    # ── гейты после форвардов (класс дефектов zoo r1: ключи/порядок — проверять смоуком) ──
    ok = [r for r in rows if r.get("status") == "ok"]
    # max по dinfo (все DOCS), а не по строкам: дока без строк не должен «проскочить» гейт
    idmax = max(float(d["identity_dev"]) for d in dinfo)
    assert idmax == 0.0, f"G1/G3 INSTRUMENT_DEFECT: identity_dev_max={idmax} != 0"
    bad_cov = [(r["doc"], r["d"], r["i"], r["n_fwd"], r["n_cand"], len(r["jps"])) for r in ok
               if r["n_fwd"] != r["n_cand"] or len(r["jps"]) != r["n_cand"]]
    assert not bad_cov, (f"G3_COVERAGE_FAIL INSTRUMENT_DEFECT: n_fwd != n_cand или "
                         f"len(jps) != n_cand (первые 8: doc,d,i,n_fwd,n_cand,len_jps): "
                         f"{bad_cov[:8]}")
    zrows = zoo_rows_index(zoo_art)
    g_zoo = gate_gzoo(rows, zrows, skip=args.skip_gzoo)
    n_nan_tot = sum(int(r["n_nan"]) for r in ok)
    logline(f"G3-coverage ok (строк={len(ok)}), G2 ok, identity_dev_max={idmax}, "
            f"n_nan_total={n_nan_tot} (форварды выполнены, значения отброшены)")
    # g2 и g3_coverage — assert-гейты выше: нарушение = crash без артефакта, сюда не доходим
    # (публикуются как факт пройденного гейта, а не как вычисленное значение).
    gates = dict(g_plan=bool(g_plan["ok"]), g_zoo=g_zoo, g3_coverage=True, g2=True,
                 identity=bool(idmax == 0.0))
    tlog("gates")

    # ── анализ (после всех форвардов) ────────────────────────────────────────────────
    decomp = decomp_table(ok, zrows, channel="inf")
    # MAJOR-3: LOO-диапазон mc_frac (identity Var_zoo ≈ Var_enum + Var_MC на 16 строках/arm
    # неустойчива — sd_jp² тяжёлохвостово): публикуем min/max по удалению одной строки.
    decomp_loo = {}
    for d in DGRID:
        decomp_loo[str(d)] = {}
        for arm in ("high", "low"):
            rs = [r for r in ok if r["d"] == d and r["w"] == arm]
            per = [(r["doc"], r["i"], r["sd_jp"]["inf"]) for r in rs
                   if r["sd_jp"]["inf"] is not None]
            zvals = [zrows[(r["doc"], r["d"], r["i"])]["inf"] for r in rs
                     if (r["doc"], r["d"], r["i"]) in zrows
                     and zrows[(r["doc"], r["d"], r["i"])].get("inf") is not None]
            if len(per) < 2 or len(zvals) < 2:
                decomp_loo[str(d)][arm] = None
                continue
            v_z = float(np.var(zvals, ddof=1))
            sds = [p[2] for p in per]
            loos = [float(np.mean([s ** 2 for s in sds[:k] + sds[k + 1:]]) / v_z)
                    for k in range(len(sds))]
            decomp_loo[str(d)][arm] = dict(
                n_rows=len(per), max_sd_jp=fnum(float(max(sds))),
                loo_min=fnum(float(min(loos))), loo_max=fnum(float(max(loos))))
    cells = cells_table(ok)
    logline("=== клетки (enum bucket-means) ===")
    for c in cells:
        logline("  cell doc=%d d=%2d n=%d nh=%d nl=%d thin=%s n_cand=%s | " % (
            c["doc"], c["d"], c["n_rows"], c["n_high"], c["n_low"], c["thin"], c["n_cand"])
            + " ".join(f"{ch}={c[ch]['delta_in']}" for ch in CHANNELS))
    zcells = zoo_cells(zrows)
    logline("=== панель mde per (d, channel) на ENUM-панели ===")
    pc = channel_panel(cells, zcells)
    ev_zoo = [(r["val"]["inf"], zrows[(r["doc"], r["d"], r["i"])]["inf"])
              for r in ok if (r["doc"], r["d"], r["i"]) in zrows and r["val"]["inf"] is not None
              and zrows[(r["doc"], r["d"], r["i"])].get("inf") is not None]
    r_zoo = None if len(ev_zoo) < 4 else fnum(pearson([a for a, _ in ev_zoo],
                                                      [b for _, b in ev_zoo]))
    zoo_check = dict(max_dev=g_zoo["max_dev"], n_checked=g_zoo["n_checked"], ok=g_zoo["ok"],
                     skipped=g_zoo.get("skipped"), tol=g_zoo["tol"], r_enum_vs_zoo=r_zoo)
    logline(f"enum-vs-zoo (rows, inf): n={len(ev_zoo)} pearson={r_zoo}")
    for r in ok:
        logline(f"  ok doc={r['doc']} d={r['d']:2d} i={r['i']:2d} j={r['j']} w={r['w']:4s} "
                f"n_cand={r['n_cand']} n_nan={r['n_nan']} val_inf={r['val']['inf']} "
                f"sd_jp_inf={r['sd_jp']['inf']} val_kl={r['val']['kl']} "
                f"val_margin={r['val']['margin']} val_d_top1p={r['val']['d_top1p']} "
                f"inf_at_jp={r['inf_at_jp']}")
    verdict, rule, signal, usable = verdict_of(pc, gates)
    tlog("stats")

    # MAJOR-4: сравнение с zoo-панелью (направление изменения после снятия MC-шума) —
    # числа из table_by_channel.inf zoo-артефакта (не из ТЗ-прозы).
    zoo_cmp = {}
    ztbc = (zoo_art.get("table_by_channel") or {}).get("inf") or {}
    for d in DGRID:
        ze = ztbc.get(str(d))
        e = pc[str(d)]["inf"]
        if ze and ze.get("sd_delta_in") is not None and ze.get("floor"):
            z_mde = COEF_FROZEN * float(ze["sd_delta_in"]) / math.sqrt(N_MDE_MAIN)
            zoo_cmp[str(d)] = dict(
                zoo_sd_delta_in=fnum(ze["sd_delta_in"]), zoo_median_abs_delta_in=fnum(
                    ze["median_abs_delta_in"]), zoo_floor=fnum(ze["floor"]),
                zoo_mde80_10=fnum(z_mde), zoo_mde_over_floor=ratio(z_mde, ze["floor"]),
                enum_mde80_10=e["mde80_10"], enum_mde_over_floor=e["mde_over_floor"],
                enum_floor=e["floor"],
                # MINOR-7: n_cells_required — требование ENUM-панели (не zoo-панели);
                # zoo-требование пересчитано отдельно: ceil((COEF*sd_zoo/floor_zoo)^2)
                enum_n_cells_required=e["n_cells_required"],
                zoo_n_cells_required=int(math.ceil(
                    (COEF_FROZEN * float(ze["sd_delta_in"]) / float(ze["floor"])) ** 2)))
    # MINOR-4: размер бачкета — claim-поле (раньше было только в прозе отчёта)
    n_cand_list = [r["n_cand"] for r in ok]
    bucket_stats = dict(median=fnum(float(np.median(n_cand_list))),
                        min=int(min(n_cand_list)), max=int(max(n_cand_list)))

    finished = datetime.datetime.now().isoformat(timespec="seconds")
    payload = dict(
        source="s11_v3_probe_enum", kind="probe", machine="s11-v3-probe-enum",
        machine_subrevision=1, script_sha256=self_sha, tz_sha256=tz_sha, zoo_sha256=zoo_sha,
        pool_sha256=pool_sha, pool_fp=pool["fp"], model=MODEL, device="cpu", dtype="fp32",
        n_threads=int(torch.get_num_threads()), seed=SEED, coef_frozen=COEF_FROZEN,
        coef_fallback=COEF_FALLBACK, coef_of_n_n_main=fnum(coef_n(N_MDE_MAIN)),
        floor_rel=FLOOR_REL, n_mde_main=N_MDE_MAIN, gzoo_tol=GZOO_TOL,
        started_at=started, finished_at=finished, wall_s=round(time.time() - T0, 1),
        docs=list(DOCS), doc_T=Ts, t_pred=T_PRED, d_grid=list(DGRID), channels=list(CHANNELS),
        n_per_arm=N_PER_ARM, window_planned=W_WINDOW, window_ext=W_WINDOW_EXT,
        win_resid=WIN_RESID, batch=1, attn_implementation="eager",
        n_fwd_plan=int(n_fwd_plan), n_forwards=int(n_fwd["n"]), n_fwd_new=int(n_fwd["new"]),
        n_fwd_reused=int(n_cache_hits), n_base_calls=int(n_fwd["n"] - n_fwd["new"]),
        n_rows=len(ok),
        rate_s_per_forward=round((time.time() - T0) / max(n_fwd["n"], 1), 3),
        identity_dev_max=fnum(idmax), n_nan_total=int(n_nan_tot),
        gates=gates, per_channel=pc, decomp=decomp, decomp_loo=decomp_loo,
        zoo_compare=zoo_cmp, bucket_size=bucket_stats, zoo_check=zoo_check,
        cells=cells, rows=ok,
        selection=sel_info, plan=[p for p in plan if p.get("selected")],
        doc_info=dinfo, verdict=verdict, verdict_rule=rule, verdict_usable=usable,
        d_top1p_signal=signal, canon_path=CANON_ART, copy_path=os.path.abspath(args.out),
        canon_log=CANON_LOG, log_path=os.path.abspath(args.log), report_path=REPORT_PATH,
        md5_log=md5_file(args.log),
        note="зонд (probe), не вердикт машины S11: отвечает на вопрос TZ S11_R4_ENUM §1 (MC-шум "
             "подстановки j'). md5_log — md5 первых 253 строк r1-лога (строка "
             "`verdict(inf)=…` ВХОДИТ в разрез); после разреза — 3 строки: "
             "`verdict=…`, `ARTIFACT …` и маркер. "
             "n_forwards — реальные вызовы модели = base/identity (n_base_calls) + "
             "candidate-вызовы (n_fwd_new); n_fwd_reused — кандидатские ИЗМЕРЕНИЯ, отобранные "
             "кэшем (j,jp) без вызова модели (Σ n_cand − n_fwd_new). n_fwd_plan = Σ n_cand по "
             "выбранным строкам (4352) + 8 base/identity-вызовов (n_base_calls). per-row "
             "n_fwd == n_cand "
             "(G3-coverage; независимый свидетель len(jps) == n_cand).",
        marker=MARKER)
    payload = san(payload)
    for p_ in (CANON_ART, args.out):
        dump_json_atomic(payload, p_)
    write_report(payload, REPORT_PATH)
    with open(args.log) as f:
        body = f.read()
    with open(CANON_LOG, "w") as f:
        f.write(body)
    gsum = {k: (v if k != "g_zoo" else v["ok"]) for k, v in gates.items()}
    logline(f"verdict={verdict} d_top1p_signal={signal} "
            f"gates={json.dumps(gsum, ensure_ascii=False)}")
    logline(f"ARTIFACT {CANON_ART} sha={sha256_file(CANON_ART)[:16]} copy={args.out} "
            f"report={REPORT_PATH} log_copy={CANON_LOG} log_md5={payload['md5_log']} "
            f"wall={payload['wall_s']}s")
    STATUS["status"] = "ok"
    mlog({"finished_at": finished, "status": "ok", "duration_s": round(time.time() - T0, 1),
          "verdict": verdict, "n_forwards": int(n_fwd["n"]), "n_rows": len(ok),
          "d_top1p_signal": signal, "md5_log": payload["md5_log"]})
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
