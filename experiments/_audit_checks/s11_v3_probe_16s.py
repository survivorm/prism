"""S11 r4-b: 16s-скрининг УСТОЙЧИВЫХ ЭКСТРЕМАЛЬНЫХ влияний (S11_V3_PROBE_16S).

ТЗ: docs/TZ_S11_R4_B_16S.md (rev3) — ЕДИНСТВЕННЫЙ источник дизайна. Рецензии R1/R2/R3
(REVISE/REVISE/PASS) — docs/dynamic/TZ_S11_R4_B_16S_REVIEW*.md. Наблюдаемая r4-b —
ДЕТЕКТИРУЮЩАЯ: «существует ли в 16s-пуле (wiki n16, невиденные доки 4..15) устойчивое
экстремальное влияние подстановки j'» (attention-сигнал: конкретные (doc, t, j')). Это
ответ ЗОНДА, НЕ вердикт машины S11 (ТЗ §4: «DETECTED_STABLE => S11 исполнен» — НЕДОПУСТИМО).

Дизайн (ТЗ §2), одна машина, один прогон:
  Stage 1 (скрининг, lean): КОД zoo (build_window/stratify/pick_jp/sel_rng) при DOCS=[0..15]
    => 384 строки (16 doc x 3 d x 8 arms); на строке ОДИН MC-бросок планового j' и РОВНО 4
    logits-only канала (inf, kl, margin, d_top1p) — 17 каналов полного zoo (attn/grad/greedy)
    НЕ считаются (MINOR-7, доп. форвардов нет). Base-форвард на дока + повторный (G3-identity).
  Stage 2 (подтверждение, КОД enum): точный перебор ВСЕХ j' count-класса бачкета для
    screen-событий (|inf| >= K*floor_d) в НЕВИДЕННЫХ доках 4..15 — с ОБЯЗАТЕЛЬНЫМ усечением до
    top-20 по |inf| (tie-break (-|inf|, doc, d, i, arm), NEW-1) — плюс ВСЕ пилот-события
    (доки 0..3), которые перебираются ВСЕГДА, вне top-20 и вне счётчиков n_events_* (MAJOR-1).
  Нулль (описательный, MAJOR-6): для каждого screen-события новых доков один случайный j'
    того же бачкета (j' != планового, сид SEED+crc32("doc|j|null")) => count_null.

Переиспользование (НЕ дублировать): модуль enum (он же импортирует zoo => один экземпляр)
даёт: пул/токенизацию с sha- и T-гейтами (load_pool), doc_ctx, build_window/stratify/pick_jp,
candidates/bucket, cand_channels (inf/kl/margin/d_top1p — определения zoo), make_fwd,
mean_f/sd_f, fnum, san, sha256_file/md5_file, logline, ZOO_ART_PATH.

Артефакт: results/local_probe/s11_v3_probe_16s.json (+ --out копия); лог
logs/S11/s11_v3_probe_16s.log (+ --log копия); отчёт
docs/dynamic/S11_V3_PROBE_16S_REPORT.md; маркер S11_V3_PROBE_16S_DONE (конец лога И отчёта).
md5_log = md5 лога ДО финальных 3 строк (`verdict=…`, `ARTIFACT …`, маркер); строка
`verdict(inf)=…` в разрез ВХОДИТ (правило enum r3, ТЗ §5).

Запуск ТОЛЬКО ./run_one.sh s11_probe_16s "python3 -u ... --log /tmp/s11_16s.log
--out /tmp/s11_16s.json" (ТЗ §6). --skip-gzoo16 разрешён ТОЛЬКО вместе с --no-trackio
(смоук на фейковой модели); assert в main() защищает реальный прогон от обхода G-zoo16.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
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

# ── enum как библиотека (он сам импортирует zoo => ОДИН экземпляр модуля zoo) ─────────
ENUM_SRC = os.path.join(ROOT, "experiments", "_audit_checks", "s11_v3_probe_enum.py")
_spec = importlib.util.spec_from_file_location("s11_v3_probe_enum_lib", ENUM_SRC)
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)                # side-эффектов нет, __main__-гард есть в enum
Z = E.Z                                    # тот же экземпляр zoo, что использует enum

# правила выборки/бачкета/каналов — только импортом (источник — zoo/enum)
fnum = Z.fnum
clean = Z.clean                      # фильтр non-finite (используется в cells/описаниях)
bucket = Z.bucket
candidates = Z.candidates
mean_f = E.mean_f
sd_f = E.sd_f
san = E.san
sha256_file = Z.sha256_file
md5_file = Z.md5_file
logline = Z.logline                        # print + Z._logf (handle назначаем в main)
cand_channels = E.cand_channels            # inf/kl/margin/d_top1p (определения zoo)
zoo_rows_index = E.zoo_rows_index

# ── константы ТЗ §2 (предекларированы ДО прогона; изменять только новой ревизией ТЗ) ───
DOCS = list(range(16))                     # смоук-хук: тест подменяет DOCS (и E.DOCS/Z.DOCS)
PILOT_DOCS = [0, 1, 2, 3]                  # пилот: контроль воспроизводимости (G-plan16/G-zoo16)
NEW_DOCS = list(range(4, 16))              # невиденные доки: область вердикта (ТЗ §1, §4)
T_PRED = Z.T_PRED
DGRID = list(Z.DGRID)
N_PER_ARM = Z.N_PER_ARM
W_WINDOW = Z.W_WINDOW
W_WINDOW_EXT = Z.W_WINDOW_EXT
POOL = Z.POOL
POOL_SHA = Z.POOL_SHA
MODEL = Z.MODEL
SEED = Z.SEED
POOL_FP_EXPECT = "36f68b77ea1c6707"        # ТЗ §2/§5 (сверяется с pool["fp"] в main)

K_EXTREME = 100.0                          # ТЗ §2: порог скрина |inf| >= K*floor_d
S_STABLE = 0.5                             # ТЗ §2: подтверждение |mean_inf| >= S*K*floor_d
# floor_d — из ЗОО-панели (table_by_channel.inf.floor zoo r2): скрин по одиночному броску,
# тот же тип строк, что и zoo-панель; самоссылка на данные этого прогона отсутствует (ТЗ §2, §7
# NEW-7: на новые доки самоссылки нет). Проверяется по zoo-артефакту assert'ом (провенанс).
FLOOR_D = {1: 0.0146276072, 8: 0.0027456380, 16: 0.0015278324}
FLOOR_D_SOURCE = ("zoo r2 (s11_v3_probe_zoo.json) table_by_channel.inf.floor — константы, "
                  "предекларированы ТЗ S11 r4-b rev2 §2 (не пересчитываются по данным прогона)")
FLOOR_D_ZOO_TOL = 1e-9                     # |константа - floor zoo-артефакта| (округление 10 знаков)
# enum-панель (другое распределение строк, floor d16 в 2.17x выше) — СЧЁТЫ ОПИСАТЕЛЬНО (ТЗ §7)
FLOOR_D_ENUM = {1: 0.016791, 8: 0.003159, 16: 0.003320}
FLOOR_D_ENUM_SOURCE = ("enum r3 (s11_v3_probe_enum_r3.json) per_channel.inf.floor — описательно, "
                       "вердикт на этих floor НЕ считается (ТЗ §7 MAJOR-6a)")
FLOOR_D_ENUM_TOL = 1e-6                    # константы округлены до 6 знаков
K_SWEEP = [50, 100, 200]                   # описательные счёты событий (ТЗ §4)
BUDGET_STAGE2_FWD = 12000                  # НЕ-связывающий верхний предел (NEW-3): превышение =
                                           # аппаратный сбой => STOP, INSTRUMENT_DEFECT
TRUNC_TOPN = 20                            # правило усечения stage 2 (NEW-1, императив)
GZOO16_TOL = 1e-6                          # G-zoo16: max|stage1.inf - zoo.inf| (MINOR-2)
N_THREADS = 4
BATCH = 1                                  # конфиг скрипта (в zoo-стоке ключа нет — NEW-6)
CHANNELS = ["inf", "kl", "margin", "d_top1p"]      # lean-4 (MINOR-7)
MARKER = "S11_V3_PROBE_16S_DONE"

CANON_ART = os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_16s.json")
CANON_LOG = os.path.join(ROOT, "logs", "S11", "s11_v3_probe_16s.log")
REPORT_PATH = os.path.join(ROOT, "docs", "dynamic", "S11_V3_PROBE_16S_REPORT.md")
TZ_PATH = os.path.join(ROOT, "docs", "TZ_S11_R4_B_16S.md")
# zoo-стор (G-plan16/G-zoo16) и enum r3 (провенанс sha + описательный floor) — env для смоука
ZOO_ART_PATH = E.ZOO_ART_PATH
ENUM_R3_PATH = os.environ.get(
    "ENUM_R3_PATH", os.path.join(ROOT, "results", "local_probe", "s11_v3_probe_enum_r3.json"))
ENUM_R3_SHA_EXPECT = ("980876e2e5fba30b2fc48ab42ff8ad3a7dc92ea9b33e9aa01c646cd611569f9c")
TRACKIO_NAME = "expS11_probe_16s_r1"

T0 = time.time()
_logf = None
torch = None
RUN = None
STATUS = {"status": "crash"}


def build_plan_16(ids_all):
    """Окно скана + стратификация — КОД zoo; DOCS передаются модулям явно (смоук-хук enum):
    чего нет в аргументах — того нет, модульные DOCS zoo/enum перебиваются сюда."""
    Z.DOCS, Z.T_PRED, Z.DGRID = list(DOCS), T_PRED, list(DGRID)
    E.DOCS, E.T_PRED, E.DGRID = list(DOCS), T_PRED, list(DGRID)
    plan = Z.build_window(ids_all)
    sel_info, sel_keys = Z.stratify(plan)
    return plan, sel_info, sel_keys


# ── ГЕЙТЫ плана/зоопанели (ТЗ §3) ────────────────────────────────────────────────────
def gate_g_plan16(plan, zoo_art, ctx):
    """G-plan16 (ТЗ §3): пилот-96 (доки 0..3) == план zoo r2 бит-в-бит по j/w/tok/n_cand (+jp,
    resid, bucket); ВСЕ строки (16x3x8=384 при полном DOCS) отобраны и consistents. Пилотная
    часть сравнивается с zoo-стором, новые доки — только внутренняя консистентность (zoo-стора
    для них не существует). Падает ДО форвардов."""
    pilot_in_docs = [d for d in DOCS if d in PILOT_DOCS]
    zp = {(p["doc"], p["d"], p["i"]): p for p in zoo_art["plan"]
          if p.get("selected") and p["doc"] in pilot_in_docs}
    zp_all = sum(1 for p in zoo_art["plan"] if p.get("selected"))   # полный план стора (96 при 4 доках)
    mine = [p for p in plan if p.get("selected")]
    errs = []
    n_expect = len(DOCS) * len(DGRID) * 2 * N_PER_ARM
    if len(mine) != n_expect:
        errs.append(f"n_selected={len(mine)} != {n_expect}")
    n_pilot_expect = len(pilot_in_docs) * len(DGRID) * 2 * N_PER_ARM
    n_zoo_docs = len(zoo_art.get("docs") or [])
    if len(zp) != n_pilot_expect or zp_all != n_zoo_docs * len(DGRID) * 2 * N_PER_ARM:
        errs.append(f"zoo plan: строк в наших пилот-доках {len(zp)} (ожидалось {n_pilot_expect}), "
                    f"всего выбрано {zp_all} (ожидалось {n_zoo_docs}x{len(DGRID)}x2x{N_PER_ARM}"
                    f"={n_zoo_docs*len(DGRID)*2*N_PER_ARM} для docs={zoo_art.get('docs')})")
    for p in sorted(mine, key=lambda q: (q["doc"], q["d"], q["i"])):
        key = (p["doc"], p["d"], p["i"])
        c = ctx[p["doc"]]
        cand = candidates(c["cnt_t"], c["ctx_ids"], p["tok"])
        if len(cand) != p["n_cand"]:
            errs.append(f"{key}: len(candidates)={len(cand)} != n_cand={p['n_cand']}")
        if p.get("jp") not in cand:
            errs.append(f"{key}: плановый jp={p.get('jp')} не в candidates")
        if p.get("status") != "ok":
            errs.append(f"{key}: status={p.get('status')}")
        if p["doc"] not in pilot_in_docs:
            continue
        q = zp.get(key)
        if q is None:
            errs.append(f"zoo plan: нет строки {key}")
            continue
        for f in ("j", "w", "tok", "n_cand", "resid", "bucket", "jp"):
            if p.get(f) != q.get(f):
                errs.append(f"{key}: поле {f} mine={p.get(f)} zoo={q.get(f)}")
    for key in sorted(zp):
        if key not in {(p["doc"], p["d"], p["i"]) for p in mine}:
            errs.append(f"zoo plan выбран, у меня нет: {key}")
    logline(f"G-plan16: docs={list(DOCS)} пилот={pilot_in_docs} строк={len(mine)} "
            f"(ожидалось {n_expect}); пилот-96 vs план zoo: расхождений={len(errs)} "
            f"zoo_art={ZOO_ART_PATH} sha={sha256_file(ZOO_ART_PATH)[:16]}")
    assert not errs, (f"G_PLAN16_FAIL INSTRUMENT_DEFECT: план не совпал с планом zoo r2 "
                      f"(первые 8): {errs[:8]}")
    return dict(ok=True, n_rows=len(mine), n_pilot_checked=len(zp),
                n_docs=len(DOCS), n_pilot_docs=len(pilot_in_docs),
                n_expect=n_expect, tol_fields=["j", "w", "tok", "n_cand", "resid", "bucket", "jp"])


def gate_gzoo16(rows, zrows, skip=False):
    """G-zoo16 (ТЗ §3): stage-1 `inf` пилот-96 (одиночный MC-бросок планового jp) == zoo rows.inf,
    max|dev| <= 1e-6, n_checked = 96 (поле inf, не среднее — MINOR-2). Crash ПОСЛЕ форвардов."""
    pilot = [d for d in DOCS if d in PILOT_DOCS]
    if skip:
        logline("G-zoo16: SKIP (--skip-gzoo16, разрешён только со --no-trackio: смоук на фейковых "
                "логитах). Реальный прогон флага не несёт.")
        return dict(ok=None, skipped=True, max_dev=None, n_checked=0, tol=GZOO16_TOL)
    dev, miss, n_exp = [], [], 0
    for r in rows:
        if r.get("status") != "ok" or r["doc"] not in pilot:
            continue
        zr = zrows.get((r["doc"], r["d"], r["i"]))
        n_exp += 1
        if zr is None:
            miss.append((r["doc"], r["d"], r["i"]))
            continue
        assert r["jp"] == zr["jp"], (
            f"G_ZOO16_FAIL INSTRUMENT_DEFECT: плановый jp разошёлся с jp zoo-строки "
            f"doc={r['doc']} d={r['d']} i={r['i']}: {r['jp']} vs {zr['jp']}")
        v = r.get("inf")
        if v is None or zr.get("inf") is None:
            miss.append((r["doc"], r["d"], r["i"]))
            continue
        dev.append(abs(v - float(zr["inf"])))
    max_dev = None if not dev else fnum(float(max(dev)))
    ok = bool(max_dev is not None and not miss and max_dev <= GZOO16_TOL and len(dev) == n_exp)
    logline(f"G-zoo16: n_checked={len(dev)} (ожидалось {n_exp}) пропусков={len(miss)} "
            f"max|inf-zoo.inf|={max_dev} tol={GZOO16_TOL} ok={ok} miss={miss[:6]}")
    assert ok, (f"G_ZOO16_FAIL INSTRUMENT_DEFECT: одиночный MC-бросок не воспроизводит zoo rows.inf "
                f"(max_dev={max_dev}, tol={GZOO16_TOL}, пропуски={miss[:6]})")
    return dict(ok=ok, skipped=False, max_dev=max_dev, n_checked=len(dev), tol=GZOO16_TOL,
                n_missing=len(miss), n_expected=n_exp)


# ── Stage 1: lean-скрининг (1 форвард на строку + base/identity на дока) ─────────────
def run_stage1(plan, ctx, fwd_plain, n_fwd, caches, lp0_by_doc):
    """384 строки: base lp0 + повторный base (G3-identity) + ОДИН MC-бросок планового j' на
    строку. Каналы lean-4 — той же функцией cand_channels, что и stage 2 (одинаковая статистика
    на обеих сторонах сравнения, AGENTS п.1). Кэш (j,jp) на дока сохраняется в `caches` и
    переиспользуется stage 2 (та же пара может попасть в два d и в перебор бачкета)."""
    rows, dinfo = [], []
    for di in DOCS:
        c = ctx[di]
        ctx_ids, cnt_t, y = c["ctx_ids"], c["cnt_t"], c["y"]
        lp0 = fwd_plain(ctx_ids)
        lp0_by_doc[di] = lp0                # переиспользуется stage 2 (тот же base, 0 доп. fwd)
        ce0 = float(-lp0[y])
        ce0b = float(-fwd_plain(ctx_ids)[y])           # G3-identity: повторный base-форвард
        identity_dev = abs(ce0 - ce0b)
        cache = caches.setdefault(di, {})
        n_doc_new, t_doc = 0, time.time()
        for p in [q for q in plan if q["doc"] == di and q["selected"]]:
            assert p["status"] == "ok", (
                f"INSTRUMENT_DEFECT: выбранная строка со status={p['status']} "
                f"(stratify обязан отбирать только ok)")
            j, jp, tok = p["j"], p["jp"], p["tok"]
            assert jp != tok, f"G2 INSTRUMENT_DEFECT: j'==tok=={tok} (doc={di} j={j})"
            assert bucket(cnt_t.get(jp, 0)) == bucket(cnt_t[tok]), (
                f"G2 INSTRUMENT_DEFECT: j' из другого бакета (doc={di} j={j} jp={jp})")
            key = (j, jp)
            if key in cache:
                d_, is_new = cache[key], False
            else:
                sub = list(ctx_ids)
                sub[j] = jp
                assert len(sub) == len(ctx_ids), "G2 INSTRUMENT_DEFECT: длина контекста изменена"
                d_ = cand_channels(lp0, fwd_plain(sub), y, ce0)
                cache[key] = d_
                is_new = True
                n_doc_new += 1
                n_fwd["new"] += 1
            assert d_["inf"] is not None, (
                f"INSTRUMENT_DEFECT: non-finite inf (doc={di} d={p['d']} i={p['i']} jp={jp})")
            r = dict(p)                                  # всё из плана Z (doc,t,d,i,j,tok,...)
            r.update(ce0=ce0, identity_dev=identity_dev, n_fwd_mc=1, n_fwd_new=int(is_new),
                     inf=d_["inf"], kl=d_["kl"], margin=d_["margin"], d_top1p=d_["d_top1p"],
                     n_cand=int(p["n_cand"]), status="ok")
            rows.append(r)
        dinfo.append(dict(doc=di, ce0=ce0, ce0_repeat=ce0b, identity_dev=identity_dev,
                          n_rows=sum(1 for r in rows if r["doc"] == di),
                          n_fwd_new=n_doc_new, wall_s=round(time.time() - t_doc, 1)))
        logline(f"  stage1 doc={di} ce0={ce0:.6f} ce0_repeat={ce0b:.6f} "
                f"identity_dev={identity_dev:.1e} new_fwd={n_doc_new} "
                f"n_fwd_total={n_fwd['n']} wall={time.time()-t_doc:.1f}s")
    return rows, dinfo


# ── Stage 2: точный перебор бачкета (код enum) + правило усечения (ТЗ §2 rev3) ───────
def screen_events(rows):
    """Screen-события: |inf| >= K*floor_d. Возвращает (pilot, new) по текущему набору DOCS;
    сортировка новых — (-|inf|, doc, d, i, arm) = tie-break усечения (NEW-1)."""
    thr = {d: K_EXTREME * FLOOR_D[d] for d in DGRID}
    ev = [r for r in rows if r.get("status") == "ok" and r.get("inf") is not None
          and abs(r["inf"]) >= thr[r["d"]]]
    pilot = sorted([r for r in ev if r["doc"] in PILOT_DOCS],
                   key=lambda r: (-abs(r["inf"]), r["doc"], r["d"], r["i"], r["w"]))
    new = sorted([r for r in ev if r["doc"] not in PILOT_DOCS],
                 key=lambda r: (-abs(r["inf"]), r["doc"], r["d"], r["i"], r["w"]))
    for k, r in enumerate(new):
        r["screen_rank_new"] = k + 1          # ранг по |inf| среди новых (1 = сильнейший)
    for r in pilot:
        r["screen_rank_new"] = None
    return pilot, new


def truncate_new(new_events):
    """Правило усечения (ТЗ §2 rev3, императив): при n>20 перебирается РОВНО 20 событий с
    наибольшим |inf| screen (tie-break (-|inf|, doc, d, i, arm)); при n<=20 — все.
    Пилот-события в эту функцию не передаются (они вне top-20 и вне счётчиков, MAJOR-1)."""
    n = len(new_events)
    keep = list(new_events[:TRUNC_TOPN]) if n > TRUNC_TOPN else list(new_events)
    drop = list(new_events[len(keep):])
    assert len(keep) + len(drop) == n and len(keep) == min(n, TRUNC_TOPN)
    return keep, drop


def row_key(r):
    return (r["doc"], r["d"], r["i"], r["w"])


def run_stage2(events, ctx, fwd_plain, n_fwd, caches, lp0_by_doc, tag):
    """Точный перебор ВСЕХ j' count-класса бачкета (код enum: candidates + кэш (j,jp)).
    tag: "pilot"|"new" — только для логов. Возвращает список словарей-событий со stage-2-полями
    (mean_inf/sd/mean-других-каналов/n_cand/len(jps)/n_fwd_mc) и печатает строку на событие."""
    out = []
    for r in events:
        di = r["doc"]
        c = ctx[di]
        ctx_ids, cnt_t, y = c["ctx_ids"], c["cnt_t"], c["y"]
        ce0 = float(r["ce0"])
        lp0 = lp0_by_doc[di]                # base того же дока из stage 1 (без доп. форварда)
        j, tok = r["j"], r["tok"]
        cand = candidates(cnt_t, ctx_ids, tok)
        assert len(cand) == r["n_cand"], (
            f"G3 INSTRUMENT_DEFECT: doc={di} d={r['d']} i={r['i']} len(cand)={len(cand)} "
            f"!= n_cand={r['n_cand']}")
        cache = caches.setdefault(di, {})
        acc = {ch: [] for ch in CHANNELS}
        jps, n_meas, n_nan, n_row_new = [], 0, 0, 0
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
                assert len(sub) == len(ctx_ids), "G2 INSTRUMENT_DEFECT: длина контекста изменена"
                d_ = cand_channels(lp0, fwd_plain(sub), y, ce0)
                cache[key] = d_
                n_row_new += 1
                n_fwd["new"] += 1
            if any(d_[ch] is None for ch in CHANNELS):
                n_nan += 1
            for ch in CHANNELS:
                acc[ch].append(d_[ch])
            n_meas += 1
        assert n_meas == r["n_cand"] == len(jps), (
            f"G3_COVERAGE_FAIL INSTRUMENT_DEFECT: stage2 doc={di} d={r['d']} i={r['i']} "
            f"n_meas={n_meas} n_cand={r['n_cand']} len(jps)={len(jps)}")
        ev = dict(doc=di, t=r["t"], d=r["d"], i=r["i"], arm=r["w"], j=j, tok=tok,
                  resid=r["resid"], jp_plan=r["jp"], n_cand=int(r["n_cand"]),
                  len_jps=len(jps), n_fwd_mc=int(n_meas), n_fwd_new=int(n_row_new),
                  n_nan=int(n_nan), inf_screen=r["inf"], screen_rank_new=r.get("screen_rank_new"),
                  role=tag, floor_d=FLOOR_D[r["d"]], thr=K_EXTREME * FLOOR_D[r["d"]],
                  mean_inf=mean_f(acc["inf"]), sd_inf=sd_f(acc["inf"]),
                  mean_kl=mean_f(acc["kl"]), mean_margin=mean_f(acc["margin"]),
                  mean_d_top1p=mean_f(acc["d_top1p"]), jps=jps)
        ev["sign_same"] = bool(ev["mean_inf"] is not None
                               and ev["mean_inf"] * ev["inf_screen"] > 0)
        ev["abs_mean_ge_s_thr"] = bool(ev["mean_inf"] is not None and abs(ev["mean_inf"])
                                       >= S_STABLE * K_EXTREME * FLOOR_D[r["d"]])
        ev["stable"] = bool(ev["sign_same"] and ev["abs_mean_ge_s_thr"])
        out.append(ev)
        logline(f"  stage2[{tag}] doc={di} d={r['d']:2d} i={r['i']:2d} arm={r['w']:4s} j={j} "
                f"jp={r['jp']} n_cand={ev['n_cand']} inf_screen={ev['inf_screen']:+.6f} "
                f"mean_inf={ev['mean_inf']} sd_inf={ev['sd_inf']} sign_same={ev['sign_same']} "
                f">=S*K*floor={ev['abs_mean_ge_s_thr']} STABLE={ev['stable']} "
                f"new_fwd={n_row_new} n_fwd_total={n_fwd['n']}")
    return out


# ── нулль (описательный контроль, MAJOR-6/NEW-4) ─────────────────────────────────────
def null_control(new_screen_events, ctx, fwd_plain, n_fwd, caches, lp0_by_doc):
    """Для каждого screen-события НОВЫХ доков — один случайный j' из того же бачкета,
    j' != планового (сид SEED + crc32("doc|j|null")). count_null = число с |inf| >= K*floor_d.
    Ожидание (NEW-4) ~ n_events/n_cand; НЕ гейт: проверка «свойство конкретного j', а не
    бачкета». Случайный j' мог уже измеряться в stage 2 -> кэш (j,jp), как и везде."""
    recs, n_null_extreme = [], 0
    for r in new_screen_events:
        di, j, tok = r["doc"], r["j"], r["tok"]
        c = ctx[di]
        cand = [x for x in candidates(c["cnt_t"], c["ctx_ids"], tok) if x != r["jp"]]
        if not cand:
            recs.append(dict(doc=di, d=r["d"], i=r["i"], j=j, n_cand=int(r["n_cand"]),
                             jp_null=None, inf_null=None, extreme=None,
                             note="бачкет из одного элемента (планового) — нулль не определён"))
            continue
        rng = np.random.default_rng(SEED + zlib.crc32(f"{di}|{j}|null".encode()))
        jp = int(cand[int(rng.integers(len(cand)))])
        assert jp != tok, f"G2 INSTRUMENT_DEFECT: нулль j'==tok (doc={di} j={j})"
        assert bucket(c["cnt_t"].get(jp, 0)) == bucket(c["cnt_t"][tok]), (
            f"G2 INSTRUMENT_DEFECT: нулль j' из другого бакета (doc={di} j={j} jp={jp})")
        sub = list(c["ctx_ids"])
        sub[j] = jp
        assert len(sub) == len(c["ctx_ids"]), "G2 INSTRUMENT_DEFECT: длина контекста"
        key = (j, jp)
        cache = caches.setdefault(di, {})
        reused = key in cache
        if reused:
            d_ = cache[key]
        else:
            d_ = cand_channels(lp0_by_doc[di], fwd_plain(sub), c["y"], float(r["ce0"]))
            cache[key] = d_
            n_fwd["new"] += 1
        thr = K_EXTREME * FLOOR_D[r["d"]]
        ext = bool(d_["inf"] is not None and abs(d_["inf"]) >= thr)
        n_null_extreme += int(ext)
        recs.append(dict(doc=di, d=r["d"], i=r["i"], j=j, n_cand=int(r["n_cand"]), jp_null=jp,
                         inf_null=d_["inf"], thr=thr, extreme=ext,
                         reused_from_cache=bool(reused)))
    logline(f"нулль (описательный, MAJOR-6/NEW-4): n_events={len(recs)} "
            f"count_null={n_null_extreme} (ожидание при 1 extreme-j' в бачкете ~ "
            f"n_events/mean n_cand = {len(recs)}/{mean_f([x['n_cand'] for x in recs])})")
    return recs, n_null_extreme


# ── описательные счёты (ТЗ §4: НЕ входят в вердикт) ──────────────────────────────────
def pilot_expectation(zoo_art, enum_r3):
    """Ожидаемый пилот-контроль (screened/stable) — ИЗ АРТЕФАКТОВ, не из прозы ТЗ:
    screen по zoo r2 rows.inf (одиночный бросок) + подтверждение по enum r3 rows.val.inf
    (точное перебор) тем же критерием K/S/floor_d. Описательный контроль (MINOR-5)."""
    e_idx = {(r["doc"], r["d"], r["i"]): r for r in enum_r3["rows"]}
    lst, n_stable = [], 0
    zdocs = list(zoo_art.get("docs") or [])
    for r in sorted([q for q in zoo_art["rows"] if q.get("selected")
                     and q.get("status") == "ok" and q.get("inf") is not None
                     and q["doc"] in zdocs], key=lambda q: (q["doc"], q["d"], q["i"])):
        thr = K_EXTREME * FLOOR_D[r["d"]]
        if abs(float(r["inf"])) < thr:
            continue
        er = e_idx.get((r["doc"], r["d"], r["i"]))
        assert er is not None and er.get("val", {}).get("inf") is not None, (
            f"INSTRUMENT_DEFECT: нет enum r3 строки для пилот-события "
            f"{(r['doc'], r['d'], r['i'])} (контроль не выводим из артефактов)")
        v = float(er["val"]["inf"])
        stb = bool(v * float(r["inf"]) > 0 and abs(v) >= S_STABLE * thr)
        n_stable += int(stb)
        lst.append(dict(doc=r["doc"], d=r["d"], i=r["i"], arm=r["w"], j=r["j"], jp=r["jp"],
                        inf_zoo=fnum(float(r["inf"])), mean_inf_enum_r3=fnum(v), stable=stb))
    return dict(screened=len(lst), enumerated=len(lst), stable=n_stable, list=lst,
                source="zoo r2 rows.inf (screen) + enum r3 rows.val.inf (точный перебор), "
                       "критерий K/S/floor_d этого ТЗ; артефакты, не проза ТЗ")


def descriptive_counts(rows):
    """Плотность событий per-doc (K=100), счёты при K in {50,100,200} и при enum-floor.
    ВЕРДИКТ-область — новые доки; пилот публикуется отдельно (контроль)."""
    new = [r for r in rows if r.get("status") == "ok" and r["doc"] not in PILOT_DOCS]
    pilot = [r for r in rows if r.get("status") == "ok" and r["doc"] in PILOT_DOCS]
    per_doc = {}
    for di in DOCS:
        rs = [r for r in rows if r.get("status") == "ok" and r["doc"] == di]
        ev = [r for r in rs if r.get("inf") is not None
              and abs(r["inf"]) >= K_EXTREME * FLOOR_D[r["d"]]]
        per_doc[str(di)] = dict(n_rows=len(rs), n_events=len(ev),
                                density=None if not rs else fnum(len(ev) / len(rs)),
                                pilot=bool(di in PILOT_DOCS))
    k_sweep = {}
    for k in K_SWEEP:
        k_sweep[str(k)] = dict(
            n_events_new=sum(1 for r in new if r["inf"] is not None
                             and abs(r["inf"]) >= k * FLOOR_D[r["d"]]),
            n_events_pilot=sum(1 for r in pilot if r["inf"] is not None
                               and abs(r["inf"]) >= k * FLOOR_D[r["d"]]))
    enum_floor = dict(
        n_events_new=sum(1 for r in new if r["inf"] is not None
                         and abs(r["inf"]) >= K_EXTREME * FLOOR_D_ENUM[r["d"]]),
        n_events_pilot=sum(1 for r in pilot if r["inf"] is not None
                           and abs(r["inf"]) >= K_EXTREME * FLOOR_D_ENUM[r["d"]]),
        floor_d=FLOOR_D_ENUM, source=FLOOR_D_ENUM_SOURCE)
    cells = []
    for d in DGRID:
        for di in DOCS:
            rs = [r for r in rows if r.get("status") == "ok" and r["doc"] == di and r["d"] == d]
            if not rs:
                continue
            inf = clean([r["inf"] for r in rs])
            ev = [r for r in rs if r["inf"] is not None
                  and abs(r["inf"]) >= K_EXTREME * FLOOR_D[d]]
            cells.append(dict(d=d, doc=di, pilot=bool(di in PILOT_DOCS), n_rows=len(rs),
                              n_events=len(ev), median_abs_inf=fnum(float(np.median(np.abs(inf)))),
                              max_abs_inf=fnum(float(np.max(np.abs(inf)))) if inf.size else None,
                              floor_d=FLOOR_D[d], thr=fnum(K_EXTREME * FLOOR_D[d])))
    return dict(per_doc_density=per_doc, k_sweep=k_sweep, enum_floor=enum_floor, cells=cells)
    # cells => payload["cells"] (статистика по (doc,d)); в вердикт не входит


# ── вердикт (порядок веток ТЗ §4 — исполняемое правило) ───────────────────────────────
VERDICT_RULE = (
    "event: stage-1 row (doc,d,i,arm,j,jp) with single-throw inf_screen = ce0 - cej(jp) and "
    "|inf_screen| >= K*floor_d (K={K}, floor_d from the zoo r2 panel, see event_rule). "
    "Confirmation (stage 2, exact enumeration of the whole count-class bucket): mean_inf = "
    "mean over ALL j' in the bucket of (ce0 - cej(j')); stable iff sign(mean_inf)==sign(inf_screen) "
    "AND |mean_inf| >= S*K*floor_d (S={S}). "
    "Truncation (TZ rev3 §2, imperative): n_events_screened counts screen events in the UNSEEN "
    "docs {new} ONLY (pilot docs {pilot} are never counted); if n_events_screened > {topn} exactly "
    "{topn} events with the largest |inf_screen| are enumerated (tie-break (-|inf|, doc, d, i, arm)), "
    "otherwise all are enumerated; n_events_truncated = n_events_screened - n_events_enumerated. "
    "Pilot events are ALWAYS enumerated, outside the top-{topn} and outside all n_events_* counters "
    "(published as pilot: screened/enumerated). Budget: stage-2 forwards > {budget} is an "
    "instrumental failure (STOP). "
    "Branch order (deterministic, exactly one branch): "
    "(1) INSTRUMENT_DEFECT if any gate in {g_plan16, g_zoo16, g2, g3_identity, g3_coverage, "
    "g_stage2_budget} is not ok (g_zoo16 ok=null, i.e. --skip-gzoo16, counts as not ok: a run that "
    "did not reproduce the zoo single-throw values publishes no verdict); "
    "(2) DETECTED_STABLE if at least one stable event exists in the UNSEEN docs (a positive answer "
    "is valid regardless of truncation); "
    "(3) INSUFFICIENT_STAGE2 if truncation happened (n_events_screened > {topn}) and 0 of the "
    "enumerated unseen events are stable; "
    "(4) NO_STABLE_EXTREME if there was no truncation and 0 stable unseen events. "
    "Pilot stability (expected 6 screened / 4 stable) is a DESCRIPTIVE control only: it never "
    "enters branches 2-4. 'DETECTED_STABLE => S11 is executable' is NOT allowed (TZ §4).")

STATUS_MAP = {
    "DETECTED_STABLE": "ANSWER_YES",
    "NO_STABLE_EXTREME": "ANSWER_NO",
    "INSTRUMENT_DEFECT": "INSTRUMENT_DEFECT (не ответ)",
    "INSUFFICIENT_STAGE2": "INSUFFICIENT (не ответ, долг: next_step)",
}

NEXT_STEP = {
    "DETECTED_STABLE": "следующий шаг (не в этом ТЗ): дизайн детектирующей машины S11-T35 "
                       "(критерий события, контроль перестановок, power на detection). "
                       "«DETECTED_STABLE ⇒ S11 исполнен» — НЕ ДОПУСКАЕТСЯ (ТЗ §4).",
    "INSUFFICIENT_STAGE2": "next_step (Q-CLOSURE, NEW-5): смена наблюдаемой (дискриминация по "
                           "count_null/плотности событий вместо одиночного броска), бюджет <= 12k fwd.",
    "NO_STABLE_EXTREME": "next_step: смена аппарата (не ре-ран); бюджет следующего шага — в его ТЗ.",
    "INSTRUMENT_DEFECT": "next_step: чистка аппарата, ре-ран тем же бюджетом 12k fwd (ТЗ §4 NEW-5).",
}


def verdict_of(gates, n_screened_new, n_enum_new, n_stable_new):
    """Вердикт по ТЗ §4 (ветки 1->2->3->4, ровно одна). Числа — из данных прогона."""
    gvals = [gates["g_plan16"], gates["g2"], gates["g3_identity"], gates["g3_coverage"],
             gates["g_stage2_budget"]]
    gz = gates["g_zoo16"]
    gate_fail = any(v is not True for v in gvals) or (gz.get("ok") is not True)
    truncated = bool(n_screened_new > TRUNC_TOPN)
    if gate_fail:
        v = "INSTRUMENT_DEFECT"
    elif n_stable_new >= 1:
        v = "DETECTED_STABLE"
    elif truncated:
        v = "INSUFFICIENT_STAGE2"
    else:
        v = "NO_STABLE_EXTREME"
    rule = (VERDICT_RULE.replace("{K}", repr(K_EXTREME)).replace("{S}", repr(S_STABLE))
            .replace("{topn}", str(TRUNC_TOPN)).replace("{budget}", str(BUDGET_STAGE2_FWD))
            .replace("{new}", str([d for d in DOCS if d not in PILOT_DOCS]))
            .replace("{pilot}", str([d for d in DOCS if d in PILOT_DOCS])))
    logline(f"verdict(inf)={v} truncated={truncated} n_screened_new={n_screened_new} "
            f"n_enum_new={n_enum_new} n_stable_new={n_stable_new} gate_fail={gate_fail} "
            f"status={STATUS_MAP[v]}")
    return v, rule, truncated


# ── отчёт (числа — только из артефакта) ──────────────────────────────────────────────
def _f(x, nd=6):
    return "None" if x is None else f"{float(x):.{nd}g}"


def _ev_table(evs):
    out = ["| doc | d | i | arm | j | j' (план) | n_cand | inf_screen | enum mean_inf | "
           "sign_same | \\|mean\\|>=S*K*floor | устойчиво |", "|---|---|---|---|---|---|---|---|"
           "---|---|---|---|"]
    for e in evs:
        out.append(f"| {e['doc']} | {e['d']} | {e['i']} | {e['arm']} | {e['j']} | {e['jp_plan']} | "
                   f"{e['n_cand']} | {_f(e['inf_screen'])} | {_f(e['mean_inf'])} | "
                   f"{e['sign_same']} | {e['abs_mean_ge_s_thr']} | {e['stable']} |")
    return out


def write_report(pl, path):
    """docs/dynamic/S11_V3_PROBE_16S_REPORT.md — ТЗ §5; маркер последней строкой."""
    ev, g, st = pl["events"], pl["gates"], pl["stats"]
    n_new = ev["new"]
    L = ["# S11 r4-b: 16s-скрининг устойчивых экстремальных влияний (S11_V3_PROBE_16S) — отчёт",
         "", f"**Status:** `{pl['status']}` (скоуп: канал `inf`, пул wiki n16, доки 4..15, "
         f"K={_f(K_EXTREME, 4)}/S={_f(S_STABLE, 2)}, floor_d из zoo-панели) — {pl['status_note']}",
         "", f"Машина: `{pl['machine']}` (machine_subrevision={pl['machine_subrevision']}), "
         f"kind={pl['kind']}. ТЗ: `docs/TZ_S11_R4_B_16S.md` rev3 (REVIEW R3 = PASS).",
         f"- провенанс sha256: script `{pl['script_sha256'][:16]}`, tz `{pl['tz_sha256'][:16]}`, "
         f"zoo-artifact `{pl['zoo_sha256'][:16]}`, enum-r3 `{pl['enum_r3_sha256'][:16]}`, "
         f"pool `{pl['pool_sha256'][:16]}` (fp `{pl['pool_fp']}`)",
         f"- start `{pl['started_at']}` → finish `{pl['finished_at']}`, wall {pl['wall_s']} s; "
         f"model `{pl['model']}` device `{pl['device']}` dtype `{pl['dtype']}` "
         f"threads {pl['n_threads']}, batch={pl['batch']}, eager",
         f"- строк stage 1: {pl['n_rows']} (ожидалось {pl['n_rows_expected']}); форвардов "
         f"план/факт {pl['n_fwd_plan']}/{pl['n_forwards']} (base/identity {pl['n_base_calls']}, "
         f"candidate-вызовов {pl['n_fwd_new']}, переиспользовано кэшем {pl['n_fwd_reused']}); "
         f"stage 2: new {ev['stage2_fwd_new']}, pilot {ev['stage2_fwd_pilot']}, "
         f"нулль {ev['stage2_fwd_null']}",
         f"- артефакт `{pl['canon_path']}` (копия `{pl['copy_path']}`), лог `{pl['log_path']}` "
         f"(md5 до финальных 3 строк `{pl['md5_log']}`; строка `verdict(inf)=…` в разрез входит), "
         f"копия лога `{pl['canon_log']}`", "", "## Гейты машины (ТЗ §3)", "",
         "| гейт | значение | смысл |", "|---|---|---|",
         f"| G-plan16 | {g['g_plan16']} | пилот-96 == план zoo r2 (j/w/tok/n_cand/resid/bucket/jp), "
         f"всего строк {pl['n_rows']} |",
         f"| G-zoo16 | ok={g['g_zoo16']['ok']} skipped={g['g_zoo16'].get('skipped')} "
         f"max_dev={_f(g['g_zoo16']['max_dev'])} n_checked={g['g_zoo16']['n_checked']} "
         f"tol={_f(g['g_zoo16']['tol'])} | stage-1 `inf` (одиночный бросок) == zoo rows.inf |",
         f"| G2 | {g['g2']} | j' != tok, bucket(jp)==bucket(tok), len(ctx) не меняется "
         f"(stage 1 + stage 2 + нулль) |",
         f"| G3-identity | {g['g3_identity']} | max|ce0-ce0_repeat| = {pl['identity_dev_max']} |",
         f"| G3-coverage | {g['g3_coverage']} | stage1 n_fwd_mc==1 на {pl['n_rows']} строках; "
         f"stage2 n_fwd_mc==n_cand и len(jps)==n_cand |",
         f"| g_stage2_budget | {g['g_stage2_budget']} | stage-2 форвардов "
         f"{ev['n_fwd_stage2_total']} <= {BUDGET_STAGE2_FWD} (не-связывающий предел, NEW-3) |",
         f"- контрольные константы: floor_d = {json.dumps(pl['floor_d'])}; enum-floor "
         f"(описательно) = {json.dumps(pl['floor_d_enum'])}", "",
         "## События (stage 1 screen + stage 2 точный перебор)", "",
         f"**Новые доки ({[d for d in DOCS if d not in PILOT_DOCS]}):** "
         f"n_events_screened={n_new['n_events_screened']}, "
         f"n_events_enumerated={n_new['n_events_enumerated']}, "
         f"n_events_truncated={n_new['n_events_truncated']}, устойчивых={n_new['stable']}", ""]
    L += _ev_table(ev["new"]["list"])
    pe, pc = ev["pilot"]["expected"], ev["pilot"]["control"]
    L += ["", f"**Пилот-контроль (доки {pc['scope_pilot_docs']}, вне top-{TRUNC_TOPN} и вне "
          f"счётчиков, MAJOR-1):** screened={ev['pilot']['screened']}, "
          f"enumerated={ev['pilot']['enumerated']}, устойчивых={ev['pilot']['stable']} | "
          f"ожидание из артефактов (zoo r2 rows.inf + enum r3 rows.val.inf): "
          f"{pe['screened']}/{pe['enumerated']}/{pe['stable']} | совпадение="
          f"{pc['match']} (описательный контроль, MINOR-5; source: {pe['source']})", ""]
    L += _ev_table(ev["pilot"]["list"])
    L += ["", "## Нулль (описательный, MAJOR-6/NEW-4)", "",
          f"count_null = {ev['count_null']} случайных j' (из бачкетов screen-событий новых доков) "
          f"превысили K*floor_d; проверено событий {st['null']['n_checked']} "
          f"(ожидание ~ n_events/mean n_cand = {st['null']['expect']} в допущении одного "
          f"extreme-j' в бачкете). Дискриминация счётом событий ({n_new['n_events_screened']}) "
          f"слабая — публикуется описательно, не гейт.", "",
          "## Описательные счёты (в вердикт НЕ входят, ТЗ §4)", "",
          "| K | событий, новые доки | событий, пилот |", "|---|---|---|"]
    for k in K_SWEEP:
        e = ev["k_sweep"][str(k)]
        L.append(f"| {k} | {e['n_events_new']} | {e['n_events_pilot']} |")
    ef = st["enum_floor"]
    L += ["", f"При **enum-floor** (d16 в 2.17× выше zoo-floor, MAJOR-6a): новых доков "
          f"{ef['n_events_new']}, пилот {ef['n_events_pilot']} (полные 6 при zoo-floor) — "
          f"счёт вердикта чувствителен к выбору панели floor (ТЗ §7).", "",
          "Плотность screen-событий по докам (K=100):", "", "| doc | строк | событий | плотность |",
          "|---|---|---|---|"]
    for k, e in st["per_doc_density"].items():
        L.append(f"| {k}{'' if not e['pilot'] else ' (пилот)'} | {e['n_rows']} | {e['n_events']} | "
                 f"{_f(e['density'], 3)} |")
    unst = ev["unstable_new"]
    L += ["", f"Нестабильные кандидаты новых доков (screen есть, подтверждение точным перебором "
          f"НЕ пройдено): {len(unst)}", ""]
    if unst:
        L += _ev_table(unst)
    L += ["", "## Вердикт", "", f"**verdict = {pl['verdict']}** → Status `{pl['status']}`", "",
          f"- область вердикта: невиденные доки {[d for d in DOCS if d not in PILOT_DOCS]}; "
          f"screened={n_new['n_events_screened']} enumerated={n_new['n_events_enumerated']} "
          f"truncated={n_new['n_events_truncated']} stable={n_new['stable']}",
          f"- критерий события (`event_rule`): |inf_screen| >= {_f(ev['event_rule']['K'], 4)}"
          f"*floor_d и (знак mean_inf совпадает, |mean_inf| >= "
          f"{_f(ev['event_rule']['S'], 2)}*K*floor_d)",
          "", "Исполняемое правило (`verdict_rule` из артефакта):", "", "```", pl["verdict_rule"],
          "```", "", "## Следующий шаг", "", NEXT_STEP.get(pl["verdict"], "—"), "",
          f"Числа взяты из артефакта `{os.path.basename(pl['canon_path'])}`; лог — "
          f"`{os.path.basename(pl['log_path'])}` (md5 до финальных 3 строк {pl['md5_log']}).",
          "", MARKER, ""]
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(txt)
    return path


# ── прогон ───────────────────────────────────────────────────────────────────────────
def main():
    global _logf, RUN, torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/s11_16s.log")
    ap.add_argument("--out", default="/tmp/s11_16s.json")
    ap.add_argument("--no-trackio", action="store_true")
    ap.add_argument("--skip-gzoo16", action="store_true",
                    help="только для смоука на фейковой модели; требует --no-trackio")
    args = ap.parse_args()
    assert (not args.skip_gzoo16) or args.no_trackio, (
        "--skip-gzoo16 разрешён ТОЛЬКО вместе с --no-trackio (иначе G-zoo16 обходится в реальном "
        "прогоне)")

    os.makedirs(os.path.dirname(CANON_LOG), exist_ok=True)
    os.makedirs(os.path.dirname(CANON_ART), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    for p_ in (ZOO_ART_PATH, ENUM_R3_PATH, TZ_PATH):
        assert os.path.exists(p_), f"нет канон-файла {p_}"
    _logf = open(args.log, "w")
    Z._logf = _logf                                  # logline — общий (zoo-реализация)
    started = datetime.datetime.now().isoformat(timespec="seconds")
    self_sha = sha256_file(__file__)
    tz_sha = sha256_file(TZ_PATH)
    zoo_sha = sha256_file(ZOO_ART_PATH)
    enum_r3_sha = sha256_file(ENUM_R3_PATH)
    assert enum_r3_sha == ENUM_R3_SHA_EXPECT, (
        f"INSTRUMENT_DEFECT: sha enum r3 {enum_r3_sha} != ожидаемый {ENUM_R3_SHA_EXPECT} "
        f"(провенанс floor/значений контроля ТЗ §2)")
    logline(f"S11_V3_PROBE_16S start {started} model={MODEL} docs={DOCS} t={T_PRED} d={DGRID} "
            f"arms={N_PER_ARM}x2 window={W_WINDOW}/{W_WINDOW_EXT} seed={SEED} batch={BATCH} "
            f"threads={N_THREADS} eager channels={CHANNELS} K={K_EXTREME} S={S_STABLE} "
            f"trunc_topn={TRUNC_TOPN} budget_stage2={BUDGET_STAGE2_FWD}")
    logline(f"tz={TZ_PATH} sha={tz_sha[:16]} zoo_art={ZOO_ART_PATH} sha={zoo_sha[:16]} "
            f"enum_r3={ENUM_R3_PATH} sha={enum_r3_sha[:16]} script_sha={self_sha[:16]}")

    zoo_art = json.load(open(ZOO_ART_PATH))
    # floor_d — провенанс: константы ТЗ обязаны совпасть с zoo-панелью (источник — стор, не проза)
    zflo = {int(k): float(v["floor"]) for k, v in zoo_art["table_by_channel"]["inf"].items()
            if k in [str(d) for d in DGRID]}
    for d in DGRID:
        assert abs(FLOOR_D[d] - zflo[d]) <= FLOOR_D_ZOO_TOL, (
            f"INSTRUMENT_DEFECT: floor_d[{d}]={FLOOR_D[d]} != zoo r2 "
            f"table_by_channel.inf.floor={zflo[d]}")
    enum_r3 = json.load(open(ENUM_R3_PATH))
    eflo = {d: float(enum_r3["per_channel"][str(d)]["inf"]["floor"]) for d in DGRID}
    for d in DGRID:
        assert abs(FLOOR_D_ENUM[d] - eflo[d]) <= FLOOR_D_ENUM_TOL, (
            f"INSTRUMENT_DEFECT: FLOOR_D_ENUM[{d}]={FLOOR_D_ENUM[d]} != enum r3 "
            f"per_channel.inf.floor={eflo[d]}")
    logline("floors (zoo-панель, константы): " + " ".join(f"d{d}:{FLOOR_D[d]}" for d in DGRID)
            + " | enum-панель (описательно): "
            + " ".join(f"d{d}:{FLOOR_D_ENUM[d]}" for d in DGRID)
            + f" | K={K_EXTREME} S={S_STABLE}")

    pool_sha_pre = sha256_file(POOL)
    if not args.no_trackio:
        try:
            import trackio
            RUN = trackio.init(project="prism", name=TRACKIO_NAME, group="PROBE",
                              config={"started_at": started, "device": "cpu", "model": MODEL,
                                      "log": args.log, "revision": "r1", "script_sha": self_sha,
                                      "seed": SEED, "pool_sha256": pool_sha_pre, "t_pred": T_PRED,
                                      "d_grid": DGRID, "arms_per_cell": N_PER_ARM,
                                      "threads": N_THREADS, "batch": BATCH, "docs": list(DOCS),
                                      "K": K_EXTREME, "S": S_STABLE,
                                      "floor_d": {str(k): v for k, v in FLOOR_D.items()},
                                      "trunc_topn": TRUNC_TOPN})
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

    mlog({"stage": "start", "t0": started}, step=0.0)               # t=0: БЕЗ md5_log (MINOR-4)
    mlog({"started_at": started, "stage": "init", "stage_s": 0.0})

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(MODEL)
    E.DOCS = list(DOCS)          # E.load_pool/E.doc_ctx берут доки из модуля enum (смоук-хук)
    pool, pool_sha, ids_all, Ts = E.load_pool(tk, pool_sha_pre)
    assert pool["fp"] == POOL_FP_EXPECT, (
        f"INSTRUMENT_DEFECT: pool_fp {pool['fp']} != {POOL_FP_EXPECT}")
    tlog("pool")
    ctx = E.doc_ctx(ids_all)
    plan, sel_info, sel_keys = build_plan_16(ids_all)
    _g_plan16 = gate_g_plan16(plan, zoo_art, ctx)
    n_rows_expected = len(DOCS) * len(DGRID) * 2 * N_PER_ARM
    n_fwd_plan = 2 * len(DOCS) + len([p for p in plan if p["selected"]]) \
        + sum(int(p["n_cand"]) for p in plan if p["selected"] and p["doc"] in PILOT_DOCS) \
        + TRUNC_TOPN * max(int(p["n_cand"]) for p in plan if p["selected"])
    logline(f"n_fwd_plan={n_fwd_plan} = base/identity 2*{len(DOCS)} + скрин {n_rows_expected} "
            f"+ пилот-перебор Σ n_cand(док 0..3) + верхняя граница top-{TRUNC_TOPN} "
            f"* max n_cand (факт зависит от числа screen-событий; ТЗ §6)")
    for s in sel_info:
        logline(f"  cell doc={s['doc']} d={s['d']:2d} window={s['window_used']} "
                f"elig={s['n_eligible_48']} nH={s['n_high_48']} nL={s['n_low_48']} "
                f"=> sel {s['n_high_sel']}H/{s['n_low_sel']}L thin={s['thin']} "
                f"i_sel={s['i_sel']} j={s['js']}")
    for p in [q for q in plan if q["selected"]]:
        logline(f"  sel doc={p['doc']:2d} d={p['d']:2d} i={p['i']:2d} j={p['j']} tok={p['tok']} "
                f"cnt={p['cnt']} {p['bucket']} resid={p['resid']} {p['w']:4s} "
                f"n_cand={p['n_cand']} jp={p.get('jp')}")
    mlog({"n_fwd_plan": n_fwd_plan, "n_rows_plan": len(sel_keys), "n_docs": len(DOCS)})
    tlog("selection")

    import torch as _t
    torch = _t
    E.torch = _t                                   # enum.cand_channels/make_fwd используют E.torch
    _t.set_num_threads(N_THREADS)
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager").eval()
    logline(f"model loaded wall={time.time()-T0:.1f}s threads={_t.get_num_threads()} "
            f"dtype=fp32 batch={BATCH}")
    tlog("model")

    n_fwd = {"n": 0, "new": 0}
    fwd_plain = E.make_fwd(model, n_fwd)           # batch=1, no-grad, только logits
    nf0 = {"s1": 0, "s2_new": 0, "s2_pilot": 0, "null": 0}
    caches, lp0_by_doc = {}, {}

    rows, dinfo = run_stage1(plan, ctx, fwd_plain, n_fwd, caches, lp0_by_doc)
    nf0["s1"] = n_fwd["new"]
    logline(f"stage1 done: rows={len(rows)} candidate-вызовов={n_fwd['new']} "
            f"всего вызовов={n_fwd['n']} wall={time.time()-T0:.1f}s")
    tlog("stage1")

    # ── гейты после форвардов (нарушение = crash без артефакта) ──
    ok = [r for r in rows if r.get("status") == "ok"]
    idmax = max(float(d["identity_dev"]) for d in dinfo)
    assert idmax == 0.0, f"G3_IDENTITY_FAIL INSTRUMENT_DEFECT: identity_dev_max={idmax} != 0"
    bad1 = [(r["doc"], r["d"], r["i"], r["n_fwd_mc"]) for r in ok if r["n_fwd_mc"] != 1]
    assert not bad1, f"G3_COVERAGE_FAIL INSTRUMENT_DEFECT: stage1 n_fwd_mc != 1: {bad1[:8]}"
    assert len(ok) == n_rows_expected, (
        f"INSTRUMENT_DEFECT: строк ok={len(ok)} != ожидалось {n_rows_expected}")
    zrows = zoo_rows_index(zoo_art)
    g_zoo16 = gate_gzoo16(rows, zrows, skip=args.skip_gzoo16)
    logline(f"гейты после stage 1: G-plan16=True G2=True (assert'ы в циклах) "
            f"G3-identity=True (max_dev={idmax}) G3-coverage(stage1)=True "
            f"G-zoo16 ok={g_zoo16['ok']} n_forwards={n_fwd['n']}")

    pilot_ev_rows, new_ev_rows = screen_events(rows)
    keep, drop = truncate_new(new_ev_rows)
    logline(f"screen(|inf|>={K_EXTREME:g}*floor_d): пилот={len(pilot_ev_rows)} "
            f"(перебираются ВСЕ), новые: screened={len(new_ev_rows)} → перебор {len(keep)} "
            f"(top-{TRUNC_TOPN}), усечено={len(drop)}; пороги d = "
            + " ".join(f"d{d}:{_f(K_EXTREME*FLOOR_D[d])}" for d in DGRID))
    for r in drop:
        logline(f"  truncated: doc={r['doc']} d={r['d']} i={r['i']} arm={r['w']} "
                f"rank={r['screen_rank_new']} inf={r['inf']:+.6f}")
    mlog({"n_events_screened": len(new_ev_rows), "n_events_pilot": len(pilot_ev_rows),
          "n_events_truncated": len(drop)})

    n_before = n_fwd["new"]
    ev_new = run_stage2(keep, ctx, fwd_plain, n_fwd, caches, lp0_by_doc, "new")
    nf0["s2_new"] = n_fwd["new"] - n_before
    n_before = n_fwd["new"]
    ev_pilot = run_stage2(pilot_ev_rows, ctx, fwd_plain, n_fwd, caches, lp0_by_doc, "pilot")
    nf0["s2_pilot"] = n_fwd["new"] - n_before
    n_stage2 = nf0["s2_new"] + nf0["s2_pilot"] + nf0["null"]
    assert n_stage2 <= BUDGET_STAGE2_FWD, (
        f"STAGE2_BUDGET_FAIL INSTRUMENT_DEFECT: форвардов stage 2 = {n_stage2} > "
        f"{BUDGET_STAGE2_FWD} (аппаратный сбой: правило усечения обязано держать <= "
        f"{TRUNC_TOPN}*max n_cand + Σ n_cand пилота)")
    n_bad_cov = [(e["doc"], e["d"], e["i"], e["n_fwd_mc"], e["n_cand"], e["len_jps"])
                 for e in (ev_new + ev_pilot)
                 if e["n_fwd_mc"] != e["n_cand"] or e["len_jps"] != e["n_cand"]]
    assert not n_bad_cov, (f"G3_COVERAGE_FAIL INSTRUMENT_DEFECT: stage2 n_fwd_mc != n_cand или "
                          f"len(jps) != n_cand: {n_bad_cov[:8]}")
    logline(f"stage2 done: перебрано new={len(ev_new)} pilot={len(ev_pilot)} "
            f"forward new = {nf0['s2_new']}/{nf0['s2_pilot']} (new/pilot), "
            f"всего вызовов={n_fwd['n']} wall={time.time()-T0:.1f}s")
    tlog("stage2")

    n_before = n_fwd["new"]
    null_recs, count_null = null_control(new_ev_rows, ctx, fwd_plain, n_fwd, caches, lp0_by_doc)
    nf0["null"] = n_fwd["new"] - n_before
    n_stage2 = nf0["s2_new"] + nf0["s2_pilot"] + nf0["null"]
    assert n_stage2 <= BUDGET_STAGE2_FWD, (
        f"STAGE2_BUDGET_FAIL INSTRUMENT_DEFECT: форвардов stage 2 (с нуллем) = {n_stage2} > "
        f"{BUDGET_STAGE2_FWD}")
    st = descriptive_counts(rows)
    st["null"] = dict(n_checked=len(null_recs), count_null=int(count_null),
                      expect=None if not null_recs else fnum(
                          len(null_recs) / float(mean_f([x["n_cand"] for x in null_recs]))),
                      records=null_recs)
    st["rate_s_per_forward"] = round((time.time() - T0) / max(n_fwd["n"], 1), 3)
    tlog("stats")

    # ── пилот-контроль: сверка с ожидаемыми 6/4 (числа из zoo r2 + enum r3, описательно) ──
    pilot_stable = sum(1 for e in ev_pilot if e["stable"])
    pilot_expect = pilot_expectation(zoo_art, enum_r3)
    pilot_dev = dict(zoo_screen_expected=pilot_expect["screened"],
                     zoo_stable_expected=pilot_expect["stable"],
                     observed_screened=len(ev_pilot), observed_stable=pilot_stable,
                     match=bool(len(ev_pilot) == pilot_expect["screened"]
                                and pilot_stable == pilot_expect["stable"]),
                     scope_pilot_docs=[d for d in DOCS if d in PILOT_DOCS],
                     expectation_source=pilot_expect["source"])
    logline(f"пилот-контроль (описательный, MINOR-5): screened={len(ev_pilot)}/"
            f"{pilot_expect['screened']} stable={pilot_stable}/{pilot_expect['stable']} "
            f"совпадение={pilot_dev['match']} (на вердикт не влияет)")

    # stage-2 поля в строки stage 1 (rows — единственный источник строк артефакта)
    by_key = {row_key(r): r for r in rows}
    for e in ev_new + ev_pilot:
        r = by_key[(e["doc"], e["d"], e["i"], e["arm"])]
        r["enum"] = dict(role=e["role"], mean_inf=e["mean_inf"], sd_inf=e["sd_inf"],
                         mean_kl=e["mean_kl"], mean_margin=e["mean_margin"],
                         mean_d_top1p=e["mean_d_top1p"], n_fwd_mc=e["n_fwd_mc"],
                         len_jps=e["len_jps"], n_fwd_new=e["n_fwd_new"], n_nan=e["n_nan"],
                         sign_same=e["sign_same"], abs_mean_ge_s_thr=e["abs_mean_ge_s_thr"],
                         stable=e["stable"], screen_rank_new=e["screen_rank_new"], thr=e["thr"])
    for r in rows:
        r.setdefault("enum", None)                    # не перебрано (усечение или не скрин)
    stable_new = [e for e in ev_new if e["stable"]]
    n_screened_new, n_enum_new = len(new_ev_rows), len(ev_new)
    gates = dict(g_plan16=True, g_zoo16=g_zoo16, g2=True, g3_identity=True, g3_coverage=True,
                 g_stage2_budget=True)
    verdict, rule, truncated = verdict_of(gates, n_screened_new, n_enum_new, len(stable_new))
    status = STATUS_MAP[verdict]
    status_note = {
        "DETECTED_STABLE": "в невиденных доках 16s-пула есть ≥1 устойчивое экстремальное влияние "
                           "подстановки (screen и точный перебор бачкета согласованы) — наблюдаемая "
                           "r4-b подтверждена в пуле. Это ответ зонда (attention-сигнал), не вердикт "
                           "машины S11.",
        "NO_STABLE_EXTREME": "устойчивых экстремальных влияний в невиденных доках нет; "
                             "экстремальные влияния не обобщаются на 16s-пул при K=100/S=0.5 "
                             "(следующий шаг — смена аппарата, не ре-ран).",
        "INSUFFICIENT_STAGE2": "stage 2 усечён (screen-событий больше 20), среди перебранных "
                               "устойчивых нет — счёт неполон, вердикта нет.",
        "INSTRUMENT_DEFECT": "гейт машины не пройден (или G-zoo16 пропущен) — вердикт не "
                             "публикуется; чинить инструмент.",
    }[verdict]

    events = dict(
        event_rule=dict(K=K_EXTREME, S=S_STABLE, floor_d={str(k): v for k, v in FLOOR_D.items()},
                        floor_d_source=FLOOR_D_SOURCE,
                        criterion="screen: |inf_screen| >= K*floor_d (inf_screen = ce0 - cej по "
                                  "плановому MC j'); подтверждение: mean_inf = среднее по ВСЕМ j' "
                                  "count-класса бачкета, устойчиво iff "
                                  "sign(mean_inf)==sign(inf_screen) И "
                                  "|mean_inf| >= S*K*floor_d",
                        trunc_topn=TRUNC_TOPN, trunc_tiebreak="(-|inf|, doc, d, i, arm)",
                        budget_stage2_fwd=BUDGET_STAGE2_FWD),
        pilot=dict(screened=len(ev_pilot), enumerated=len(ev_pilot), stable=pilot_stable,
                   list=ev_pilot, expected=pilot_expect, control=pilot_dev,
                   note="перебираются ВСЕГДА, вне top-20 и вне счётчиков n_events_* (MAJOR-1); "
                        "на вердикт не влияют (описательный контроль, MINOR-5)"),
        new=dict(n_events_screened=n_screened_new, n_events_enumerated=n_enum_new,
                 n_events_truncated=n_screened_new - n_enum_new, stable=len(stable_new),
                 list=ev_new, truncated=[dict(doc=r["doc"], d=r["d"], i=r["i"], arm=r["w"],
                                              rank=r["screen_rank_new"], inf_screen=r["inf"])
                                         for r in drop]),
        stage2_fwd_new=nf0["s2_new"], stage2_fwd_pilot=nf0["s2_pilot"], stage2_fwd_null=nf0["null"],
        n_fwd_stage2_total=n_stage2,
        k_sweep=st.pop("k_sweep"),
        enum_floor_count=int(st["enum_floor"]["n_events_new"]),
        count_null=int(count_null), unstable_new=[e for e in ev_new if not e["stable"]])

    n_meas_null = sum(1 for x in null_recs if x["jp_null"] is not None)
    n_measurements = len(ok) + sum(e["n_fwd_mc"] for e in (ev_new + ev_pilot)) + n_meas_null
    n_base_calls = n_fwd["n"] - n_fwd["new"]
    n_reused = n_measurements - n_fwd["new"]
    assert n_reused >= 0, (f"INSTRUMENT_DEFECT: n_reused={n_reused} < 0 "
                          f"(измерений {n_measurements} < вызовов модели {n_fwd['new']})")
    finished = datetime.datetime.now().isoformat(timespec="seconds")
    # md5_log — снимок лога ДО финальных 3 строк; len() фиксируется, чтобы инвариант
    # «префикс не менялся» проверялся в конце того же прогона (артефакт ≠ проза).
    md5_snapshot = md5_file(args.log)
    md5_snapshot_len = len(open(args.log, encoding="utf-8").read())
    payload = dict(
        source="s11_v3_probe_16s", kind="probe", machine="s11-v3-probe-16s",
        machine_subrevision=1, script_sha256=self_sha, tz_sha256=tz_sha, zoo_sha256=zoo_sha,
        enum_r3_sha256=enum_r3_sha, pool_sha256=pool_sha, pool_fp=pool["fp"],
        model=MODEL, device="cpu", dtype="fp32", n_threads=int(_t.get_num_threads()),
        seed=SEED, batch=BATCH, attn_implementation="eager", t_pred=T_PRED,
        d_grid=list(DGRID), channels=list(CHANNELS), n_per_arm=N_PER_ARM,
        window_planned=W_WINDOW, window_ext=W_WINDOW_EXT, win_resid=Z.WIN,
        docs=list(DOCS), pilot_docs=[d for d in DOCS if d in PILOT_DOCS],
        new_docs=[d for d in DOCS if d not in PILOT_DOCS], doc_T=Ts,
        K=K_EXTREME, S=S_STABLE, k_sweep=list(K_SWEEP), trunc_topn=TRUNC_TOPN,
        trunc_tiebreak="(-|inf|, doc, d, i, arm)", budget_stage2_fwd=BUDGET_STAGE2_FWD,
        floor_d={str(k): v for k, v in FLOOR_D.items()}, floor_d_source=FLOOR_D_SOURCE,
        floor_d_zoo_artifact={str(k): v for k, v in zflo.items()},
        floor_d_enum={str(k): v for k, v in FLOOR_D_ENUM.items()},
        floor_d_enum_source=FLOOR_D_ENUM_SOURCE,
        floor_d_enum_artifact={str(k): v for k, v in eflo.items()},
        started_at=started, finished_at=finished, wall_s=round(time.time() - T0, 1),
        n_rows=len(rows), n_rows_expected=n_rows_expected, n_fwd_plan=int(n_fwd_plan),
        n_forwards=int(n_fwd["n"]), n_fwd_new=int(n_fwd["new"]),
        n_fwd_reused=int(n_reused),
        n_base_calls=int(n_base_calls), n_fwd_stage1_new=int(nf0["s1"]),
        identity_dev_max=fnum(idmax), n_nan_total=int(sum(e["n_nan"] for e in (ev_new + ev_pilot))),
        rate_s_per_forward=st["rate_s_per_forward"],
        gates=gates, stats=st, events=events, rows=rows, cells=st.pop("cells"),
        n_measurements=int(n_measurements), n_meas_null=int(n_meas_null), doc_info=dinfo,
        selection=sel_info, plan=[p for p in plan if p.get("selected")],
        verdict=verdict, verdict_rule=rule, status=status, status_note=status_note,
        next_step=NEXT_STEP[verdict],
        # top-level зеркало главных счётчиков (поле claim из ТЗ §7; дублируют events.new/events.pilot)
        n_docs=len(DOCS), n_events_screened=n_screened_new, n_events_enumerated=n_enum_new,
        n_events_stable=len(stable_new), n_events_truncated=n_screened_new - n_enum_new,
        stage2_truncated=truncated, gates_ok_all=bool(verdict != "INSTRUMENT_DEFECT"),
        canon_path=CANON_ART, copy_path=os.path.abspath(args.out), canon_log=CANON_LOG,
        log_path=os.path.abspath(args.log), report_path=REPORT_PATH,
        md5_log=md5_snapshot, md5_snapshot_len=md5_snapshot_len,
        note="16s-скрининг устойчивых экстремальных влияний (ТЗ S11 r4-b rev3), lean-4 канала "
             "(inf/kl/margin/d_top1p, только logits): 17 каналов полного zoo (attn/grad/greedy) НЕ "
             "считались (MINOR-7), доп. форвардов на строку нет. md5_log — md5 лога ДО финальных "
             "3 строк (`verdict=…`, `ARTIFACT …`, маркер); строка `verdict(inf)=…` в разрез ВХОДИТ "
             "(правило enum r3, ТЗ §5). n_forwards — реальные вызовы модели = base/identity "
             "(n_base_calls = 2*len(DOCS)) + candidate-вызовы (n_fwd_new = stage1 n_fwd_stage1_new "
             "+ stage2 events + null); n_fwd_reused — измерения (n_measurements = скрин-строки "
             "+ Σ n_fwd_mc перебранных событий + нулль), закрытые кэшем (j,jp) без вызова "
             "модели. Скрин: 1 MC-бросок на строку (n_fwd_mc=1); подтверждение: полный перебор "
             "count-класса бачкета "
             "(n_fwd_mc==n_cand, len(jps)==n_cand). Пилот-доки 0..3 — контроль (bit-сверка плана и "
             "одиночных бросков с zoo r2), в счётчики n_events_* и в вердикт не входят.",
        marker=MARKER)
    payload = san(payload)
    for p_ in (CANON_ART, args.out):
        dump_json_atomic(payload, p_)
    write_report(payload, REPORT_PATH)
    with open(args.log) as f, open(CANON_LOG, "w") as g_:
        g_.write(f.read())
    gsum = {k: (v if k != "g_zoo16" else v["ok"]) for k, v in gates.items()}
    logline(f"verdict={verdict} status={status} events_new=screened/{n_screened_new} "
            f"enumerated/{n_enum_new} stable/{len(stable_new)} "
            f"pilot={len(ev_pilot)}/{pilot_stable} count_null={count_null} "
            f"gates={json.dumps(gsum, ensure_ascii=False)}")
    _body_now = open(args.log, encoding="utf-8").read()[:md5_snapshot_len]
    assert hashlib.md5(_body_now.encode()).hexdigest() == md5_snapshot and len(_body_now) == \
        md5_snapshot_len, ("INSTRUMENT_DEFECT: префикс лога (md5-разрез) изменился после снимка "
                           "md5_log — лог писался не в один проход (проверь, что прогон один)")
    logline(f"ARTIFACT {CANON_ART} sha={sha256_file(CANON_ART)[:16]} copy={args.out} "
            f"report={REPORT_PATH} log_copy={CANON_LOG} log_md5={payload['md5_log']} "
            f"wall={payload['wall_s']}s")
    STATUS["status"] = "ok"
    mlog({"finished_at": finished, "status": "ok", "verdict": verdict, "status_status": status,
          "n_forwards": int(n_fwd["n"]), "n_rows": len(rows), "md5_log": payload["md5_log"],
          "n_events_screened": n_screened_new, "n_events_stable": len(stable_new),
          "count_null": count_null, "duration_s": round(time.time() - T0, 1)})
    if RUN is not None:
        try:
            RUN.finish()
        except Exception:                                            # noqa: BLE001
            pass
    logline(MARKER)
    with open(args.log) as f, open(CANON_LOG, "w") as g_:
        g_.write(f.read())


def trackio_finalize():
    """Финальная точка trackio: status=ok при успехе и status=crash при исключении (краш —
    НЕ молча). Вынесено из __main__-гарда, чтобы ветка crash была тестируемой (смоук вызывает
    main() напрямую и в свой except обязан позвать ровно ЭТУ функцию)."""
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
